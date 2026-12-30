#!/usr/bin/env python3
"""Train the Qwen3 text autoencoder (paper Appendix A.2, Eq. 15).

    caption -> Qwen3-Embedding-0.6B (frozen) -> Linear 1024->256 -> Perceiver resampler -> z [32, 256]
    z -> projector -> 32 prefix embeddings -> Qwen3-1.7B + LoRA -> caption  (next-token loss)

Stage 1 trains the input projection, resampler, projector and decoder LoRA on image captions (LAION).
Stage 2 freezes the encoder side (input projection + resampler, so text latents are fixed after stage 1) and
continues the projector + LoRA on image and audio captions (LAION + AudioCaps).

Optional caption-style indicator (--style-mode): a short text prompt placed between the latent prefix and the
caption, e.g. "Caption:" for every caption (const), or "Audio caption:" for AudioCaps captions and "Caption:"
for LAION captions (by-source). The indicator tokens are not part of the loss.

    # stage 1
    accelerate launch train_text_autoencoder.py --stage 1 --output runs/text_ae/s1 \
        --laion-recaptions <laion>/recaptions/llava --laion-train manifests/laion_train.txt \
        --laion-val manifests/laion_val.txt --audiocaps-val <audiocaps>/val.csv --style-mode const
    # stage 2
    accelerate launch train_text_autoencoder.py --stage 2 --init runs/text_ae/s1/final --output runs/text_ae/s2 \
        --laion-recaptions <laion>/recaptions/llava --laion-train manifests/laion_train.txt \
        --audiocaps-train <audiocaps>/train.csv --laion-val manifests/laion_val.txt \
        --audiocaps-val <audiocaps>/val.csv --style-mode by-source
"""
import argparse
import json
import math
import os
import random
import shutil
import time
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from modaliff.text_autoencoder import (DEFAULT_CONFIG, DEFAULT_STYLE_PROMPTS, PerceiverResampler, Projector,
                                       TextAECollator, TextAutoencoder)
from modaliff.wandb_utils import init_wandb

TRAINABLE_FILES = ("input_proj", "resampler", "projector")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def load_laion_captions(recaptions: str, manifest: str, field: str):
    """[(key, caption)] for the keys of `manifest` (<shard>/<key> per line), in manifest order."""
    keys = [k.strip() for k in open(manifest) if k.strip()]
    wanted = set(keys)
    caps = {}
    for path in sorted(Path(recaptions).glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                k = f"{path.stem}/{rec['key']}"
                if k in wanted:
                    c = rec.get(field)
                    caps[k] = (c[0] if isinstance(c, list) else c).strip()
    missing = [k for k in keys if not caps.get(k)]
    if missing:
        raise ValueError(f"{len(missing)} manifest keys have no '{field}' caption, e.g. {missing[:3]}")
    return [(k, caps[k]) for k in keys]


def load_audiocaps_captions(csv_path: str):
    """[(audio_id, caption)], one item per caption."""
    from data_pipeline.extract_audiocaps_latents import read_audiocaps_rows
    return [(aid, cap) for aid, _, cap in read_audiocaps_rows(csv_path)]


def style_of(source: str, style_mode: str):
    if style_mode == "none":
        return None
    if style_mode == "const":
        return "neutral"
    return "audio" if source == "audiocaps" else "neutral"


class StepBatches:
    """Micro-batches of this rank for optimizer steps [start, total): global step s uses the samples
    perm_e[(s mod S) * G : (s mod S + 1) * G] of epoch e = s // S (a fresh permutation per epoch), split into
    `world * accum` micro-batches of `micro` items. Resuming at step s reproduces the same order."""

    def __init__(self, n, micro, accum, world, rank, steps_per_epoch, start, total, seed):
        self.n, self.micro, self.accum, self.world, self.rank = n, micro, accum, world, rank
        self.S, self.start, self.total, self.seed = steps_per_epoch, start, total, seed
        self._perm_epoch, self._perm = None, None

    def perm(self, epoch):
        if self._perm_epoch != epoch:
            g = torch.Generator().manual_seed(self.seed + epoch)
            self._perm, self._perm_epoch = torch.randperm(self.n, generator=g), epoch
        return self._perm

    def __len__(self):
        return (self.total - self.start) * self.accum

    def __iter__(self):
        G = self.micro * self.accum * self.world
        for s in range(self.start, self.total):
            p = self.perm(s // self.S)
            base = (s % self.S) * G + self.rank * self.accum * self.micro
            for a in range(self.accum):
                yield p[base + a * self.micro: base + (a + 1) * self.micro].tolist()


class Items(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def load_module_state(module: nn.Module, path: Path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict({k.removeprefix("_orig_mod."): v.float() for k, v in sd.items()}, strict=True)


def build_model(cfg, args, init_dir):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    enc_tok = AutoTokenizer.from_pretrained(cfg["encoder_model"])
    dec_tok = AutoTokenizer.from_pretrained(cfg["decoder_model"])
    if dec_tok.pad_token is None:
        dec_tok.pad_token = dec_tok.eos_token
    assert enc_tok.padding_side == "right" and dec_tok.padding_side == "right"
    encoder = AutoModel.from_pretrained(cfg["encoder_model"], torch_dtype=torch.bfloat16)
    decoder = AutoModelForCausalLM.from_pretrained(cfg["decoder_model"], torch_dtype=torch.bfloat16,
                                                   attn_implementation=args.attn_implementation)
    d_enc, d_dec, d = encoder.config.hidden_size, decoder.config.hidden_size, cfg["latent_dim"]
    torch.manual_seed(args.seed)
    if init_dir is not None and (init_dir / "decoder_lora").exists():
        decoder = PeftModel.from_pretrained(decoder, str(init_dir / "decoder_lora"), is_trainable=True)
    else:
        decoder = get_peft_model(decoder, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"], target_modules=list(cfg["lora_target_modules"])))
    resampler = PerceiverResampler(dim=d, num_queries=cfg["num_prefix_tokens"], num_layers=cfg["resampler_layers"],
                                   num_heads=cfg["resampler_heads"], ff_mult=cfg["resampler_ff_mult"])
    input_proj = nn.Linear(d_enc, d) if d != d_enc else None
    projector = Projector(d_in=d, d_out=d_dec, use_mlp=cfg["projector"] == "mlp")
    if init_dir is not None:
        for name, m in (("input_proj", input_proj), ("resampler", resampler), ("projector", projector)):
            if m is not None:
                load_module_state(m, init_dir / f"{name}.pt")
    model = TextAutoencoder(encoder, input_proj, resampler, projector, decoder,
                            noise_std=args.noise_std, noise_T=args.noise_T)
    return model, enc_tok, dec_tok


def trainable_parameters(model: TextAutoencoder, stage: int, freeze_projector: bool):
    groups = {"input_proj": model.input_proj, "resampler": model.resampler, "projector": model.projector}
    frozen = {"input_proj", "resampler"} if stage == 2 else set()
    if freeze_projector:
        frozen.add("projector")
    params = []
    for name, m in groups.items():
        if m is None:
            continue
        m.requires_grad_(name not in frozen)
        if name not in frozen:
            params += list(m.parameters())
    params += [p for n, p in model.decoder.named_parameters() if "lora_" in n]
    for n, p in model.decoder.named_parameters():
        p.requires_grad_("lora_" in n)
    return params


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path: Path, model: TextAutoencoder, cfg, optimizer, scheduler, step, extra):
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name in TRAINABLE_FILES:
        m = getattr(model, name)
        if m is not None:
            torch.save({k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, tmp / f"{name}.pt")
    model.decoder.save_pretrained(str(tmp / "decoder_lora"))
    (tmp / "config.json").write_text(json.dumps({**cfg, "step": step, **extra}, indent=2))
    if optimizer is not None:
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                            "python": random.getstate()}}, tmp / "training_state.pt")
    shutil.rmtree(path, ignore_errors=True)
    os.replace(tmp, path)


def prune_checkpoints(out: Path, keep_last: int, best: str):
    ckpts = sorted((p for p in out.glob("checkpoint-*") if p.is_dir() and not p.name.endswith(".tmp")),
                   key=lambda p: int(p.name.split("-")[1]))
    for p in ckpts[:-keep_last]:
        if p.name != best:
            shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_loss(model, collator, items, accelerator, batch_size):
    """Token-level CE and teacher-forced accuracy on the caption tokens, summed over all processes."""
    model.eval()
    mine = items[accelerator.process_index::accelerator.num_processes]
    stats = torch.zeros(3, device=accelerator.device, dtype=torch.float64)   # ce_sum, correct, tokens
    for i in range(0, len(mine), batch_size):
        b = {k: v.to(accelerator.device) for k, v in collator(mine[i:i + batch_size]).items()}
        with accelerator.autocast():
            _, logits = model(**b)
        M = logits.shape[1] - b["decoder_input_ids"].shape[1]
        pred = logits[:, M - 1:-1].float()          # position t predicts decoder token t
        tgt, mask = b["decoder_input_ids"], b["decoder_loss_mask"].bool()
        ce = F.cross_entropy(pred[mask], tgt[mask], reduction="sum")
        stats += torch.stack([ce.double(), (pred.argmax(-1) == tgt)[mask].sum().double(),
                              mask.sum().double()])
    stats = accelerator.reduce(stats, reduction="sum")
    model.train()
    return {"loss": (stats[0] / stats[2]).item(), "token_acc": (stats[1] / stats[2]).item()}


@torch.no_grad()
def generate(model, enc_tok, dec_tok, collator, captions, style, device, batch_size=32, max_new_tokens=96):
    """Greedy reconstruction: caption -> z (no noise) -> decoder(prefix [+ indicator]) until eos."""
    model.eval()
    ind = collator.style_ids.get(style, []) if collator.style_ids else []
    out = []
    for i in range(0, len(captions), batch_size):
        caps = captions[i:i + batch_size]
        enc = enc_tok([c + enc_tok.eos_token for c in caps], max_length=collator.max_encoder_len,
                      truncation=True, padding="longest", return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = model.projector(model.encode(enc["input_ids"], enc["attention_mask"]))
            if ind:
                emb = model.decoder.get_input_embeddings()(torch.tensor(ind, device=device))
                prefix = torch.cat([prefix, emb.unsqueeze(0).expand(len(caps), -1, -1).to(prefix.dtype)], 1)
            ids = model.decoder.generate(inputs_embeds=prefix, attention_mask=torch.ones(prefix.shape[:2], device=device),
                                         max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                         eos_token_id=dec_tok.eos_token_id, pad_token_id=dec_tok.pad_token_id)
        out += [t.strip() for t in dec_tok.batch_decode(ids, skip_special_tokens=True)]
    model.train()
    return out


def generation_metrics(refs, hyps):
    import sacrebleu
    norm = lambda s: " ".join(s.lower().split())
    exact = sum(norm(r) == norm(h) for r, h in zip(refs, hyps)) / max(len(refs), 1)
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    ratio = sum(len(h.split()) for h in hyps) / max(sum(len(r.split()) for r in refs), 1)
    return {"exact": exact, "bleu4": bleu, "len_ratio": ratio}


def evaluate(model, enc_tok, dec_tok, collator, val_sets, eval_styles, accelerator, args):
    raw = accelerator.unwrap_model(model)
    metrics, tables = {}, {}
    for name, items in val_sets.items():
        for k, v in eval_loss(model, collator, items, accelerator, args.eval_batch_size).items():
            metrics[f"val/{name}/{k}"] = v
    if accelerator.is_main_process:
        for name, items in val_sets.items():
            refs = [c for c, _ in items[:args.gen_samples]]
            for style in eval_styles:
                hyps = generate(raw, enc_tok, dec_tok, collator, refs, style, accelerator.device)
                tag = f"gen/{name}/{style or 'none'}"
                metrics.update({f"{tag}/{k}": v for k, v in generation_metrics(refs, hyps).items()})
                tables[tag] = list(zip(refs[:16], hyps[:16]))
    accelerator.wait_for_everyone()
    return metrics, tables


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--init", default=None, help="checkpoint dir to start from (required for stage 2)")
    p.add_argument("--resume", default=None, help="checkpoint dir of this run to continue ('latest' = newest)")
    # data
    p.add_argument("--laion-recaptions", required=True, help="directory of <shard>.jsonl caption files")
    p.add_argument("--laion-field", default="llava")
    p.add_argument("--laion-train", required=True, help="manifest of training keys (<shard>/<key>)")
    p.add_argument("--laion-val", default=None, help="manifest of validation keys")
    p.add_argument("--audiocaps-train", default=None, help="AudioCaps train csv (stage 2: merged corpus)")
    p.add_argument("--audiocaps-val", default=None, help="AudioCaps val csv")
    p.add_argument("--max-samples", type=int, default=0, help="use only the first N training items (tests)")
    # architecture (stage 2 inherits it from --init)
    p.add_argument("--projector", choices=["mlp", "linear"], default="mlp")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--style-mode", choices=["none", "const", "by-source"], default="none")
    p.add_argument("--style-prompts", default=json.dumps(DEFAULT_STYLE_PROMPTS))
    p.add_argument("--noise-std", type=float, default=0.01, help="Gaussian noise added to z while training")
    p.add_argument("--noise-T", type=int, default=0, help=">0: cosine-schedule noise with t ~ U[1, T] instead")
    p.add_argument("--freeze-projector", action="store_true", help="stage 2: train the LoRA only")
    p.add_argument("--max-encoder-len", type=int, default=256)
    p.add_argument("--max-decoder-len", type=int, default=256)
    # optimisation (paper: lr 1e-5, batch 64, 5 epochs stage 1 / 3 epochs stage 2)
    p.add_argument("--epochs", type=int, default=None, help="default 5 (stage 1) / 3 (stage 2)")
    p.add_argument("--batch-size", type=int, default=64, help="global batch size")
    p.add_argument("--micro-batch-size", type=int, default=64, help="per-GPU micro batch")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (tests; schedule unchanged)")
    p.add_argument("--attn-implementation", default="sdpa")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # logging / evaluation / checkpoints
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--gen-samples", type=int, default=256, help="captions per val set for reconstruction metrics")
    p.add_argument("--eval-only", action="store_true", help="evaluate --init and write eval.json, no training")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    from accelerate import Accelerator

    accelerator = Accelerator(mixed_precision="bf16")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume == "latest":
        ckpts = sorted(out.glob("checkpoint-*[0-9]"), key=lambda p: int(p.name.split("-")[1]))
        args.resume = str(ckpts[-1]) if ckpts else None
    resume = Path(args.resume) if args.resume else None
    init = Path(args.init) if args.init else None
    if args.stage == 2 and init is None and resume is None:
        raise SystemExit("stage 2 needs --init <stage-1 checkpoint>")
    epochs = args.epochs or (5 if args.stage == 1 else 3)

    # configuration: architecture from the checkpoint being continued, recipe from the command line
    src = resume or init
    cfg = dict(DEFAULT_CONFIG)
    if src is not None and (src / "config.json").exists():
        saved = json.loads((src / "config.json").read_text())
        cfg.update({k: saved[k] for k in DEFAULT_CONFIG if k in saved})
    elif src is None:
        cfg.update(projector=args.projector, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                   lora_dropout=args.lora_dropout)
    prompts = json.loads(args.style_prompts)
    cfg["style_mode"] = args.style_mode
    cfg["style_prompts"] = (None if args.style_mode == "none" else
                            {"neutral": prompts["neutral"]} if args.style_mode == "const" else
                            {"neutral": prompts["neutral"], "audio": prompts["audio"]})
    eval_styles = [None] if cfg["style_prompts"] is None else list(cfg["style_prompts"])

    model, enc_tok, dec_tok = build_model(cfg, args, resume or init)
    collator = TextAECollator(enc_tok, dec_tok, cfg["style_prompts"], args.max_encoder_len, args.max_decoder_len)

    # validation sets
    val_sets = {}
    if args.laion_val:
        val_sets["laion"] = [(c, style_of("laion", args.style_mode))
                             for _, c in load_laion_captions(args.laion_recaptions, args.laion_val, args.laion_field)]
    if args.audiocaps_val:
        val_sets["audiocaps"] = [(c, style_of("audiocaps", args.style_mode))
                                 for _, c in load_audiocaps_captions(args.audiocaps_val)]

    recipe = {"stage": args.stage, "init": str(init) if init else None, "epochs": epochs, "lr": args.lr,
              "batch_size": args.batch_size, "noise_std": args.noise_std, "noise_T": args.noise_T,
              "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
              "freeze_projector": args.freeze_projector, "laion_train": args.laion_train,
              "audiocaps_train": args.audiocaps_train, "seed": args.seed}

    if args.eval_only:
        model = accelerator.prepare(model)
        metrics, tables = evaluate(model, enc_tok, dec_tok, collator, val_sets, eval_styles, accelerator, args)
        if accelerator.is_main_process:
            (out / "eval.json").write_text(json.dumps({"checkpoint": str(init), "metrics": metrics,
                                                       "examples": tables}, indent=2))
            print(json.dumps(metrics, indent=2))
        return

    # training data
    items = [(c, style_of("laion", args.style_mode))
             for _, c in load_laion_captions(args.laion_recaptions, args.laion_train, args.laion_field)]
    if args.audiocaps_train:
        items += [(c, style_of("audiocaps", args.style_mode)) for _, c in load_audiocaps_captions(args.audiocaps_train)]
    if args.max_samples:
        items = random.Random(args.seed).sample(items, min(args.max_samples, len(items)))
    world = accelerator.num_processes
    assert args.batch_size % (args.micro_batch_size * world) == 0, "batch size must be micro x GPUs x accum"
    accum = args.batch_size // (args.micro_batch_size * world)
    steps_per_epoch = len(items) // args.batch_size
    total_steps = steps_per_epoch * epochs
    warmup = int(total_steps * args.warmup_ratio)

    params = trainable_parameters(model, args.stage, args.freeze_projector)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step = 0
    if resume is not None and (resume / "training_state.pt").exists():
        state = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        random.setstate(state["rng"]["python"])
        torch.set_rng_state(state["rng"]["torch"])
    model, optimizer = accelerator.prepare(model, optimizer)
    model.train()

    n_train = sum(p.numel() for p in params)
    if accelerator.is_main_process:
        print(f"stage {args.stage}: {len(items)} captions, {steps_per_epoch} steps/epoch x {epochs} epochs = "
              f"{total_steps} steps (batch {args.batch_size} = {args.micro_batch_size} x {world} GPUs x {accum}); "
              f"{n_train / 1e6:.2f}M trainable params; start at step {step}", flush=True)

    run = None
    if accelerator.is_main_process and args.wandb_project:
        id_file = out / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:12]
        id_file.write_text(run_id)
        run = init_wandb(project=args.wandb_project, name=args.wandb_run or out.name, id=run_id, resume="allow",
                         config={**cfg, **recipe, "total_steps": total_steps, "steps_per_epoch": steps_per_epoch,
                                 "n_train_items": len(items), "trainable_params": n_train, "world": world,
                                 "micro_batch_size": args.micro_batch_size, "accum": accum})

    def log(payload, tables=None):
        if run is None:
            return
        import wandb
        if tables:
            for tag, rows in tables.items():
                payload[f"examples/{tag}"] = wandb.Table(columns=["reference", "reconstruction"],
                                                         data=[list(r) for r in rows])
        run.log(payload, step=step)

    best_path = out / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {"loss": float("inf"), "name": ""}

    def checkpoint(name, metrics=None):
        nonlocal best
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            save_checkpoint(out / name, accelerator.unwrap_model(model), cfg, optimizer, scheduler, step,
                            {"recipe": recipe, "metrics": metrics or {}})
            if metrics:
                # best = mean val loss over the sets this stage trains on (AudioCaps only once it is in the data)
                sel = [v for k, v in metrics.items() if k.endswith("/loss")
                       and (args.audiocaps_train or not k.startswith("val/audiocaps/"))]
                score = sum(sel) / max(1, len(sel))
                if score < best["loss"]:
                    best = {"loss": score, "name": name, "step": step}
                    best_path.write_text(json.dumps(best))
            prune_checkpoints(out, args.keep_last, best["name"])
        accelerator.wait_for_everyone()

    loader = DataLoader(Items(items), batch_sampler=StepBatches(
        len(items), args.micro_batch_size, accum, world, accelerator.process_index, steps_per_epoch, step,
        total_steps, args.seed), collate_fn=collator, num_workers=args.num_workers, pin_memory=True)
    stop = min(total_steps, args.max_steps) if args.max_steps else total_steps
    it = iter(loader)
    t0, seen, tokens, loss_acc = time.time(), 0, 0, 0.0
    while step < stop:
        for a in range(accum):
            batch = {k: v.to(accelerator.device, non_blocking=True) for k, v in next(it).items()}
            ctx = accelerator.no_sync(model) if a < accum - 1 else torch.enable_grad()
            with ctx, accelerator.autocast():
                loss, _ = model(**batch)
                accelerator.backward(loss / accum)
            loss_acc += loss.detach().float() / accum
            seen += batch["decoder_input_ids"].shape[0]
            tokens += int(batch["decoder_loss_mask"].sum())
        grad_norm = accelerator.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_every == 0 or step == stop:
            mean_loss = accelerator.reduce(loss_acc.reshape(1), reduction="mean").item() / (
                args.log_every if step % args.log_every == 0 else step % args.log_every)
            dt = time.time() - t0
            payload = {"train/loss": mean_loss, "train/lr": scheduler.get_last_lr()[0],
                       "train/grad_norm": float(grad_norm), "train/epoch": step / steps_per_epoch,
                       "perf/samples_per_s": seen * world / dt, "perf/caption_tokens_per_s": tokens * world / dt,
                       "perf/gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            if accelerator.is_main_process:
                eta = (stop - step) * dt / max(1, args.log_every) / 3600
                print(f"step {step}/{stop}  loss {mean_loss:.4f}  lr {payload['train/lr']:.2e}  "
                      f"{payload['perf/samples_per_s']:.0f} samples/s  mem {payload['perf/gpu_mem_gb']:.1f} GB  "
                      f"eta {eta:.2f} h", flush=True)
            log(payload)
            t0, seen, tokens, loss_acc = time.time(), 0, 0, 0.0

        end_of_epoch = step % steps_per_epoch == 0
        if val_sets and (step % args.eval_every == 0 or step == stop):
            metrics, tables = evaluate(model, enc_tok, dec_tok, collator, val_sets, eval_styles, accelerator, args)
            if accelerator.is_main_process:
                print("  " + "  ".join(f"{k} {v:.4f}" for k, v in sorted(metrics.items())), flush=True)
            log(dict(metrics), tables)
            if step % args.save_every == 0 or end_of_epoch or step == stop:
                checkpoint(f"checkpoint-{step}", metrics)
        elif step % args.save_every == 0 or end_of_epoch:
            checkpoint(f"checkpoint-{step}")

    if step >= total_steps:
        checkpoint("final")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
