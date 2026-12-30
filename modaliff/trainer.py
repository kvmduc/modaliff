"""Training loops: one-to-one base training (Eq. 8), learning image<->audio without image-audio pairs
(Eq. 10) and LoRA multi-condition finetuning (Eq. 13)."""
from __future__ import annotations

import json
import os
import random
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import AutocastKwargs
from ema_pytorch import EMA
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .latents import as_tokens, scale
from .model import AUDIO, IMAGE, TEXT

# one-to-one routes: name -> (target modality, condition modality, data source)
ROUTES = {
    "t2i": (IMAGE, TEXT, "image_text"),
    "i2t": (TEXT, IMAGE, "image_text"),
    "t2a": (AUDIO, TEXT, "image_text"),      # the joint dataset also yields the audio-caption pair
    "a2t": (TEXT, AUDIO, "image_text"),
    "a2i": (IMAGE, AUDIO, "image_audio"),
    "i2a": (AUDIO, IMAGE, "image_audio"),
}

# learning image<->audio without image-audio pairs (Eq. 10). A batch holds an image-text pair and an
# independent audio-text pair; the caption paired with the condition provides the teacher route.
UNPAIRED_SLOTS = {"image": IMAGE, "image_text": TEXT, "audio": AUDIO, "audio_text": TEXT}
UNPAIRED_TASKS = [
    dict(name="a2i", target="image", cond="audio", teacher_cond="audio_text"),
    dict(name="i2a", target="audio", cond="image", teacher_cond="image_text"),
]
PAIRED_TASKS = [
    dict(name="t2i", target="image", cond="image_text"),
    dict(name="i2t", target="image_text", cond="image"),
    dict(name="t2a", target="audio", cond="audio_text"),
    dict(name="a2t", target="audio_text", cond="audio"),
]

# multi-condition finetuning tasks per composed-pair mode (Eq. 13). The student sees
# `cond_key` as context and `extra_key` as an extra condition; the teacher sees txt12.
COMPOSITION_TASKS = {
    "img_img": [
        dict(name="(T+I)->I", target_key="img1", target_cls=IMAGE,
             cond_key="txt1", cond_cls=TEXT, extra_key="img2", extra_cls=IMAGE),
    ],
    "audio_audio": [
        dict(name="(T+A)->A", target_key="audio1", target_cls=AUDIO,
             cond_key="txt1", cond_cls=TEXT, extra_key="audio2", extra_cls=AUDIO),
    ],
    "img_audio": [
        dict(name="(T+A)->I", target_key="img1", target_cls=IMAGE,
             cond_key="txt1", cond_cls=TEXT, extra_key="audio2", extra_cls=AUDIO),
        dict(name="(T+I)->A", target_key="audio2", target_cls=AUDIO,
             cond_key="img1", cond_cls=IMAGE, extra_key="txt2", extra_cls=TEXT),
        # the target of a text output is the composed caption itself: regress onto it directly
        dict(name="(I+A)->T", target_key="txt12", target_cls=TEXT,
             cond_key="img1", cond_cls=IMAGE, extra_key="audio2", extra_cls=AUDIO, supervised=True),
    ],
}
COMPOSED_MODALITY = {"img1": IMAGE, "img2": IMAGE, "audio1": AUDIO, "audio2": AUDIO,
                     "txt1": TEXT, "txt2": TEXT, "txt12": TEXT}


def parameters_only(state: dict) -> dict:
    """Drop the noise-schedule buffers that older checkpoints stored next to the weights."""
    keep = ("model.", "ema_model.model.", "online_model.model.")
    return {k: v for k, v in state.items() if k.startswith(keep) or k in ("initted", "step")}


def cycle(loader):
    while True:
        yield from loader


class Trainer:
    """Optimiser, EMA, mixed precision and checkpointing around a diffusion model.

    Checkpoints (`model-<step>.pt`) hold the online weights ("model"), the EMA wrapper state
    ("ema", whose "ema_model.model.*" entries are the denoiser used for sampling), the optimiser
    state and the run config.
    """

    def __init__(self, diffusion, *, results_dir, config: dict, batch_size: int, lr: float,
                 num_steps: int, warmup_steps: int = 0, save_every: int = 10_000,
                 ema_decay: float = 0.995, ema_update_every: int = 10, max_grad_norm: float = 1.0,
                 mixed_precision: str = "bf16", log_every: int = 200, wandb_project: Optional[str] = None,
                 on_save_cmd: Optional[str] = None):
        self.accelerator = Accelerator(
            split_batches=True, mixed_precision=mixed_precision,
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
        self.batch_size = batch_size
        self.lr, self.num_steps, self.warmup_steps = lr, num_steps, warmup_steps
        self.save_every, self.max_grad_norm, self.log_every = save_every, max_grad_norm, log_every
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.on_save_cmd = on_save_cmd
        self.step = 0

        self.opt = AdamW([p for p in diffusion.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        if self.is_main:
            self.ema = EMA(diffusion, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)
            (self.results_dir / "config.json").write_text(json.dumps(config, indent=2))
        self.model, self.opt = self.accelerator.prepare(diffusion, self.opt)

        self.wandb = None
        if wandb_project and self.is_main:
            import wandb
            from .wandb_utils import init_wandb
            # one wandb run per results dir, continued across resubmissions
            id_file = self.results_dir / "wandb_id.txt"
            if not id_file.exists():
                id_file.write_text(uuid.uuid4().hex[:12])
            init_wandb(project=wandb_project, name=self.results_dir.name, config=config,
                       id=id_file.read_text().strip(), resume="allow")
            self.wandb = wandb

    @property
    def device(self):
        return self.accelerator.device

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def diffusion(self):
        return self.accelerator.unwrap_model(self.model)

    def loader(self, dataset: Dataset, num_workers: int = 4) -> "cycle":
        cached = getattr(dataset, "cache_in_ram", False)
        workers = 0 if cached else num_workers
        dl = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True,
                        pin_memory=not cached, num_workers=workers,
                        **(dict(prefetch_factor=2, persistent_workers=True) if workers > 0 else {}))
        return cycle(self.accelerator.prepare(dl))

    # ── checkpoints ──────────────────────────────────────────────────────────
    def save(self):
        if not self.accelerator.is_local_main_process:
            return
        path = self.results_dir / f"model-{self.step}.pt"
        tmp = path.with_name(f".{path.name}.tmp")
        torch.save({"step": self.step, "model": self.accelerator.get_state_dict(self.model),
                    "ema": self.ema.state_dict(), "opt": self.opt.state_dict(), "config": self.config}, tmp)
        os.replace(tmp, path)  # never leave a half-written checkpoint behind
        if self.on_save_cmd:
            cmd = self.on_save_cmd.format(ckpt=path, step=self.step)
            try:  # e.g. submit an evaluation job; never blocks or stops training
                subprocess.Popen(cmd, shell=True, stdout=open(self.results_dir / "on_save.log", "a"),
                                 stderr=subprocess.STDOUT)
                print(f"[on-save] {cmd}", flush=True)
            except Exception as e:
                print(f"[on-save] failed to launch {cmd!r}: {e}", flush=True)

    def resume(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        self.diffusion.load_state_dict(parameters_only(data["model"]))
        self.opt.load_state_dict(data["opt"])
        if self.is_main:
            self.ema.load_state_dict(parameters_only(data["ema"]))
        self.step = data["step"]

    def load_ema(self, path):
        """Continue the EMA of a training checkpoint (the online weights are loaded by the caller)."""
        if self.is_main:
            data = torch.load(path, map_location=self.device, weights_only=True)
            self.ema.load_state_dict(parameters_only(data["ema"]))

    # ── loop ─────────────────────────────────────────────────────────────────
    def _fit(self, loss_fn: Callable[[], Dict[str, torch.Tensor]]):
        acc = self.accelerator
        sums, counts, t_log, s_log = {}, {}, time.time(), self.step
        with tqdm(initial=self.step, total=self.num_steps, disable=not self.is_main) as pbar:
            while self.step < self.num_steps:
                self.model.train()
                if self.warmup_steps > 0 and self.step < self.warmup_steps:
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr * (self.step + 1) / self.warmup_steps

                logs = loss_fn()                      # forward + backward
                acc.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.opt.step()
                self.opt.zero_grad()
                self.step += 1

                if self.is_main:
                    self.ema.update()
                    for k, v in logs.items():  # running means since the last log (per-route losses are sparse)
                        sums[k] = sums.get(k, 0.0) + v.item()
                        counts[k] = counts.get(k, 0) + 1
                    if self.wandb is not None and self.step % self.log_every == 0:
                        dt = (time.time() - t_log) / max(1, self.step - s_log)
                        self.wandb.log({**{k: sums[k] / counts[k] for k in sums},
                                        "lr": self.opt.param_groups[0]["lr"], "sec_per_step": dt,
                                        "samples_per_sec": self.batch_size / dt,
                                        "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30
                                        if torch.cuda.is_available() else 0.0}, step=self.step)
                        sums, counts, t_log, s_log = {}, {}, time.time(), self.step
                    if self.step % self.save_every == 0:
                        self.save()
                pbar.set_description(f"loss {logs['loss'].item():.4f}")
                acc.wait_for_everyone()
                pbar.update(1)
        acc.print("training complete")

    def train(self, routes: Sequence[str], image_text: Dataset, image_audio: Optional[Dataset] = None,
              extra_image_text: Optional[Dataset] = None, extra_upsample: int = 1):
        """One-to-one training. Each step draws one route (the same on every rank) and a batch
        from its data source. `image_text` yields (image, text, audio, audio_text) items;
        `image_audio` yields (image, audio) pairs; `extra_image_text` yields (image, text) pairs
        that are used for the text->image route only (`extra_upsample` sets their weight)."""
        loaders = {"image_text": self.loader(image_text, num_workers=8)}
        if image_audio is not None:
            loaders["image_audio"] = self.loader(image_audio)
        if extra_image_text is not None:
            loaders["extra"] = self.loader(extra_image_text)

        plan = [(r, *ROUTES[r]) for r in routes]
        if any(src == "image_audio" for *_, src in plan) and image_audio is None:
            raise ValueError("a2i / i2a routes need an image-audio dataset")
        if extra_image_text is not None and "t2i" in routes:
            plan += [("t2i_extra", IMAGE, TEXT, "extra")] * max(1, extra_upsample)

        def loss_fn():
            name, tgt_mod, ctx_mod, src = random.Random(self.step).choice(plan)
            batch = next(loaders[src])
            if src == "image_text":
                image, text, audio, audio_text = batch
                pick = {IMAGE: image, AUDIO: audio}
                text_for = audio_text if AUDIO in (tgt_mod, ctx_mod) else text
                target = text_for if tgt_mod == TEXT else pick[tgt_mod]
                context = text_for if ctx_mod == TEXT else pick[ctx_mod]
            elif src == "image_audio":
                image, audio = batch
                target, context = (image, audio) if tgt_mod == IMAGE else (audio, image)
            else:  # extra image-text pairs, text->image only
                target, context = batch
            target = scale(as_tokens(target).to(self.device), tgt_mod)
            context = scale(as_tokens(context).to(self.device), ctx_mod)
            B = target.shape[0]
            with self.accelerator.autocast():
                loss = self.model(target, context=context,
                                  target_class=torch.full((B,), tgt_mod, device=self.device, dtype=torch.long),
                                  context_class=torch.full((B,), ctx_mod, device=self.device, dtype=torch.long))
            self.accelerator.backward(loss)
            return {"loss": loss.detach(), f"loss/{name}": loss.detach()}

        self._fit(loss_fn)

    def train_unpaired(self, image_text: Dataset, num_refine_steps: int = 3, lambda_unpaired: float = 1.0,
                       lambda_paired: float = 1.0):
        """Learn audio->image and image->audio from image-text and audio-text pairs only (Eq. 10),
        jointly with the four paired routes (Eq. 6). `image_text` yields (image, text, audio, audio_text)."""
        batches = self.loader(image_text, num_workers=8)

        def loss_fn():
            batch = dict(zip(UNPAIRED_SLOTS, next(batches)))
            xs = {k: scale(as_tokens(v.to(self.device, non_blocking=True)), UNPAIRED_SLOTS[k]) for k, v in batch.items()}
            B = xs["image"].shape[0]
            t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device).long()
            # the teacher passes run under no_grad inside this autocast region: disable the weight cache
            with self.accelerator.autocast(autocast_handler=AutocastKwargs(cache_enabled=False)):
                terms = self.diffusion.unpaired_losses(xs, UNPAIRED_SLOTS, t, UNPAIRED_TASKS, PAIRED_TASKS,
                                                       num_refine_steps=num_refine_steps,
                                                       lambda_unpaired=lambda_unpaired, lambda_paired=lambda_paired)
                loss = terms["loss"].mean()
            self.accelerator.backward(loss)
            return {"loss": loss.detach(), **{k: v.mean().detach() for k, v in terms.items() if k != "loss"}}

        self._fit(loss_fn)

    def train_composition(self, composed: Dataset, num_refine_steps: int = 3, loss_weight: float = 1.0):
        """LoRA finetuning on composed pairs (Eq. 13). Only the adapters train; the base
        one-to-one routes are untouched (run them with the adapters disabled)."""
        tasks = COMPOSITION_TASKS[composed.mode]
        dl = DataLoader(composed, batch_size=self.batch_size, shuffle=True, drop_last=True,
                        num_workers=4, pin_memory=True)
        batches = cycle(self.accelerator.prepare(dl))

        def loss_fn():
            batch = next(batches)
            xs = {k: scale(as_tokens(v.to(self.device, non_blocking=True)), COMPOSED_MODALITY[k])
                  for k, v in batch.items()}
            B = next(iter(xs.values())).shape[0]
            t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device).long()
            # teacher passes run under no_grad inside this autocast region; disable the autocast
            # weight cache so the student's adapters still receive gradients
            with self.accelerator.autocast(autocast_handler=AutocastKwargs(cache_enabled=False)):
                terms = self.diffusion.composition_losses(xs, t, tasks, num_refine_steps=num_refine_steps,
                                                          frozen_teacher=True)
                loss = loss_weight * terms["loss"].mean()
            self.accelerator.backward(loss)
            return {"loss": loss.detach(), **{k: v.mean().detach() for k, v in terms.items() if k != "loss"}}

        self._fit(loss_fn)
