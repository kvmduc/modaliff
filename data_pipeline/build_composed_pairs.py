#!/usr/bin/env python3
"""Composed pairs, step 3: encode the composed captions and write the training pair files.

Reads the jsonl files of compose_captions.py, keeps ONE partner per primary sample (the highest
judge composite), removes duplicate caption versions (keeping at most --max-versions), encodes them with
the text-autoencoder encoder and writes one file per primary sample. The pairs are shuffled (--seed);
the first --num-test (paper: 1K) are held out for evaluation in --test-dir, and the next --num-pairs
(paper: 50K) form the training set in --output-dir:

    <output-dir>/<primary_rel>                  (same relative path as the primary caption latent)
        {"txt12":      Tensor (V, 32, 256) float32,   # V <= 5 composed-caption latents
         "txt12_text": [V composed captions],
         "img2" | "audio2": Tensor (768,) | (512,) float32,   # partner modality latent
         "txt2":       Tensor (32, 256) float32}      # partner caption latent (img_audio only)
    <output-dir>/metadata.json                  mode, keys, primary/partner dirs (absolute), ...
    <output-dir>/pairing_<shard>.json           primary_rel -> partner_rel
    <test-dir>/...                              the held-out pairs, same layout

This is the --pairs-dir of train_composable.py (ComposedPairsDataset); mode and the primary text /
modality dirs are taken from metadata.json. Shard with --num-shards/--shard-id; --resume skips files that
already exist.

    python -m data_pipeline.build_composed_pairs --mode img_audio \
        --primary-txt-dir <laion>/caption_qwen3 --primary-mod-dir <laion>/image_clip \
        --partner-txt-dir <audiocaps>/caption_qwen3 --partner-mod-dir <audiocaps>/audio_clap \
        --composed '<work>/composed_img_audio_*.jsonl' --text-ae-ckpt <text_ae_checkpoint> \
        --output-dir <composed_pairs>/img_audio
"""
import argparse
import glob
import json
import random
from pathlib import Path

from data_pipeline.composed_common import (add_mode_args, load_modality_latent, load_text_latent,
                                           resolve_mode)


def load_composed(patterns):
    """Best-composite record per primary_rel, sorted by primary_rel."""
    best = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    pr = rec["primary_rel"]
                    if pr not in best or rec["composite"] > best[pr]["composite"]:
                        best[pr] = rec
    return [best[k] for k in sorted(best)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_mode_args(p, mod_dirs=True)
    p.add_argument("--composed", required=True, nargs="+", help="Composed jsonl file(s) / glob(s).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--test-dir", default=None, help="Held-out pairs (default: <output-dir>_test).")
    p.add_argument("--num-pairs", type=int, default=50_000, help="Training pairs (paper: 50K; 0 = all).")
    p.add_argument("--num-test", type=int, default=1000, help="Held-out pairs (paper: 1K).")
    p.add_argument("--max-versions", type=int, default=5, help="Max composed captions stored per pair.")
    p.add_argument("--text-ae-ckpt", required=True, help="Text-autoencoder checkpoint dir (resampler.pt, input_proj.pt).")
    p.add_argument("--text-encoder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--batch-size", type=int, default=64, help="Pairs per write loop.")
    p.add_argument("--encode-batch", type=int, default=64, help="Captions per encoder forward.")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Skip pair files that already exist.")
    p.add_argument("--seed", type=int, default=42, help="Seed of the train / test split.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cfg = resolve_mode(p, args)

    import torch
    from tqdm import tqdm

    from data_pipeline.common import encode_texts, load_text_encoder

    partner_txt_dir, partner_mod_dir = Path(args.partner_txt_dir), Path(args.partner_mod_dir)
    records = load_composed(args.composed)
    random.Random(args.seed).shuffle(records)
    test = records[:args.num_test]
    train = records[args.num_test:]
    if args.num_pairs > 0:
        train = train[:args.num_pairs]
    print(f"[build] mode={cfg.name}: {len(records)} composed pairs -> {len(train)} train, {len(test)} test")
    splits = [(Path(args.output_dir), train), (Path(args.test_dir or f"{args.output_dir.rstrip('/')}_test"), test)]

    keys = ["txt12", "txt12_text", cfg.partner_mod_key] + (["txt2"] if cfg.save_txt2 else [])
    jobs = []  # (output dir, record) of this shard
    for out_dir, split in splits:
        if not split:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        shard = sorted(split, key=lambda r: r["primary_rel"])[args.shard_id::args.num_shards]
        jobs += [(out_dir, r) for r in shard]
        pairing_path = out_dir / f"pairing_{args.shard_id}.json"
        if not pairing_path.exists():
            pairing_path.write_text(json.dumps({r["primary_rel"]: r["partner_rel"] for r in shard}, indent=2))
        metadata_path = out_dir / "metadata.json"
        if not metadata_path.exists():
            metadata_path.write_text(json.dumps({
                "version": 1,
                "mode": cfg.name,
                "keys": keys,
                "primary_txt_dir": str(Path(args.primary_txt_dir).resolve()),
                "primary_mod_dir": str(Path(args.primary_mod_dir).resolve()),
                "partner_txt_dir": str(partner_txt_dir.resolve()),
                "partner_mod_dir": str(partner_mod_dir.resolve()),
                "partner_mod_key": cfg.partner_mod_key,
                "save_txt2": cfg.save_txt2,
                "same_source": cfg.same_source,
                "qwen3_ckpt": str(Path(args.text_ae_ckpt).resolve()),
                "num_prefix_tokens": 32,
                "resampler_dim": 256,
                "num_pairs": len(split),
                "seed": args.seed,
                "num_shards": args.num_shards,
                "builder": "data_pipeline/build_composed_pairs.py",
            }, indent=2))
    print(f"[build] shard {args.shard_id}/{args.num_shards}: {len(jobs)} pair files")

    device = args.device if torch.cuda.is_available() else "cpu"
    text_ae = load_text_encoder(args.text_ae_ckpt, device, args.text_encoder)
    n_done = 0
    for start in tqdm(range(0, len(jobs), args.batch_size), desc="Encoding txt12"):
        items, flat = [], []
        for out_dir, rec in jobs[start:start + args.batch_size]:
            out_path = out_dir / rec["primary_rel"]
            if args.resume and out_path.exists():
                continue
            try:
                mod2 = load_modality_latent(partner_mod_dir / rec["partner_rel"])
                txt2 = load_text_latent(partner_txt_dir / rec["partner_rel"]) if cfg.save_txt2 else None
            except Exception as e:  # noqa: BLE001 - missing partner latent
                print(f"  [skip] {rec['primary_rel']}: {e}")
                continue
            versions = list(dict.fromkeys(v for v in rec["txt12"] if v))[:args.max_versions]
            if versions:
                items.append((out_path, mod2, txt2, versions))
                flat.extend(versions)
        if not items:
            continue
        latents = torch.cat([encode_texts(text_ae, flat[s:s + args.encode_batch], append_eos=True)
                             for s in range(0, len(flat), args.encode_batch)])
        offset = 0
        for out_path, mod2, txt2, versions in items:
            pair = {"txt12": latents[offset:offset + len(versions)].clone(), "txt12_text": versions,
                    cfg.partner_mod_key: mod2.clone()}
            offset += len(versions)
            if cfg.save_txt2:
                pair["txt2"] = txt2.clone()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(pair, out_path)
            n_done += 1
    print(f"[build] wrote {n_done} pair files")


if __name__ == "__main__":
    main()
