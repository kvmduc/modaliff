#!/usr/bin/env python3
"""Encode captions into text-autoencoder latents (text only; no images or audio needed).

LAION   --recaptions <dir of <shard>.jsonl> --field llava --keys <manifest of <shard>/<key>>
        -> <output>/<shard>/<key>.pt   {"latent": Tensor (32, 256) float32, "text": [caption]}
AudioCaps --audiocaps-csv <split>.csv
        -> <output>/<audio_id>.pt      {"latent": Tensor (K, 32, 256) float32, "text": [K captions]}
                                        (squeezed to (32, 256) when K == 1)

These are the --text-dir / --audio-text-dir / --extra-text-dir inputs of train.py. Captions are encoded as the
text autoencoder is trained (caption + eos, at most --max-length tokens); --no-eos drops the eos string.
Existing outputs are skipped.

    python -m data_pipeline.encode_captions --text-ae-ckpt runs/text_ae/s1/final --output latents/laion/caption_qwen3 \
        --recaptions recaptions/llava --field llava --keys manifests/laion_all.txt
    python -m data_pipeline.encode_captions --text-ae-ckpt runs/text_ae/s1/final \
        --output latents/audiocaps/caption_qwen3 --audiocaps-csv audiocaps/train.csv
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tqdm import tqdm


def laion_groups(recaptions, field, keys_file):
    keys = [k.strip() for k in open(keys_file) if k.strip()]
    wanted, caps = set(keys), {}
    for path in sorted(Path(recaptions).glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                k = f"{path.stem}/{rec['key']}"
                if k in wanted:
                    c = rec.get(field)
                    caps[k] = [(c[0] if isinstance(c, list) else c).strip()]
    missing = [k for k in keys if not caps.get(k, [""])[0]]
    if missing:
        raise ValueError(f"{len(missing)} keys without a '{field}' caption, e.g. {missing[:3]}")
    return [(k, caps[k]) for k in keys]


def audiocaps_groups(csv_path):
    from data_pipeline.extract_audiocaps_latents import load_audiocaps_csv
    return sorted(load_audiocaps_csv(csv_path).items())


@torch.no_grad()
def encode(codec, texts, max_length, append_eos):
    tok = codec.enc_tokenizer
    enc = tok([t + tok.eos_token if append_eos else t for t in texts], max_length=max_length, truncation=True,
              padding="longest", return_tensors="pt").to(codec.device)
    hidden = codec.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
    if codec.input_proj is not None:
        hidden = codec.input_proj(hidden)
    return codec.resampler(hidden, enc["attention_mask"]).float().cpu()


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-ae-ckpt", required=True, help="text-autoencoder dir (resampler.pt, input_proj.pt)")
    p.add_argument("--output", required=True)
    p.add_argument("--recaptions", default=None)
    p.add_argument("--field", default="llava")
    p.add_argument("--keys", default=None, help="manifest of <shard>/<key> (LAION)")
    p.add_argument("--audiocaps-csv", default=None)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--no-eos", action="store_true")
    p.add_argument("--batch-size", type=int, default=256, help="captions per forward pass")
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if (args.audiocaps_csv is None) == (args.keys is None):
        p.error("give either --keys (with --recaptions) or --audiocaps-csv")

    from data_pipeline.common import load_text_encoder

    groups = (audiocaps_groups(args.audiocaps_csv) if args.audiocaps_csv
              else laion_groups(args.recaptions, args.field, args.keys))
    groups = groups[args.shard_id::args.num_shards]
    out = Path(args.output)
    todo = [(k, caps) for k, caps in groups if not (out / f"{k}.pt").exists()]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(groups)} items, {len(todo)} to encode")
    if not todo:
        return
    codec = load_text_encoder(args.text_ae_ckpt, args.device)
    # sort by length so batches pad little; outputs are written per item, so order does not matter
    flat = sorted(((len(c), i, j, c) for i, (_, caps) in enumerate(todo) for j, c in enumerate(caps)))
    latents = [[None] * len(caps) for _, caps in todo]
    remaining = [len(caps) for _, caps in todo]
    writer = ThreadPoolExecutor(8)
    for s in tqdm(range(0, len(flat), args.batch_size), mininterval=30):
        chunk = flat[s:s + args.batch_size]
        z = encode(codec, [c for *_, c in chunk], args.max_length, not args.no_eos)
        for (_, i, j, _), zi in zip(chunk, z):
            latents[i][j] = zi.clone()
            remaining[i] -= 1
            if remaining[i] == 0:
                k, caps = todo[i]
                lat = torch.stack(latents[i])
                writer.submit(save, out / f"{k}.pt", {"latent": lat.squeeze(0) if len(caps) == 1 else lat,
                                                     "text": list(caps)})
                latents[i] = None
    writer.shutdown(wait=True)
    print("done")


if __name__ == "__main__":
    main()
