#!/usr/bin/env python3
"""CLIP ViT-L/14 image latents for a folder of images (e.g. the synthesized AudioCaps images).

Inputs : --images  folder of <id>.png / .jpg / .jpeg / .webp
Outputs: <output>/<id>.pt   Tensor (768,) float32 (CLIP `image_embeds`, same as extract_laion_latents.py)

With the AudioCaps caption latents (same <id>), these are the --extra-image-dir / --extra-text-dir pairs of
train.py. Existing outputs are skipped.

    python -m data_pipeline.extract_image_folder_latents --images audiocaps/syn_images \
        --output latents/audiocaps/image_clip
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.paths[i].stem, im.convert("RGB")


def save(path: Path, x):
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(x, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from data_pipeline.common import encode_images, load_image_encoder

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in EXTS and not f.name.startswith("."))
    paths = paths[args.shard_id::args.num_shards]
    todo = [f for f in paths if not (out / f"{f.stem}.pt").exists()]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(paths)} images, {len(todo)} to encode")
    if not todo:
        return
    clip = load_image_encoder(args.device)
    loader = DataLoader(Images(todo), batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=lambda b: tuple(zip(*b)))
    writer = ThreadPoolExecutor(8)
    for ids, images in tqdm(loader, mininterval=30):
        for i, z in zip(ids, encode_images(clip, list(images))):
            writer.submit(save, out / f"{i}.pt", z.clone())
    writer.shutdown(wait=True)
    print("done")


if __name__ == "__main__":
    main()
