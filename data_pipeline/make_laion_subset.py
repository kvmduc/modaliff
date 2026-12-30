"""Write the LAION key manifests used by the text autoencoder and caption-latent extraction.

A key is `<shard>/<key>` (the relative latent path without `.pt`). It is listed when the image has a CLIP latent
under `--image-dir` and a non-empty caption in `--recaptions/<shard>.jsonl`.

    <output>/laion_all.txt     every such key
    <output>/laion_val.txt     `--num-val` keys held out for validation (fixed seed)
    <output>/laion_train.txt   the rest

Example:
    python -m data_pipeline.make_laion_subset --image-dir latents/laion/image_clip \
        --recaptions recaptions/llava --field llava --output manifests
"""
import argparse
import json
import os
import random
from pathlib import Path


def image_keys(image_dir: Path) -> set:
    keys = set()
    for shard in os.scandir(image_dir):
        if shard.is_dir():
            keys.update(f"{shard.name}/{f.name[:-3]}" for f in os.scandir(shard.path) if f.name.endswith(".pt"))
    return keys


def caption_keys(recaptions: Path, field: str) -> set:
    keys = set()
    for path in sorted(recaptions.glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                cap = rec.get(field)
                if isinstance(cap, list):
                    cap = cap[0] if cap else ""
                if cap and str(cap).strip():
                    keys.add(f"{path.stem}/{rec['key']}")
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image-dir", required=True, help="LAION image latents (<shard>/<key>.pt).")
    p.add_argument("--recaptions", required=True, help="Directory of <shard>.jsonl caption files.")
    p.add_argument("--field", default="llava", help="Caption field in the jsonl records.")
    p.add_argument("--output", required=True, help="Directory for the manifest files.")
    p.add_argument("--num-val", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    img, cap = image_keys(Path(args.image_dir)), caption_keys(Path(args.recaptions), args.field)
    keys = sorted(img & cap)
    print(f"{len(img)} image latents, {len(cap)} non-empty captions, {len(keys)} keys with both")
    val = set(random.Random(args.seed).sample(keys, args.num_val))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("all", keys), ("val", [k for k in keys if k in val]),
                         ("train", [k for k in keys if k not in val])):
        (out / f"laion_{name}.txt").write_text("".join(k + "\n" for k in subset))
        print(f"  laion_{name}.txt: {len(subset)}")


if __name__ == "__main__":
    main()
