"""Generate an image, a caption or a sound from one or several conditions.

    # one-to-one
    python generate.py --target image --text "a dog barking in a park"      # released weights from the Hub
    python generate.py --weights checkpoints/modaliff-L --target image --text "a dog barking in a park"
    python generate.py --weights checkpoints/modaliff-L --target text --audio examples/dog.wav
    # several conditions, training-free score composition (Eq. 11)
    python generate.py --weights checkpoints/modaliff-L --target image \
        --text "a man is speaking" --audio examples/crowd.wav --weight-text 2 --weight-audio 2
    # several conditions with a finetuned model (train_composable.py)
    python generate.py --weights checkpoints/modaliff-L-img_audio --target text \
        --image examples/street.jpg --audio examples/siren.wav

Outputs go to --out-dir as <index>.png / .txt / .wav.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from modaliff.codecs import AUDIO_SAMPLE_RATE
from modaliff.pipeline import DEFAULT_REPO, Modaliff, load_audio


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=DEFAULT_REPO,
                   help=f"Hugging Face repo id, exported weights directory or training checkpoint (default {DEFAULT_REPO})")
    p.add_argument("--text-autoencoder", default=None,
                   help="text autoencoder directory, or a subdirectory of the weights directory "
                        "(default: <weights>/text_autoencoder)")
    p.add_argument("--target", required=True, choices=["image", "text", "audio"])
    p.add_argument("--text", help="text condition")
    p.add_argument("--image", help="image condition (file)")
    p.add_argument("--audio", help="audio condition (file, resampled to 16 kHz mono)")
    p.add_argument("--mode", choices=["auto", "single", "composed", "joint"], default="auto")
    p.add_argument("--cond-scale", type=float, default=6.0, help="guidance scale (single / joint)")
    p.add_argument("--weight-text", type=float, default=2.0, help="composition weight (composed)")
    p.add_argument("--weight-image", type=float, default=2.0)
    p.add_argument("--weight-audio", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--text-style", default=None, choices=["neutral", "audio"],
                   help="caption-style indicator of the text decoder (default: audio style when an audio condition is given)")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    n = args.num_samples
    conds = {}
    if args.text:
        conds["text"] = [args.text] * n
    if args.image:
        conds["image"] = [Image.open(args.image).convert("RGB")] * n
    if args.audio:
        conds["audio"] = load_audio(args.audio).unsqueeze(0).repeat(n, 1)
    if not conds:
        p.error("give at least one of --text / --image / --audio")

    torch.manual_seed(args.seed)
    pipe = Modaliff.from_pretrained(args.weights, args.text_autoencoder, device=args.device)
    out = pipe.generate(args.target, mode=args.mode, cond_scale=args.cond_scale, steps=args.steps,
                        text_style=args.text_style,
                        weights={"text": args.weight_text, "image": args.weight_image, "audio": args.weight_audio},
                        **conds)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(out):
        if args.target == "image":
            item.save(out_dir / f"{i}.png")
        elif args.target == "text":
            (out_dir / f"{i}.txt").write_text(item + "\n")
            print(item)
        else:
            sf.write(out_dir / f"{i}.wav", np.asarray(item).squeeze(), AUDIO_SAMPLE_RATE)
    print(f"saved {len(out)} output(s) to {out_dir}")


if __name__ == "__main__":
    main()
