"""Train the Modaliff denoiser on one-to-one routes (paper Sec. 3.2, Eq. 8).

    accelerate launch train.py --results-dir runs/modaliff-L \
        --image-dir latents/laion/image_clip --text-dir latents/laion/caption_qwen3 \
        --audio-dir latents/audiocaps/audio_clap --audio-text-dir latents/audiocaps/caption_qwen3 \
        --vggsound-dir latents/vggsound/train \
        --extra-image-dir latents/audiocaps/image_clip --extra-text-dir latents/audiocaps/caption_qwen3

Without --vggsound-dir the a2i / i2a routes are not trained (the "no image-audio pairs" setting);
train_unpaired.py then learns them through text (Eq. 10).
"""
import argparse
import hashlib
import json
import os
import random

import torch

from modaliff.data import ImageTextAudioDataset, LatentPairDataset
from modaliff.pipeline import DEFAULT_CONFIG, PRESETS, build_diffusion, build_denoiser
from modaliff.trainer import ROUTES, Trainer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data (latent directories, see data_pipeline/)")
    d.add_argument("--image-dir", required=True, help="image latents of the image-text pairs")
    d.add_argument("--text-dir", required=True, help="caption latents of the image-text pairs (same relative paths)")
    d.add_argument("--audio-dir", required=True, help="audio latents of the audio-text pairs")
    d.add_argument("--audio-text-dir", required=True, help="caption latents of the audio-text pairs (same stems)")
    d.add_argument("--vggsound-dir", help="directory with image_clip/ and audio_clap/ for image-audio pairs")
    d.add_argument("--image-text-samples", type=int, default=800_000,
                   help="random subset of the image-text pairs (paper: 800K; 0 = all)")
    d.add_argument("--extra-image-dir", help="extra image-text pairs used for text->image only")
    d.add_argument("--extra-text-dir")
    d.add_argument("--extra-upsample", type=int, default=1)
    d.add_argument("--routes", nargs="+", choices=list(ROUTES), help="default: all routes the data allows")
    d.add_argument("--exclude-keys", help="file of image-text relative paths (<shard>/<key>) to leave out, "
                                          "e.g. a held-out validation list; applied before the subset draw")
    d.add_argument("--cache-in-ram", action="store_true")
    d.add_argument("--cache-dir", help="packed latent caches: built once (see --pack-only), then memory-mapped "
                                       "by every process; implies --cache-in-ram")
    d.add_argument("--pack-only", action="store_true", help="build the --cache-dir caches and exit (one process)")
    d.add_argument("--max-samples", type=int, default=0, help="truncate every dataset (debugging)")

    m = p.add_argument_group("model")
    m.add_argument("--preset", choices=list(PRESETS), default="L")
    m.add_argument("--objective", choices=["pred_x0", "pred_noise", "pred_v"], default="pred_x0")
    m.add_argument("--scheduler", choices=["ddpm", "rf"], default="ddpm", help="rf = rectified flow (Tab. 7)")
    m.add_argument("--beta-schedule", choices=["cosine", "linear"], default="cosine")
    m.add_argument("--local-pe", action="store_true", help="ablation: local indexing instead of role-based PE")
    m.add_argument("--no-attr-emb", action="store_true", help="ablation: no role/modality attributes")
    m.add_argument("--seq-level-adaln", action="store_true", help="ablation: sequence-level AdaLN")

    t = p.add_argument_group("training")
    t.add_argument("--results-dir", required=True)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--warmup-steps", type=int, default=5000)
    t.add_argument("--steps", type=int, default=500_000)
    t.add_argument("--save-every", type=int, default=40_000)
    t.add_argument("--resume", help="training checkpoint (model-<step>.pt) to continue from")
    t.add_argument("--seed", type=int, default=1337)
    t.add_argument("--wandb-project", help="log to Weights & Biases")
    t.add_argument("--on-save-cmd", help="shell command launched (non-blocking) after each checkpoint; "
                                         "{ckpt} and {step} are filled in, e.g. an sbatch of an eval job")
    args = p.parse_args()
    if args.pack_only and not args.cache_dir:
        p.error("--pack-only needs --cache-dir")

    seed = args.seed + int(os.environ.get("LOCAL_RANK", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    if args.pack_only:
        build_data(args)
        print("caches written to", args.cache_dir)
        return

    config = dict(DEFAULT_CONFIG, preset=args.preset, objective=args.objective, scheduler=args.scheduler,
                  beta_schedule=args.beta_schedule, role_based_pe=not args.local_pe,
                  use_attr_emb=not args.no_attr_emb, seq_level_adaln=args.seq_level_adaln)
    diffusion = build_diffusion(build_denoiser(config), config)

    image_text, image_audio, extra = build_data(args)
    routes = args.routes or ["t2i", "i2t", "t2a", "a2t"] + (["a2i", "i2a"] if image_audio else [])

    trainer = Trainer(diffusion, results_dir=args.results_dir, config={**config, **vars(args)},
                      batch_size=args.batch_size, lr=args.lr, num_steps=args.steps,
                      warmup_steps=args.warmup_steps, save_every=args.save_every,
                      wandb_project=args.wandb_project, on_save_cmd=args.on_save_cmd)
    if trainer.is_main:
        print(f"denoiser parameters: {sum(q.numel() for q in diffusion.model.parameters()):,}; routes: {routes}")
    if args.resume:
        trainer.resume(args.resume)
    trainer.train(routes, image_text, image_audio=image_audio, extra_image_text=extra,
                  extra_upsample=args.extra_upsample)


def cache_file(args, kind, *parts):
    """<cache-dir>/<kind>_<hash of the inputs>.pt (None without --cache-dir)."""
    if not args.cache_dir:
        return None
    key = json.dumps([os.path.abspath(str(x)) if isinstance(x, str) and os.path.exists(x) else x for x in parts])
    path = os.path.join(args.cache_dir, f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.pt")
    if not os.path.exists(path) and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise SystemExit(f"cache {path} is missing: run train.py --pack-only with the same data flags first")
    return path


def build_data(args):
    exclude = [k for k in open(args.exclude_keys)] if args.exclude_keys else None
    excl_hash = hashlib.sha1("".join(sorted(exclude)).encode()).hexdigest()[:10] if exclude else None
    image_text = ImageTextAudioDataset(
        args.image_dir, args.text_dir, args.audio_dir, args.audio_text_dir, cache_in_ram=args.cache_in_ram,
        max_samples=args.max_samples, num_image_text=args.image_text_samples, exclude=exclude,
        cache_file=cache_file(args, "image_text", args.image_dir, args.text_dir, args.audio_dir,
                              args.audio_text_dir, args.image_text_samples, excl_hash, args.max_samples))
    image_audio = extra = None
    if args.vggsound_dir:
        image_audio = LatentPairDataset(
            f"{args.vggsound_dir}/image_clip", f"{args.vggsound_dir}/audio_clap", kinds=("image", "audio"),
            cache_in_ram=args.cache_in_ram, max_samples=args.max_samples,
            cache_file=cache_file(args, "image_audio", args.vggsound_dir, args.max_samples))
    if args.extra_image_dir and args.extra_text_dir:
        extra = LatentPairDataset(
            args.extra_image_dir, args.extra_text_dir, kinds=("image", "text"), cache_in_ram=args.cache_in_ram,
            max_samples=args.max_samples,
            cache_file=cache_file(args, "extra", args.extra_image_dir, args.extra_text_dir, args.max_samples))
    return image_text, image_audio, extra


if __name__ == "__main__":
    main()
