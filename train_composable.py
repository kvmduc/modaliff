"""Finetune a trained Modaliff model for multi-condition generation (paper Sec. 3.3, Eq. 13).

LoRA adapters (rank 16, scaling 32) are added to the attention projections of a frozen base
model and trained on composed pairs built by data_pipeline/. Each composed-pair mode trains its
own adapter set:

    img_img      (T+I)->I
    audio_audio  (T+A)->A
    img_audio    (T+A)->I, (T+I)->A, (I+A)->T

    python train_composable.py --base runs/modaliff-L/model-400000.pt \
        --pairs-dir latents/composed/img_audio \
        --primary-text-dir latents/laion/caption_qwen3 --primary-mod-dir latents/laion/image_clip \
        --results-dir runs/modaliff-L-img_audio
"""
import argparse
import os
import random

import torch

from modaliff.data import ComposedPairsDataset
from modaliff.lora import freeze_all_but_lora, inject_lora
from modaliff.pipeline import build_diffusion, load_denoiser
from modaliff.trainer import Trainer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="base model: training checkpoint or exported weights")
    p.add_argument("--base-weights", choices=["online", "ema"], default="online",
                   help="which weights of a training checkpoint to start from (paper runs: online)")
    p.add_argument("--pairs-dir", required=True, help="composed pairs (with metadata.json)")
    p.add_argument("--primary-text-dir", help="caption latents of the primary items (default: metadata.json)")
    p.add_argument("--primary-mod-dir", help="image/audio latents of the primary items (default: metadata.json)")
    p.add_argument("--cache-in-ram", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--refine-steps", type=int, default=3, help="teacher refinement steps on x_t")
    p.add_argument("--results-dir", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-6, help="paper: 5e-6")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--resume", help="finetuning checkpoint (model-<step>.pt) to continue from")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--wandb-project")
    args = p.parse_args()

    seed = args.seed + int(os.environ.get("LOCAL_RANK", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    denoiser, config = load_denoiser(args.base, weights=args.base_weights)
    inject_lora(denoiser, r=args.lora_r, alpha=args.lora_alpha)
    config.update(lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    diffusion = build_diffusion(denoiser, config)
    n_train = freeze_all_but_lora(diffusion)

    composed = ComposedPairsDataset(args.pairs_dir, txt_dir=args.primary_text_dir, mod_dir=args.primary_mod_dir,
                                    cache_in_ram=args.cache_in_ram, max_samples=args.max_samples)
    trainer = Trainer(diffusion, results_dir=args.results_dir, config={**config, **vars(args)},
                      batch_size=args.batch_size, lr=args.lr, num_steps=args.steps,
                      warmup_steps=args.warmup_steps, save_every=args.save_every,
                      wandb_project=args.wandb_project)
    if trainer.is_main:
        print(f"trainable LoRA parameters: {n_train:,}; mode: {composed.mode}")
    if args.resume:
        trainer.resume(args.resume)
    trainer.train_composition(composed, num_refine_steps=args.refine_steps)


if __name__ == "__main__":
    main()
