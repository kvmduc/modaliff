"""Learn image<->audio without image-audio pairs (paper Sec. 3.2, Eq. 10).

Starts from a model trained on the one-to-one routes WITHOUT image-audio pairs (train.py without
--vggsound-dir) and finetunes it with Eq. 6: lambda_unpaired * L_unpair (Eq. 10) + lambda_paired * L_pair
(Eq. 8). Text is the shared modality. For audio -> image, the teacher is the learned
audio-caption -> image route: the noisy image is drawn from it and the audio -> image prediction is
regressed onto the teacher's prediction (likewise for image -> audio with the image caption).

    accelerate launch train_unpaired.py --base runs/modaliff-L-noVGG/model-400000.pt \\
        --image-dir latents/laion/image_clip --text-dir latents/laion/caption_qwen3 \\
        --audio-dir latents/audiocaps/audio_clap --audio-text-dir latents/audiocaps/caption_qwen3 \\
        --results-dir runs/modaliff-L-noVGG-unpaired
"""
import argparse
import os
import random
from pathlib import Path

import torch

from modaliff.data import ImageTextAudioDataset
from modaliff.pipeline import build_diffusion, load_denoiser
from modaliff.trainer import Trainer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="base model: training checkpoint (online weights + EMA) "
                                                 "or exported weights")
    d = p.add_argument_group("data (latent directories, see data_pipeline/)")
    d.add_argument("--image-dir", required=True)
    d.add_argument("--text-dir", required=True)
    d.add_argument("--audio-dir", required=True)
    d.add_argument("--audio-text-dir", required=True)
    d.add_argument("--image-text-samples", type=int, default=800_000,
                   help="random subset of the image-text pairs (paper: 800K; 0 = all)")
    d.add_argument("--cache-in-ram", action="store_true")
    d.add_argument("--max-samples", type=int, default=0, help="truncate every dataset (debugging)")

    t = p.add_argument_group("training")
    t.add_argument("--lambda-unpaired", type=float, default=1.0, help="lambda_1 in Eq. 6 (weight of Eq. 10)")
    t.add_argument("--lambda-paired", type=float, default=1.0, help="lambda_2 in Eq. 6 (weight of Eq. 8)")
    t.add_argument("--refine-steps", type=int, default=3,
                   help="x0-renoising steps that draw the noisy target from the teacher route")
    t.add_argument("--results-dir", required=True)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=5e-6)
    t.add_argument("--warmup-steps", type=int, default=0)
    t.add_argument("--steps", type=int, default=200_000)
    t.add_argument("--save-every", type=int, default=20_000)
    t.add_argument("--resume", help="checkpoint of this run (model-<step>.pt) to continue from")
    t.add_argument("--seed", type=int, default=1337)
    t.add_argument("--wandb-project")
    args = p.parse_args()

    seed = args.seed + int(os.environ.get("LOCAL_RANK", 0))
    random.seed(seed)
    torch.manual_seed(seed)

    denoiser, config = load_denoiser(args.base, weights="online")
    if config.get("lora_r"):
        raise ValueError("--base must be a base model, not a LoRA-finetuned one")
    diffusion = build_diffusion(denoiser.requires_grad_(True).train(), config)

    data = ImageTextAudioDataset(args.image_dir, args.text_dir, args.audio_dir, args.audio_text_dir,
                                 cache_in_ram=args.cache_in_ram, max_samples=args.max_samples,
                                 num_image_text=args.image_text_samples)
    trainer = Trainer(diffusion, results_dir=args.results_dir, config={**config, **vars(args)},
                      batch_size=args.batch_size, lr=args.lr, num_steps=args.steps,
                      warmup_steps=args.warmup_steps, save_every=args.save_every,
                      wandb_project=args.wandb_project)
    if args.resume:
        trainer.resume(args.resume)
    elif Path(args.base).is_file():
        trainer.load_ema(args.base)
    trainer.train_unpaired(data, num_refine_steps=args.refine_steps, lambda_unpaired=args.lambda_unpaired,
                           lambda_paired=args.lambda_paired)


if __name__ == "__main__":
    main()
