#!/usr/bin/env python3
"""Synthesize one image per AudioCaps clip from its caption with FLUX.2 [klein].

These images give the extra caption->image pairs of the text->image route (train.py --extra-image-dir, after
extract_image_folder_latents.py). Each clip uses its caption with the smallest audiocap_id.

Inputs : --csv     AudioCaps split csv (audiocap_id, youtube_id, start_time, caption)
Outputs: <output>/<audio_id>.png                 audio_id = "<youtube_id>_<int(start_time)>"
         <output>/meta.json                       model, revision and sampling settings
         <output>/prompts/shard_<i>.jsonl         {"id", "caption", "prompt", "seed"} per written image

Every image has its own seed (from a hash of its audio_id) and its own noise generator, so the result does not
depend on batch size, sharding or resubmission. Existing images are skipped.
Needs diffusers >= 0.37 (Flux2KleinPipeline).

    python -m data_pipeline.synthesize_images --csv <audiocaps>/train.csv --output <audiocaps>/syn_images
    # Slurm array: --num-shards / --shard-id default to SLURM_ARRAY_TASK_COUNT / SLURM_ARRAY_TASK_ID
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from data_pipeline.extract_audiocaps_latents import read_audiocaps_rows


def image_seed(audio_id: str, offset: int = 0) -> int:
    return (int(hashlib.sha256(audio_id.encode()).hexdigest()[:8], 16) + offset) % (2 ** 31)


def first_captions(csv_path):
    """audio_id -> caption with the smallest audiocap_id."""
    best = {}
    for aid, cap_id, cap in read_audiocaps_rows(csv_path):
        if aid not in best or cap_id < best[aid][0]:
            best[aid] = (cap_id, cap)
    return {aid: cap for aid, (_, cap) in best.items()}


def save_png(image, path: Path):
    tmp = path.with_name(f".{path.name}.tmp")
    image.save(tmp, format="PNG")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B", help="step-distilled klein (4 steps)")
    p.add_argument("--revision", default=None)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--guidance-scale", type=float, default=1.0, help="ignored by the distilled klein")
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--prompt-template", default="{caption}")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only the first N clips (after sharding); for tests")
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run", default=None)
    p.add_argument("--grid-every", type=int, default=2000, help="log a sample grid to wandb every N images")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from diffusers import Flux2KleinPipeline

    out = Path(args.output)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    captions = first_captions(args.csv)
    ids = sorted(captions)[args.shard_id::args.num_shards]
    if args.limit:
        ids = ids[:args.limit]
    todo = [a for a in ids if not (out / f"{a}.png").exists()]
    print(f"{len(captions)} clips; shard {args.shard_id}/{args.num_shards}: {len(ids)} clips, {len(todo)} to generate")
    if not todo:
        return

    pipe = Flux2KleinPipeline.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.bfloat16)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)
    meta = {"model": args.model, "revision": args.revision, "is_distilled": pipe.config.get("is_distilled"),
            "model_path": getattr(pipe, "_name_or_path", None), "steps": args.steps,
            "guidance_scale": args.guidance_scale, "size": args.size, "prompt_template": args.prompt_template,
            "seed": "int(sha256(audio_id)[:8], 16) + seed_offset mod 2^31", "seed_offset": args.seed_offset,
            "csv": str(args.csv)}
    if not (out / "meta.json").exists():
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

    run = None
    if args.wandb_project:
        import wandb
        from modaliff.wandb_utils import init_wandb
        run = init_wandb(project=args.wandb_project, name=args.wandb_run or f"synth-shard{args.shard_id}",
                         config={**meta, **vars(args)})

    writer = ThreadPoolExecutor(4)
    log = open(out / "prompts" / f"shard_{args.shard_id}.jsonl", "a")
    bs, i, done, t0, next_grid = args.batch_size, 0, 0, time.time(), 0
    while i < len(todo):
        batch = todo[i:i + bs]
        prompts = [args.prompt_template.format(caption=captions[a]) for a in batch]
        seeds = [image_seed(a, args.seed_offset) for a in batch]
        gens = [torch.Generator("cpu").manual_seed(s) for s in seeds]
        try:
            images = pipe(prompt=prompts, height=args.size, width=args.size, num_inference_steps=args.steps,
                          guidance_scale=args.guidance_scale, generator=gens, max_sequence_length=512).images
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"OOM -> batch size {bs}")
            continue
        for a, im, prompt, seed in zip(batch, images, prompts, seeds):
            writer.submit(save_png, im, out / f"{a}.png")
            log.write(json.dumps({"id": a, "caption": captions[a], "prompt": prompt, "seed": seed}) + "\n")
        log.flush()
        i += len(batch)
        done += len(batch)
        rate = done / (time.time() - t0)
        if run is not None:
            payload = {"images": done, "images_per_s": rate, "batch_size": bs,
                       "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
            if done >= next_grid:
                payload["samples"] = [wandb.Image(im, caption=pr[:200]) for im, pr in zip(images[:16], prompts)]
                next_grid += args.grid_every
            run.log(payload, step=done)
        if done % (bs * 25) < len(batch) or i >= len(todo):
            eta = (len(todo) - done) / max(rate, 1e-9) / 3600
            mem = torch.cuda.max_memory_allocated() / 2 ** 30
            print(f"{done}/{len(todo)}  {rate:.2f} img/s  batch {bs}  peak mem {mem:.1f} GB  eta {eta:.2f} h", flush=True)
    writer.shutdown(wait=True)
    log.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
