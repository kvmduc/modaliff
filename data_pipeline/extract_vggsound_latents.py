#!/usr/bin/env python3
"""Extract VGGSound image-audio latent pairs: CLIP frame embeddings + CLAP audio embeddings.

Inputs : --csv        VGGSound split csv, no header: "<youtube_id>_<start>.mp4,<label>"
         --audio-dir  <stem>.wav (from prepare_vggsound.py)
         --frame-dir  <stem>.jpg (from prepare_vggsound.py)
Outputs: <output>/audio_clap/<stem>.pt  Tensor (512,) float32
         <output>/image_clip/<stem>.pt  Tensor (768,) float32

Use <latent_root>/<split> as --output; `train.py --vggsound-dir <latent_root>/<split>` reads
<latent_root>/<split>/{image_clip,audio_clap}/<stem>.pt and pairs them by stem.
The CLIP image encoder runs in float16 for this dataset. Clips whose output already exists are skipped.

    python -m data_pipeline.extract_vggsound_latents --csv <vggsound>/train.csv \
        --audio-dir <vggsound>/train_audio --frame-dir <vggsound>/train_frames --output <vggsound_latents>/train
"""
import argparse
import csv
from pathlib import Path


def load_vggsound_ids(csv_path):
    ids = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip() and ",".join(row[1:]).strip():
                ids.append(Path(row[0].strip()).stem)
    return list(dict.fromkeys(ids))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="VGGSound split csv (train.csv / test.csv).")
    p.add_argument("--audio-dir", required=True, help="Directory of <stem>.wav files.")
    p.add_argument("--frame-dir", required=True, help="Directory of <stem>.jpg frames.")
    p.add_argument("--output", required=True, help="Output dir, i.e. <latent_root>/<split>.")
    p.add_argument("--audioldm-model", default="audioldm-s-full-v2",
                   help="AudioLDM checkpoint whose CLAP encoder is used.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-shards", type=int, default=1, help="Split the clip list across jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--skip-audio", action="store_true", help="Do not extract CLAP audio latents.")
    p.add_argument("--skip-image", action="store_true", help="Do not extract CLIP image latents.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    from PIL import Image
    from tqdm import tqdm

    from data_pipeline.common import (encode_images, encode_waveforms, load_audio_encoder,
                                      load_image_encoder, read_waveform)

    device = args.device if torch.cuda.is_available() else "cpu"
    audio_dir, frame_dir = Path(args.audio_dir), Path(args.frame_dir)
    ids = load_vggsound_ids(args.csv)
    items = [i for i in ids if (audio_dir / f"{i}.wav").exists()]
    print(f"{len(ids)} clips in csv, {len(items)} with audio")
    items = items[args.shard_id::args.num_shards]

    audio_out = Path(args.output) / "audio_clap"
    image_out = Path(args.output) / "image_clip"
    audio_out.mkdir(parents=True, exist_ok=True)
    image_out.mkdir(parents=True, exist_ok=True)

    todo = [] if args.skip_audio else [i for i in items if not (audio_out / f"{i}.pt").exists()]
    if todo:
        clap = load_audio_encoder(args.audioldm_model, device)
        for s in tqdm(range(0, len(todo), args.batch_size), desc="CLAP audio"):
            loaded = []
            for i in todo[s:s + args.batch_size]:
                try:
                    loaded.append((i, read_waveform(audio_dir / f"{i}.wav")))
                except Exception as e:  # noqa: BLE001 - unreadable clip
                    print(f"  [skip] {i}: {e}")
            if not loaded:
                continue
            for (i, _), z in zip(loaded, encode_waveforms(clap, [w for _, w in loaded])):
                torch.save(z.clone(), audio_out / f"{i}.pt")
        del clap
        torch.cuda.empty_cache()

    todo = [] if args.skip_image else [i for i in items if (frame_dir / f"{i}.jpg").exists()
                                       and not (image_out / f"{i}.pt").exists()]
    if todo:
        clip = load_image_encoder(device, fp16=True)
        for s in tqdm(range(0, len(todo), args.batch_size), desc="CLIP image"):
            loaded = []
            for i in todo[s:s + args.batch_size]:
                try:
                    loaded.append((i, Image.open(frame_dir / f"{i}.jpg").convert("RGB")))
                except Exception as e:  # noqa: BLE001 - unreadable frame
                    print(f"  [skip] {i}: {e}")
            if not loaded:
                continue
            for (i, _), z in zip(loaded, encode_images(clip, [im for _, im in loaded])):
                torch.save(z.clone(), image_out / f"{i}.pt")


if __name__ == "__main__":
    main()
