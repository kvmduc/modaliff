#!/usr/bin/env python3
"""Extract CLIP image latents and Qwen3 text-AE caption latents for the LAION-Aesthetics image-text set.

Inputs : --input       img2dataset webdataset shards (<root>/<chunk>/<tar>.tar)
         --recaptions  <shard>.jsonl files written by recaption_laion.py
Outputs: <output>/image_clip/<shard>/<key>.pt     Tensor (768,) float32   CLIP ViT-L/14 image_embeds
         <output>/caption_qwen3/<shard>/<key>.pt  {"latent": Tensor (32, 256) float32, "text": [caption]}
         shard = "<chunk>_<tar stem>", key = webdataset __key__

Only images with a record in the recaption files are kept. The caption is the alt-text, replaced by the
LLaVA caption when the alt-text is noisy (--recaption noisy, paper setting) or always (--recaption all).
The image latent is written when the image decodes and both sides are >= 128 px. Captions are encoded WITHOUT appending the tokenizer's
eos string (see common.encode_texts). image_clip/ and caption_qwen3/ are read together by
train.py (--image-dir / --text-dir), matched by relative path.

    python -m data_pipeline.extract_laion_latents --input <laion_root> --recaptions <recaptions>/llava \
        --output <laion_latents> --text-ae-ckpt <text_ae_checkpoint>
"""
import argparse
import json
from pathlib import Path

MIN_IMAGE_SIZE = 128


def load_recaptions(path: Path, recaption: str) -> dict:
    """key -> list of caption strings: the LLaVA caption for noisy alt-texts (or for all records with
    recaption="all"), otherwise the alt-text. A record value may be a string or a list of strings."""
    from data_pipeline.common import is_noisy_caption

    captions = {}
    if not path.exists():
        return captions
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            original = str(rec.get("original") or "")
            use_llava = recaption == "all" or is_noisy_caption(original)
            raw = rec.get("llava") if use_llava else original
            items = raw if isinstance(raw, list) else [raw]
            captions[rec["key"]] = [str(c).strip() for c in items if c and str(c).strip()]
    return captions


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Webdataset root (searched recursively for *.tar) or one .tar.")
    p.add_argument("--recaptions", required=True, help="Directory of <shard>.jsonl recaption files.")
    p.add_argument("--recaption", choices=["noisy", "all"], default="noisy",
                   help="use the LLaVA caption for noisy alt-texts only (paper) or for every image")
    p.add_argument("--output", required=True, help="Output root (image_clip/ and caption_qwen3/ are created).")
    p.add_argument("--text-ae-ckpt", required=True, help="Text-autoencoder checkpoint dir (resampler.pt, input_proj.pt).")
    p.add_argument("--text-encoder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-shards", type=int, default=1, help="Split the tar list across jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import webdataset as wds
    from tqdm import tqdm

    from data_pipeline.common import (encode_caption_groups, encode_images, list_tar_files,
                                      load_image_encoder, load_text_encoder, shard_name)

    device = args.device if torch.cuda.is_available() else "cpu"
    clip = load_image_encoder(device)
    text_ae = load_text_encoder(args.text_ae_ckpt, device, args.text_encoder)

    out_root = Path(args.output)
    tars = list_tar_files(args.input)[args.shard_id::args.num_shards]
    print(f"{len(tars)} tar files for shard {args.shard_id}/{args.num_shards}")

    for tar in tars:
        shard = shard_name(tar)
        recaptions = load_recaptions(Path(args.recaptions) / f"{shard}.jsonl", args.recaption)
        if not recaptions:
            print(f"  [skip] {shard}: no recaptions")
            continue
        img_dir = out_root / "image_clip" / shard
        txt_dir = out_root / "caption_qwen3" / shard
        img_dir.mkdir(parents=True, exist_ok=True)
        txt_dir.mkdir(parents=True, exist_ok=True)

        batch = []  # (key, PIL image or None, [captions])

        def flush():
            with_img = [(k, im) for k, im, _ in batch if im is not None]
            if with_img:
                for (k, _), z in zip(with_img, encode_images(clip, [im for _, im in with_img])):
                    torch.save(z.clone(), img_dir / f"{k}.pt")
            for (k, _, caps), lat in zip(batch, encode_caption_groups(text_ae, [c for _, _, c in batch],
                                                                      append_eos=False)):
                torch.save({"latent": lat, "text": caps}, txt_dir / f"{k}.pt")
            batch.clear()

        dataset = wds.WebDataset(str(tar), shardshuffle=False).decode("pil", handler=wds.ignore_and_continue)
        for sample in tqdm(dataset, desc=shard):
            caps = recaptions.get(sample.get("__key__"))
            if not caps:
                continue
            img = sample.get("jpg") or sample.get("png") or sample.get("webp")
            if img is not None and min(img.size) < MIN_IMAGE_SIZE:
                img = None
            batch.append((sample["__key__"], img, caps))
            if len(batch) >= args.batch_size:
                flush()
        if batch:
            flush()


if __name__ == "__main__":
    main()
