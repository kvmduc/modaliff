#!/usr/bin/env python3
"""Recaption LAION-Aesthetics images with LLaVA-1.5 (one short sentence per image).

With --recaption noisy (paper setting) only images whose alt-text is noisy (empty, or containing a URL,
file name or HTML fragment, see common.is_noisy_caption) are recaptioned; --recaption all recaptions
every image.

Input : img2dataset webdataset shards, e.g. <laion_root>/00000/00000.tar (one sub-folder per parquet chunk)
Output: <output>/<shard>.jsonl, shard = "<parent>_<tar stem>" (e.g. 00000_00000.jsonl), one record per image:
            {"key": "000000008", "original": <alt-text>, "llava": <new caption or "">, "width": W, "height": H}

Images smaller than --min-image-size on either side are skipped (no record). Existing shard files are
skipped, so the script can be re-run to resume. Split the work with --num-shards/--shard-id.

    python -m data_pipeline.recaption_laion --input <laion_root> --output <recaptions>/llava
"""
import argparse
import json
from pathlib import Path

PROMPT = "Describe this image in one sentence."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Webdataset root (searched recursively for *.tar) or one .tar.")
    p.add_argument("--output", required=True, help="Output directory for <shard>.jsonl files.")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--max-new-tokens", type=int, default=70)
    p.add_argument("--min-image-size", type=int, default=128)
    p.add_argument("--recaption", choices=["noisy", "all"], default="noisy",
                   help="recaption only noisy alt-texts (paper) or every image")
    p.add_argument("--num-shards", type=int, default=1, help="Split the tar list across jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    import torch
    import webdataset as wds
    from tqdm import tqdm
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    from data_pipeline.common import is_noisy_caption, list_tar_files, shard_name

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model)
    model = LlavaForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

    @torch.no_grad()
    def caption(img):
        inputs = processor(images=img, text=prompt, return_tensors="pt").to(device, dtype)
        ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        return processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tars = list_tar_files(args.input)[args.shard_id::args.num_shards]
    print(f"{len(tars)} tar files for shard {args.shard_id}/{args.num_shards}")

    for tar in tars:
        out_file = out_dir / f"{shard_name(tar)}.jsonl"
        if out_file.exists():
            continue
        tmp_file = out_file.with_suffix(".jsonl.tmp")
        dataset = wds.WebDataset(str(tar), shardshuffle=False).decode("pil", handler=wds.ignore_and_continue)
        n_ok = n_total = 0
        with open(tmp_file, "w") as f:
            for sample in tqdm(dataset, desc=shard_name(tar)):
                n_total += 1
                img = sample.get("jpg") or sample.get("png") or sample.get("webp")
                if img is None or min(img.size) < args.min_image_size:
                    continue
                if img.mode != "RGB":
                    img = img.convert("RGB")
                meta = sample.get("json", {})
                original = meta.get("caption", "") or sample.get("txt", "")
                new_caption = ""
                if args.recaption == "all" or is_noisy_caption(original):
                    try:
                        new_caption = caption(img)
                    except Exception as e:  # noqa: BLE001 - skip undecodable / failing samples
                        print(f"  [skip] {sample.get('__key__')}: {e}")
                        continue
                f.write(json.dumps({"key": sample["__key__"],
                                    "original": original,
                                    "llava": new_caption,
                                    "width": img.size[0], "height": img.size[1]}) + "\n")
                n_ok += 1
        tmp_file.rename(out_file)
        print(f"  {n_ok}/{n_total} kept -> {out_file}")


if __name__ == "__main__":
    main()
