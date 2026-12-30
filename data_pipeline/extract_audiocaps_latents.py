#!/usr/bin/env python3
"""Extract AudioCaps latents: CLAP audio embeddings + Qwen3 text-AE caption latents.

Inputs : --csv      AudioCaps v2 split csv (columns: audiocap_id, youtube_id, start_time, caption)
         --wav-dir  <youtube_id>_<start_time>.wav clips (any sample rate; resampled to 16 kHz)
Outputs: <output>/audio_clap/<audio_id>.pt     Tensor (512,) float32
         <output>/caption_qwen3/<audio_id>.pt  {"latent": Tensor (K, 32, 256) float32, "text": [K captions]}
                                               (latent squeezed to (32, 256) when K == 1)
         audio_id = "<youtube_id>_<int(start_time)>"; all captions of a clip are stored together.

Audio: AudioLDM loader (16 kHz, normalised, zero-padded to 10.24 s) -> CLAP 'fusion' audio embedding.
Text : captions encoded with the tokenizer eos string appended (TextCodec.encode).
audio_clap/ + caption_qwen3/ are --audio-dir / --audio-text-dir of train.py (matched by file stem);
caption_qwen3/ is also the text side of the extra text->image pairs and of the audio composed pairs.
Clips whose output already exists are skipped.

    python -m data_pipeline.extract_audiocaps_latents --csv <audiocaps>/train.csv --wav-dir <audiocaps>/train \
        --output <audiocaps_latents> --text-ae-ckpt <text_ae_checkpoint>
"""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path


def read_audiocaps_rows(csv_path):
    """[(audio_id, audiocap_id, caption)] in csv order.

    A few AudioCaps v2 captions contain a stray carriage return; it is replaced by a space so the caption is
    kept whole instead of being split into a broken extra row."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        text = f.read().replace("\r\n", "\n").replace("\r", " ")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        ytid, start, cap = row.get("youtube_id"), row.get("start_time"), row.get("caption")
        if not ytid or not start or not cap or not cap.strip():
            continue
        aid = (row.get("audiocap_id") or "").strip()
        rows.append((f"{ytid.strip()}_{int(start)}", int(aid) if aid.isdigit() else -1, cap.strip()))
    return rows


def load_audiocaps_csv(csv_path):
    """audio_id -> [captions], in csv order."""
    captions = defaultdict(list)
    for aid, _, cap in read_audiocaps_rows(csv_path):
        captions[aid].append(cap)
    return dict(captions)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="AudioCaps csv (e.g. train.csv).")
    p.add_argument("--wav-dir", required=True, help="Directory of <youtube_id>_<start_time>.wav files.")
    p.add_argument("--output", required=True, help="Output root (audio_clap/ and caption_qwen3/ are created).")
    p.add_argument("--text-ae-ckpt", default=None, help="Text-autoencoder checkpoint dir (required unless --skip-text).")
    p.add_argument("--text-encoder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--audioldm-model", default="audioldm-s-full",
                   help="AudioLDM checkpoint whose CLAP encoder is used.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-shards", type=int, default=1, help="Split the clip list across jobs.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--skip-audio", action="store_true", help="Do not extract CLAP audio latents.")
    p.add_argument("--skip-text", action="store_true", help="Do not extract caption latents.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.skip_text and args.text_ae_ckpt is None:
        p.error("--text-ae-ckpt is required unless --skip-text")

    import torch
    from tqdm import tqdm

    from data_pipeline.common import (encode_caption_groups, encode_waveforms, load_audio_encoder,
                                      load_text_encoder, read_waveform)

    device = args.device if torch.cuda.is_available() else "cpu"
    audio_to_caps = load_audiocaps_csv(args.csv)
    wav_dir = Path(args.wav_dir)
    items = [(aid, wav_dir / f"{aid}.wav", caps) for aid, caps in audio_to_caps.items()
             if (wav_dir / f"{aid}.wav").exists()]
    print(f"{len(audio_to_caps)} clips in csv, {len(items)} with audio")
    items = items[args.shard_id::args.num_shards]

    audio_out = Path(args.output) / "audio_clap"
    text_out = Path(args.output) / "caption_qwen3"
    audio_out.mkdir(parents=True, exist_ok=True)
    text_out.mkdir(parents=True, exist_ok=True)

    todo = [] if args.skip_audio else [it for it in items if not (audio_out / f"{it[0]}.pt").exists()]
    if todo:
        clap = load_audio_encoder(args.audioldm_model, device)
        for s in tqdm(range(0, len(todo), args.batch_size), desc="CLAP audio"):
            loaded = []
            for aid, wav_path, _ in todo[s:s + args.batch_size]:
                try:
                    loaded.append((aid, read_waveform(wav_path)))
                except Exception as e:  # noqa: BLE001 - unreadable clip
                    print(f"  [skip] {aid}: {e}")
            if not loaded:
                continue
            for (aid, _), z in zip(loaded, encode_waveforms(clap, [w for _, w in loaded])):
                torch.save(z.clone(), audio_out / f"{aid}.pt")
        del clap
        torch.cuda.empty_cache()

    todo = [] if args.skip_text else [it for it in items if not (text_out / f"{it[0]}.pt").exists()]
    if todo:
        text_ae = load_text_encoder(args.text_ae_ckpt, device, args.text_encoder)
        for s in tqdm(range(0, len(todo), args.batch_size), desc="Qwen3 captions"):
            batch = todo[s:s + args.batch_size]
            for (aid, _, caps), lat in zip(batch, encode_caption_groups(text_ae, [c for _, _, c in batch],
                                                                        append_eos=True)):
                torch.save({"latent": lat, "text": caps}, text_out / f"{aid}.pt")


if __name__ == "__main__":
    main()
