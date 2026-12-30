# Data pipeline

Scripts that turn the raw datasets into the pre-extracted latents read by the trainer, and build the
composed (two-condition) examples used for caption-based LoRA finetuning. Run every script from the
repository root as a module (`python -m data_pipeline.<script> ...`); `--help` lists all options.

All encoders are the frozen codecs of the model (`modaliff/codecs.py`):

| modality | encoder | latent saved on disk |
|---|---|---|
| image | CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) `image_embeds` | `(768,)` float32 |
| text  | text-autoencoder encoder: Qwen3-Embedding-0.6B → linear 1024→256 → Perceiver resampler (4 layers, 32 queries) | `(32, 256)` float32 |
| audio | CLAP (HTSAT) of AudioLDM, 16 kHz input zero-padded to 10.24 s, `fusion` mode | `(512,)` float32 |

The text encoder needs a text-autoencoder checkpoint directory containing `resampler.pt` and
`input_proj.pt` (`--text-ae-ckpt`). The CLAP weights are taken from an AudioLDM checkpoint
(`--audioldm-model`, downloaded to the AudioLDM cache on first use).

Requirements beyond the model: `webdataset`, `img2dataset` (LAION download), `ffmpeg` (VGGSound),
`sentence-transformers` and `faiss` (composed pairs), and the `audioldm` package.

---

## 1. Raw datasets

```
<laion_root>/                 img2dataset webdataset output (LAION-Aesthetics v2, aesthetic score >= 6.25)
  00000/00000.tar, 00000/00000_stats.json, 00000/00001.tar, ...
  00001/...                   one sub-folder per chunk of the metadata parquet
<audiocaps>/
  train.csv                   AudioCaps v2: audiocap_id, youtube_id, start_time, caption
  train/<youtube_id>_<start_time>.wav
<vggsound>/
  train.csv                   no header: <youtube_id>_<start>.mp4,<label>
  vggsound_00.tar.gz ... vggsound_19.tar.gz   archives with the .mp4 clips
```

**LAION-Aesthetics.** The image–text set is the LAION-Aesthetics v2 6.25+ metadata parquet
(2,877,494 rows; columns `URL, TEXT, WIDTH, HEIGHT, similarity, punsafe, pwatermark, AESTHETIC_SCORE, hash`),
split into 10 chunks and downloaded chunk by chunk with img2dataset:

```bash
img2dataset --url_list <parquet_chunk_k> --input_format parquet --url_col URL --caption_col TEXT \
    --output_format webdataset --output_folder <laion_root>/0000k \
    --image_size 384 --resize_only_if_bigger=True --resize_mode keep_ratio --skip_reencode=True \
    --save_additional_columns '["similarity","hash","punsafe","pwatermark","AESTHETIC_SCORE"]' \
    --processes_count 4 --thread_count 64
```

**VGGSound.** `prepare_vggsound.py` extracts, for every clip listed in a split csv, a mono 16 kHz wav and
one 256×256 frame (at t = 5 s) from the `.mp4` archives (the archives of the `lenghanz/VGGSound` dataset
on the Hugging Face Hub were used).

## 2. Latent extraction

```bash
# LAION: recaption images whose alt-text is noisy (URLs, file names, HTML fragments) with LLaVA-1.5-7B
# ("Describe this image in one sentence.", greedy, 70 tokens); --recaption all recaptions every image
python -m data_pipeline.recaption_laion --input <laion_root> --output <work>/recaptions/llava \
    [--num-shards N --shard-id k]

# LAION: CLIP image latents + caption latents (alt-text, or the LLaVA caption where it was noisy)
python -m data_pipeline.extract_laion_latents --input <laion_root> --recaptions <work>/recaptions/llava \
    --output <latents>/laion --text-ae-ckpt <text_ae_ckpt> [--num-shards N --shard-id k]

# AudioCaps v2 (train split): CLAP audio latents + caption latents
python -m data_pipeline.extract_audiocaps_latents --csv <audiocaps>/train.csv --wav-dir <audiocaps>/train \
    --output <latents>/audiocaps --text-ae-ckpt <text_ae_ckpt>

# VGGSound (train split): frames + audio, then CLIP + CLAP latents
python -m data_pipeline.prepare_vggsound --csv <vggsound>/train.csv --archives <vggsound>/vggsound_*.tar.gz \
    --audio-out <vggsound>/train_audio --frame-out <vggsound>/train_frames
python -m data_pipeline.extract_vggsound_latents --csv <vggsound>/train.csv \
    --audio-dir <vggsound>/train_audio --frame-dir <vggsound>/train_frames --output <latents>/vggsound/train
```

Notes that matter for reproducing the released model:
* LAION captions are encoded **without** appending the tokenizer's eos string; AudioCaps captions and
  composed captions are encoded **with** it (as `TextCodec.encode` does).
* The VGGSound CLIP encoder runs in float16; LAION images use float32.
* AudioCaps used the CLAP of `audioldm-s-full`, VGGSound the CLAP of `audioldm-s-full-v2` (script defaults).
* Images smaller than 128 px on either side are dropped at the recaption step.
* `train.py` samples 800K of the LAION image–text pairs (`--image-text-samples`, fixed seed; 0 = all).

### Synthesized AudioCaps images (extra caption→image pairs)

One image per AudioCaps clip, generated from its caption with FLUX.2 [klein] 4B (step-distilled, 4 steps,
1024×1024, a fixed seed per clip), then encoded with CLIP. They feed only the text→image route
(`train.py --extra-image-dir / --extra-text-dir`). Needs `diffusers>=0.37`.

```bash
python -m data_pipeline.synthesize_images --csv <audiocaps>/train.csv --output <audiocaps>/syn_images \
    [--num-shards N --shard-id k]
python -m data_pipeline.extract_image_folder_latents --images <audiocaps>/syn_images \
    --output <latents>/audiocaps/image_clip
```

### Caption latents only (after training a new text autoencoder)

`encode_captions.py` encodes captions without touching images or audio, as the text autoencoder is trained
(caption + eos, at most 256 tokens):

```bash
python -m data_pipeline.make_laion_subset --image-dir <latents>/laion/image_clip \
    --recaptions <work>/recaptions/llava --field llava --output <work>/manifests
python -m data_pipeline.encode_captions --text-ae-ckpt <text_ae_ckpt> --output <latents>/laion/caption_qwen3 \
    --recaptions <work>/recaptions/llava --field llava --keys <work>/manifests/laion_all.txt
python -m data_pipeline.encode_captions --text-ae-ckpt <text_ae_ckpt> --output <latents>/audiocaps/caption_qwen3 \
    --audiocaps-csv <audiocaps>/train.csv
```

## 3. Composed pairs (multi-condition finetuning)

Three modes, each `X^i + X^j → X^k` built from two paired samples whose captions are merged into one
caption `txt12`:

| mode | primary sample (mod1, txt1) | partner sample (mod2, txt2) | finetuned routes |
|---|---|---|---|
| `img_audio`   | LAION (image, caption)     | AudioCaps (audio, caption) | (T+A)→I, (T+I)→A, (I+A)→T |
| `img_img`     | LAION (image, caption)     | LAION (image, caption)     | (T+I)→I |
| `audio_audio` | AudioCaps (audio, caption) | AudioCaps (audio, caption) | (T+A)→A |

Pairs are kept when the caption similarity (cosine between all-MiniLM-L6-v2 sentence embeddings) lies in
[γ_min, γ_max] = [0.4, 0.8] (`--gamma-min` / `--gamma-max`).

1. **`match_pairs.py`** — indexes all partner captions (FAISS, IVF with 1024 lists, nprobe 1), retrieves the
   256 nearest partners of every primary caption and keeps up to 3 with similarity inside the band.
2. **`compose_captions.py`** — Qwen2.5-3B-Instruct rates coherence and novelty (1–5) of every candidate,
   keeps pairs with `(coherence + novelty) / 2 >= 3.5`, and writes 5 composed captions per kept pair
   (temperature 0.9, with 8 style-example captions from the primary pool, + 4 from the partner pool for
   `img_audio`). Versions that are non-ASCII, copy a style example, or share no content word with the source
   captions are dropped.
3. **`build_composed_pairs.py`** — keeps the best-rated partner per primary sample, holds out 1K pairs for
   evaluation (`--num-test`, written to `<output-dir>_test`), keeps 50K for training (`--num-pairs`), encodes
   the (deduplicated, at most 5) composed captions and writes the pair files + `metadata.json`.

```bash
MODE=img_audio
ARGS="--mode $MODE --primary-txt-dir <latents>/laion/caption_qwen3 --partner-txt-dir <latents>/audiocaps/caption_qwen3"

# build the partner index once, then match the primary shards against it
python -m data_pipeline.match_pairs $ARGS --store-dir <work>/store_$MODE --build-store-only
for k in 0 1 2 3 4 5 6 7; do      # one job per shard
  python -m data_pipeline.match_pairs $ARGS --store-dir <work>/store_$MODE \
      --num-shards 8 --shard-id $k --max-primary 40000 --out <work>/candidates_${MODE}_$k.jsonl
done
for k in $(seq 0 15); do          # one GPU job per shard
  python -m data_pipeline.compose_captions $ARGS --candidates "<work>/candidates_${MODE}_*.jsonl" \
      --style-examples-file <work>/style_$MODE.json --num-shards 16 --shard-id $k \
      --out <work>/composed_${MODE}_$k.jsonl
done
python -m data_pipeline.build_composed_pairs $ARGS \
    --primary-mod-dir <latents>/laion/image_clip --partner-mod-dir <latents>/audiocaps/audio_clap \
    --composed "<work>/composed_${MODE}_*.jsonl" --text-ae-ckpt <text_ae_ckpt> \
    --output-dir <composed_pairs>/$MODE
```

For `img_img` pass only the LAION dirs (`--primary-txt-dir <latents>/laion/caption_qwen3`,
`--primary-mod-dir <latents>/laion/image_clip`); for `audio_audio` only the AudioCaps dirs. Raise
`--max-primary` in `match_pairs.py` if fewer than 51K pairs survive the judge.

---

## 4. On-disk formats (what `modaliff/data.py` reads)

All tensors are saved with `torch.save`; a "caption file" is
`{"latent": Tensor (32, 256) or (K, 32, 256) float32, "text": [K caption strings]}`
(one caption is drawn at random per access when K > 1).

**`ImageTextAudioDataset`** (base training; image–text + audio–text)

| `train.py` argument | directory | file |
|---|---|---|
| `--image-dir`      | `<latents>/laion/image_clip`        | `<shard>/<key>.pt`: Tensor (768,) |
| `--text-dir`       | `<latents>/laion/caption_qwen3`     | `<shard>/<key>.pt`: caption file, K = 1 |
| `--audio-dir`      | `<latents>/audiocaps/audio_clap`    | `<audio_id>.pt`: Tensor (512,) |
| `--audio-text-dir` | `<latents>/audiocaps/caption_qwen3` | `<audio_id>.pt`: caption file, K = #captions |

Image and text files are paired by relative path (`<shard>` = `<chunk>_<tar>`, `<key>` = webdataset key);
audio and caption files by stem (`<audio_id>` = `<youtube_id>_<start_time>`).

**`LatentPairDataset`** (`--extra-image-dir` / `--extra-text-dir`, text→image route only): stem-matched
`<stem>.pt` CLIP image latents (768,) and caption files. In the paper runs the text side is
`<latents>/audiocaps/caption_qwen3` and the image side holds images synthesized from AudioCaps captions
(the image synthesis step is not part of this pipeline).

**`LatentPairDataset`** (`--vggsound-dir <latents>/vggsound/train`):
`<latents>/vggsound/train/image_clip/<stem>.pt` Tensor (768,) and
`<latents>/vggsound/train/audio_clap/<stem>.pt` Tensor (512,), paired by stem.

**`ComposedPairsDataset`** (`train_composable.py --pairs-dir <composed_pairs>/<mode>`):

```
<composed_pairs>/<mode>/
  metadata.json          {"version": 1, "mode", "keys", "primary_txt_dir", "primary_mod_dir",
                          "partner_txt_dir", "partner_mod_dir", "partner_mod_key", "save_txt2",
                          "same_source", "qwen3_ckpt", "num_prefix_tokens": 32, "resampler_dim": 256,
                          "num_pairs", "seed", "num_shards", "builder"}
  pairing_<shard>.json   primary_rel -> partner_rel
  <primary_rel>          one file per primary sample, at the primary caption file's relative path
      "txt12":      Tensor (V, 32, 256)   V <= 5 composed-caption latents
      "txt12_text": [V strings]
      "img2":       Tensor (768,)         partner CLIP latent      (img_img)
      "audio2":     Tensor (512,)         partner CLAP latent      (audio_audio, img_audio)
      "txt2":       Tensor (32, 256)      partner caption latent   (img_audio)
```

`txt1` and the primary modality (`img1` / `audio1`) are not copied: the dataset loads them from
`primary_txt_dir` / `primary_mod_dir` (from `metadata.json`, or `--primary-text-dir` /
`--primary-mod-dir` when the latents have moved) at the same relative path.
