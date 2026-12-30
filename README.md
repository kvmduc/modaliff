# Modaliff: A Unified Token Diffusion Model for Any-to-Any Generation

[![AAAI 2027 Oral](https://img.shields.io/badge/AAAI%202027-Oral-4338ca)](https://kvmduc.github.io/modaliff-website/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.25533-b31b1b)](https://arxiv.org/abs/2610.25533)
[![Project page](https://img.shields.io/badge/Project-page-0f766e)](https://kvmduc.github.io/modaliff-website/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-kvmduc3%2Fmodaliff-f59e0b)](https://huggingface.co/kvmduc3/modaliff)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b)](LICENSE)

Duc Kieu, Kien Do, Minh Khoa Le, Tung Kieu, Dang Nguyen, Thin Nguyen

> **Accepted at AAAI 2027 as an oral presentation.**

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/teaser.png">
    <img src="assets/teaser.webp" width="100%" alt="Existing any-to-any approaches (joint modeling, shared representation) compared with Modaliff, which learns from bimodal pairs and keeps each modality's native tokens, and the four steps of Modaliff: encode, concatenate, denoise, decode">
  </picture>
</p>

Modaliff generates text, images and audio from any of the other modalities with one diffusion
transformer. Every condition keeps its native tokens (text 32×256, image 1×768, audio 1×512); the
conditions and the noisy target are concatenated into one token sequence and denoised by a single
shared network. Per-token attributes (role, modality, timestep) drive a token-wise AdaLN, and a
role-based positional embedding lets a target read its conditions as an unordered set. Multiple
conditions can be combined at inference time by score composition, or with a small LoRA finetuned
on composed captions.

## Installation

```bash
git clone https://github.com/kvmduc/modaliff.git && cd modaliff
conda create -n modaliff python=3.10 -y && conda activate modaliff
pip install -r requirements.txt
pip install --no-deps audioldm==0.1.1      # without its pinned dependencies (they are in requirements.txt)
```

The default `torch` wheel may need a newer NVIDIA driver than yours. If `torch.cuda.is_available()` is `False`, install
a build for your driver's CUDA version, keeping `torch`, `torchvision` and `torchaudio` on matching versions, e.g. for a
CUDA 12.x driver:

```bash
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

## Quick start

The released weights are on the Hugging Face Hub ([kvmduc3/modaliff](https://huggingface.co/kvmduc3/modaliff)) and
are downloaded on first use, together with the frozen codecs (about 18 GB in total). A GPU with about 24 GB of memory is needed.

```bash
jupyter notebook demo.ipynb          # every route, guidance, multi-condition composition, your own files
python generate.py --target image --text "a dog barking in a park"
```

## Models

| component | model | role |
|---|---|---|
| denoiser | Modaliff DiT-L (558M) | this repository |
| text | Qwen3-Embedding-0.6B → Perceiver resampler → 32×256 latent → Qwen3-1.7B (+ LoRA) | text autoencoder trained for Modaliff |
| image | CLIP ViT-L/14 image embedding (`openai/clip-vit-large-patch14`) → Stable-UnCLIP-small (`sd2-community/stable-diffusion-2-1-unclip-small`) | frozen, from Hugging Face |
| audio | CLAP audio embedding → AudioLDM-S (`audioldm-s-full-v2`) | frozen; an unmodified copy of the checkpoint is in the `audioldm/` folder of the weights (CC BY-NC-SA 4.0) |

Modaliff weights are loaded from a Hugging Face repo id (default `kvmduc3/modaliff`), a directory holding
`denoiser.safetensors` and `config.json` (written by `export_weights.py`), or directly from a training checkpoint
`model-<step>.pt`. The text autoencoder directory holds `resampler.pt`, `input_proj.pt`, `projector.pt` and
`decoder_lora/`; by default it is the `text_autoencoder/` subdirectory of the weights. A local weights directory
has the same layout as the Hub repo:

```
checkpoints/modaliff-L/
  denoiser.safetensors, config.json
  text_autoencoder/             resampler.pt, input_proj.pt, projector.pt, decoder_lora/, config.json
  audioldm/audioldm-s-full-v2.ckpt
```

The AudioLDM checkpoint is downloaded into `audioldm/` on first use if it is missing (with Hub weights it goes to
the Hugging Face cache). Setting `$AUDIOLDM_CACHE_DIR` to a folder that already holds `audioldm-s-full-v2.ckpt`
uses that copy instead, e.g. for offline machines.

## Inference

```bash
# one-to-one
python generate.py --target image --text "a dog barking in a park"
python generate.py --target text --audio dog.wav

# several conditions, training-free score composition (Eq. 11)
python generate.py --target image --text "a man is speaking" --audio crowd.wav --weight-text 2 --weight-audio 2

# several conditions with a finetuned model (see "Multi-condition finetuning"),
# exported with export_weights.py --text-autoencoder
python generate.py --weights checkpoints/modaliff-L-img_audio --target text --image street.jpg --audio siren.wav
```

From Python:

```python
from modaliff import Modaliff
from modaliff.pipeline import load_audio

pipe = Modaliff.from_pretrained()            # kvmduc3/modaliff; or a local directory / checkpoint
images = pipe.generate("image", text=["a dog barking in a park"])                 # list of PIL images
captions = pipe.generate("text", audio=load_audio("dog.wav"))                       # list of str
sounds = pipe.generate("audio", image=[pil_image], text=["rain on a tin roof"],      # [B, 1, T] at 16 kHz
                       mode="composed", weights={"image": 2.0, "text": 2.0})
```

`mode` is `single` (one condition, classifier-free guidance `cond_scale`, default 6), `composed`
(per-condition weights, default 2 each) or `joint` (finetuned model). Sampling uses 50 DDIM steps.
A finetuned checkpoint runs one-to-one routes with its adapters disabled, so it reproduces the base
model there.

## Data

Training uses pre-extracted latents. `data_pipeline/` builds them from LAION-Aesthetics (image–text),
AudioCaps v2 (audio–text) and VGGSound (image–audio), and builds the composed pairs for
multi-condition finetuning. See [data_pipeline/README.md](data_pipeline/README.md).

## Training

### Text autoencoder

Qwen3-Embedding-0.6B (frozen) → linear 1024→256 → Perceiver resampler (32 queries) gives the 32×256 text
latent; an MLP projector maps it to 32 prefix embeddings of a Qwen3-1.7B decoder with LoRA (r 16, α 32),
trained with next-token prediction (Eq. 15). Paper setting: learning rate 1e-5, batch 64, AdamW.
Stage 1 trains the projections, resampler and LoRA for 5 epochs on image captions; stage 2 freezes the
encoder side (so text latents no longer change) and continues the projector and LoRA for 3 epochs on image
and audio captions.

```bash
python -m data_pipeline.make_laion_subset --image-dir latents/laion/image_clip \
    --recaptions recaptions/llava --field llava --output manifests
accelerate launch train_text_autoencoder.py --stage 1 --output runs/text_ae/s1 \
    --laion-recaptions recaptions/llava --laion-train manifests/laion_train.txt \
    --laion-val manifests/laion_val.txt --audiocaps-val audiocaps/val.csv --style-mode const
accelerate launch train_text_autoencoder.py --stage 2 --init runs/text_ae/s1/final --output runs/text_ae/s2 \
    --laion-recaptions recaptions/llava --laion-train manifests/laion_train.txt \
    --audiocaps-train audiocaps/train.csv --laion-val manifests/laion_val.txt \
    --audiocaps-val audiocaps/val.csv --style-mode by-source
```

* `--style-mode` adds a short text indicator between the latent prefix and the caption: `const` puts
  "Caption:" before every caption, `by-source` puts "Audio caption:" before AudioCaps captions and "Caption:"
  before the others; `none` uses no indicator. Generation picks the audio style when an audio condition is
  given (`generate.py --text-style` overrides).
* `--noise-std` (default 0.01) adds Gaussian noise to the latent during training; `--projector linear`,
  `--epochs`, `--lr` and `--batch-size` change the recipe. `--resume latest` continues a run.
* Each checkpoint directory (`resampler.pt`, `input_proj.pt`, `projector.pt`, `decoder_lora/`, `config.json`)
  is a `--text-autoencoder` directory for inference and a `--text-ae-ckpt` directory for the data pipeline.

### Base model

One-to-one routes (Eq. 8; paper setting: 500K iterations, batch 512, bf16, learning rate
3e-5 with 5K warmup steps, one H100 80GB):

```bash
accelerate launch train.py --results-dir runs/modaliff-L \
    --image-dir latents/laion/image_clip --text-dir latents/laion/caption_qwen3 \
    --audio-dir latents/audiocaps/audio_clap --audio-text-dir latents/audiocaps/caption_qwen3 \
    --vggsound-dir latents/vggsound/train \
    --extra-image-dir latents/audiocaps/image_clip --extra-text-dir latents/audiocaps/caption_qwen3
```

* Without `--vggsound-dir` the image↔audio routes are not trained (the "no image–audio pairs" setting);
  `train_unpaired.py` then learns them through text (see below).
* `--image-text-samples` (default 800K) draws a fixed random subset of the image–text pairs (0 = all).
* `--extra-image-dir` / `--extra-text-dir` add image–caption pairs that only feed the text→image route
  (the paper runs used images synthesized from AudioCaps captions; optional).
* `--exclude-keys <file>` leaves out image–text pairs (one `<shard>/<key>` per line), e.g. a held-out
  validation set, before the subset is drawn.
* `--cache-dir <dir>` keeps all latents in memory as a few packed tensors. Build the caches once with the
  same data flags plus `--pack-only` (one process); every run, and every process of a multi-GPU run, then
  memory-maps them in seconds instead of reading millions of small files. A cache built from a different
  file list is rejected.
* `--on-save-cmd "<command with {ckpt} and {step}>"` runs a shell command (non-blocking) after each
  checkpoint, e.g. to submit an evaluation job.
* `--preset S|M|L|XL` sets the denoiser size (L is the main model).
* Paper ablations: `--objective pred_noise|pred_v`, `--scheduler rf` (Tab. 7), `--local-pe` (Fig. 4),
  `--no-attr-emb`, `--seq-level-adaln` (Tab. 8).

Checkpoints are written to `--results-dir` every `--save-every` steps; `--resume` continues a run.
Export the EMA weights for inference with

```bash
python export_weights.py runs/modaliff-L/model-400000.pt checkpoints/modaliff-L \
    --text-autoencoder runs/text_ae/s2/final
```

`--text-autoencoder` bundles the text autoencoder as `checkpoints/modaliff-L/text_autoencoder/`, the layout of the
released repo, so `--weights checkpoints/modaliff-L` needs no other path.

### Learning image↔audio without image–audio pairs

Starting from a model trained without `--vggsound-dir`, `train_unpaired.py` learns audio→image and
image→audio through the shared text modality (Eq. 10), jointly with the paired routes (Eq. 6,
λ1 = λ2 = 1, learning rate 5e-6). For audio→image, the noisy image is drawn from the learned
audio-caption→image route, and the audio→image prediction is regressed onto that route's prediction.

```bash
accelerate launch train_unpaired.py --base runs/modaliff-L-noVGG/model-400000.pt \
    --image-dir latents/laion/image_clip --text-dir latents/laion/caption_qwen3 \
    --audio-dir latents/audiocaps/audio_clap --audio-text-dir latents/audiocaps/caption_qwen3 \
    --results-dir runs/modaliff-L-noVGG-unpaired
```

`--lambda-unpaired`, `--lambda-paired` and `--refine-steps` set λ1, λ2 and the number of renoising steps
that draw the noisy target from the teacher route.

### Multi-condition finetuning

LoRA adapters (rank 16, scaling 32) on a frozen base model, trained on composed pairs (Eq. 13) for 60K
iterations at learning rate 5e-6. Each
composed-pair mode gives one adapter set: `img_img` for (T+I)→I, `audio_audio` for (T+A)→A, and
`img_audio` for (T+A)→I, (T+I)→A and (I+A)→T.

```bash
python train_composable.py --base runs/modaliff-L/model-400000.pt \
    --pairs-dir latents/composed/img_audio \
    --primary-text-dir latents/laion/caption_qwen3 --primary-mod-dir latents/laion/image_clip \
    --results-dir runs/modaliff-L-img_audio
```

## Repository layout

```
modaliff/
  model.py                 denoiser (token sequence, token-wise AdaLN, role-based RoPE)
  diffusion.py             diffusion process, losses (Eq. 8, 10, 13), samplers (CFG, Eq. 11, joint)
  lora.py                  LoRA adapters
  codecs.py                frozen image / text / audio encoders and decoders
  text_autoencoder.py      text autoencoder (resampler, projector, training model)
  data.py                  latent datasets
  trainer.py               training loops
  pipeline.py              checkpoint loading and the Modaliff inference API
train_text_autoencoder.py  text autoencoder (two stages)
train.py                   base training
train_unpaired.py          image<->audio without image-audio pairs (Eq. 10)
train_composable.py        multi-condition finetuning
generate.py                inference CLI
demo.ipynb                 demo notebook
assets/                   README figure (animated teaser.webp, static teaser.png)
export_weights.py          training checkpoint -> inference weights
data_pipeline/             latent extraction and composed-pair construction
```

## Citation

```bibtex
@inproceedings{kieu2027modaliff,
  title         = {Modaliff: A Unified Token Diffusion Model for Any-to-Any Generation},
  author        = {Kieu, Duc and Do, Kien and Le, Minh Khoa and Kieu, Tung and Nguyen, Dang and Nguyen, Thin},
  booktitle     = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year          = {2027},
  eprint        = {2610.25533},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.25533}
}
```

## Acknowledgements

The diffusion utilities started from [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
Modaliff builds on [AudioLDM](https://github.com/haoheliu/AudioLDM), [Stable unCLIP](https://huggingface.co/sd2-community/stable-diffusion-2-1-unclip-small),
[CLIP](https://github.com/openai/CLIP) and [Qwen3](https://github.com/QwenLM/Qwen3). The AudioLDM checkpoint
redistributed with the weights is © its authors and licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## License

The code is released under the [MIT License](LICENSE). Third-party code and the pretrained models downloaded at
run time keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
