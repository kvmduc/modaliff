"""Shared helpers for the latent-extraction scripts.

All encoders are the frozen codecs of the model (`modaliff.codecs`):

    image  CLIP ViT-L/14 `image_embeds`            -> (768,)   float32
    text   Qwen3 text-autoencoder encoder latent   -> (32, 256) float32
    audio  CLAP (HTSAT, from AudioLDM) embedding   -> (512,)   float32

Heavy imports are done lazily so every script's `--help` works without a GPU stack.
"""
import re
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

# AudioLDM convention: 10 s at 102.4 mel frames/s with hop 160 -> 163840 samples @ 16 kHz.
AUDIO_SEGMENT_LENGTH = int(10.0 * 102.4) * 160


# alt-texts with URLs, file names or HTML fragments (tags, entities) are replaced by a LLaVA caption
_NOISY_CAPTION = re.compile(r"https?://|www\.|\.(?:com|net|org|jpe?g|png|gif|webp|html?)\b"
                            r"|</?[a-zA-Z][^>]*>|&(?:[a-zA-Z]+|#\d+);", re.IGNORECASE)


def is_noisy_caption(text: str) -> bool:
    """True for an empty alt-text or one containing a URL, file name or HTML fragment."""
    return not text.strip() or bool(_NOISY_CAPTION.search(text))


# ---------------------------------------------------------------------------
# Image (CLIP)
# ---------------------------------------------------------------------------

def load_image_encoder(device: str, fp16: bool = False):
    """CLIP ViT-L/14 image encoder (decoder not loaded). `fp16` casts the encoder weights to half."""
    from modaliff.codecs import ImageCodec

    codec = ImageCodec(device=device, load_decoder=False)
    if fp16:
        codec.encoder.half()
    return codec


@torch.no_grad()
def encode_images(codec, images) -> torch.Tensor:
    """List of PIL images -> (B, 768) float32 on CPU."""
    return codec.encode([im.convert("RGB") for im in images]).squeeze(1).float().cpu()


# ---------------------------------------------------------------------------
# Text (Qwen3 text autoencoder, encoder side only)
# ---------------------------------------------------------------------------

def load_text_encoder(checkpoint_dir: str, device: str, encoder_model: str = "Qwen/Qwen3-Embedding-0.6B"):
    """Qwen3-Embedding-0.6B + input projection + Perceiver resampler from a text-AE checkpoint dir
    (needs `resampler.pt` and `input_proj.pt`)."""
    from modaliff.codecs import TextCodec

    return TextCodec(checkpoint_dir, device=device, encoder_model=encoder_model, load_decoder=False)


@torch.no_grad()
def encode_texts(codec, texts: Sequence[str], append_eos: bool = True) -> torch.Tensor:
    """Captions -> (B, 32, 256) float32 on CPU.

    `append_eos=True` is `TextCodec.encode` (the tokenizer's eos string is appended to every caption).
    The LAION caption latents were extracted WITHOUT that extra eos string, so the LAION script
    passes `append_eos=False`; AudioCaps captions and composed captions use `append_eos=True`.
    """
    texts = list(texts)
    if append_eos:
        return codec.encode(texts).float().cpu()
    enc = codec.enc_tokenizer(texts, max_length=codec.max_encoder_len, padding="max_length",
                              truncation=True, return_tensors="pt").to(codec.device)
    hidden = codec.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
    if codec.input_proj is not None:
        hidden = codec.input_proj(hidden)
    return codec.resampler(hidden, enc["attention_mask"]).float().cpu()


def encode_caption_groups(codec, groups: List[List[str]], append_eos: bool) -> List[torch.Tensor]:
    """Encode several caption lists in one pass. Returns one tensor per group:
    (K, 32, 256) for K > 1 captions, squeezed to (32, 256) for a single caption."""
    flat = [c for g in groups for c in g]
    latents = encode_texts(codec, flat, append_eos=append_eos)
    out, offset = [], 0
    for g in groups:
        lat = latents[offset:offset + len(g)].clone()
        offset += len(g)
        out.append(lat.squeeze(0) if lat.shape[0] == 1 else lat)
    return out


# ---------------------------------------------------------------------------
# Audio (CLAP)
# ---------------------------------------------------------------------------

def load_audio_encoder(audioldm_model: str, device: str):
    """CLAP audio encoder taken from an AudioLDM checkpoint (`audioldm-s-full` or `audioldm-s-full-v2`;
    both use the same model config). `audioldm-s-full-v2` is found by `find_audioldm_checkpoint`
    ($AUDIOLDM_CACHE_DIR if set, else the Modaliff weights repo); other names use AudioLDM's own download."""
    import os

    from modaliff.codecs import AUDIOLDM_HUB_FILES, AudioCodec, find_audioldm_checkpoint

    if audioldm_model in AUDIOLDM_HUB_FILES:
        return AudioCodec(device=device, ckpt_path=find_audioldm_checkpoint(audioldm_model))
    from audioldm.utils import download_checkpoint, get_metadata
    ckpt_path = get_metadata()[audioldm_model]["path"]
    if not os.path.exists(ckpt_path):
        download_checkpoint(audioldm_model)
    return AudioCodec(device=device, ckpt_path=ckpt_path)


def read_waveform(path) -> np.ndarray:
    """AudioLDM loader: resample to 16 kHz, normalise, zero-pad to 10.24 s -> (T,) float64.
    (Clips longer than the segment are NOT truncated; this is AudioLDM's `read_wav_file` behaviour.)"""
    from audioldm.audio.tools import read_wav_file

    return read_wav_file(str(path), AUDIO_SEGMENT_LENGTH)[0]


@torch.no_grad()
def encode_waveforms(codec, waveforms: List[np.ndarray]) -> torch.Tensor:
    """16 kHz waveforms -> (B, 512) float32 on CPU (CLAP resamples to 48 kHz, 'fusion'/'repeatpad')."""
    if len({w.shape[-1] for w in waveforms}) == 1:
        batch = torch.FloatTensor(np.stack(waveforms, axis=0))
        return codec.encode(batch).squeeze(1).float().cpu()
    # Clips longer than 10.24 s keep their length, so a mixed batch cannot be stacked.
    return torch.cat([encode_waveforms(codec, [w]) for w in waveforms], dim=0)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def list_tar_files(root: str) -> List[Path]:
    """Webdataset shards under `root` (recursive). If img2dataset `*_stats.json` files are present,
    only tars with a stats file (i.e. completed shards) are returned."""
    root = Path(root)
    if root.is_file():
        return [root]
    tars = sorted(root.rglob("*.tar"))
    completed = [t for t in tars if t.with_name(f"{t.stem}_stats.json").exists()]
    return completed or tars


def shard_name(tar_path: Path) -> str:
    """'<parent>/<stem>.tar' -> '<parent>_<stem>' (e.g. 00003/00012.tar -> 00003_00012)."""
    return f"{tar_path.parent.name}_{tar_path.stem}"
