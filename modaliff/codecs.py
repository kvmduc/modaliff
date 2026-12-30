"""Frozen modality encoders/decoders.

Each codec maps raw data to the compact semantic latent the denoiser works on, and back:

    image  CLIP ViT-L/14 image embedding  [B, 1, 768]   decoded with Stable-UnCLIP-small
    text   Qwen3 text autoencoder latent  [B, 32, 256]  decoded with Qwen3-1.7B (+ LoRA)
    audio  CLAP (HTSAT) audio embedding   [B, 1, 512]   decoded with AudioLDM-S

All codecs are frozen; only the denoiser is trained.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn

from .text_autoencoder import PerceiverResampler, Projector

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
UNCLIP_MODEL_ID = "sd2-community/stable-diffusion-2-1-unclip-small"
AUDIOLDM_MODEL_NAME = "audioldm-s-full-v2"
# AudioLDM's own download source (Zenodo) refuses automated downloads, so an unmodified copy of the checkpoint
# (CC BY-NC-SA 4.0, Liu et al. 2023; SHA-256 97480c92...d663614) is hosted in the Modaliff weights repo,
# pinned to the commit that added it.
AUDIOLDM_HUB_FILES = {
    "audioldm-s-full-v2": ("kvmduc3/modaliff", "audioldm/audioldm-s-full-v2.ckpt",
                           "ebd7e0fd3952635af6fe8c7a0bba167b82c38309"),
}
AUDIO_SAMPLE_RATE = 16000
AUDIO_SECONDS = 10.0


# ---------------------------------------------------------------------------
# Image: CLIP image embedding <-> Stable-UnCLIP
# ---------------------------------------------------------------------------

class ImageCodec:
    def __init__(self, device: Union[str, torch.device] = "cuda", load_decoder: bool = True):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.device = torch.device(device)
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL_ID)
        self.encoder = CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_ID).to(self.device).eval()
        self.encoder.requires_grad_(False)
        self.decoder = None
        if load_decoder:
            from diffusers import StableUnCLIPImg2ImgPipeline
            self.decoder = StableUnCLIPImg2ImgPipeline.from_pretrained(
                UNCLIP_MODEL_ID, torch_dtype=torch.float16).to(self.device)
            self.decoder.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def encode(self, pil_images) -> torch.Tensor:
        """PIL image(s) -> [B, 1, 768]."""
        px = self.processor(images=pil_images, return_tensors="pt")["pixel_values"].to(self.device)
        return self.encoder(px).image_embeds.unsqueeze(1)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, prompts: Optional[List[str]] = None,
               num_inference_steps: int = 50, guidance_scale: float = 5.0,
               generator: Optional[torch.Generator] = None, batch_size: int = 16):
        """[B, 1, 768] (or [B, 768]) -> list of PIL images."""
        assert self.decoder is not None, "ImageCodec was built with load_decoder=False"
        emb = latents.to(self.device, dtype=torch.float16)
        if emb.ndim == 3:
            emb = emb.squeeze(1)
        prompts = prompts or [""] * emb.shape[0]
        images = []
        with torch.autocast(self.device.type, dtype=torch.float16):
            for i in range(0, emb.shape[0], batch_size):
                out = self.decoder(image_embeds=emb[i:i + batch_size], prompt=prompts[i:i + batch_size],
                                   num_inference_steps=num_inference_steps,
                                   guidance_scale=guidance_scale, generator=generator)
                images.extend(out.images)
        return images


# ---------------------------------------------------------------------------
# Text: Qwen3 text autoencoder (encoder + Perceiver resampler / projector + decoder LoRA)
# ---------------------------------------------------------------------------

class TextCodec:
    """Text <-> [B, 32, 256] latent.

    `checkpoint_dir` holds the trained text-autoencoder weights:
        resampler.pt, input_proj.pt, projector.pt, decoder_lora/ [, config.json]
    config.json (written by train_text_autoencoder.py) sets the architecture and the optional caption-style
    indicator; without it the original architecture (MLP projector, no indicator) is assumed.
    """

    def __init__(self, checkpoint_dir: Union[str, Path], device: Union[str, torch.device] = "cuda",
                 encoder_model: str = "Qwen/Qwen3-Embedding-0.6B",
                 decoder_model: str = "Qwen/Qwen3-1.7B",
                 num_prefix_tokens: int = 32, latent_dim: int = 256,
                 resampler_layers: int = 4, resampler_heads: int = 8, resampler_ff_mult: int = 4,
                 max_encoder_len: int = 512, load_decoder: bool = True):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        ckpt = Path(checkpoint_dir)
        cfg = json.loads((ckpt / "config.json").read_text()) if (ckpt / "config.json").exists() else {}
        encoder_model = cfg.get("encoder_model", encoder_model)
        decoder_model = cfg.get("decoder_model", decoder_model)
        num_prefix_tokens = cfg.get("num_prefix_tokens", num_prefix_tokens)
        latent_dim = cfg.get("latent_dim", latent_dim)
        resampler_layers = cfg.get("resampler_layers", resampler_layers)
        resampler_heads = cfg.get("resampler_heads", resampler_heads)
        resampler_ff_mult = cfg.get("resampler_ff_mult", resampler_ff_mult)
        self.style_prompts = cfg.get("style_prompts") or None
        self.device = torch.device(device)
        self.max_encoder_len = max_encoder_len
        dtype = torch.bfloat16

        def _load(module: nn.Module, name: str):
            sd = torch.load(ckpt / name, map_location="cpu", weights_only=True)
            module.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()}, strict=True)
            module.to(self.device, dtype=dtype).eval().requires_grad_(False)
            return module

        # encoder side
        self.enc_tokenizer = AutoTokenizer.from_pretrained(encoder_model)
        self.encoder = AutoModel.from_pretrained(encoder_model, torch_dtype=dtype).to(self.device).eval()
        self.encoder.requires_grad_(False)
        d_enc = self.encoder.config.hidden_size
        self.input_proj = _load(nn.Linear(d_enc, latent_dim), "input_proj.pt") if latent_dim != d_enc else None
        self.resampler = _load(PerceiverResampler(dim=latent_dim, num_queries=num_prefix_tokens,
                                                  num_layers=resampler_layers, num_heads=resampler_heads,
                                                  ff_mult=resampler_ff_mult), "resampler.pt")

        # decoder side
        self.decoder = None
        if load_decoder:
            from peft import PeftModel
            self.dec_tokenizer = AutoTokenizer.from_pretrained(decoder_model)
            if self.dec_tokenizer.pad_token is None:
                self.dec_tokenizer.pad_token = self.dec_tokenizer.eos_token
            decoder = AutoModelForCausalLM.from_pretrained(decoder_model, torch_dtype=dtype)
            d_dec = decoder.config.hidden_size
            self.decoder = PeftModel.from_pretrained(decoder, str(ckpt / "decoder_lora")).to(self.device).eval()
            self.decoder.requires_grad_(False)
            self.projector = _load(Projector(d_in=latent_dim, d_out=d_dec, use_mlp=cfg.get("projector", "mlp") == "mlp"),
                                   "projector.pt")
            self.style_ids = {k: self.dec_tokenizer(v, add_special_tokens=False).input_ids
                              for k, v in (self.style_prompts or {}).items()}

    @torch.no_grad()
    def encode(self, texts: Union[str, Sequence[str]]) -> torch.Tensor:
        """Caption(s) -> [B, 32, 256] (bfloat16)."""
        if isinstance(texts, str):
            texts = [texts]
        eos = self.enc_tokenizer.eos_token
        enc = self.enc_tokenizer([t + eos for t in texts], max_length=self.max_encoder_len,
                                 padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        hidden = self.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        if self.input_proj is not None:
            hidden = self.input_proj(hidden)
        return self.resampler(hidden, enc["attention_mask"])

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, max_new_tokens: int = 48, num_beams: int = 4,
               style: Optional[str] = None) -> List[str]:
        """[B, 32, 256] -> list of captions (beam search, stops at the first sentence end).

        `style` picks the caption-style indicator of a decoder trained with one ("neutral", "audio"); unknown or
        None falls back to "neutral". Ignored for decoders without an indicator."""
        assert self.decoder is not None, "TextCodec was built with load_decoder=False"
        prefix = self.projector(latents.to(self.device, dtype=torch.bfloat16))
        if self.style_ids:
            ind = self.style_ids.get(style) or self.style_ids.get("neutral") or next(iter(self.style_ids.values()))
            emb = self.decoder.get_input_embeddings()(torch.tensor(ind, device=self.device))
            prefix = torch.cat([prefix, emb.to(prefix.dtype).unsqueeze(0).expand(prefix.shape[0], -1, -1)], dim=1)
        B, M = prefix.shape[:2]
        vocab = self.dec_tokenizer.get_vocab()
        stop_ids = {self.dec_tokenizer.eos_token_id} | {
            self.dec_tokenizer.convert_tokens_to_ids(t) for t in (".", ".\n", "\n") if t in vocab}
        out = self.decoder.generate(
            inputs_embeds=prefix, attention_mask=torch.ones(B, M, device=self.device),
            max_new_tokens=max_new_tokens, num_beams=num_beams, repetition_penalty=1.5,
            no_repeat_ngram_size=3, do_sample=False, eos_token_id=sorted(stop_ids - {None}),
            pad_token_id=self.dec_tokenizer.pad_token_id, use_cache=True)
        texts = self.dec_tokenizer.batch_decode(out, skip_special_tokens=True)
        return [t.strip() for t in texts] if self.style_ids else texts


# ---------------------------------------------------------------------------
# Audio: CLAP audio embedding <-> AudioLDM-S
# ---------------------------------------------------------------------------

def find_audioldm_checkpoint(model_name: str = AUDIOLDM_MODEL_NAME, weights_dir=None) -> str:
    """Path of the AudioLDM checkpoint, downloaded if needed. Looked up in order:
    1. `<weights_dir>/audioldm/<model_name>.ckpt` (the layout of the released weights repo);
    2. `$AUDIOLDM_CACHE_DIR/<model_name>.ckpt`, only if that variable is set;
    3. downloaded from the Modaliff weights repo: into `<weights_dir>/audioldm/` when the weights are a local
       directory, else into the Hugging Face cache.
    """
    def complete(p):
        return p is not None and os.path.isfile(p) and os.path.getsize(p) > 2 * 10 ** 9

    local = os.path.join(str(weights_dir), "audioldm", f"{model_name}.ckpt") if weights_dir else None
    if complete(local):
        return local
    env = os.environ.get("AUDIOLDM_CACHE_DIR")
    if env and complete(os.path.join(env, f"{model_name}.ckpt")):
        return os.path.join(env, f"{model_name}.ckpt")
    if model_name not in AUDIOLDM_HUB_FILES:
        raise FileNotFoundError(f"no checkpoint for {model_name!r}; pass ckpt_path=")
    from huggingface_hub import hf_hub_download
    repo_id, filename, revision = AUDIOLDM_HUB_FILES[model_name]
    return hf_hub_download(repo_id, filename, revision=revision,
                           local_dir=str(weights_dir) if weights_dir else None)


def build_audioldm(model_name: str = AUDIOLDM_MODEL_NAME, ckpt_path: Optional[str] = None,
                   device: Union[str, torch.device] = "cuda", weights_dir=None):
    """AudioLDM conditioned on CLAP *audio* embeddings.

    Same as `audioldm.build_model`, but loads the checkpoint with strict=False: recent
    `transformers` versions no longer register the `position_ids` buffer that the released
    checkpoint contains. Without `ckpt_path`, the checkpoint is found by `find_audioldm_checkpoint`.
    """
    try:
        from audioldm import LatentDiffusion
    except ImportError as e:
        raise ImportError("AudioLDM is not installed. Install it without its pinned dependencies: "
                          "pip install --no-deps audioldm==0.1.1 (its runtime requirements are in "
                          "requirements.txt)") from e
    from audioldm.pipeline import duration_to_latent_t_size, set_cond_audio
    from audioldm.utils import default_audioldm_config

    device = torch.device(device)
    if ckpt_path is None:
        ckpt_path = find_audioldm_checkpoint(model_name, weights_dir)
    config = default_audioldm_config(model_name)
    config["model"]["params"]["device"] = device
    config["model"]["params"]["cond_stage_key"] = "text"
    ldm = LatentDiffusion(**config["model"]["params"])
    state = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    missing, unexpected = ldm.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"AudioLDM checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    ldm = set_cond_audio(ldm.eval().to(device))
    ldm.cond_stage_model.unconditional_prob = 0.0
    ldm.cond_stage_model.random_mute = False
    ldm.latent_t_size = duration_to_latent_t_size(AUDIO_SECONDS)
    return ldm


class AudioCodec:
    def __init__(self, device: Union[str, torch.device] = "cuda", ckpt_path: Optional[str] = None, weights_dir=None):
        self.device = torch.device(device)
        self.ldm = build_audioldm(ckpt_path=ckpt_path, device=self.device, weights_dir=weights_dir)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """16 kHz waveform [B, T] (10 s) -> CLAP embedding [B, 1, 512]."""
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim == 3:
            waveform = waveform.squeeze(1)
        return self.ldm.cond_stage_model(waveform.to(self.device))

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, ddim_steps: int = 200, guidance_scale: float = 2.5):
        """[B, 1, 512] -> waveform numpy array [B, 1, T] at 16 kHz."""
        if latents.ndim == 2:
            latents = latents.unsqueeze(1)
        B = latents.shape[0]
        cond = latents.to(self.device, dtype=torch.float32)
        uncond = self.ldm.cond_stage_model.get_unconditional_condition(B).to(self.device)
        with self.ldm.ema_scope("Generate"):
            samples, _ = self.ldm.sample_log(cond=cond, batch_size=B, ddim=True, ddim_steps=ddim_steps, eta=1.0,
                                             unconditional_guidance_scale=guidance_scale,
                                             unconditional_conditioning=uncond)
            if torch.max(torch.abs(samples)) > 1e2:
                samples = torch.clip(samples, min=-10, max=10)
            with torch.autocast(self.device.type, dtype=torch.float32):
                mel = self.ldm.decode_first_stage(samples.float()).float()
                return self.ldm.mel_spectrogram_to_waveform(mel)
