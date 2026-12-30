"""Inference: load a denoiser and generate any modality from one or several conditions.

    pipe = Modaliff.from_pretrained()                   # released weights from the Hugging Face Hub
    pipe = Modaliff.from_pretrained("checkpoints/modaliff-L", text_autoencoder="checkpoints/text_ae")
    images = pipe.generate("image", text=["a dog barking in a park"])
    images = pipe.generate("image", text=["a man speaking"], audio=wav)            # composition
    captions = pipe.generate("text", image=[pil], audio=wav, mode="joint")        # finetuned model
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch

from .codecs import AUDIO_SAMPLE_RATE, AudioCodec, ImageCodec, TextCodec
from .text_autoencoder import style_for_conditions
from .diffusion import GaussianDiffusion, RectifiedFlow
from .latents import LATENT_SHAPE, MODALITIES, as_tokens, scale, unscale
from .lora import inject_lora, set_lora_enabled
from .model import AUDIO, IMAGE, TEXT, ModaliffDiT

PRESETS = {  # denoiser sizes (Appx. A.1); L is the main model (558M parameters)
    "S": dict(hidden_size=384, depth=12, num_heads=6),
    "M": dict(hidden_size=768, depth=12, num_heads=12),
    "L": dict(hidden_size=1024, depth=24, num_heads=16),
    "XL": dict(hidden_size=1152, depth=28, num_heads=16),
}
DEFAULT_CONFIG = dict(preset="L", objective="pred_x0", beta_schedule="cosine", scheduler="ddpm",
                      role_based_pe=True, use_attr_emb=True, seq_level_adaln=False,
                      lora_r=None, lora_alpha=32)

# Finetuned multi-condition model: which condition is the student's `context` (the other one
# enters as an extra condition), mirroring the finetuning tasks.
JOINT_PRIMARY = {
    (IMAGE, frozenset({TEXT, AUDIO})): TEXT,     # (T+A)->I
    (AUDIO, frozenset({TEXT, IMAGE})): IMAGE,    # (T+I)->A
    (TEXT, frozenset({IMAGE, AUDIO})): IMAGE,    # (I+A)->T
    (IMAGE, frozenset({TEXT, IMAGE})): TEXT,     # (T+I)->I
    (AUDIO, frozenset({TEXT, AUDIO})): TEXT,     # (T+A)->A
}


def build_denoiser(config: dict) -> ModaliffDiT:
    return ModaliffDiT(**PRESETS[config["preset"]], role_based_pe=config["role_based_pe"],
                       use_attr_emb=config["use_attr_emb"], seq_level_adaln=config["seq_level_adaln"])


def build_diffusion(denoiser, config: dict):
    if config["scheduler"] == "rf":
        return RectifiedFlow(denoiser)
    return GaussianDiffusion(denoiser, objective=config["objective"], beta_schedule=config["beta_schedule"])


def _extract(data: dict, weights: str) -> Dict[str, torch.Tensor]:
    """Denoiser weights from a training checkpoint ("ema" or "online") or a plain state dict."""
    if "ema" in data and "model" in data:
        src, prefix = (data["ema"], "ema_model.model.") if weights == "ema" else (data["model"], "model.")
        return {k[len(prefix):]: v for k, v in src.items() if k.startswith(prefix)}
    return data


DEFAULT_REPO = "kvmduc3/modaliff"   # Hugging Face model repo with the released weights
TEXT_AE_SUBDIR = "text_autoencoder"
# Not part of a model snapshot: the AudioLDM checkpoint in the weights repo is fetched by the audio codec
# (codecs.find_audioldm_checkpoint), and only when no local copy exists.
HUB_IGNORE = ["audioldm/*"]


def resolve_path(path_or_repo, base: Optional[Path] = None, revision: Optional[str] = None) -> Path:
    """A local file / directory, a subdirectory of `base` (e.g. "text_autoencoder" inside a
    downloaded model repo), or a Hugging Face repo id ("user/name"), downloaded on first use."""
    p = Path(path_or_repo).expanduser()
    if p.exists():
        return p
    if base is not None and (Path(base) / path_or_repo).exists():
        return Path(base) / path_or_repo
    s = str(path_or_repo)
    if s.count("/") == 1 and not s.startswith((".", "/", "~")):
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=s, revision=revision, ignore_patterns=HUB_IGNORE))
    raise FileNotFoundError(f"{path_or_repo!r} is neither a local path nor a Hugging Face repo id")


def _in_hf_cache(path: Path) -> bool:
    """True for a snapshot directory inside the Hugging Face cache (not a place to write files into)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    try:
        return Path(path).resolve().is_relative_to(Path(HF_HUB_CACHE).resolve())
    except OSError:
        return False


def load_denoiser(path, config: Optional[dict] = None, weights: str = "ema") -> tuple:
    """Load (denoiser, config) from exported weights (a directory with denoiser.safetensors and
    config.json, or a Hugging Face repo id holding them) or a training checkpoint `model-<step>.pt`
    (weights="ema" or "online"). `config` overrides the stored config; LoRA adapters are created
    when the weights have them."""
    path = resolve_path(path)
    cfg = dict(DEFAULT_CONFIG)
    if path.is_dir():
        from safetensors.torch import load_file
        cfg.update(json.loads((path / "config.json").read_text()))
        state = load_file(str(path / "denoiser.safetensors"))
    else:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(data.get("config"), dict):
            cfg.update({k: v for k, v in data["config"].items() if k in DEFAULT_CONFIG})
        state = _extract(data, weights)
        del data
    cfg.update(config or {})
    denoiser = build_denoiser(cfg)
    lora_a = [v for k, v in state.items() if k.endswith("lora_A.weight")]
    if lora_a:
        cfg["lora_r"] = lora_a[0].shape[0]
        inject_lora(denoiser, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    denoiser.load_state_dict(state, strict=True)
    return denoiser.eval().requires_grad_(False), cfg


class Modaliff:
    def __init__(self, diffusion, image: ImageCodec, text: TextCodec, audio: AudioCodec, device):
        self.diffusion = diffusion.to(device).eval()
        self.codecs = {IMAGE: image, TEXT: text, AUDIO: audio}
        self.device = torch.device(device)
        self.weights_dir = None  # set by from_pretrained when the weights are a directory

    @classmethod
    def from_pretrained(cls, weights=DEFAULT_REPO, text_autoencoder=None, config: Optional[dict] = None,
                        device="cuda", checkpoint_weights: str = "ema"):
        """`weights`: a Hugging Face repo id (default: the released model), an exported weights
        directory, or a training checkpoint. `text_autoencoder`: a directory, a subdirectory of the
        weights directory, or None for `<weights dir>/text_autoencoder`."""
        root = resolve_path(weights)
        denoiser, cfg = load_denoiser(root, config, checkpoint_weights)
        base = root if root.is_dir() else None
        # a local weights directory also holds the AudioLDM checkpoint (audioldm/); a Hub snapshot does not
        local_dir = base if base is not None and not _in_hf_cache(base) else None
        if text_autoencoder is None:
            if base is None or not (base / TEXT_AE_SUBDIR).is_dir():
                raise ValueError("pass text_autoencoder= (no text_autoencoder/ next to the weights)")
            text_autoencoder = TEXT_AE_SUBDIR
        ta = resolve_path(text_autoencoder, base=base)
        pipe = cls(build_diffusion(denoiser, cfg), ImageCodec(device), TextCodec(ta, device),
                   AudioCodec(device, weights_dir=local_dir), device)
        pipe.weights_dir = base
        return pipe

    # ── latents ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def encode(self, modality: int, inputs) -> torch.Tensor:
        """Raw inputs -> scaled latent tokens [B, L, C] (image: PIL list, text: str list,
        audio: 16 kHz waveform [B, T])."""
        z = as_tokens(self.codecs[modality].encode(inputs)).to(self.device, torch.float32)
        return scale(z, modality)

    @torch.no_grad()
    def decode(self, modality: int, latent: torch.Tensor):
        return self.codecs[modality].decode(unscale(latent, modality))

    # ── generation ───────────────────────────────────────────────────────────
    @torch.no_grad()
    def generate(self, target: str, *, image=None, text=None, audio=None, mode: str = "auto",
                 cond_scale: float = 6.0, weights: Optional[Dict[str, float]] = None, steps: int = 50,
                 decode: bool = True, text_style: Optional[str] = None):
        """Generate `target` ("image" | "text" | "audio") from the given conditions.

        mode="single"    one condition, classifier-free guidance with `cond_scale`
        mode="composed"  several conditions, training-free score composition (Eq. 11) with
                         per-condition weights `weights` (default 2.0 each)
        mode="joint"     several conditions in one forward pass (requires a model finetuned with
                         train_composable.py), guidance `cond_scale`
        mode="auto"      "single" for one condition, else "joint" if the model has LoRA
                         adapters and "composed" otherwise
        Returns PIL images, captions, or a waveform array [B, 1, T] at 16 kHz (decode=True),
        else the target latent.
        For a text decoder trained with a caption-style indicator, captions generated from a condition set that
        contains audio use the audio style and all others the neutral style; `text_style` overrides this.
        """
        tgt = MODALITIES[target]
        given = {m: x for m, x in ((IMAGE, image), (TEXT, text), (AUDIO, audio)) if x is not None}
        if not given:
            raise ValueError("provide at least one condition")
        if image is not None and not isinstance(image, (list, tuple)):
            given[IMAGE] = [image]
        if text is not None and isinstance(text, str):
            given[TEXT] = [text]
        if audio is not None and audio.ndim == 1:
            given[AUDIO] = audio.unsqueeze(0)
        conds = {m: self.encode(m, x) for m, x in given.items()}
        B = next(iter(conds.values())).shape[0]
        shape = (B, *LATENT_SHAPE[tgt])
        has_lora = any(hasattr(m, "lora_A") for m in self.diffusion.model.modules())
        if mode == "auto":
            mode = "single" if len(conds) == 1 else ("joint" if has_lora else "composed")

        if mode == "single":
            (ctx_mod, ctx), = conds.items()
            set_lora_enabled(self.diffusion.model, False)            # one-to-one = frozen base
            z = self.diffusion.sample(ctx, ctx_mod, tgt, shape, cond_scale=cond_scale, steps=steps)
        elif mode == "composed":
            set_lora_enabled(self.diffusion.model, False)
            w = {MODALITIES[k]: v for k, v in (weights or {}).items()}
            z = self.diffusion.sample_composed([(c, m, w.get(m, 2.0)) for m, c in conds.items()], tgt, shape,
                                               steps=steps)
        elif mode == "joint":
            if not has_lora:
                raise ValueError("mode='joint' needs a finetuned (LoRA) checkpoint")
            set_lora_enabled(self.diffusion.model, True)
            primary = JOINT_PRIMARY.get((tgt, frozenset(conds)), next(iter(conds)))
            extras = [(c, m) for m, c in conds.items() if m != primary]
            z = self.diffusion.sample_joint((conds[primary], primary), extras, tgt, shape,
                                            cond_scale=cond_scale, steps=steps)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if decode and tgt == TEXT:
            names = {IMAGE: "image", TEXT: "text", AUDIO: "audio"}
            codec = self.codecs[TEXT]
            style = text_style or style_for_conditions([names[m] for m in conds], codec.style_prompts)
            return codec.decode(unscale(z, TEXT), style=style)
        return self.decode(tgt, z) if decode else z


def load_audio(path, sample_rate: int = AUDIO_SAMPLE_RATE) -> torch.Tensor:
    """Mono waveform [T] at 16 kHz."""
    import soundfile as sf   # torchaudio.load needs the separate torchcodec package since torchaudio 2.9
    import torchaudio
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)    # [T, channels]
    wav = torch.from_numpy(data.T.copy())
    wav = wav.mean(0) if wav.shape[0] > 1 else wav[0]
    return torchaudio.functional.resample(wav, sr, sample_rate) if sr != sample_rate else wav
