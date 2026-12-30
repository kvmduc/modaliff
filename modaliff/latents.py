"""Latent shapes and the per-modality scale applied before diffusion."""
import torch

from .model import AUDIO, IMAGE, TEXT

MODALITIES = {"image": IMAGE, "text": TEXT, "audio": AUDIO}
LATENT_SHAPE = {IMAGE: (1, 768), TEXT: (32, 256), AUDIO: (1, 512)}
# latents are multiplied by this factor before entering the diffusion process
SCALE = {IMAGE: 1.0, TEXT: 1.0, AUDIO: 0.9228}


def as_tokens(x: torch.Tensor) -> torch.Tensor:
    """[B, C] -> [B, 1, C]; token-shaped latents pass through."""
    return x.unsqueeze(1) if x.ndim == 2 else x


def scale(x: torch.Tensor, modality: int) -> torch.Tensor:
    return x * SCALE[modality] if SCALE[modality] != 1.0 else x


def unscale(x: torch.Tensor, modality: int) -> torch.Tensor:
    return x / SCALE[modality] if SCALE[modality] != 1.0 else x
