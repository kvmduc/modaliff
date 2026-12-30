"""LoRA adapters for multi-condition finetuning.

The base denoiser stays frozen; rank-r adapters are added to the attention projections
(`qkv`, `proj`) of every block. One-to-one generation runs with the adapters disabled, so the
finetuned model reproduces the base model exactly on those routes.
"""
import math
from contextlib import contextmanager

import torch.nn as nn


class LoRALinear(nn.Module):
    """Frozen base linear layer plus a trainable low-rank update B @ A (B zero-initialised)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = alpha / r
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + self.lora_B(self.lora_A(x)) * self.scaling
        return out


def inject_lora(denoiser: nn.Module, r: int = 16, alpha: int = 32, targets=("qkv", "proj")) -> int:
    """Wrap each block's target linear layers in place; returns the number of wrapped layers."""
    n = 0
    for block in denoiser.blocks:
        for name in targets:
            module = getattr(block, name)
            if isinstance(module, nn.Linear):
                setattr(block, name, LoRALinear(module, r=r, alpha=alpha))
                n += 1
    return n


def freeze_all_but_lora(module: nn.Module) -> int:
    """Only LoRA parameters stay trainable; returns their count."""
    n = 0
    for name, p in module.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        p.requires_grad_(is_lora)
        n += p.numel() if is_lora else 0
    return n


def set_lora_enabled(module: nn.Module, flag: bool) -> None:
    for m in module.modules():
        if isinstance(m, LoRALinear):
            m.enabled = flag


@contextmanager
def lora_disabled(module: nn.Module):
    """Temporarily run the frozen base (no-op when the module has no adapters)."""
    mods = [m for m in module.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield
    finally:
        for m, p in zip(mods, prev):
            m.enabled = p
