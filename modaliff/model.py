"""Modaliff denoiser: one transformer over a single token sequence of conditions and targets.

Every condition keeps its native tokens (image 1x768, text 32x256, audio 1x512). Each segment
is projected to the hidden size, the noisy target segment is appended, and a shared stack of
blocks processes the whole sequence (paper Sec. 3.1, Eq. 7-9):

  * attribute tuple (r, i, t): role (condition / target), modality and per-token timestep
    (0 for clean conditions). Role and modality embeddings are added to the token content and,
    together with the timestep embedding, form the per-token AdaLN conditioning vector
    ("token-wise AdaLN").
  * role-based positional embedding: condition queries use local positions inside their own
    segment; target queries see every condition at one shared position (an unordered set) and
    order their own tokens from 1. Implemented with two RoPE tables (one per query role).
  * attention mask: a condition attends only to tokens of its own modality; a target attends to
    all conditions and to targets of its own modality.

Ablations from the paper are exposed as constructor flags:
  role_based_pe=False   -> "local indexing" (every segment restarts at position 0), Fig. 4
  use_attr_emb=False    -> "w/o attributes" (AdaLN sees only the timestep), Tab. 8
  seq_level_adaln=True  -> "Seq.-level AdaLN" (mean-pooled conditioning vector), Tab. 8
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE, TEXT, AUDIO = 0, 1, 2                      # modality ids
MODALITY_KEYS = {IMAGE: "image", TEXT: "text", AUDIO: "speech"}
CONDITION, TARGET = 0, 1                          # role ids


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = x_f.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x_f / rms * self.weight).to(x.dtype)


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of (possibly per-token) timesteps: [...] -> [..., dim]."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.unsqueeze(-1).float() * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[..., :1])], dim=-1)
    return emb


# ─── Rotary position embedding ───────────────────────────────────────────────

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: [B, heads, seq, head_dim]; cos, sin: [seq, head_dim]. V is never rotated."""
    cos, sin = cos[None, None], sin[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def rope_table(positions: torch.Tensor, head_dim: int, base: float = 10000.0):
    """1-D RoPE (cos, sin), each [seq, head_dim], for float positions [seq]."""
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(half, dtype=torch.float32) / half))
    angles = positions[:, None] * freqs[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def segment_positions(lengths: Sequence[int], roles: Sequence[int], view: str) -> torch.Tensor:
    """Token positions of the concatenated sequence for one query view.

    view="local":  every segment is indexed 0..L-1 (conditions keep their internal order).
    view="target": conditions collapse to position 0 (a bag of tokens); target segments are
                   indexed 1..L, just past the bag.
    """
    parts = []
    for L, role in zip(lengths, roles):
        if view == "local":
            parts.append(torch.arange(L, dtype=torch.float32))
        elif role == CONDITION:
            parts.append(torch.zeros(L, dtype=torch.float32))
        else:
            parts.append(torch.arange(L, dtype=torch.float32) + 1)
    return torch.cat(parts)


def attention_mask(roles: torch.Tensor, modalities: torch.Tensor) -> torch.Tensor:
    """Additive [seq, seq] mask (0 = allow, -inf = block).

    A condition attends to condition tokens of its own modality; a target attends to every
    condition and to target tokens of its own modality.
    """
    is_cond_k = roles[None, :] == CONDITION
    is_tgt_q = roles[:, None] == TARGET
    same_mod = modalities[:, None] == modalities[None, :]
    cond_visible = is_cond_k & (is_tgt_q | same_mod)
    same_target = is_tgt_q & (roles[None, :] == TARGET) & same_mod
    mask = torch.zeros(len(roles), len(roles), dtype=torch.float32)
    mask[~(cond_visible | same_target)] = float("-inf")
    return mask


# ─── Blocks ──────────────────────────────────────────────────────────────────

class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size: int, ffn_hidden_size: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size * 2)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size)

    def forward(self, x):
        x_proj, x_gate = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(x_proj * F.silu(x_gate))


class ModaliffBlock(nn.Module):
    """Transformer block with per-token adaLN-Zero modulation, QK RMSNorm, RoPE and SwiGLU."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.ffn = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        # shift/scale/gate for attention and FFN, from the per-token conditioning vector
        self.adaLN_proj = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x, c, rope_local, rope_target, is_target, mask):
        """
        x, c        [B, N, d]   tokens and per-token conditioning
        rope_local  (cos, sin)  positions read by condition queries
        rope_target (cos, sin)  positions read by target queries, or None (single table)
        is_target   [N] bool
        mask        [N, N] additive attention mask
        """
        B, N, C = x.shape
        sh_a, sc_a, g_a, sh_f, sc_f, g_f = self.adaLN_proj(c).chunk(6, dim=-1)

        h = self.norm1(x) * (1 + sc_a) + sh_a
        q, k, v = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        attn_mask = mask[None, None]

        q_c, k_c = apply_rope(q, k, *rope_local)
        out = F.scaled_dot_product_attention(q_c, k_c, v, attn_mask=attn_mask)
        if rope_target is not None:
            # every key is rotated by the query's view, so target rows need their own pass
            q_t, k_t = apply_rope(q, k, *rope_target)
            out_t = F.scaled_dot_product_attention(q_t, k_t, v, attn_mask=attn_mask)
            out = torch.where(is_target.view(1, 1, -1, 1), out_t, out)
        x = x + g_a * self.proj(out.transpose(1, 2).reshape(B, N, C))

        h = self.norm2(x) * (1 + sc_f) + sh_f
        return x + g_f * self.ffn(h)


class PerTokenTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = self.mlp(timestep_embedding(t.reshape(-1), self.freq_dim))
        return emb.reshape(*t.shape, -1)


# ─── Denoiser ────────────────────────────────────────────────────────────────

class ModaliffDiT(nn.Module):
    def __init__(
        self,
        image_in_channels: int = 768,
        text_in_channels: int = 256,
        speech_in_channels: int = 512,
        hidden_size: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        cond_drop_prob: float = 0.1,
        rope_base: float = 10000.0,
        role_based_pe: bool = True,
        use_attr_emb: bool = True,
        seq_level_adaln: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.cond_drop_prob = cond_drop_prob
        self.rope_base = rope_base
        self.role_based_pe = role_based_pe
        self.use_attr_emb = use_attr_emb
        self.seq_level_adaln = seq_level_adaln

        dims = {"image": image_in_channels, "text": text_in_channels, "speech": speech_in_channels}
        self.proj_in = nn.ModuleDict({k: nn.Linear(c, hidden_size) for k, c in dims.items()})
        self.proj_out = nn.ModuleDict({k: nn.Linear(hidden_size, c) for k, c in dims.items()})
        self.t_embedder = PerTokenTimestepEmbedder(hidden_size)
        self.role_emb = nn.Embedding(2, hidden_size)
        self.modality_emb = nn.Embedding(3, hidden_size)
        self.blocks = nn.ModuleList([ModaliffBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.ModuleDict({k: RMSNorm(hidden_size) for k in dims})
        # learned null token per modality, used for classifier-free guidance
        self.null_cond = nn.ParameterDict({k: nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02) for k in dims})
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:                       # adaLN-Zero: blocks start as identity
            nn.init.constant_(block.adaLN_proj[-1].weight, 0)
            nn.init.constant_(block.adaLN_proj[-1].bias, 0)
        for head in self.proj_out.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _modality(class_id) -> int:
        if isinstance(class_id, torch.Tensor):
            class_id = int(class_id.reshape(-1)[0].item())
        return int(class_id)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        context: torch.Tensor,
        target_class,
        context_class,
        cond_drop_prob: Optional[float] = None,
        extra_conds: Optional[List[Tuple[torch.Tensor, int]]] = None,
    ) -> torch.Tensor:
        """Predict the target segment.

        x             [B, L_t, C_t]  noisy target latent
        time          [B]            diffusion step of the target
        context       [B, L_c, C_c]  first condition
        target_class / context_class  modality id (0 image, 1 text, 2 audio), int or [B] tensor
        extra_conds   further conditions [(tokens, modality id), ...] (multi-condition input)
        cond_drop_prob  probability of replacing each condition by its null token
                        (training: model default; 0 / 1 for conditional / unconditional passes)
        """
        device = x.device
        B = x.shape[0]
        drop = self.cond_drop_prob if cond_drop_prob is None else cond_drop_prob

        # 1. project segments; conditions are dropped to the null token per sample
        segs = []                                           # (tokens [B, L, d], modality id, role)
        for tokens, mod in [(context, context_class)] + list(extra_conds or []):
            mod = self._modality(mod)
            key = MODALITY_KEYS[mod]
            h = self.proj_in[key](tokens.to(device))
            keep = torch.rand(B, device=device) >= drop
            h = torch.where(keep[:, None, None], h, self.null_cond[key].expand(B, h.shape[1], -1))
            segs.append((h, mod, CONDITION))
        tgt_mod = self._modality(target_class)
        segs.append((self.proj_in[MODALITY_KEYS[tgt_mod]](x), tgt_mod, TARGET))

        lengths = [h.shape[1] for h, _, _ in segs]
        roles = torch.cat([torch.full((L,), r, dtype=torch.long) for L, (_, _, r) in zip(lengths, segs)])
        mods = torch.cat([torch.full((L,), m, dtype=torch.long) for L, (_, m, _) in zip(lengths, segs)])
        roles_d, mods_d = roles.to(device), mods.to(device)

        # 2. per-token timestep (0 for conditions) and attribute embeddings
        t_tok = torch.cat([torch.zeros(B, L, device=device) if r == CONDITION
                           else time.float().to(device).unsqueeze(1).expand(B, L)
                           for L, (_, _, r) in zip(lengths, segs)], dim=1)
        x_seq = torch.cat([h for h, _, _ in segs], dim=1)
        c = self.t_embedder(t_tok)
        if self.use_attr_emb:
            r_emb, m_emb = self.role_emb(roles_d), self.modality_emb(mods_d)
            c = c + r_emb.unsqueeze(0).expand_as(c) + m_emb.unsqueeze(0).expand_as(c)
            x_seq = x_seq + r_emb + m_emb
        if self.seq_level_adaln:
            c = c.mean(dim=1, keepdim=True)

        # 3. positions, mask
        head_dim = self.hidden_size // self.num_heads
        seg_roles = [r for _, _, r in segs]
        rope_local = tuple(t.to(device) for t in rope_table(segment_positions(lengths, seg_roles, "local"),
                                                             head_dim, self.rope_base))
        rope_target = None
        if self.role_based_pe:
            rope_target = tuple(t.to(device) for t in rope_table(segment_positions(lengths, seg_roles, "target"),
                                                                  head_dim, self.rope_base))
        mask = attention_mask(roles, mods).to(device)
        is_target = roles_d == TARGET

        for block in self.blocks:
            x_seq = block(x_seq, c, rope_local, rope_target, is_target, mask)

        key = MODALITY_KEYS[tgt_mod]
        return self.proj_out[key](self.final_norm[key](x_seq[:, -lengths[-1]:]))

    def forward_with_cond_scale(self, *args, cond_scale: float = 1.0, **kwargs):
        """Returns (guided, unconditional, conditional) outputs for classifier-free guidance."""
        kwargs.pop("cond_drop_prob", None)
        cond = self.forward(*args, cond_drop_prob=0.0, **kwargs)
        if cond_scale == 1:
            return cond, 0, cond
        null = self.forward(*args, cond_drop_prob=1.0, **kwargs)
        return null + (cond - null) * cond_scale, null, cond
