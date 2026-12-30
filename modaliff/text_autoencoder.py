"""Text autoencoder (paper Appendix A.2, "High-fidelity Text Autoencoder").

    caption -> Qwen3-Embedding-0.6B (frozen) -> input projection -> Perceiver resampler -> Z [32, 256]
    Z -> projector -> prefix embeddings -> Qwen3-1.7B decoder (+ LoRA) -> caption

Only the resampler, projections and decoder LoRA are trained (train_text_autoencoder.py);
`modaliff.codecs.TextCodec` loads a trained checkpoint for encoding and decoding.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

class PerceiverResamplerLayer(nn.Module):
    """Single layer: cross-attn(queries, encoder_out) -> self-attn(queries) -> FFN."""

    def __init__(self, dim: int, num_heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        # Cross-attention (queries attend to encoder outputs)
        self.cross_attn_q_norm = nn.LayerNorm(dim)
        self.cross_attn_kv_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )

        # Self-attention among queries
        self.self_attn_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )

        # Feed-forward
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,       # [B, M, dim]
        kv: torch.Tensor,            # [B, L, dim]
        kv_mask: Optional[torch.Tensor] = None,  # [B, L] bool, True = keep
    ) -> torch.Tensor:
        # --- Cross-attention (pre-norm) ---
        q_normed = self.cross_attn_q_norm(queries)
        kv_normed = self.cross_attn_kv_norm(kv)
        # nn.MHA key_padding_mask: True = IGNORE
        key_padding_mask = ~kv_mask.bool() if kv_mask is not None else None
        attn_out, _ = self.cross_attn(
            q_normed, kv_normed, kv_normed,
            key_padding_mask=key_padding_mask,
        )
        queries = queries + attn_out

        # --- Self-attention (pre-norm) ---
        q_normed = self.self_attn_norm(queries)
        attn_out, _ = self.self_attn(q_normed, q_normed, q_normed)
        queries = queries + attn_out

        # --- FFN (pre-norm) ---
        queries = queries + self.ff(self.ff_norm(queries))

        return queries


class PerceiverResampler(nn.Module):
    """
    Perceiver Resampler: compresses variable-length encoder outputs
    into a fixed set of M latent vectors via learned queries + cross-attention.

    Args:
        dim:         Latent dimension (typically = d_enc).
        num_queries: Number of output prefix tokens M.
        num_layers:  Number of Perceiver layers (2 is a good default).
        num_heads:   Number of attention heads.
        ff_mult:     FFN hidden dim multiplier.
        dropout:     Dropout rate.
    """

    def __init__(
        self,
        dim: int,
        num_queries: int = 64,
        num_layers: int = 2,
        num_heads: int = 8,
        ff_mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.dim = dim

        # Learnable queries (small init for stability)
        self.latent_queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)

        self.layers = nn.ModuleList([
            PerceiverResamplerLayer(dim, num_heads, ff_mult, dropout)
            for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(dim)

    def forward(
        self,
        encoder_hidden: torch.Tensor,                # [B, L, d_enc]
        encoder_mask: Optional[torch.Tensor] = None,  # [B, L]
    ) -> torch.Tensor:
        B = encoder_hidden.shape[0]
        queries = self.latent_queries.unsqueeze(0).expand(B, -1, -1)  # [B, M, dim]

        for layer in self.layers:
            queries = layer(queries, encoder_hidden, encoder_mask)

        return self.output_norm(queries)  # [B, M, dim]


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------

class Projector(nn.Module):
    """
    Projects resampler output from d_latent to d_dec.

    Args:
        d_in:     Input dimension (d_latent, typically = d_enc).
        d_out:    Output dimension (d_dec).
        use_mlp:  If True, uses a 2-layer MLP; otherwise a single Linear.
    """

    def __init__(self, d_in: int, d_out: int, use_mlp: bool = True):
        super().__init__()
        if use_mlp:
            self.proj = nn.Sequential(
                nn.Linear(d_in, d_out),
                nn.GELU(),
                nn.LayerNorm(d_out),
                nn.Linear(d_out, d_out),
            )
        else:
            self.proj = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# Training-time autoencoder (train_text_autoencoder.py)
# ---------------------------------------------------------------------------

# Text indicator placed between the latent prefix and the caption ("style" of the caption).
DEFAULT_STYLE_PROMPTS = {"neutral": "Caption:", "audio": "Audio caption:"}

DEFAULT_CONFIG = dict(
    encoder_model="Qwen/Qwen3-Embedding-0.6B", decoder_model="Qwen/Qwen3-1.7B",
    num_prefix_tokens=32, latent_dim=256, resampler_layers=4, resampler_heads=8, resampler_ff_mult=4,
    projector="mlp", lora_r=16, lora_alpha=32, lora_dropout=0.05,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    style_prompts=None,   # None: no indicator (original design); dict: name -> prompt text
    style_mode="none",    # none | const (always "neutral") | by-source (LAION neutral, AudioCaps audio)
)


def cosine_alphas_cumprod(timesteps: int = 1000, s: float = 0.008) -> torch.Tensor:
    """Improved-DDPM cosine schedule; index t-1 gives alpha_bar_t."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    return (f / f[0])[1:].float()


def style_for_conditions(conditions: Sequence[str], style_prompts) -> Optional[str]:
    """Inference rule: captions generated from a condition set that contains audio use the audio style
    (when the decoder has one); everything else uses the neutral style."""
    if not style_prompts:
        return None
    if "audio" in conditions and "audio" in style_prompts:
        return "audio"
    return "neutral" if "neutral" in style_prompts else next(iter(style_prompts))


class TextAutoencoder(nn.Module):
    """caption -> frozen encoder -> input_proj -> resampler -> z [B, M, d] (+ noise while training)
       -> projector -> prefix; decoder([prefix, indicator, caption]) -> next-token loss on the caption.

    Matches finetune_qwen3/model.py PrefixReconstructionModel when no indicator is used."""

    def __init__(self, encoder, input_proj, resampler, projector, decoder,
                 noise_std: float = 0.0, noise_T: int = 0):
        super().__init__()
        self.encoder, self.input_proj, self.resampler = encoder, input_proj, resampler
        self.projector, self.decoder = projector, decoder
        self.noise_std, self.noise_T = noise_std, noise_T
        self.register_buffer("alphas_cumprod", cosine_alphas_cumprod(1000), persistent=False)
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, input_ids, attention_mask) -> torch.Tensor:
        with torch.no_grad():
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.input_proj is not None:
            hidden = self.input_proj(hidden)
        return self.resampler(hidden, attention_mask)

    def add_noise(self, z: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return z
        if self.noise_T > 0:   # one t ~ U[1, T] per batch, cosine schedule (original "T250" runs)
            t = torch.randint(1, self.noise_T + 1, (1,)).item()
            a = self.alphas_cumprod[t - 1]
            return a.sqrt() * z + (1.0 - a).sqrt() * torch.randn_like(z)
        if self.noise_std > 0:
            return z + torch.randn_like(z) * self.noise_std
        return z

    def forward(self, encoder_input_ids, encoder_attention_mask, decoder_input_ids, decoder_attention_mask,
                decoder_loss_mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
        prefix = self.projector(self.add_noise(self.encode(encoder_input_ids, encoder_attention_mask)))
        B, M = prefix.shape[:2]
        embeds = torch.cat([prefix, self.decoder.get_input_embeddings()(decoder_input_ids)], dim=1)
        mask = torch.cat([torch.ones(B, M, device=prefix.device, dtype=decoder_attention_mask.dtype),
                          decoder_attention_mask], dim=1)
        loss_mask = decoder_attention_mask if decoder_loss_mask is None else decoder_loss_mask
        labels = torch.cat([torch.full((B, M), -100, device=prefix.device, dtype=decoder_input_ids.dtype),
                            decoder_input_ids.masked_fill(loss_mask == 0, -100)], dim=1)
        out = self.decoder(inputs_embeds=embeds, attention_mask=mask, labels=labels)
        return out.loss, out.logits


class TextAECollator:
    """List of (caption, style) -> padded encoder / decoder batches (padded to the longest item).

    encoder input: caption + encoder eos (the Qwen3-Embedding tokenizer appends <|endoftext|> itself)
    decoder input: indicator tokens + (" " if an indicator is used) + caption + decoder eos;
                   the loss mask covers only the caption tokens and eos."""

    def __init__(self, enc_tokenizer, dec_tokenizer, style_prompts: Optional[Dict[str, str]] = None,
                 max_encoder_len: int = 256, max_decoder_len: int = 256):
        self.enc_tok, self.dec_tok = enc_tokenizer, dec_tokenizer
        self.max_encoder_len, self.max_decoder_len = max_encoder_len, max_decoder_len
        self.style_ids = {k: dec_tokenizer(v, add_special_tokens=False).input_ids
                          for k, v in (style_prompts or {}).items()}

    def decoder_ids(self, caption: str, style: Optional[str]) -> Tuple[List[int], int]:
        ind = self.style_ids.get(style, []) if self.style_ids else []
        text = (" " if ind else "") + caption + self.dec_tok.eos_token
        cap = self.dec_tok(text, max_length=self.max_decoder_len - len(ind), truncation=True).input_ids
        return ind + cap, len(ind)

    def __call__(self, items: Sequence[Tuple[str, Optional[str]]]) -> Dict[str, torch.Tensor]:
        caps = [c for c, _ in items]
        enc = self.enc_tok([c + self.enc_tok.eos_token for c in caps], max_length=self.max_encoder_len,
                           truncation=True, padding="longest", return_tensors="pt")
        dec = [self.decoder_ids(c, s) for c, s in items]
        T = max(len(ids) for ids, _ in dec)
        pad = self.dec_tok.pad_token_id
        ids = torch.full((len(dec), T), pad, dtype=torch.long)
        attn = torch.zeros(len(dec), T, dtype=torch.long)
        loss = torch.zeros(len(dec), T, dtype=torch.long)
        for i, (x, n_ind) in enumerate(dec):
            ids[i, :len(x)] = torch.tensor(x)
            attn[i, :len(x)] = 1
            loss[i, n_ind:len(x)] = 1
        return {"encoder_input_ids": enc["input_ids"], "encoder_attention_mask": enc["attention_mask"],
                "decoder_input_ids": ids, "decoder_attention_mask": attn, "decoder_loss_mask": loss}
