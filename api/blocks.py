"""Hand-written Transformer building blocks (no nn.TransformerEncoderLayer).

Notation used in every shape comment:
    B = batch, T = sequence length (Tq / Tk for query / key side),
    D = d_model, H = n_heads, Dh = D // H = per-head width, F = d_ff.

All blocks are *pre-norm* (LayerNorm before each sub-layer, residual around it),
which is exactly what ``nn.TransformerEncoderLayer(norm_first=True)`` computes --
``api/parity.py`` copies weights between the two so tests can prove it.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

MAX_LEN = 64


# ---------------------------------------------------------------------------
# Embedding + positional encoding
# ---------------------------------------------------------------------------
def sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    """Sinusoidal positional encoding. Returns [max_len, D].

    PE[pos, 2i]   = sin(pos / 10000^(2i/D))
    PE[pos, 2i+1] = cos(pos / 10000^(2i/D))
    """
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)             # [L, 1]
    freq = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )                                                                          # [D/2]
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class TokenEmbedding(nn.Module):
    """Token embedding + (optionally) sinusoidal positional encoding."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int = MAX_LEN):
        super().__init__()
        self.d_model = d_model
        self.tok = nn.Embedding(vocab_size, d_model)
        # persistent=False: the table is a formula, not a learned weight.
        self.register_buffer("pe", sinusoidal_table(max_len, d_model), persistent=False)

    def forward(self, x: torch.Tensor, use_pe: bool = True) -> torch.Tensor:
        """x: [B, T] int ids -> [B, T, D]."""
        h = self.tok(x)                                                       # [B, T, D]
        if use_pe:
            h = h + self.pe[: x.shape[1]].unsqueeze(0)                        # broadcast over B
        return h


# ---------------------------------------------------------------------------
# Multi-head attention
# ---------------------------------------------------------------------------
def causal_mask(t: int, device=None) -> torch.Tensor:
    """[T, T] bool, True = may attend (position i sees positions <= i)."""
    return torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention run in H parallel heads, then re-mixed.

        head_h = softmax(Q_h K_h^T / sqrt(Dh)) V_h
        out    = Concat(head_1 .. head_H) W_O
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """[B, T, D] -> [B, H, T, Dh]."""
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        x_q: torch.Tensor,                     # [B, Tq, D]  where queries come from
        x_kv: torch.Tensor,                    # [B, Tk, D]  where keys/values come from
        mask: Optional[torch.Tensor] = None,   # [Tq, Tk] bool, True = allowed
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, tq, d = x_q.shape
        q = self._split(self.q_proj(x_q))      # [B, H, Tq, Dh]
        k = self._split(self.k_proj(x_kv))     # [B, H, Tk, Dh]
        v = self._split(self.v_proj(x_kv))     # [B, H, Tk, Dh]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)   # [B, H, Tq, Tk]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)                         # rows sum to 1
        ctx = attn @ v                                               # [B, H, Tq, Dh]
        ctx = ctx.transpose(1, 2).reshape(b, tq, d)                  # [B, Tq, D] (concat heads)
        return self.out_proj(ctx), attn


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    """Pre-norm encoder block: bidirectional self-attention + feed-forward."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T, D] -> (y [B, T, D], attn [B, H, T, T])."""
        n = self.norm1(x)
        a, attn = self.attn(n, n)                                    # no mask: sees everything
        x = x + a
        x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))   # [B,T,D]->[B,T,F]->[B,T,D]
        return x, attn


class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, optional cross-attention, FFN.

    With ``cross=False`` this is a GPT-style decoder-only block. With
    ``cross=True`` it also attends to an encoder ``memory`` (encoder-decoder).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, cross: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn: Optional[MultiHeadAttention] = None
        if cross:
            self.norm_x = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(
        self, x: torch.Tensor, memory: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """x: [B, T, D]; memory: [B, S, D] or None.

        Returns (y [B,T,D], self_attn [B,H,T,T], cross_attn [B,H,T,S] | None).
        """
        n = self.norm1(x)
        a, self_attn = self.self_attn(n, n, causal_mask(x.shape[1], x.device))
        x = x + a
        cross_attn = None
        if self.cross_attn is not None:
            if memory is None:
                raise ValueError("cross-attention block needs encoder memory")
            c, cross_attn = self.cross_attn(self.norm_x(x), memory)  # queries=decoder, keys=encoder
            x = x + c
        x = x + self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x, self_attn, cross_attn


def stack_attn(attns: List[torch.Tensor]) -> torch.Tensor:
    """List of L tensors [B,H,Tq,Tk] -> [B, L, H, Tq, Tk]."""
    return torch.stack(attns, dim=1)
