"""The three archetypes, assembled from the hand-written blocks in ``blocks.py``."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn

from api.blocks import DecoderBlock, EncoderBlock, TokenEmbedding
from shared.data import N_CLASSES, VOCAB_SIZE

DEFAULT_CONFIG = {"d_model": 32, "n_heads": 2, "n_layers": 2, "d_ff": 64}


class EncoderClassifier(nn.Module):
    """ENCODER archetype: read the whole sequence at once, then classify it."""

    def __init__(self, vocab_size=VOCAB_SIZE, n_classes=N_CLASSES, d_model=32,
                 n_heads=2, n_layers=2, d_ff=64):
        super().__init__()
        self.embed = TokenEmbedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, use_pe: bool = True
                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """x [B,T] -> (logits [B,C], per-layer attn list of [B,H,T,T])."""
        h = self.embed(x, use_pe)                       # [B,T,D]
        attns = []
        for layer in self.layers:
            h, a = layer(h)
            attns.append(a)
        pooled = self.norm(h).mean(dim=1)               # mean-pool over T -> [B,D]
        return self.head(pooled), attns


class DecoderLM(nn.Module):
    """DECODER archetype: causal language model; predicts token t from tokens < t."""

    def __init__(self, vocab_size=VOCAB_SIZE, d_model=32, n_heads=2, n_layers=2, d_ff=64):
        super().__init__()
        self.embed = TokenEmbedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, cross=False) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """x [B,T] -> (logits [B,T,V], per-layer causal attn list of [B,H,T,T])."""
        h = self.embed(x)
        attns = []
        for layer in self.layers:
            h, a, _ = layer(h)
            attns.append(a)
        return self.head(self.norm(h)), attns


class EncoderDecoder(nn.Module):
    """ENCODER-DECODER archetype: encode the source, decode the target via cross-attention."""

    def __init__(self, vocab_size=VOCAB_SIZE, d_model=32, n_heads=2, n_layers=2, d_ff=64):
        super().__init__()
        self.src_embed = TokenEmbedding(vocab_size, d_model)
        self.tgt_embed = TokenEmbedding(vocab_size, d_model)
        self.enc_layers = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_layers = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, cross=True) for _ in range(n_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, List[torch.Tensor]]]:
        """src [B,S], tgt_in [B,T] -> (logits [B,T,V], {"enc","dec_self","cross"} attn lists)."""
        h = self.src_embed(src)                          # [B,S,D]
        enc = []
        for layer in self.enc_layers:
            h, a = layer(h)
            enc.append(a)
        memory = self.enc_norm(h)                        # [B,S,D]
        d = self.tgt_embed(tgt_in)                       # [B,T,D]
        dec_self, cross = [], []
        for layer in self.dec_layers:
            d, sa, ca = layer(d, memory)
            dec_self.append(sa)
            cross.append(ca)                             # [B,H,T,S]
        return self.head(self.dec_norm(d)), {"enc": enc, "dec_self": dec_self, "cross": cross}


MODEL_NAMES = ("encoder", "decoder", "encdec")


def build_model(name: str, config: dict | None = None) -> nn.Module:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if name == "encoder":
        return EncoderClassifier(**cfg)
    if name == "decoder":
        return DecoderLM(**cfg)
    if name == "encdec":
        return EncoderDecoder(**cfg)
    raise ValueError(f"unknown model {name!r}")
