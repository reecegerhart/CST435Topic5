"""Weight-copying helpers that let tests/benchmarks compare the hand-written
encoder block against ``torch.nn.TransformerEncoderLayer`` under MATCHED
initialization (identical numbers in every weight)."""
from __future__ import annotations

import copy
from typing import List

import torch
from torch import nn

from api.blocks import EncoderBlock
from api.models import EncoderClassifier


def make_torch_layer(d_model: int, n_heads: int, d_ff: int) -> nn.TransformerEncoderLayer:
    """The reference layer configured to compute the same function as EncoderBlock."""
    return nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
        dropout=0.0, activation="relu", batch_first=True, norm_first=True,
    )


@torch.no_grad()
def copy_block_to_torch(block: EncoderBlock, layer: nn.TransformerEncoderLayer) -> None:
    a = block.attn
    layer.self_attn.in_proj_weight.copy_(
        torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], dim=0))
    layer.self_attn.in_proj_bias.copy_(
        torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias], dim=0))
    layer.self_attn.out_proj.weight.copy_(a.out_proj.weight)
    layer.self_attn.out_proj.bias.copy_(a.out_proj.bias)
    layer.linear1.weight.copy_(block.linear1.weight)
    layer.linear1.bias.copy_(block.linear1.bias)
    layer.linear2.weight.copy_(block.linear2.weight)
    layer.linear2.bias.copy_(block.linear2.bias)
    layer.norm1.weight.copy_(block.norm1.weight)
    layer.norm1.bias.copy_(block.norm1.bias)
    layer.norm2.weight.copy_(block.norm2.weight)
    layer.norm2.bias.copy_(block.norm2.bias)


class TorchRefClassifier(nn.Module):
    """Same classifier as EncoderClassifier but with torch's own encoder layers.

    Embedding, final norm and head are deep-copied from ``mine`` so both models
    start from identical weights.
    """

    def __init__(self, mine: EncoderClassifier, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.embed = copy.deepcopy(mine.embed)
        self.norm = copy.deepcopy(mine.norm)
        self.head = copy.deepcopy(mine.head)
        layers: List[nn.Module] = []
        for blk in mine.layers:
            layer = make_torch_layer(d_model, n_heads, d_ff)
            copy_block_to_torch(blk, layer)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(self.norm(h).mean(dim=1))
