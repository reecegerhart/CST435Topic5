"""Unit tests for the hand-written blocks (shapes, attention math, masking)."""
import torch

from api.blocks import (DecoderBlock, EncoderBlock, MultiHeadAttention,
                        TokenEmbedding, causal_mask, sinusoidal_table)

B, T, D, H, F = 3, 8, 32, 4, 64


def test_sinusoidal_table_values():
    pe = sinusoidal_table(16, D)
    assert pe.shape == (16, D)
    assert torch.allclose(pe[0, 0::2], torch.zeros(D // 2))      # sin(0) = 0
    assert torch.allclose(pe[0, 1::2], torch.ones(D // 2))       # cos(0) = 1


def test_embedding_pe_toggle_changes_output():
    emb = TokenEmbedding(7, D)
    x = torch.randint(1, 6, (B, T))
    assert emb(x, True).shape == (B, T, D)
    assert not torch.allclose(emb(x, True), emb(x, False))


def test_attention_shapes_and_rows_sum_to_one():
    mha = MultiHeadAttention(D, H)
    x = torch.randn(B, T, D)
    out, attn = mha(x, x)
    assert out.shape == (B, T, D)
    assert attn.shape == (B, H, T, T)
    assert torch.allclose(attn.sum(-1), torch.ones(B, H, T), atol=1e-5)


def test_cross_attention_shapes():
    mha = MultiHeadAttention(D, H)
    out, attn = mha(torch.randn(B, 5, D), torch.randn(B, 9, D))
    assert out.shape == (B, 5, D) and attn.shape == (B, H, 5, 9)


def test_d_model_must_divide_heads():
    import pytest
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)


def test_causal_mask_blocks_future():
    m = causal_mask(4)
    assert m[0, 1].item() is False and m[3, 0].item() is True


def test_decoder_block_attention_is_lower_triangular():
    blk = DecoderBlock(D, H, F)
    _, sa, ca = blk(torch.randn(B, T, D))
    assert ca is None
    assert torch.allclose(torch.triu(sa, diagonal=1), torch.zeros_like(sa))


def test_decoder_does_not_leak_future_tokens():
    """Changing a LATER token must not change an EARLIER position's output."""
    torch.manual_seed(0)
    blk = DecoderBlock(D, H, F).eval()
    x = torch.randn(1, T, D)
    y1, _, _ = blk(x)
    x2 = x.clone()
    x2[:, -1] += 5.0
    y2, _, _ = blk(x2)
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)


def test_encoder_block_is_bidirectional():
    torch.manual_seed(0)
    blk = EncoderBlock(D, H, F).eval()
    x = torch.randn(1, T, D)
    y1, _ = blk(x)
    x2 = x.clone()
    x2[:, -1] += 5.0
    y2, _ = blk(x2)
    assert not torch.allclose(y1[:, 0], y2[:, 0], atol=1e-6)


def test_cross_block_requires_memory():
    import pytest
    blk = DecoderBlock(D, H, F, cross=True)
    with pytest.raises(ValueError):
        blk(torch.randn(1, T, D))


def test_encoder_without_pe_is_permutation_invariant():
    from api.models import EncoderClassifier
    torch.manual_seed(0)
    m = EncoderClassifier().eval()
    x = torch.tensor([[2, 4, 5, 3, 3, 5, 4, 1]])
    perm = x[:, torch.randperm(8)]
    with torch.no_grad():
        a, _ = m(x, use_pe=False)
        b, _ = m(perm, use_pe=False)
        c, _ = m(x, use_pe=True)
        d, _ = m(perm, use_pe=True)
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(c, d, atol=1e-5)
