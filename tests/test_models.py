"""Training smoke tests: all three archetypes learn (loss falls); the encoder
clears a high accuracy floor on the palindrome task."""
import torch

from api import training
from shared.data import BOS, SEQ_LEN


def test_encoder_learns_palindromes():
    model, m, hist = training.train_encoder(n_rows=2000, epochs=20)
    assert hist[-1] < hist[0]
    assert m["accuracy"] > 0.85 and m["macro_f1"] > 0.85


def test_decoder_loss_decreases_and_generates_valid_symbols():
    model, m, hist = training.train_decoder(n_rows=800, epochs=5)
    assert hist[-1] < hist[0]
    out = training.greedy_complete(model, torch.tensor([[1, 2, 3, 4]]), SEQ_LEN)
    assert out.shape == (1, SEQ_LEN)
    assert ((out >= 1) & (out <= 5)).all()


def test_encdec_loss_decreases_and_decodes_right_length():
    model, m, hist = training.train_encdec(n_rows=800, epochs=5)
    assert hist[-1] < hist[0]
    out = training.greedy_decode(model, torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3]]), SEQ_LEN)
    assert out.shape == (1, SEQ_LEN)


def test_artifact_roundtrip(tmp_path):
    model, m, _ = training.train_encoder(n_rows=300, epochs=1)
    p = tmp_path / "encoder.pt"
    training.save_artifact(p, model, m)
    loaded, metrics = training.load_artifact("encoder", p)
    x = torch.randint(1, 6, (2, 8))
    assert torch.allclose(model(x)[0], loaded(x)[0], atol=1e-6)
    assert metrics == m
