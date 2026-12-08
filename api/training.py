"""Training + greedy decoding for the three archetypes (CPU, seconds per model).

Nothing here talks to the network. ``scripts/train_all.py`` calls these and
writes small weight files to ``artifacts/`` that the service loads at startup.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from api.models import DEFAULT_CONFIG, build_model
from shared.data import (
    BOS, N_CLASSES, N_SYMBOLS, SEQ_LEN,
    generate_classification, generate_palindromes, generate_random,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _split(n: int, test_size: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    n_test = int(n * test_size)
    return idx[n_test:], idx[:n_test]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def _shift_right(y: torch.Tensor) -> torch.Tensor:
    """Decoder input for teacher forcing: [BOS, y_0 .. y_{T-2}]."""
    bos = torch.full((y.shape[0], 1), BOS, dtype=y.dtype)
    return torch.cat([bos, y[:, :-1]], dim=1)


def _block_symbol_logits(logits: torch.Tensor) -> torch.Tensor:
    """Forbid PAD (0) and BOS from being generated: only symbols 1..N_SYMBOLS."""
    logits = logits.clone()
    logits[..., 0] = float("-inf")
    logits[..., N_SYMBOLS + 1:] = float("-inf")
    return logits


def _fit(model: nn.Module, step_loss, n: int, lr: float, batch_size: int,
         epochs: int, seed: int) -> List[float]:
    """Generic Adam loop. ``step_loss(idx)`` returns the batch loss for row indices."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[float] = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad()
            loss = step_loss(idx)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
    model.eval()
    return history


# ---------------------------------------------------------------------------
# greedy generation (used by training metrics AND by the service)
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_complete(model, prefix: torch.Tensor, total_len: int) -> torch.Tensor:
    """Decoder-only: extend ``prefix [B,m]`` to ``[B,total_len]`` one token at a time."""
    tokens = prefix
    for _ in range(total_len - prefix.shape[1]):
        inp = torch.cat([torch.full((tokens.shape[0], 1), BOS, dtype=tokens.dtype), tokens], 1)
        logits, _ = model(inp)                                   # [B, m+1, V]
        nxt = _block_symbol_logits(logits[:, -1]).argmax(-1, keepdim=True)
        tokens = torch.cat([tokens, nxt], 1)
    return tokens


@torch.no_grad()
def greedy_decode(model, src: torch.Tensor, tgt_len: int) -> torch.Tensor:
    """Encoder-decoder: produce ``[B,tgt_len]`` from ``src [B,S]``."""
    out = torch.empty((src.shape[0], 0), dtype=src.dtype)
    for _ in range(tgt_len):
        inp = torch.cat([torch.full((src.shape[0], 1), BOS, dtype=src.dtype), out], 1)
        logits, _ = model(src, inp)
        nxt = _block_symbol_logits(logits[:, -1]).argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], 1)
    return out


# ---------------------------------------------------------------------------
# trainers -> (model, metrics, loss_history)
# ---------------------------------------------------------------------------
def train_encoder(n_rows=3000, seq_len=SEQ_LEN, lr=0.005, batch_size=64, epochs=20,
                  seed=42, test_size=0.2, config=None):
    X, y = generate_classification(n_rows, seq_len, seed)
    tr, te = _split(len(X), test_size)
    x_tr, y_tr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr])
    torch.manual_seed(0)
    model = build_model("encoder", config)
    loss_fn = nn.CrossEntropyLoss()

    def step(idx):
        logits, _ = model(x_tr[idx])
        return loss_fn(logits, y_tr[idx])

    history = _fit(model, step, len(tr), lr, batch_size, epochs, seed)
    with torch.no_grad():
        preds = model(torch.from_numpy(X[te]))[0].argmax(1).numpy()
    metrics = {
        "accuracy": float((preds == y[te]).mean()),
        "macro_f1": macro_f1(y[te], preds, N_CLASSES),
    }
    return model, metrics, history


def train_decoder(n_rows=3000, seq_len=SEQ_LEN, lr=0.003, batch_size=64, epochs=30,
                  seed=42, test_size=0.2, config=None):
    X = generate_palindromes(n_rows, seq_len, seed)
    tr, te = _split(len(X), test_size)
    y_tr = torch.from_numpy(X[tr])
    inp_tr = _shift_right(y_tr)
    torch.manual_seed(0)
    model = build_model("decoder", config)
    loss_fn = nn.CrossEntropyLoss()

    def step(idx):
        logits, _ = model(inp_tr[idx])                           # [B,T,V]
        return loss_fn(logits.reshape(-1, logits.shape[-1]), y_tr[idx].reshape(-1))

    history = _fit(model, step, len(tr), lr, batch_size, epochs, seed)

    full = torch.from_numpy(X[te])
    half = seq_len // 2
    gen = greedy_complete(model, full[:, :half], seq_len)
    metrics = {
        # fraction of held-out palindromes completed EXACTLY from their first half
        "completion_exact_match": float((gen == full).all(dim=1).float().mean()),
        "second_half_token_accuracy": float((gen[:, half:] == full[:, half:]).float().mean()),
    }
    return model, metrics, history


def train_encdec(n_rows=3000, seq_len=SEQ_LEN, lr=0.003, batch_size=64, epochs=60,
                 seed=42, test_size=0.2, config=None):
    X = generate_random(n_rows, seq_len, seed)
    tr, te = _split(len(X), test_size)
    src_tr = torch.from_numpy(X[tr])
    tgt_tr = src_tr.flip(1)                                      # task: reverse the sequence
    inp_tr = _shift_right(tgt_tr)
    torch.manual_seed(0)
    model = build_model("encdec", config)
    loss_fn = nn.CrossEntropyLoss()

    def step(idx):
        logits, _ = model(src_tr[idx], inp_tr[idx])
        return loss_fn(logits.reshape(-1, logits.shape[-1]), tgt_tr[idx].reshape(-1))

    history = _fit(model, step, len(tr), lr, batch_size, epochs, seed)

    src_te = torch.from_numpy(X[te])
    out = greedy_decode(model, src_te, seq_len)
    metrics = {
        "reverse_exact_match": float((out == src_te.flip(1)).all(dim=1).float().mean()),
        "token_accuracy": float((out == src_te.flip(1)).float().mean()),
    }
    return model, metrics, history


TRAINERS = {"encoder": train_encoder, "decoder": train_decoder, "encdec": train_encdec}


# ---------------------------------------------------------------------------
# artifacts (small state_dict files; safe to commit)
# ---------------------------------------------------------------------------
def save_artifact(path: Path, model: nn.Module, metrics: Dict[str, float], config=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "metrics": metrics,
         "config": {**DEFAULT_CONFIG, **(config or {})}},
        path,
    )


def load_artifact(name: str, path: Path):
    """Return (model in eval mode, metrics dict)."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(name, obj["config"])
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model, obj["metrics"]
