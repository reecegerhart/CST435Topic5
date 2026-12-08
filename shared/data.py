"""Synthetic symbol-sequence data shared by all three archetypes.

All three models live in the same small "palindrome world" so their native
strengths can be compared on the SAME input:

  * encoder         -> *understands* a whole sequence: palindrome or random?
  * decoder         -> *generates*: given the first half of a palindrome,
                       write the rest (it was trained only on palindromes)
  * encoder-decoder -> *transforms* one sequence into another: reverse it

Vocabulary: 0 = PAD (unused, reserved), 1..5 = symbols, 6 = BOS.
Nothing is downloaded: sequences are regenerated deterministically from a seed.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

PAD = 0
N_SYMBOLS = 5
BOS = N_SYMBOLS + 1            # 6
VOCAB_SIZE = N_SYMBOLS + 2     # ids 0..6
SEQ_LEN = 8
CLASS_NAMES: List[str] = ["random", "palindrome"]
N_CLASSES = len(CLASS_NAMES)


def _symbols(rng: np.random.Generator, size: int) -> np.ndarray:
    return rng.integers(1, N_SYMBOLS + 1, size=size, dtype=np.int64)


def make_palindrome(rng: np.random.Generator, seq_len: int = SEQ_LEN) -> np.ndarray:
    half = _symbols(rng, seq_len // 2)
    if seq_len % 2 == 0:
        return np.concatenate([half, half[::-1]])
    return np.concatenate([half, _symbols(rng, 1), half[::-1]])


def make_non_palindrome(rng: np.random.Generator, seq_len: int = SEQ_LEN) -> np.ndarray:
    while True:
        seq = _symbols(rng, seq_len)
        if not np.array_equal(seq, seq[::-1]):
            return seq


def generate_classification(
    n_rows: int, seq_len: int = SEQ_LEN, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Balanced palindrome / random sequences. Returns (X [N,T], y [N])."""
    rng = np.random.default_rng(seed)
    X = np.empty((n_rows, seq_len), dtype=np.int64)
    y = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        label = int(rng.integers(0, N_CLASSES))
        X[i] = make_palindrome(rng, seq_len) if label == 1 else make_non_palindrome(rng, seq_len)
        y[i] = label
    return X, y


def generate_palindromes(n_rows: int, seq_len: int = SEQ_LEN, seed: int = 43) -> np.ndarray:
    """Palindromes only -- the decoder's training text. Returns X [N,T]."""
    rng = np.random.default_rng(seed)
    return np.stack([make_palindrome(rng, seq_len) for _ in range(n_rows)])


def generate_random(n_rows: int, seq_len: int = SEQ_LEN, seed: int = 44) -> np.ndarray:
    """Uniform random symbol sequences -- the encoder-decoder's source side."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, N_SYMBOLS + 1, size=(n_rows, seq_len), dtype=np.int64)
