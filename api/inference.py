"""Model registry + timed inference for the three archetypes.

``latency_ms`` is SERVER-SIDE: wall-clock time of the forward pass(es) only,
measured with ``time.perf_counter`` inside the service. It excludes network
transit, request parsing, response serialization and the Supabase write -- the
UI reports those separately as the end-to-end time.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from api import training
from api.models import MODEL_NAMES
from shared.data import BOS, CLASS_NAMES

log = logging.getLogger("trioformer")


class Registry:
    """Loads weights from ``artifact_dir``; trains a quick fallback if missing."""

    def __init__(self, artifact_dir: Path, fallback_epochs: Optional[int] = None):
        self.dir = Path(artifact_dir)
        self.fallback_epochs = fallback_epochs
        self.models: Dict[str, torch.nn.Module] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}

    @classmethod
    def from_env(cls) -> "Registry":
        d = os.environ.get("TRIOFORMER_ARTIFACT_DIR", str(Path(__file__).resolve().parent.parent / "artifacts"))
        ep = os.environ.get("TRIOFORMER_FALLBACK_EPOCHS")
        return cls(Path(d), int(ep) if ep else None)

    def load_all(self) -> None:
        for name in MODEL_NAMES:
            self.get(name)

    def get(self, name: str) -> torch.nn.Module:
        if name in self.models:
            return self.models[name]
        path = self.dir / f"{name}.pt"
        if path.exists():
            model, metrics = training.load_artifact(name, path)
        else:
            log.warning("no artifact for %s at %s -- training a fallback", name, path)
            kwargs = {"epochs": self.fallback_epochs} if self.fallback_epochs else {}
            model, metrics, _ = training.TRAINERS[name](**kwargs)
            training.save_artifact(path, model, metrics)
        self.models[name] = model
        self.metrics[name] = metrics
        return model

    def status(self) -> Dict[str, bool]:
        return {n: n in self.models for n in MODEL_NAMES}


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _nested(attn: torch.Tensor) -> list:
    """list of L tensors [1,H,Tq,Tk] -> nested lists [L][H][Tq][Tk]."""
    return [layer[0].tolist() for layer in attn]


def run_encoder(reg: Registry, sequence: List[int], use_pe: bool = True) -> dict:
    model = reg.get("encoder")
    x = torch.tensor([sequence], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, attns = model(x, use_pe=use_pe)
        probs = torch.softmax(logits, dim=1)[0]
    latency = _ms(t0)
    label = int(probs.argmax())
    return {
        "label": label,
        "class_name": CLASS_NAMES[label],
        "confidence": float(probs[label]),
        "probs": [float(p) for p in probs],
        "attention": _nested(attns),
        "latency_ms": latency,
    }


def run_decoder(reg: Registry, prefix: List[int], total_len: int) -> dict:
    model = reg.get("decoder")
    p = torch.tensor([prefix], dtype=torch.long)
    t0 = time.perf_counter()
    tokens = training.greedy_complete(model, p, total_len)
    latency = _ms(t0)
    full = tokens[0].tolist()
    # Attention for the finished sequence (a teacher-forced pass; not timed).
    with torch.no_grad():
        inp = torch.cat([torch.full((1, 1), BOS, dtype=torch.long), tokens[:, :-1]], 1)
        _, attns = model(inp)
    return {
        "prefix": list(prefix),
        "tokens": full,
        "generated": full[len(prefix):],
        "attention": _nested(attns),
        "latency_ms": latency,
    }


def run_encdec(reg: Registry, sequence: List[int]) -> dict:
    model = reg.get("encdec")
    src = torch.tensor([sequence], dtype=torch.long)
    t0 = time.perf_counter()
    out = training.greedy_decode(model, src, len(sequence))
    latency = _ms(t0)
    with torch.no_grad():
        inp = torch.cat([torch.full((1, 1), BOS, dtype=torch.long), out[:, :-1]], 1)
        _, attns = model(src, inp)
    return {
        "source": list(sequence),
        "output": out[0].tolist(),
        "is_reverse": out[0].tolist() == list(reversed(sequence)),
        "cross_attention": _nested(attns["cross"]),
        "latency_ms": latency,
    }
