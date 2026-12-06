"""Shared fixtures. Endpoint tests run WITHOUT cloud access: the db module is
replaced by an in-memory fake, and models use a 1-epoch fallback in a temp dir."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ui"))   # lets tests import ui/api_client.py


@pytest.fixture
def fake_db(monkeypatch):
    from api import db
    store = {"inferences": [], "refreshes": 0}

    def insert_inference(model, input_sha256, output, latency_ms):
        row = {"id": len(store["inferences"]) + 1, "model": model,
               "input_sha256": input_sha256, "output": output, "latency_ms": latency_ms}
        store["inferences"].append(row)
        return row

    def refresh():
        store["refreshes"] += 1

    def read():
        return [{"model": r["model"], "bucket": "2026-01-01T00:00:00+00:00", "n": 1,
                 "median_ms": r["latency_ms"], "p95_ms": r["latency_ms"],
                 "mean_ms": r["latency_ms"]} for r in store["inferences"]]

    monkeypatch.setattr(db, "ping", lambda: True)
    monkeypatch.setattr(db, "insert_inference", insert_inference)
    monkeypatch.setattr(db, "refresh_benchmarks", refresh)
    monkeypatch.setattr(db, "read_benchmarks", read)
    return store


@pytest.fixture
def client(fake_db, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("TRIOFORMER_ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setenv("TRIOFORMER_FALLBACK_EPOCHS", "1")
    from api.main import app
    with TestClient(app) as c:
        c.store = fake_db
        yield c
