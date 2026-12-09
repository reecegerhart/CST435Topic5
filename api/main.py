"""TrioFormer FastAPI service (deployed on Render).

Seven endpoints:
    POST /encoder/classify   POST /decoder/generate   POST /encdec/transduce
    POST /compare            GET  /benchmarks         GET  /healthz   GET /version

Every model endpoint measures server-side latency, then writes
(model, input hash, output, latency_ms) to Supabase BEFORE responding. If the
data layer is down the endpoint still answers and says ``logged: false`` --
it never pretends a row was written.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api import db, inference
from shared.schemas import (
    BenchmarksResponse, CompareRequest, CompareResponse, DecoderRequest,
    DecoderResponse, EncDecRequest, EncDecResponse, EncoderRequest,
    EncoderResponse, Health, Version,
)

log = logging.getLogger("trioformer")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = inference.Registry.from_env()
    app.state.registry.load_all()          # load (or quick-train) before serving
    yield


app = FastAPI(
    title="TrioFormer API",
    description="Side-by-side encoder, decoder and encoder-decoder inference.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _reg(request: Request) -> inference.Registry:
    return request.app.state.registry


def _hash(model: str, payload) -> str:
    """sha256 over the model name + input. Set INPUT_HASH_SALT so the hash of a
    tiny input space (5 symbols) cannot be reversed by brute force."""
    salt = os.environ.get("INPUT_HASH_SALT", "")
    blob = json.dumps({"m": model, "x": payload}, sort_keys=True)
    return hashlib.sha256((salt + blob).encode()).hexdigest()


def _log(model: str, sha: str, output: dict, latency_ms: float) -> bool:
    try:
        db.insert_inference(model, sha, output, latency_ms)
        return True
    except Exception as exc:  # data layer down: degrade, don't fail the request
        log.warning("inference not logged: %s", exc)
        return False


def _encoder(reg, req: EncoderRequest) -> EncoderResponse:
    r = inference.run_encoder(reg, req.sequence, req.use_positional_encoding)
    sha = _hash("encoder", {"s": req.sequence, "pe": req.use_positional_encoding})
    logged = _log("encoder", sha, {"class_name": r["class_name"], "confidence": r["confidence"]},
                  r["latency_ms"])
    return EncoderResponse(sequence=req.sequence, positional_encoding=req.use_positional_encoding,
                           input_sha256=sha, logged=logged, **r)


def _decoder(reg, prefix, total_len) -> DecoderResponse:
    r = inference.run_decoder(reg, prefix, total_len)
    sha = _hash("decoder", {"p": prefix, "n": total_len})
    logged = _log("decoder", sha, {"tokens": r["tokens"]}, r["latency_ms"])
    return DecoderResponse(input_sha256=sha, logged=logged, **r)


def _encdec(reg, sequence) -> EncDecResponse:
    r = inference.run_encdec(reg, sequence)
    sha = _hash("encdec", sequence)
    logged = _log("encdec", sha, {"output": r["output"]}, r["latency_ms"])
    return EncDecResponse(input_sha256=sha, logged=logged, **r)


@app.post("/encoder/classify", response_model=EncoderResponse, tags=["models"])
def encoder_classify(req: EncoderRequest, request: Request) -> EncoderResponse:
    """ENCODER: is this sequence a palindrome? Returns per-head attention."""
    return _encoder(_reg(request), req)


@app.post("/decoder/generate", response_model=DecoderResponse, tags=["models"])
def decoder_generate(req: DecoderRequest, request: Request) -> DecoderResponse:
    """DECODER: continue a palindrome from its first symbols."""
    return _decoder(_reg(request), req.prefix, req.total_len)


@app.post("/encdec/transduce", response_model=EncDecResponse, tags=["models"])
def encdec_transduce(req: EncDecRequest, request: Request) -> EncDecResponse:
    """ENCODER-DECODER: rewrite the sequence reversed (cross-attention heatmaps)."""
    return _encdec(_reg(request), req.sequence)


@app.post("/compare", response_model=CompareResponse, tags=["models"])
def compare(req: CompareRequest, request: Request) -> CompareResponse:
    """All three archetypes on ONE input; each logs its own latency row."""
    reg = _reg(request)
    seq = req.sequence
    enc = _encoder(reg, EncoderRequest(sequence=seq))
    dec = _decoder(reg, seq[: max(1, len(seq) // 2)], len(seq))
    ed = _encdec(reg, seq)
    return CompareResponse(
        sequence=seq, encoder=enc, decoder=dec, encdec=ed,
        total_server_ms=enc.latency_ms + dec.latency_ms + ed.latency_ms,
    )


@app.get("/benchmarks", response_model=BenchmarksResponse, tags=["ops"])
def benchmarks() -> BenchmarksResponse:
    """Refresh the benchmarks materialized view, then return it."""
    try:
        refreshed = True
        try:
            db.refresh_benchmarks()
        except Exception as exc:
            log.warning("benchmarks refresh failed: %s", exc)
            refreshed = False
        rows = db.read_benchmarks()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"data layer unavailable: {exc}")
    return BenchmarksResponse(refreshed=refreshed, rows=[
        {"model": r["model"], "bucket": str(r["bucket"]), "n": int(r["n"]),
         "median_ms": float(r["median_ms"]), "p95_ms": float(r["p95_ms"]),
         "mean_ms": float(r["mean_ms"])} for r in rows
    ])


@app.get("/healthz", response_model=Health, tags=["ops"])
def healthz(request: Request) -> Health:
    reg = getattr(request.app.state, "registry", None)
    models = reg.status() if reg else {}
    model_ok = bool(models) and all(models.values())
    data_ok = db.ping()
    return Health(status="ok" if (model_ok and data_ok) else "degraded",
                  model_loader=model_ok, models=models, data_client=data_ok)


def _git_sha() -> str:
    if os.environ.get("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


@app.get("/version", response_model=Version, tags=["ops"])
def version() -> Version:
    url = os.environ.get("SUPABASE_URL", "")
    ref = url.split("//", 1)[1].split(".", 1)[0] if url.startswith("https://") else None
    return Version(git_sha=_git_sha(), torch_version=torch.__version__, supabase_project_ref=ref)
