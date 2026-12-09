"""Pydantic request/response contract between the UI tier and the model service."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from shared.data import N_SYMBOLS

Attention = List[List[List[List[float]]]]   # [layer][head][query][key]


def _check_symbols(seq: List[int]) -> List[int]:
    if any(t < 1 or t > N_SYMBOLS for t in seq):
        raise ValueError(f"symbol ids must be integers in 1..{N_SYMBOLS}")
    return seq


# ---------------------------------------------------------------------------
# requests
# ---------------------------------------------------------------------------
class EncoderRequest(BaseModel):
    sequence: List[int] = Field(..., min_length=2, max_length=16)
    use_positional_encoding: bool = Field(
        True, description="Set false to ablate positional encoding at inference time.")

    @field_validator("sequence")
    @classmethod
    def _symbols_ok(cls, v):
        return _check_symbols(v)


class DecoderRequest(BaseModel):
    prefix: List[int] = Field(..., min_length=1, max_length=15)
    total_len: int = Field(8, ge=2, le=16, description="Final length after generation.")

    @field_validator("prefix")
    @classmethod
    def _symbols_ok(cls, v):
        return _check_symbols(v)

    @model_validator(mode="after")
    def _prefix_shorter(self):
        if len(self.prefix) >= self.total_len:
            raise ValueError("prefix must be shorter than total_len")
        return self


class EncDecRequest(BaseModel):
    sequence: List[int] = Field(..., min_length=2, max_length=16)

    @field_validator("sequence")
    @classmethod
    def _symbols_ok(cls, v):
        return _check_symbols(v)


class CompareRequest(BaseModel):
    sequence: List[int] = Field(..., min_length=2, max_length=16)

    @field_validator("sequence")
    @classmethod
    def _symbols_ok(cls, v):
        return _check_symbols(v)


# ---------------------------------------------------------------------------
# responses  (latency_ms is SERVER-SIDE inference time only)
# ---------------------------------------------------------------------------
class _Logged(BaseModel):
    latency_ms: float = Field(..., description="Server-side inference time in ms.")
    input_sha256: str = Field(..., description="Hash of the input; raw input is never stored.")
    logged: bool = Field(..., description="True if the inference row reached Supabase.")


class EncoderResponse(_Logged):
    model: str = "encoder"
    sequence: List[int]
    positional_encoding: bool
    label: int
    class_name: str
    confidence: float
    probs: List[float]
    attention: Attention


class DecoderResponse(_Logged):
    model: str = "decoder"
    prefix: List[int]
    generated: List[int]
    tokens: List[int]
    attention: Attention


class EncDecResponse(_Logged):
    model: str = "encdec"
    source: List[int]
    output: List[int]
    is_reverse: bool
    cross_attention: Attention


class CompareResponse(BaseModel):
    sequence: List[int]
    encoder: EncoderResponse
    decoder: DecoderResponse
    encdec: EncDecResponse
    total_server_ms: float


class BenchmarkRow(BaseModel):
    model: str
    bucket: str
    n: int
    median_ms: float
    p95_ms: float
    mean_ms: float


class BenchmarksResponse(BaseModel):
    refreshed: bool = Field(..., description="Whether the materialized view was refreshed just now.")
    rows: List[BenchmarkRow]


class Health(BaseModel):
    status: str
    model_loader: bool
    models: Dict[str, bool]
    data_client: bool


class Version(BaseModel):
    git_sha: str
    torch_version: str
    supabase_project_ref: Optional[str]
