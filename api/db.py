"""Supabase data layer for the service tier (service-role key; server-side only).

Env vars:  SUPABASE_URL, SUPABASE_SERVICE_KEY
Every model endpoint calls ``insert_inference`` -- the one write path.
"""
from __future__ import annotations

import os
from typing import List, Optional

_client = None


def get_client():
    global _client
    if _client is None:
        from supabase import create_client   # lazy: tests stub this module
        _client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
    return _client


def ping() -> bool:
    try:
        get_client().table("inferences").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def insert_inference(model: str, input_sha256: str, output: dict, latency_ms: float) -> dict:
    resp = (
        get_client()
        .table("inferences")
        .insert({"model": model, "input_sha256": input_sha256,
                 "output": output, "latency_ms": latency_ms})
        .execute()
    )
    return resp.data[0]


def refresh_benchmarks() -> None:
    get_client().rpc("refresh_benchmarks").execute()


def read_benchmarks(limit: int = 2000) -> List[dict]:
    return (
        get_client().table("benchmarks").select("*")
        .order("bucket").limit(limit).execute().data
    )
