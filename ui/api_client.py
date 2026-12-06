"""HTTP client for the TrioFormer service, with cold-start vs outage handling.

Pure Python (no Streamlit import) so it can be unit-tested. Render's free tier
puts an idle service to sleep; the first request then fails with a timeout or a
502/503/504 while it wakes. We retry those for ``cold_start_budget_s`` and
report the wait separately from the normal round-trip time. Connection errors
and 500s are treated as an outage, not a cold start.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import requests

WAKING_STATUSES = {502, 503, 504}


@dataclass
class ApiResult:
    ok: bool
    data: Optional[dict] = None
    kind: Optional[str] = None        # None | "cold_start" | "outage" | "client_error"
    message: str = ""
    e2e_ms: Optional[float] = None    # round trip of the SUCCESSFUL attempt (UI tier <-> service)
    cold_start_s: float = 0.0         # time spent waiting for the service to wake (0 if warm)
    attempts: int = 0


def call_api(
    base_url: str,
    method: str,
    path: str,
    payload: Optional[dict] = None,
    *,
    timeout_s: float = 15.0,
    cold_start_budget_s: float = 75.0,
    retry_wait_s: float = 4.0,
    session=requests,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    on_wait: Optional[Callable[[float], None]] = None,
) -> ApiResult:
    url = base_url.rstrip("/") + path
    start = clock()
    attempts = 0
    saw_waking = False
    conn_errors = 0
    last_detail = ""

    while True:
        attempts += 1
        t0 = clock()
        try:
            resp = session.request(method, url, json=payload, timeout=timeout_s)
        except requests.Timeout:
            saw_waking, last_detail = True, "request timed out"
        except requests.ConnectionError as exc:
            conn_errors += 1
            last_detail = f"could not connect ({type(exc).__name__})"
            if conn_errors >= 2:
                return ApiResult(False, kind="outage", attempts=attempts, message=(
                    "The service could not be reached. It may be down or the URL may be wrong. "
                    "Check the Render dashboard, then press the button again."))
        else:
            e2e = (clock() - t0) * 1000.0
            if resp.status_code < 300:
                return ApiResult(True, data=resp.json(), e2e_ms=e2e, attempts=attempts,
                                 cold_start_s=(t0 - start) if attempts > 1 else 0.0)
            if resp.status_code in WAKING_STATUSES:
                saw_waking, last_detail = True, f"HTTP {resp.status_code}"
            elif 400 <= resp.status_code < 500:
                try:
                    detail = resp.json().get("detail", resp.text)
                except Exception:
                    detail = resp.text
                return ApiResult(False, kind="client_error", attempts=attempts,
                                 message=f"The service rejected the input: {detail}")
            else:
                return ApiResult(False, kind="outage", attempts=attempts, message=(
                    f"The service failed internally (HTTP {resp.status_code}). "
                    "This is an error, not a cold start. Try again shortly; if it persists, "
                    "check the Render logs."))

        elapsed = clock() - start
        if elapsed >= cold_start_budget_s:
            break
        if on_wait:
            on_wait(elapsed)
        sleep(retry_wait_s)

    waited = clock() - start
    if saw_waking:
        return ApiResult(False, kind="cold_start", attempts=attempts, cold_start_s=waited, message=(
            f"The service is still waking up after {waited:.0f}s ({last_detail}). The free tier "
            "sleeps when idle and can take a minute or more to start. Press the button again."))
    return ApiResult(False, kind="outage", attempts=attempts, message=(
        f"The service did not respond ({last_detail}). Press the button again, or check Render."))
