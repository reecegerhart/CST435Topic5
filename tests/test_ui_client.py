"""UI client: cold start vs outage vs client error, and E2E timing (no network, no torch)."""
import requests

from api_client import call_api


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body or {}, str(body)

    def json(self):
        return self._body


class Script:
    """Fake session: replays scripted outcomes (Resp or Exception) and advances a fake clock."""
    def __init__(self, outcomes, clock, step=1.0):
        self.outcomes, self.clock, self.step = list(outcomes), clock, step

    def request(self, *a, **k):
        self.clock.t += self.step
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


class Clock:
    t = 0.0
    def __call__(self):
        return self.t


def run(outcomes, **kw):
    clk = Clock()
    return call_api("http://x", "GET", "/p", session=Script(outcomes, clk), clock=clk,
                    sleep=lambda s: setattr(clk, "t", clk.t + s), **kw)


def test_success_reports_e2e_and_no_cold_start():
    r = run([Resp(200, {"a": 1})])
    assert r.ok and r.data == {"a": 1} and r.cold_start_s == 0 and r.e2e_ms > 0


def test_cold_start_then_recovers_without_reload():
    r = run([requests.Timeout(), Resp(503), Resp(200, {"ok": True})])
    assert r.ok and r.attempts == 3 and r.cold_start_s > 0


def test_still_waking_after_budget_is_cold_start_not_outage():
    r = run([Resp(503)] * 50, cold_start_budget_s=20)
    assert not r.ok and r.kind == "cold_start" and "waking" in r.message


def test_connection_errors_are_outage():
    r = run([requests.ConnectionError(), requests.ConnectionError()])
    assert not r.ok and r.kind == "outage"


def test_500_is_outage_not_cold_start():
    r = run([Resp(500)])
    assert r.kind == "outage" and "not a cold start" in r.message


def test_422_surfaces_detail_without_retry():
    r = run([Resp(422, {"detail": "bad symbols"})])
    assert r.kind == "client_error" and "bad symbols" in r.message and r.attempts == 1
