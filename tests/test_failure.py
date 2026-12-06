"""Realistic external-dependency failure: the data layer is down."""
from api import db

SEQ = [2, 4, 5, 3, 3, 5, 4, 2]


def test_model_endpoint_degrades_when_supabase_write_fails(client, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("supabase unreachable")
    monkeypatch.setattr(db, "insert_inference", boom)
    r = client.post("/encoder/classify", json={"sequence": SEQ})
    assert r.status_code == 200
    d = r.json()
    assert d["logged"] is False and d["class_name"] in ("palindrome", "random")


def test_benchmarks_returns_503_when_view_unreadable(client, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("down")
    monkeypatch.setattr(db, "refresh_benchmarks", boom)
    monkeypatch.setattr(db, "read_benchmarks", boom)
    r = client.get("/benchmarks")
    assert r.status_code == 503 and "data layer unavailable" in r.json()["detail"]


def test_healthz_degraded_not_crashed_when_supabase_down(client, monkeypatch):
    monkeypatch.setattr(db, "ping", lambda: False)
    d = client.get("/healthz").json()
    assert d["status"] == "degraded" and d["data_client"] is False and d["model_loader"] is True
