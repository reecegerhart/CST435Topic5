"""Backs the README claim: the UI tier runs no model, writes no SQL, holds no service key."""
import re
from pathlib import Path

UI = Path(__file__).resolve().parent.parent / "ui"


def _ui_sources():
    return {p: p.read_text() for p in UI.rglob("*.py")}


def test_ui_does_not_import_ml_or_service_code():
    for p, src in _ui_sources().items():
        assert not re.search(r"^\s*(import|from)\s+(torch|api|shared)\b", src, re.M), p


def test_ui_has_no_service_role_key_or_writes():
    for p, src in _ui_sources().items():
        assert "SUPABASE_SERVICE_KEY" not in src, p
        for verb in (".insert(", ".update(", ".delete(", ".upsert(", ".rpc("):
            assert verb not in src, f"{p} contains {verb}"


def test_ui_reads_only_the_benchmarks_view():
    src = (UI / "app.py").read_text()
    assert src.count('.table("') == 1 and '.table("benchmarks")' in src


def test_ui_requirements_exclude_torch():
    pkgs = [l.split("==")[0].strip().lower() for l in (UI / "requirements.txt").read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    assert "torch" not in pkgs


def test_no_secrets_committed():
    root = UI.parent
    assert not (UI / ".streamlit" / "secrets.toml").exists()
    assert not (root / ".env").exists()
