"""Train all three archetypes and write artifacts/*.pt + artifacts/metrics.json.

    python scripts/train_all.py
Commit the artifacts/ folder so Render loads them instead of training at startup.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import training  # noqa: E402

out = {}
for name, trainer in training.TRAINERS.items():
    t0 = time.perf_counter()
    model, metrics, hist = trainer()
    training.save_artifact(ROOT / "artifacts" / f"{name}.pt", model, metrics)
    out[name] = {**metrics, "final_loss": hist[-1], "train_seconds": round(time.perf_counter() - t0, 1)}
    print(name, out[name])
(ROOT / "artifacts" / "metrics.json").write_text(json.dumps(out, indent=2))
