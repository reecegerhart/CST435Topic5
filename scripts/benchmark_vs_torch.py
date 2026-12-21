"""Benchmark the hand-written encoder against torch.nn.TransformerEncoderLayer
under MATCHED initialization (same weights, same data order). Writes
docs/benchmark_vs_torch.md -- paste its table into the README.

    python scripts/benchmark_vs_torch.py
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.models import EncoderClassifier  # noqa: E402
from api.parity import TorchRefClassifier  # noqa: E402
from shared.data import generate_classification  # noqa: E402

EPOCHS, BS, LR = 20, 64, 0.005
X, y = generate_classification(3000, 8, 42)
x, y = torch.from_numpy(X), torch.from_numpy(y)
n_tr = 2400


def run(model, forward):
    torch.manual_seed(7)                                   # identical batch order
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, t0 = [], time.perf_counter()
    for _ in range(EPOCHS):
        perm, total = torch.randperm(n_tr), 0.0
        for s in range(0, n_tr, BS):
            idx = perm[s:s + BS]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(forward(model, x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / n_tr)
    model.eval()
    with torch.no_grad():
        acc = (forward(model, x[n_tr:]).argmax(1) == y[n_tr:]).float().mean().item()
    return losses, acc, time.perf_counter() - t0


torch.manual_seed(0)
mine = EncoderClassifier()
ref = TorchRefClassifier(mine, 32, 2, 64)
m_loss, m_acc, m_t = run(mine, lambda m, b: m(b)[0])
r_loss, r_acc, r_t = run(ref, lambda m, b: m(b))

rows = ["| Model | Final train loss | Held-out accuracy | Train time (s) |", "|---|---|---|---|",
        f"| Hand-written block | {m_loss[-1]:.4f} | {m_acc:.3f} | {m_t:.1f} |",
        f"| torch.nn.TransformerEncoderLayer | {r_loss[-1]:.4f} | {r_acc:.3f} | {r_t:.1f} |"]
text = "\n".join(rows)
print(text)
(ROOT / "docs" / "benchmark_vs_torch.md").write_text(
    "# Hand-written block vs torch.nn (matched initialization)\n\n" + text + "\n")
