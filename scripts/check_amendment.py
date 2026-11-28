"""Check the prospective numerical amendment and its recorded environment."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
freeze = json.loads((ROOT / "amendment-freeze.json").read_text())
for name, expected in freeze["files"].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
diagnostic = json.loads((ROOT / "results/numerical-diagnostic.json").read_text())
assert len(diagnostic) == 10
assert all(row["nonfinite_hidden"] == 0 for row in diagnostic if row["dtype"] == "torch.bfloat16")
assert all(row["nonfinite_last_real"] > 0 for row in diagnostic if row["dtype"] == "torch.float16")
summary = json.loads((ROOT / "results/summary.json").read_text())
assert summary["environment"]["dtype"] == "bfloat16"
assert summary["environment"]["amendment"] == "numerical-v1-bfloat16"
assert summary["environment"]["device"] == "mps"
failure = json.loads((ROOT / "results/failed-fp16.json").read_text())
assert failure["status"] == "numerically_infeasible" and not failure["scores_persisted"]
print(f'Numerical amendment: {len(freeze["files"])} hashes, 10 finite-count diagnostics and BF16 environment match')
