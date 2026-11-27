"""Independent scalar recount and optional local NumPy probe/vector parity."""

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, fraction):
    values = sorted(values)
    place = (len(values) - 1) * fraction
    lo = math.floor(place)
    return values[lo] + (values[math.ceil(place)] - values[lo]) * (place - lo)


def main():
    sample = json.loads((ROOT / "results/sample-manifest.json").read_text())
    rows = json.loads((ROOT / "results/scores.json").read_text())
    summary = json.loads((ROOT / "results/summary.json").read_text())
    forwards = json.loads((ROOT / "results/forwards.json").read_text())
    lengths = {row["id"]: row["length"] for row in sample["selected"]}
    assert len(lengths) == 64 and all(128 <= size <= 1024 for size in lengths.values())
    assert len({row["question_sha256"] for row in sample["selected"]}) == 64
    assert all(set(order) == set(lengths) and len(order) == 64 for order in sample["schedules"].values())
    assert len(rows) == 1088 and [row["vector_index"] for row in rows] == list(range(1088))
    anchors = {row["id"]: row for row in rows if row["method"] == "singleton"}
    assert len(anchors) == 64
    assert {key for row in rows for key in row["scores"]} == {"gsm8k", "math", "aime", "knowlogic"}
    for row in rows:
        assert row["length"] == lengths[row["id"]]
        assert all(math.isfinite(score) and 0 <= score <= 1 for score in row["scores"].values())
        if row["method"] == "singleton":
            expected_last = row["length"] - 1
            assert row["padded_length"] == row["length"]
        else:
            identifiers = sample["schedules"][row["schedule"]][row["batch"] * 8:(row["batch"] + 1) * 8]
            assert row["id"] in identifiers
            assert row["padded_length"] == max(lengths[key] for key in identifiers)
            expected_last = row["padded_length"] - 1 if row["side"] == "left" or row["method"] in ["released", "masked-last"] else row["length"] - 1
        assert row["pooled_index"] == expected_last
    expected_keys = {(side, method, key, identifier) for side in ["right", "left"] for method in ["released", "masked-last", "unmasked-real", "stable"] for key in sample["schedules"] for identifier in lengths}
    assert Counter((row["side"], row["method"], row["schedule"], row["id"]) for row in rows if row["method"] != "singleton") == Counter({key: 1 for key in expected_keys})
    checked = 0
    groups = {}
    for item in summary["groups"]:
        selected = [row for row in rows if row["side"] == item["side"] and row["method"] == item["method"]]
        values = [abs(row["scores"][item["probe"]] - anchors[row["id"]]["scores"][item["probe"]]) for row in selected]
        expected = {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values), "p95": percentile(values, 0.95), "max": max(values), "flips": sum((row["scores"][item["probe"]] > 0.5) != (anchors[row["id"]]["scores"][item["probe"]] > 0.5) for row in selected)}
        for name, value in expected.items():
            assert abs(item[name] - value) <= 1e-12, (item, name, value)
            checked += 1
        groups[item["side"], item["probe"], item["method"]] = item
    assert len(groups) == 32
    baseline = groups["right", "gsm8k", "released"]["mean"]
    corrected = groups["right", "gsm8k", "stable"]["mean"]
    assert summary["primary"]["baseline"] == groups["right", "gsm8k", "released"]
    assert summary["primary"]["corrected"] == groups["right", "gsm8k", "stable"]
    conditions = {"baseline_drift_informative": baseline >= 0.001, "corrected_mean_at_most_001": corrected <= 0.01, "at_least_90_percent_mean_drift_reduction": corrected <= 0.1 * baseline, "no_unresolved": summary["unresolved"] == 0}
    assert summary["primary"]["conditions"] == conditions
    expected_status = "passed" if all(conditions.values()) else "uninformative" if not conditions["baseline_drift_informative"] else "missed"
    assert summary["primary"]["status"] == expected_status
    assert len(forwards) == summary["forward_passes"] == 128
    expected_forwards = [([row["id"]], "right", True) for row in sample["selected"]]
    for side in ["right", "left"]:
        for identifiers in sample["schedules"].values():
            for offset in range(0, 64, 8):
                for masked in [False, True]:
                    expected_forwards.append((identifiers[offset:offset + 8], side, masked))
    for actual, (identifiers, side, masked) in zip(forwards, expected_forwards, strict=True):
        width = max(lengths[key] for key in identifiers)
        assert actual["ids"] == identifiers and actual["side"] == side
        assert actual["masked"] is masked and actual["padded_length"] == width
        assert actual["real_tokens"] == sum(lengths[key] for key in identifiers)
        assert actual["padded_tokens"] == len(identifiers) * width
        assert math.isfinite(actual["seconds"]) and actual["seconds"] >= 0
    assert summary["subject_count"] == len(lengths)
    assert abs(sum(row["seconds"] for row in forwards) - summary["model_forward_seconds"]) <= 1e-9
    assert summary["runtime_seconds_excluding_load"] >= summary["model_forward_seconds"]
    assert sum(len(row["ids"]) for row in forwards) == summary["item_forwards"] == 576
    assert summary["representations"] == 1088 and summary["score_count"] == 4352
    assert sum(row["padded_tokens"] for row in forwards) == summary["padded_tokens"]
    assert sum(row["real_tokens"] for row in forwards) == summary["real_tokens"]
    frozen = json.loads((ROOT / "freeze.json").read_text())
    public_hashes = 0
    for name, expected in frozen["files"].items():
        path = ROOT / name
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
            public_hashes += 1
        else:
            assert name.startswith("source/"), name
    vector_path = ROOT / "analysis/vectors.npz"
    parity = {"available": vector_path.exists(), "scores": 0}
    if vector_path.exists():
        import numpy as np
        import torch
        vectors = np.load(vector_path)["vectors"].astype(np.float64)
        assert vectors.shape == (1088, 1536) and np.isfinite(vectors).all()
        for probe, part in [("gsm8k", "gsm8k-train"), ("math", "math-train"), ("aime", "aime_83_24"), ("knowlogic", "knowlogic-train")]:
            path, = (ROOT / "source").glob(f"DeepSeek-R1-Distill-Qwen-1.5B_{part}_*.pt")
            weights = {key: value.numpy().astype(np.float64) for key, value in torch.load(path, weights_only=True, map_location="cpu")["model"].items()}
            value = vectors
            if "hidden.weight" in weights:
                value = np.maximum(0, np.einsum("ni,ji->nj", value, weights["hidden.weight"]) + weights["hidden.bias"])
            logits = np.einsum("ni,ji->nj", value, weights["output.weight"]) + weights["output.bias"]
            scores = 1 / (1 + np.exp(-np.clip(logits[:, 0], -700, 700)))
            assert np.max(np.abs(scores - [row["scores"][probe] for row in rows])) <= 2e-6
            parity["scores"] += len(rows)
    report = {"numeric_summaries": checked, "representations": len(rows), "public_scores": len(rows) * 4, "local_vector_probe_parity": parity, "available_frozen_hashes": public_hashes, "primary": expected_status, "differences": 0}
    (ROOT / "results/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
