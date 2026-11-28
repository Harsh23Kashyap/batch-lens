"""Scalar recount of descriptive rows; optional private-vector parity uses math.dist."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("right", "left")
SCHEDULES = ("hash", "length")
METHODS = ("released", "masked-last", "unmasked-real", "stable")
PROBES = ("gsm8k", "math", "aime", "knowlogic")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(actual, expected):
    if type(actual) not in (int, float) or not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10):
        raise AssertionError(("descriptive numerical mismatch", actual, expected))


def summary(values):
    ordered = sorted(values)
    assert len(ordered) == 64 and all(math.isfinite(value) and value >= 0 for value in ordered)
    position = 0.95 * (len(ordered) - 1)
    lower = math.floor(position)
    percentile = ordered[lower] + (position - lower) * (ordered[lower + 1] - ordered[lower])
    return {"n": len(ordered), "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "p95": percentile, "max": max(ordered)}


def check(public=False):
    values = json.loads((ROOT / "results/descriptive.json").read_text())
    records = json.loads((ROOT / "results/scores.json").read_text())
    assert len(records) == 1088 and [row["vector_index"] for row in records] == list(range(1088))
    assert values["scores_sha256"] == digest(ROOT / "results/scores.json")
    assert (values["subjects"], values["nonanchor_representations"], values["representation_width"], values["score_comparisons"]) == (64, 1024, 1536, 4096)
    assert values["analysis_status"] == "post-run implementation of prespecified descriptive endpoints; no primary retuning"
    anchors = {row["id"]: row for row in records if row["method"] == "singleton"}
    assert len(anchors) == 64
    nonanchors = [row for row in records if row["method"] != "singleton"]
    l2 = values["l2_records"]
    assert len(l2) == len(nonanchors) == 1024
    for row, measured in zip(l2, nonanchors, strict=True):
        assert set(row) == {"vector_index", "anchor_vector_index", "id", "side", "schedule", "method", "l2"}
        assert all(row[key] == measured[key] for key in ("vector_index", "id", "side", "schedule", "method"))
        assert row["anchor_vector_index"] == anchors[row["id"]]["vector_index"]
        assert type(row["l2"]) in (int, float) and math.isfinite(row["l2"]) and row["l2"] >= 0
    assert len(values["l2_groups"]) == 16 and len(values["score_groups"]) == 64
    expected_l2_keys = {(side, schedule, method) for side in SIDES for schedule in SCHEDULES for method in METHODS}
    assert {(row["side"], row["schedule"], row["method"]) for row in values["l2_groups"]} == expected_l2_keys
    assert {(row["side"], row["schedule"], row["method"], row["probe"]) for row in values["score_groups"]} == {(*key, probe) for key in expected_l2_keys for probe in PROBES}
    for side, schedule, method in sorted(expected_l2_keys):
        subset = [row for row in nonanchors if (row["side"], row["schedule"], row["method"]) == (side, schedule, method)]
        assert len(subset) == 64 and {row["id"] for row in subset} == set(anchors)
        distances = [row["l2"] for row in l2 if (row["side"], row["schedule"], row["method"]) == (side, schedule, method)]
        stored = next(row for row in values["l2_groups"] if (row["side"], row["schedule"], row["method"]) == (side, schedule, method))
        assert set(stored) == {"side", "schedule", "method", "n", "mean", "median", "p95", "max"}
        for key, expected in summary(distances).items():
            close(stored[key], expected)
        for probe in PROBES:
            differences, flips = [], 0
            for row in subset:
                assert set(row["scores"]) == set(PROBES)
                actual, anchor = row["scores"][probe], anchors[row["id"]]["scores"][probe]
                assert math.isfinite(actual) and math.isfinite(anchor) and 0 <= actual <= 1 and 0 <= anchor <= 1
                differences.append(abs(actual - anchor))
                flips += (actual > 0.5) != (anchor > 0.5)
            stored = next(row for row in values["score_groups"] if (row["side"], row["schedule"], row["method"], row["probe"]) == (side, schedule, method, probe))
            assert set(stored) == {"side", "schedule", "method", "probe", "n", "mean", "median", "p95", "max", "flips"}
            assert stored["flips"] == flips
            for key, expected in summary(differences).items():
                close(stored[key], expected)
    vectors_path = ROOT / "analysis/vectors.npz"
    vector_checks = 0
    if vectors_path.exists() and not public:
        import numpy as np
        assert values["private_vectors_sha256"] == digest(vectors_path)
        with np.load(vectors_path, allow_pickle=False) as saved:
            matrix = saved["vectors"]
        assert matrix.shape == (1088, 1536)
        for row in l2:
            actual = [float(value) for value in matrix[row["vector_index"]]]
            reference = [float(value) for value in matrix[row["anchor_vector_index"]]]
            assert all(math.isfinite(value) for value in actual + reference)
            close(row["l2"], math.dist(actual, reference))
            vector_checks += 1
    frozen_checked, skipped = {}, []
    for name, count in (("freeze.json", 16), ("amendment-freeze.json", 6)):
        frozen = json.loads((ROOT / name).read_text())
        assert len(frozen["files"]) == count
        checked = 0
        for relative, expected in frozen["files"].items():
            path = ROOT / relative
            if not path.exists() and relative.startswith("source/"):
                skipped.append(relative)
                continue
            assert digest(path) == expected, relative
            checked += 1
        frozen_checked[name] = checked
    assert values["frozen_files_verified"] == {"freeze.json": 16, "amendment-freeze.json": 6}
    return {"status": "passed", "analysis_code_timing": "post-run, prespecified descriptive endpoints",
        "public_l2_records_recounted": 1024, "l2_groups_recounted": 16, "score_groups_recounted": 64,
        "score_comparisons_recounted": 4096, "private_vector_distances_checked": vector_checks,
        "private_vector_parity": "passed" if vector_checks == 1024 else "skipped: private vectors absent or public-only mode",
        "frozen_paths_checked": frozen_checked, "private_frozen_paths_skipped": skipped,
        "descriptive_sha256": digest(ROOT / "results/descriptive.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = check(args.public)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.report:
        if args.report.exists():
            raise FileExistsError("Preserve the existing local descriptive validation report")
        args.report.write_text(rendered)
    print(rendered)
