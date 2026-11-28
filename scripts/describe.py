"""Post-run implementation of the protocol's prespecified descriptive endpoints."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("right", "left")
SCHEDULES = ("hash", "length")
METHODS = ("released", "masked-last", "unmasked-real", "stable")
PROBES = ("gsm8k", "math", "aime", "knowlogic")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summaries(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) != 64 or not np.isfinite(values).all():
        raise ValueError("Expected 64 complete finite descriptive comparisons")
    return {"n": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95, method="linear")), "max": float(values.max())}


def main():
    target = ROOT / "results/descriptive.json"
    if target.exists():
        raise FileExistsError("Preserve an existing descriptive artifact")
    checked = {}
    for name in ("freeze.json", "amendment-freeze.json"):
        frozen = json.loads((ROOT / name).read_text())
        for relative, expected in frozen["files"].items():
            if digest(ROOT / relative) != expected:
                raise ValueError("Changed frozen input: " + relative)
        checked[name] = len(frozen["files"])
    source = ROOT / "results/scores.json"
    records = json.loads(source.read_text())
    anchors = {row["id"]: row for row in records if row["method"] == "singleton"}
    with np.load(ROOT / "analysis/vectors.npz", allow_pickle=False) as saved:
        vectors = np.asarray(saved["vectors"], dtype=np.float64)
    if len(records) != 1088 or len(anchors) != 64 or vectors.shape != (1088, 1536) or not np.isfinite(vectors).all():
        raise ValueError("The completed saved run is incomplete or nonfinite")
    if [row["vector_index"] for row in records] != list(range(1088)):
        raise ValueError("Saved score/vector order changed")
    l2 = []
    for row in records:
        if row["method"] == "singleton":
            continue
        anchor = anchors[row["id"]]
        difference = vectors[row["vector_index"]] - vectors[anchor["vector_index"]]
        l2.append({"vector_index": row["vector_index"], "anchor_vector_index": anchor["vector_index"],
                   "id": row["id"], "side": row["side"], "schedule": row["schedule"], "method": row["method"],
                   "l2": float(np.linalg.norm(difference))})
    l2_groups, score_groups = [], []
    for side in SIDES:
        for schedule in SCHEDULES:
            for method in METHODS:
                group = {"side": side, "schedule": schedule, "method": method}
                part = [row for row in records if all(row[key] == value for key, value in group.items())]
                distances = [row["l2"] for row in l2 if all(row[key] == value for key, value in group.items())]
                l2_groups.append({**group, **summaries(distances)})
                for probe in PROBES:
                    differences = [abs(row["scores"][probe] - anchors[row["id"]]["scores"][probe]) for row in part]
                    flips = sum((row["scores"][probe] > 0.5) != (anchors[row["id"]]["scores"][probe] > 0.5) for row in part)
                    score_groups.append({**group, "probe": probe, **summaries(differences), "flips": flips})
    output = {"analysis_status": "post-run implementation of prespecified descriptive endpoints; no primary retuning",
        "metric": "Euclidean distance from the matching singleton final-layer representation, float64 arithmetic",
        "subjects": 64, "nonanchor_representations": 1024, "representation_width": 1536,
        "score_comparisons": 4096, "scores_sha256": digest(source),
        "private_vectors_sha256": digest(ROOT / "analysis/vectors.npz"), "frozen_files_verified": checked,
        "l2_records": l2, "l2_groups": l2_groups, "score_groups": score_groups,
        "scope": "Descriptive batch-invariance views over the same BF16 run; repeated schedules are not independent subjects. L2 and probe drift do not establish answer correctness."}
    target.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"l2_records": len(l2), "l2_groups": len(l2_groups), "score_groups": len(score_groups),
                      "frozen_files_verified": checked, "sha256": digest(target)}))


if __name__ == "__main__":
    main()
