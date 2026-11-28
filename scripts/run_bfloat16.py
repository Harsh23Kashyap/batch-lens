"""Run the prospectively frozen BF16 replacement after the FP16 numerical failure."""

import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batch_lens import drift_summary, mask_layout, primary_decision


def load_probes():
    result = {}
    for name, part in [("gsm8k", "gsm8k-train"), ("math", "math-train"), ("aime", "aime_83_24"), ("knowlogic", "knowlogic-train")]:
        paths = list((ROOT / "source").glob(f"DeepSeek-R1-Distill-Qwen-1.5B_{part}_*.pt"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one pinned {name} probe")
        checkpoint = torch.load(paths[0], weights_only=True, map_location="cpu")
        weights = checkpoint["model"]
        size = weights.get("hidden.weight", weights["output.weight"]).shape[1]
        if size != 1536 or weights["output.weight"].shape[0] != 1:
            raise ValueError(f"Incompatible probe shape: {name}")
        if not all(torch.isfinite(value).all() for value in weights.values()):
            raise ValueError(f"Nonfinite weights: {name}")
        result[name] = {key: value.float() for key, value in weights.items()}
    return result


def probe_scores(features, weights):
    x = torch.from_numpy(np.asarray(features, dtype=np.float32))
    if "hidden.weight" in weights:
        x = F.relu(F.linear(x, weights["hidden.weight"], weights["hidden.bias"]))
    return torch.sigmoid(F.linear(x, weights["output.weight"], weights["output.bias"])).flatten().numpy()


def main():
    frozen = json.loads((ROOT / "freeze.json").read_text())
    for name, expected in frozen["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen file changed: {name}")
    amendment = json.loads((ROOT / "amendment-freeze.json").read_text())
    for name, expected in amendment["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Amended file changed: {name}")
    if (ROOT / "results/scores.json").exists():
        raise FileExistsError("Scored results already exist; do not overwrite a frozen run")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Frozen MPS environment unavailable; no silent backend substitution")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    probes = load_probes()
    sample = json.loads((ROOT / "results/sample-manifest.json").read_text())
    selected = json.loads((ROOT / "source/selected-inputs.json").read_text())
    by_id = {row["id"]: row for row in selected}
    model_path = (ROOT / "analysis/model-path.txt").read_text().strip()
    for name, metadata in frozen["model_files"].items():
        with (Path(model_path) / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != metadata["sha256"]:
            raise ValueError(f"Pinned model input changed: {name}")
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True)
    model = model.to("mps").eval()
    if model.config.hidden_size != 1536:
        raise ValueError("Pinned decoder has the wrong hidden width")
    vectors, records, forward_log = [], [], []
    progress = ROOT / "analysis/bfloat16-progress"
    progress.mkdir(exist_ok=True)

    def checkpoint():
        np.savez_compressed(progress / "vectors.npz", vectors=np.stack(vectors))
        (progress / "records.json").write_text(json.dumps(records, allow_nan=False) + "\n")
        (progress / "forwards.json").write_text(json.dumps(forward_log, allow_nan=False) + "\n")

    def save_vector(row_id, vector, schedule, side, method, batch_id, pad_length, last_index):
        if not np.isfinite(vector).all():
            raise ValueError(f"Nonfinite hidden vector: {row_id}/{schedule}/{side}/{method}")
        index = len(vectors)
        vectors.append(vector)
        scores = {name: float(probe_scores(vector[None], weights)[0]) for name, weights in probes.items()}
        if not all(np.isfinite(score) and 0 <= score <= 1 for score in scores.values()):
            raise ValueError(f"Nonfinite probe output: {row_id}/{schedule}/{side}/{method}")
        records.append({"vector_index": index, "id": row_id, "schedule": schedule, "side": side, "method": method, "batch": batch_id, "length": by_id[row_id]["length"], "padded_length": pad_length, "pooled_index": last_index, "scores": scores})

    def forward(items, side, masked):
        width = max(row["length"] for row in items)
        ids = np.full((len(items), width), sample["tokenizer"]["pad_token_id"], dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(items):
            start = 0 if side == "right" else width - row["length"]
            ids[i, start:start + row["length"]] = row["tokens"]
            mask[i, start:start + row["length"]] = 1
        positions, last = mask_layout(mask)
        args = {"input_ids": torch.from_numpy(ids).to("mps"), "use_cache": False, "return_dict": True}
        if masked:
            args.update(attention_mask=torch.from_numpy(mask).to("mps"), position_ids=torch.from_numpy(positions).to("mps"))
        torch.mps.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            hidden = model(**args).last_hidden_state
            at_end = hidden[:, -1, :].float().cpu().numpy()
            at_real = hidden[torch.arange(len(items), device="mps"), torch.tensor(last, device="mps"), :].float().cpu().numpy()
        torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        forward_log.append({"ids": [row["id"] for row in items], "side": side, "masked": masked, "padded_length": width, "padded_tokens": int(ids.size), "real_tokens": int(mask.sum()), "seconds": elapsed})
        if not np.isfinite(at_end).all() or not np.isfinite(at_real).all():
            (progress / "numerical-failure.json").write_text(json.dumps(forward_log[-1], indent=2) + "\n")
            raise ValueError("Nonfinite pooled representation; preserve progress and stop")
        del hidden, args
        return at_end, at_real, last, width

    started = time.perf_counter()
    for row in selected:
        _, actual, last, width = forward([row], "right", True)
        save_vector(row["id"], actual[0], "singleton", "none", "singleton", -1, width, int(last[0]))
        if len(records) % 8 == 0:
            checkpoint()
    print("64 singleton anchors recorded", flush=True)
    for side in ["right", "left"]:
        for schedule, identifiers in sample["schedules"].items():
            for offset in range(0, len(identifiers), 8):
                items = [by_id[key] for key in identifiers[offset:offset + 8]]
                for masked in [False, True]:
                    at_end, at_real, last, width = forward(items, side, masked)
                    for method, matrix, indices in [
                        ("masked-last" if masked else "released", at_end, [width - 1] * len(items)),
                        ("stable" if masked else "unmasked-real", at_real, last),
                    ]:
                        for i, row in enumerate(items):
                            save_vector(row["id"], matrix[i], schedule, side, method, offset // 8, width, int(indices[i]))
                checkpoint()
                print(f"{side} / {schedule} / batch {offset // 8 + 1} of 8", flush=True)
    runtime = time.perf_counter() - started
    anchors = {row["id"]: row["scores"] for row in records if row["method"] == "singleton"}
    groups = []
    for side in ["right", "left"]:
        for probe in probes:
            for method in ["released", "masked-last", "unmasked-real", "stable"]:
                rows = [row for row in records if row["side"] == side and row["method"] == method]
                summary = drift_summary([anchors[row["id"]][probe] for row in rows], [row["scores"][probe] for row in rows])
                groups.append({"side": side, "probe": probe, "method": method, **summary})
    primary = {row["method"]: row for row in groups if row["side"] == "right" and row["probe"] == "gsm8k"}
    summary = {"primary": {"baseline": primary["released"], "corrected": primary["stable"], **primary_decision(primary["released"], primary["stable"])}, "groups": groups, "subject_count": len(selected), "representations": len(records), "score_count": len(records) * len(probes), "forward_passes": len(forward_log), "item_forwards": sum(len(row["ids"]) for row in forward_log), "padded_tokens": sum(row["padded_tokens"] for row in forward_log), "real_tokens": sum(row["real_tokens"] for row in forward_log), "runtime_seconds_excluding_load": runtime, "model_forward_seconds": sum(row["seconds"] for row in forward_log), "unresolved": 0, "environment": {"python": platform.python_version(), "platform": platform.platform(), "device": "mps", "dtype": "bfloat16", "amendment": "numerical-v1-bfloat16", "attention": "eager", "versions": {name: version(name) for name in ["torch", "transformers", "numpy", "huggingface-hub", "safetensors"]}}}
    np.savez_compressed(ROOT / "analysis/vectors.npz", vectors=np.stack(vectors))
    (ROOT / "results/scores.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")
    (ROOT / "results/forwards.json").write_text(json.dumps(forward_log, indent=2) + "\n")
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["primary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
