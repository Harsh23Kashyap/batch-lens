"""Acquire pinned public research inputs locally; never export their text or weights."""

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, path, expected):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response, path.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
    if checksum(path) != expected:
        raise ValueError(f"Pinned input hash differs: {path.name}")


def main():
    (ROOT / "source").mkdir(exist_ok=True)
    (ROOT / "analysis").mkdir(exist_ok=True)
    download("https://raw.githubusercontent.com/AngelaZZZ-611/reasoning_models_probing/309d790fca62796c9149ec4a65fa295847d49954/initial_cot/DeepSeek-R1-Distill-Qwen-1.5B_gsm8k-test_rollout_temperature0.6.jsonl", ROOT / "source/released-gsm8k-test.jsonl", "838ca574137d7a06fa814657754f733ecd389871d1ce8cba2ddfd8b567a694f5")
    archive = ROOT / "source/probes-download.bin"
    download("https://drive.google.com/uc?export=download&id=140GPBMca27-hAL5P8phK_jl2O9mReqo8", archive, "0d446821b0d8f2f1925bab747fe002dd3da09665bdd994f0c8c230df84a0ac31")
    probes = {}
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            if member.isfile() and member.name.startswith("probe_collection/DeepSeek-R1-Distill-Qwen-1.5B_") and member.name.endswith(".pt"):
                path = ROOT / "source" / Path(member.name).name
                path.write_bytes(handle.extractfile(member).read())
                probes[path.name] = checksum(path)
    if len(probes) != 4:
        raise ValueError("Expected exactly four author-released probes")
    model = Path(snapshot_download("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", revision=REVISION, allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE"], token=False))
    (ROOT / "analysis/model-path.txt").write_text(str(model) + "\n")
    files = {path.name: {"sha256": checksum(path), "bytes": path.stat().st_size} for path in sorted(model.iterdir()) if path.is_file()}
    (ROOT / "analysis/model-files.json").write_text(json.dumps({"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "revision": REVISION, "files": files, "probes": probes}, indent=2) + "\n")
    print("Pinned source, four probes and model hashes verified; all inputs remain local")


if __name__ == "__main__":
    main()
