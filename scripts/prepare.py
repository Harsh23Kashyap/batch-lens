"""Freeze a length-bounded sample without reading source answer labels."""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False, local_files_only=True)
    source = ROOT / "source/released-gsm8k-test.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    counts = {"empty_body": 0, "length": 0, "duplicate_question": 0}
    eligible, questions = [], set()
    for row in sorted(rows, key=lambda row: row["id"]):
        body = row["completion"].split("</think>", 1)[0]
        if body.startswith("<think>"):
            body = body[len("<think>"):]
        if not body.strip():
            counts["empty_body"] += 1
            continue
        instruction = row["instruction"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        prompt = tokenizer.bos_token * 2 + "<｜User｜>" + instruction + "<｜Assistant｜><think>\n" + body + "\n\n"
        token_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not 128 <= len(token_ids) <= 1024:
            counts["length"] += 1
            continue
        question_hash = digest(" ".join(row["instruction"].split()))
        if question_hash in questions:
            counts["duplicate_question"] += 1
            continue
        questions.add(question_hash)
        eligible.append({"id": row["id"], "tokens": token_ids, "length": len(token_ids), "prompt_sha256": digest(prompt), "question_sha256": question_hash, "order_hash": digest(f"batch-lens-v1:{row['id']}")})
    selected = sorted(eligible, key=lambda row: row["order_hash"])[:64]
    if len(selected) != 64:
        raise ValueError(f"Only {len(selected)} eligible cases; do not alter the frozen bounds")
    schedules = {
        "hash": [row["id"] for row in selected],
        "length": [row["id"] for row in sorted(selected, key=lambda row: (row["length"], row["order_hash"]))],
    }
    public = {"source_rows": len(rows), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "exclusions": counts, "eligible": len(eligible), "selected": [{k: v for k, v in row.items() if k != "tokens"} for row in selected], "batch_size": 8, "schedules": schedules, "tokenizer": {"padding_side": tokenizer.padding_side, "pad_token_id": tokenizer.pad_token_id, "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id, "revision": REVISION, "automatic_special_tokens": True, "explicit_bos_count": 2}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "source/selected-inputs.json").write_text(json.dumps(selected, separators=(",", ":")) + "\n")
    (ROOT / "results/sample-manifest.json").write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps({"source_rows": len(rows), "eligible": len(eligible), "selected": len(selected), "exclusions": counts, "length_range": [min(row["length"] for row in selected), max(row["length"] for row in selected)]}))


if __name__ == "__main__":
    main()
