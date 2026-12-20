# Batch Lens

An actual hidden-state extraction experiment and a browser replay inspired by Zhang et al., [*Reasoning Models Know When They’re Right*](https://arxiv.org/abs/2504.05419v1).

**Measured result, after an explicit numerical amendment:** in the BF16 replacement, right-padding mean absolute GSM8K-probe score drift fell from **0.088271 to zero** when pooling the last real token with valid attention/positions. Pooling that token without a mask also had zero observed drift on the right. The original FP16/MPS run failed numerically and remains recorded as failed.

[Findings](FINDINGS.md) · [Original protocol](PROTOCOL.md) · [Numerical amendment](AMENDMENTS.md) · [Source coverage](SOURCE_COVERAGE.md) · [Interactive replay](https://harsh23kashyap.github.io/batch-lens/)

The target is agreement with a singleton score. This experiment does not establish answer correctness, calibrated probabilities, safe acceptance, the paper’s accuracy or early-exit token savings. A consistent probe can still be wrong.

## What actually ran

- The pinned MIT DeepSeek-R1-Distill-Qwen-1.5B decoder, four actual author-released pretrained probes and 64 full reasoning prefixes from the released GSM8K test file.
- Two fixed schedules of eight, right and left padding, and four extraction adapters. No correctness labels selected cases or entered the primary calculation.
- 128 backbone forwards, 576 item evaluations, 1,088 saved hidden vectors and 4,352 probe scores. Masked/unmasked passes each supply two pooling choices; these are not four separate backbone calls.
- A separate scalar checker recounts all 32 summaries, coverage, pooling indices, forward identity and token work. Local float64 NumPy calculations independently reproduce all 4,352 CPU probe scores within 2e-6. Seven core/probe/tiny-decoder preflight tests passed before the original freeze.

The paper and selected extraction source were read through the coverage stated in SOURCE_COVERAGE.md. The unlicensed released implementation is not copied or executed. The adapters and probe calculation are independently written. Original questions/reasoning, weights, vectors, PDFs and private QA stay local.

## Recount the public results

Python 3.12+ and Node are sufficient for the saved-data path; no model or GPU is needed.


For the commands below, first use the isolated research checkout described in the [reproduction guide](presentation/REPRODUCING.md). This branch also contains maintained website and publishing changes.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-check.txt
.venv/bin/python -m unittest discover -s tests -p test_core.py -v
.venv/bin/python scripts/check_results.py
.venv/bin/python scripts/check_amendment.py
.venv/bin/python scripts/check_descriptive.py --public
.venv/bin/python website/build.py
.venv/bin/python scripts/check_site.py
node --check website/dist/app.js
python3 -m http.server 8860 --directory website/dist
```

The frozen scalar checker writes a new ephemeral `results/validation.json`. In a public checkout it correctly reports private vector parity unavailable. The website uses the preserved `results/local-validation.json`, which records the actual local vector/probe check; the public recount does not overwrite that evidence. Public CI runs the five NumPy core tests and the saved-data checks. The two Torch/probe/backbone tests are a separately recorded local preflight.

## Repeat actual model evaluation

The recorded full environment is pinned in `requirements.txt`: Python 3.12.12, Torch 2.15.0, Transformers 5.24.1 and NumPy 2.5.5. The original implementation and sample were committed at `e8cd9cc`; the prospective BF16 replacement at `08464d6`. The original 16 file hashes and six amendment hashes remain unchanged. The model revision and all six model-file hashes are pinned in `freeze.json`.

Acquire the original artifacts through `scripts/acquire.py`, respecting their source terms, and reconstruct the frozen selection with `scripts/prepare.py`. Raw text and author probe tensors are acquired locally, not redistributed. Use a separate results directory/checkout for a new measured run; both runners refuse to overwrite the saved scores. The recorded replacement requires MPS and BF16 and makes no silent CPU, model or quantization substitution. Cross-platform numerical equivalence has not been tested.

The original FP16 runner is preserved for provenance and is known to fail numerically in this environment. The replacement persists private progress before aggregation and stops on any non-finite pooled value. AMENDMENTS.md explains the change and the fixed finite-count diagnostic. Do not silently edit either freeze, drop a failed case or replace a failed primary with a secondary probe.

The separately implemented post-run descriptive analysis reports representation L2 and per-schedule score drift, as prespecified in the protocol. Its independent checker recounts all 1,024 private vector distances locally and the numeric derivatives in public CI; it does not retune the primary. See `results/descriptive.json` and `results/descriptive-validation-local.json`.

## The application

Batch Lens selects the actual case, companions, padding side and probe. It shows singleton/adapter scores, all 32 summaries, the full paired scatter and a JSON export. An authored mask sandbox demonstrates indices and valid-token positions without generating a model score. A finite pooling animation has explicit replay and motion-off controls. Exact values and source hashes remain accessible outside the figures.

Harsh Kashyap built this independent study. The paper’s authors have not reviewed or endorsed it. Own code is MIT; licenses and source boundaries are in THIRD_PARTY_NOTICES.md. Deployment, accessibility and performance are recorded separately in QUALITY.md when verified.
