# Numerical amendment, recorded before the replacement study

## The frozen FP16 run failed

The original protocol, scientific implementation, sample and tests remain unchanged at commit `e8cd9cc`. Its log records 64 singleton anchors and all 32 scheduled batches. Summary construction then raised `ValueError: Scores must have complete matching finite anchors`. The runner wrote vectors and score files only after summary construction, so that failed process left no recoverable vector or per-forward artifact. No primary mean, adapter ranking or successful study result was obtained from it. The original FP16 configuration is numerically infeasible in this local run, not a passing experiment.

The failure log and original freeze are preserved locally. `results/failed-fp16.json` records the failure without invented numeric outcomes.

## Fixed diagnostic

Before running a replacement experiment, the first frozen source row, 1097 (780 tokens), and the first original hash-ordered batch were evaluated with the same model, device, eager attention and input construction. The diagnostic checks a singleton and all four right/left × masked/unmasked forward shapes. It reports finite counts rather than comparing adapter drift or choosing cases by results.

FP16 produced non-finite hidden states at all positions in that diagnostic, including every last-real token. It therefore also produced non-finite CPU probe outputs. BF16 produced zero non-finite hidden values or probe scores in all five matching calls. This localizes the observed failure before the float32 probe calculation. It does not identify the first failing transformer layer or prove a specific overflow mechanism. No `nan_to_num`, clipping, case removal, changed probe weights or shortened sequence is used.

## Prospectively fixed replacement

Run `scripts/run_bfloat16.py` with **BF16 on MPS for every singleton, baseline and extension**, retaining the same pinned model, all 64 subjects, both schedules, batch size eight, both padding sides, four probes and original thresholds. CPU probe arithmetic remains float32. The original frozen files are checked before execution. The new runner, this amendment, the diagnostic script and diagnostic counts are hashed in a separate amendment freeze before the replacement full study.

The replacement also persists private vectors, scores and forward metadata every eight singletons and after each scheduled batch, before computing group summaries. It refuses non-finite vectors or scores immediately and refuses to overwrite an existing result. These changes improve evidence preservation; they do not change the measured quantities. Public CI uses the unchanged scalar checker; an added check verifies the amendment hashes and BF16 environment.

The full-run primary outcome remains unknown when this amendment is committed. Any eventual website and findings must identify the BF16 replacement, preserve the FP16 failure and distinguish this environment from the original paper’s NF4/CUDA runs. Invariance still does not establish correctness, calibration, accuracy or token savings.
