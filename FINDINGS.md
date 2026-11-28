# Batch Lens: measured findings

The documented **BF16 replacement** met the original finite batch-invariance target: right-padding mean absolute GSM8K-probe score drift changed from **0.0882707224 to zero** across 128 scheduled evaluations of 64 subjects. The original FP16/MPS run failed numerically and is not a successful result. Both the original freeze and the prospective replacement freeze are preserved.

The ablation is as important as the headline: **pooling the last real token without a mask also gave zero observed right-padding drift**. The experiment therefore supports final-real-token pooling on that side; it does not show that an attention mask is necessary for trailing padding in this causal decoder. With leading padding, explicit masking and valid positions reduced but did not eliminate drift.

## Inputs and execution

The released GSM8K test file has 1,319 completions. Of these, 449 full constructed prefixes meet the fixed 128–1,024-token rule; 870 are excluded for length and none for empty reasoning or duplicate questions. The first 64 eligible rows under a predeclared hash rule were frozen before scores. Their lengths range from 488 to 1,021 tokens. No truncation or correctness-based selection is used. Input construction preserves the released extractor’s explicit wrapper and tokenizer BOS behavior.

The actual model is MIT DeepSeek-R1-Distill-Qwen-1.5B, revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, with the downloaded 3,554,214,621-byte safetensors file hash verified. The BF16 replacement uses MPS, eager attention, evaluation/inference mode and no KV cache. The LM vocabulary projection is omitted; the final decoder hidden state is the measured representation. A tiny authored model preflight checked decoder/LM hidden-state parity.

Four actual author-released pretrained probe tensors are used: GSM8K, MATH and AIME ReLU MLPs, and a KnowLogic linear probe. They operate in float32 on saved decoder representations. Their sigmoid outputs are scores, not newly calibrated probabilities. Class-weight training metadata is not applied as an invented probability transform. All prefixes here come from the same GSM8K release; the other training-set probes are fixed secondary views.

There are 128 actual backbone forwards, 576 item evaluations, 1,088 saved vectors and 4,352 probe scores. The two pooling choices share each masked or unmasked forward. Token work is 512,626 padded positions versus 464,130 real-token positions. Forward time sums to 710.53s; the full loop takes 830.87s excluding model load and including private progress preservation. This is one shared local Mac run, not isolated serving throughput or a speed comparison.

## Fixed primary and ablations

Absolute drift is measured against the same input evaluated alone with valid attention and positions. Each adapter has 64 cases × two fixed schedules, not 128 independent subjects. A flip compares score >0.5 with its singleton; it is not a safety decision or observed correctness change.

| Right padding, GSM8K probe | Mean drift | p95 | Maximum | Threshold flips / 128 |
|---|---:|---:|---:|---:|
| Released call shape: IDs only, last column | 0.08827072 | 0.25365089 | 0.32069731 | 0 |
| Mask + valid positions, last column | 0.08906461 | 0.18915892 | 0.21647877 | 6 |
| IDs only, last real token | 0 | 0 | 0 | 0 |
| Mask + valid positions, last real token | 0 | 0 | 0 | 0 |

The target requires corrected mean drift ≤0.01, at least 90% mean-drift reduction, an informative baseline and no missing result. All conditions hold in the BF16 replacement. Zero is the exact observed saved-score difference in this run, not a proof of hardware-independent numerical identity. The baseline had no primary 0.5 flips despite its nonzero drift; no acceptance failure is inferred from that result.

Masking while still pooling a padded right-hand position does not fix the indexing problem. It changes the wrong-position score and produces six crossings in this fixed diagnostic. Trailing padding follows real tokens in causal attention, explaining why pooling the real token without a mask can already agree with the singleton.

## Prespecified secondary views

| Probe | Right released mean | Right corrected mean | Left released mean | Left corrected mean | Left corrected max |
|---|---:|---:|---:|---:|---:|
| GSM8K | 0.08827072 | 0 | 0.10443504 | 0.00164849 | 0.01559925 |
| MATH | 0.03478949 | 0 | 0.03478462 | 0.00127558 | 0.00501025 |
| AIME | 0.29908439 | 0 | 0.04970535 | 0.00199384 | 0.01538062 |
| KnowLogic | 0.11695789 | 0 | 0.06375170 | 0.00279203 | 0.01014823 |

All four right-padding real-token ablations have zero saved-score drift. On the left, the final real token is already the last column; the two unmasked pooling variants therefore agree with each other, as do the two masked variants. Corrected left-padding drift remains nonzero. AIME’s released right-padding shape has 64/128 crossings, while the primary GSM8K shape has zero. Those are secondary score diagnostics on GSM8K prefixes, not accuracy or calibration estimates. Every one of the 32 summaries remains available in JSON and the app.

## Representation and schedule diagnostics

Post-run reporting implements the protocol’s prespecified representation-L2 and per-schedule diagnostics. The analysis code was written after the model run; it is not described as pre-frozen. It changes no input, score, primary target or recorded model output.

| Pooling adapter | Right mean vector L2 | Left mean vector L2 |
|---|---:|---:|
| Released call shape | 79.400035 | 61.943589 |
| Mask + last position | 24.587639 | 1.429831 |
| No mask + real token | 0 | 61.943589 |
| Mask + real token | 0 | 1.429831 |

Each value pools both fixed schedules, with 128 repeated-subject evaluations per cell. Right-padding real-token vectors matched the singleton vectors exactly in the saved run, so zero score drift there is accompanied by vector identity. Left corrected representations remain different. Raw Euclidean distance depends on the hidden-feature scale and is not a semantic-distance or correctness measure.

`results/descriptive.json` retains 1,024 per-vector distances, sixteen side/schedule/adapter L2 groups and sixty-four side/schedule/adapter/probe score groups. A separate checker independently reproduces every private distance with Python `math.dist`, all 4,096 scheduled probe comparisons and all group summaries. Public CI recounts the numeric derivatives and explicitly skips raw-vector parity when those private vectors are absent. The preserved local validation report records the actual complete check. Both original freezes still match.

## Numerical failure and amendment

The original FP16 process logged all singleton anchors and scheduled batches, then rejected non-finite scores during aggregation. Because its persistence occurred after that step, no original vectors, per-forward metadata or usable score artifact survived. The failure log and freeze are retained locally; results/failed-fp16.json states that gap.

A fixed diagnostic on the first frozen case and its original first batch compared five forward shapes. All FP16 hidden values were non-finite, including the real pooled tokens. The same BF16 calls had zero non-finite hidden values or probe scores. This places the observed failure before the float32 probe. It does not identify a particular transformer layer or establish the exact arithmetic cause.

The replacement dtype, unchanged subjects/schedules/targets and progress persistence were committed at `08464d6` before the replacement full study. The original protocol/code files remain unchanged at `e8cd9cc`. No clipping, dropped case, new probe, shortened input or outcome-based tolerance was introduced. The successful result belongs to that explicit BF16 amendment, not the failed original environment.

## Independent checks and limits

The independent scalar checker recounts 192 summary cells, every pooling index and scheduled tuple, all 128 ordered forward records and their token totals, 1,088 vectors’ public score rows, all 32 groups and the primary conditions. A separate float64 NumPy implementation reproduces all 4,352 probe scores from the private saved vectors and pinned tensor weights within 2e-6. All 16 original and six amendment file hashes match. There are zero observed validation differences.

Public CI can repeat the saved-data recount and five NumPy core tests without weights, original text or a GPU. The local vector/probe parity and two Torch/tiny-model preflight tests remain separately recorded evidence. No original-paper accuracy, label-generation, multi-model calibration, early-exit decisions, NF4/CUDA run or token saving is reproduced. No correctness labels enter this study.

This is an engineering preflight for a verifier extraction adapter on short released prefixes, one pinned backbone and one BF16/MPS environment. It does not prove the paper’s numerical results wrong, guarantee a stable verifier is correct, or establish a new probing method. The next test should vary dtype/hardware under a prospective protocol, then evaluate correctness and calibration on a separately labelled set. That follow-up is not implemented here.

The browser application replays the actual scores and demonstrates indexing in a clearly authored sandbox. Raw questions, reasoning, checkpoint weights and hidden vectors are not public. Harsh Kashyap and Codex produced this independent work; the original authors have not reviewed or endorsed it.
