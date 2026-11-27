# Does a verifier score depend on its batch companions?

Design recorded 28 November 2026 before model forward passes or scored results. Hashes of this protocol, input selection, probes and implementation will be saved before evaluation.

## Question and scope

The paper extracts a final-layer representation and applies a small correctness probe. The released extraction function pads a batch, forwards only input IDs and selects the last sequence position. On the current pinned tokenizer, padding defaults to the right. Can an explicit attention mask, valid-token positions and final-real-token pooling make those scores agree with the same input evaluated alone?

This is an engineering extension around the published probing mechanism. It does not reproduce the original multi-model accuracy, calibration, intermediate-answer labels, Gemini labelling, NF4/CUDA execution or early-exit token savings. We will not claim the paper's numerical results are invalid. The source function is a lead for this controlled audit; actual behavior is measured in the stated local environment.

The target is batch invariance, not answer correctness. No correctness labels are used to select cases or compute the primary outcome. Probe sigmoid outputs are called scores, not calibrated probabilities or safe acceptance thresholds. A stable score can still be wrong.

## Sources and acquisition

- Full 18-page arXiv:2504.05419v1 was read through EOF, including references and appendices. Local PDF SHA-256 c32a216f1eb0d49db8a1c6873e465b0a52e3c67fb15dc3961361cc6edf700504.
- Official repository AngelaZZZ-611/reasoning_models_probing at 309d790fca62796c9149ec4a65fa295847d49954. The inspected tree has no declared code license. Its selected code is read as evidence, not copied, imported, executed or redistributed. Own code follows the published mathematical probe and an independently written extraction adapter.
- Actual author-released Qwen-1.5B GSM8K test completions: 1,319 source rows, SHA-256 838ca574137d7a06fa814657754f733ecd389871d1ce8cba2ddfd8b567a694f5. Raw questions, reasoning, answer labels and source records remain local.
- Author-linked public probe archive, SHA-256 0d446821b0d8f2f1925bab747fe002dd3da09665bdd994f0c8c230df84a0ac31. Safely load tensor dictionaries with torch.load(weights_only=True). No arbitrary checkpoint code is executed. Original weights remain local; source links, hashes and numeric study outputs may be published with attribution.
- MIT DeepSeek-R1-Distill-Qwen-1.5B at HF revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562. Pin actual downloaded file hashes. Never use a quantized substitute under the original model's name.

## Fixed evaluation sample

For each source row, take the generated reasoning before the first </think>, removing a leading <think> only if present. Exclude an absent/empty reasoning body. Build the same explicit instruction/BOS/user/assistant/think wrapper described by the released extractor, followed by that complete reasoning body and two newlines. The tokenizer's automatic BOS behavior is preserved and recorded, including the explicit duplicated BOS from that extraction path. No answer or correctness label is appended.

Measure full tokenized input length with the pinned tokenizer. Eligible rows have 128–1,024 total tokens, inclusive, and a unique original question. Do not truncate long examples. Sort eligible rows by SHA-256 of `batch-lens-v1:` plus their source row ID, take the first 64, then freeze IDs, content hashes and token lengths. If fewer than 64 exist, report the actual shortfall before running; never change limits in response to scores. Exclusion counts cover missing bodies, length and duplicate questions.

This is a bounded sample of short released reasoning prefixes, not representative of all GSM8K or all reasoning lengths. There is no fitting, development selection or chosen winner. The official source is a test release, but no new population generalization claim follows from that label.

Use two fixed batch schedules of eight: hash order and increasing length with hash tie-breaks. Every selected case appears once in each schedule. The primary padding side is the tokenizer's verified default, right. Left padding is a prespecified secondary stress. Padding length is the longest actual sequence in that batch, not an invented extra pad budget. Always retain the original input and attention mask separately.

## Compared extraction adapters

All adapters use the same pinned backbone, input token IDs, dtype, model evaluation mode and probe weights. The singleton anchor evaluates each input alone with valid attention and positions, then takes its final token.

1. **Released call shape**: padded input IDs only, no attention mask or supplied positions, pool the last sequence position. This independently recreates the relevant call shape; it is not execution of the unlicensed source.
2. **Masked, last position**: explicit mask and cumulative valid-token positions, still pool the last sequence position. This isolates the remaining padded-position selection problem on the right.
3. **Unmasked, real token**: input IDs only, pool the original input's last real token. Causality makes trailing padding different from leading padding; both sides remain visible.
4. **Masked, real token**: explicit mask and cumulative valid-token positions, pool the original input's final real token. This is the proposed adapter.

For each padded batch, one unmasked and one masked backbone pass may supply their two pooling choices. This reuses identical arithmetic without pretending it is four model invocations. Record actual forward passes, item evaluations, padded-token work and representation/score counts separately. For left padding, the final real index is the rightmost mask value of one; for right padding it is length minus one. Reject all-zero masks and non-binary/discontiguous padding in the helper contract.

Use the decoder backbone without the unused LM vocabulary projection. Its final hidden state is the representation under study; test model/LM backbone parity on an authored tiny preflight if feasible. Do not substitute sentence embeddings or output log-probabilities for a hidden state. Load in FP16 on MPS, eager attention, use_cache=False, fixed seed zero and eval/inference mode. The probe operates on float32 CPU representations. Record exact Python/Torch/Transformers/tokenizer versions. Hardware/dtype/library differences from the original experiment are explicit.

The GSM8K-trained probe is primary. MATH-, AIME- and KnowLogic-trained probes are fixed secondary views over the same saved representations. Use published tensor shapes and the paper's linear or two-layer ReLU formula, with no retraining, probability reweighting, temperature scaling or threshold tuning. Class-weight metadata is retained as source metadata, not silently used as a new calibration transform.

## Primary outcome and failure rule

For each case/schedule, compute absolute sigmoid-score difference from its singleton anchor. The primary population is 64 cases × two schedules at right padding with the GSM8K probe. Report mean, median, p95 and maximum absolute difference for every adapter, and exact flips at score >0.5 relative to its singleton. The denominator is 128 paired scheduled evaluations per adapter; subjects are 64 repeated cases, not 128 independent people/problems.

The extension passes its finite engineering target only if its mean absolute drift is at most 0.01, and at most 10% of the released-call-shape mean drift. If baseline drift is below 0.001, call the improvement question uninformative even if both are stable. Any missing forward/result remains unresolved and prevents a pass. No p-value or population confidence interval is computed over this constructed batching experiment.

Left padding, each secondary probe, bucketed versus hash batches, representation L2 differences, score flips and actual forward timings are descriptive secondary analyses. Timing includes recorded synchronization and reflects one local run, not serving throughput or a hardware-general speedup. No favorable secondary can replace a failed primary. Keep every case, including instability under the corrected adapter; do not tune tolerance or choose a different probe after seeing results.

## Validation, application and publication

Meaningful tests cover left/right/empty masks, pooled-position identity, all-real and singleton cases, malformed masks and the linear/MLP formulas against an independently written NumPy calculation. A separate result checker recomputes probe scores from local saved vectors and source tensor weights, then recounts all public numeric rows, drift summaries, flips and the primary decision. It verifies the frozen hashes, sample uniqueness, batch coverage, padding lengths and exact last-real indices. Public CI can recount numeric outputs without downloading a model; full vector/probe parity remains a separate locally reproduced check.

The proposed website, Batch Lens, will show real saved score changes, a batch-length ribbon, pooling positions, four adapters, both padding sides and all four probes. A separate authored mask sandbox demonstrates indexing, without claiming browser model inference. Any animation is finite and labelled; numeric diagrams are derived from actual lengths/scores. Source, methods, negative cases and machine-readable exports remain accessible. UI, Unslop, Clean Slop, Humanizer, native browser QA, whole-document accessibility checks and dated performance tests precede publication.

The per-project public allowlist excludes model/probe binaries, source code copies, raw questions/reasoning, private vectors, PDFs, QA probes/screenshots, credentials and application/correspondence documents. All public work credits Codex assistance. He He's official page says MS supervision is generally unavailable but permits a compelling research-specific exception; this does not create a position. Preserve the exception route, omit unverified application/SOP claims and send no email automatically.
