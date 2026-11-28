# Source coverage

Read for this bounded engineering study, 28 November 2026. Text coverage and execution are separate facts.

| Source | Coverage | Execution / use |
|---|---|---|
| [Reasoning Models Know When They’re Right](https://arxiv.org/abs/2504.05419), v1 | All 18 pages, 1,208 layout-text lines through EOF, including references and appendices. No claim of visual inspection of every figure. PDF SHA-256 `c32a216f1eb0d49db8a1c6873e465b0a52e3c67fb15dc3961361cc6edf700504`. | Published probe mechanism and extraction lead. Original multi-model experiments, labels and early-exit evaluation not reproduced. |
| [Released repository](https://github.com/AngelaZZZ-611/reasoning_models_probing/tree/309d790fca62796c9149ec4a65fa295847d49954) | README 219 lines; requirements 11; compute_metrics 91; dataloader 135; get_representation 151; probe_model 42; train_predictor_with_class_weights 250. Each read through EOF. | No declared repository code license. Selected source was read, not copied, imported, executed or redistributed. Independently written adapters implement the stated mathematical operations. |
| `src/test_predictor_with_class_weights.py` | 269 lines acquired; excluded from full-reading claims. The complete source tree was not audited. | Not executed. |
| Released Qwen-1.5B GSM8K test completions | 1,319 records parsed, exact source hash in frozen manifest. Questions and reasoning stay local. | Used label-free prefix lengths, hashes and token IDs. Correctness labels unused. Numeric selection manifest is public. |
| Four author-linked probes | Tensor shapes, finite weights and pinned hashes inspected; safely loaded with `weights_only=True`. | Actual pretrained linear/ReLU probes, no retraining or class-weight probability correction. Weights not redistributed. |
| [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) | Six acquired files pinned by exact bytes/hashes. 3,554,214,621-byte model safetensors; MIT license. | Failed FP16 configuration and prospectively amended BF16 MPS decoder backbone, eager attention, no LM vocabulary projection. The authored tiny-model preflight checks LM/backbone hidden-state parity. |
| Current installed extraction APIs | Installed Transformers / Torch code paths and signatures checked; exact versions recorded in the run. | Differences from the original NF4/CUDA environment remain explicit. |

The official profile, [hhexiy.ai](https://hhexiy.ai/), states that MS/undergraduate supervision is generally unavailable and describes a research-specific exception route. This is not evidence of an opening. Correspondence and graduate-application details remain outside the public repository.
