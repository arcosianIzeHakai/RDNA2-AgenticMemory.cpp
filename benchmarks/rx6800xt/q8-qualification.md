# Q8 long-context qualification

![Q8 long-context qualification chart](q8-qualification.png)

[Vector chart (SVG)](q8-qualification.svg) · [Source data (JSON)](q8-qualification.json)

This report captures three direct 500,000-context load and inference passes using Q8_0 weights and q8_0/q8_0 KV, plus three separate workload smoke-test results. “Three direct 500K passes” applies only to the first three rows. The other rows are not 500K passes, and the two Stage 1 failures are not represented as model-load failures.

## Test conditions

- Reference system: RX 6800 XT 16 GB, Ryzen 7 7800X3D, 16 GB system RAM.
- Shared settings: 8 CPU threads, batch 512, maximum output 32,768, Flash Attention, SSD cache enabled.
- Direct 500K runs: `--load-mode dio`, `-ub 64`, `GGML_CUDA_NO_PINNED=1`, Q8_0 weights, q8_0/q8_0 KV, and 500,000 allocated context.
- The three 1M-family profiles were separately permitted and verified to load, infer, and use the SSD cache through the protected `11454` route at 500,000 context under the resource guard.
- Prefill/decode and load figures in the first three rows are the direct-run measurements. The protected-route check is a separate pass; it does not mean every metric in the table was measured inside Msty.
- “Not recorded” is used where the run record did not provide a metric.

## Model metrics and outcomes

| Model | Weight | KV K/V | Context | NGL | mmproj | Load | Peak working set | Prefill | Decode | Result |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `empero-ai_Qwythos-9B-v2-Q8_0.gguf` | Q8_0 | q8_0/q8_0 | 500,000 | 22 | none | 12.4 s | 7.64 GB | 43.05 tok/s | 14.41 tok/s | Direct load/inference pass; cache clean |
| `Qwen3.5-9B-Claude-3xMerge-UNCENSORED-heretic.Q8_0.gguf` | Q8_0 | q8_0/q8_0 | 500,000 | 22 | BF16 | 16.1 s | 7.55 GB | 74.75 tok/s | 14.64 tok/s | Direct load/inference pass; cache clean |
| `Qwythos-9B-Claude-Mythos-5-1M-uncensored-heretic-Q8_0.gguf` | Q8_0 | q8_0/q8_0 | 500,000 | 21 | BF16 | 16.8 s | 7.97 GB | 57.23 tok/s | 14.03 tok/s | Direct load/inference pass; cache clean |
| `B1-9B.Q8_0.gguf` | Q8_0 | q8_0/q8_0 | 262,144 | 99 | not recorded | not recorded | not recorded | not recorded | 40.87 tok/s | Loaded and ran; Stage 1 calculation score was 3/13 exact rubric fields |
| `DeepSeek-V4-Pro-Qwen3.5-9B-Tema_Q-Abliterated.Q8_0.gguf` | Q8_0 | q8_0/q8_0 | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | 41.07 tok/s on cached request 2 | Stage 1 workload failed; the tool bridge reported zero tool errors |
| `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-q8_0.gguf` | Q8_0 | q8_0/q8_0 | not recorded | not recorded | not recorded | not recorded | not recorded | not recorded | 40.19 tok/s on request 1 | Requests 1–2 completed; this record does not establish a complex-workload pass |

## Workload and cache evidence for the other three rows

| Model | Request evidence | Outcome |
| :--- | :--- | :--- |
| B1-9B | Cold request 1 processed 29,830 new tokens. Request 2 reused 29,826 cached tokens and had 2.22 s TTFT. | Stage 1 returned 3/13 exact rubric fields. The model was retained; this is a workload failure, not a load failure. |
| DeepSeek Tema_Q Abliterated | Cold request 1 processed 29,890 tokens with 33.85 s TTFT. Request 2 reported a 30,031-token cached hit, 2.09 s TTFT, and 41.07 tok/s. | Stage 1 failed. `tool_errs=0`; the run record does not attribute the failure to a tool execution error. |
| DeepSeek uncensored Heretic | Cold request 1 processed 29,894 tokens at 40.19 tok/s decode. Request 2 hit a 29,890-token checkpoint with 2.39 s TTFT and `tool_errs=0`. | Requests 1–2 completed. No complex-workload result was recorded. |

## Preset and policy state reported for this run

The saved global profile uses Q8_0 weights, q8_0/q8_0 KV, temperature 0.4, maximum output 32,768, `ub=64`, `load-mode=dio`, and `checkpoint-min-step=8192`. The three 1M-family models use 500,000 context with NGL 22/22/21; Mellum2.1 uses 131,072, and the other 28 listed models use 262,144. The profile and cache policy were reported saved in `models-preset.ini`, `profiles.json`, `msty.cloud.db`, and `policy.json`, with 32 eligible models and SSD caching enabled.

The reported implementation checks were 63 agent-tool tests and 6 policy-refresh tests passing. These are software checks, separate from the per-model inference outcomes above.

## Interpretation

These results establish direct 500K Q8 load/inference/cache passes for the first three models. They do not establish that all six completed the same complex workflow, that the entire 500K context was populated, or that the remaining models passed complex-workload qualification. The two Stage 1 failures are retained as model/workload outcomes; the separate cache-hit evidence shows that those failures are not cache misses.
