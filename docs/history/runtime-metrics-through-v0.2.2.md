# Historical runtime measurements through v0.2.2

These are the earlier published measurements and preset generations, preserved with their original scope. They are not current-build qualification results. [Current reports](../../README.md#current-build-and-measured-results).

## Rolling response TTFT and token results

Live rolling-cache follow-up TTFT: Huihui Qwythos 2.026 s, PINQWEN 2.101 s, Qwen2.5 Instruct 5.321 s, Qwythos standard 2.049 s, Qwythos Heretic 1.907 s, GLM Q4_K_S 6.458 s.

After reload, SSD rolling-cache follow-up TTFT: Huihui Qwythos 3.233 s, PINQWEN 3.305 s, Qwen2.5 Instruct 7.760 s, Qwythos standard 3.098 s, Qwythos Heretic 3.061 s, GLM Q4_K_S 11.130 s.

Each row below is one measured response. TTFT is request-to-first client-observed generated delta; empty role and host-generated tool-ID-only events are excluded. Prefill includes synchronous snapshot I/O inside the native prompt-processing timer. Cache sources are listed below each table.

## Initial tool request

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 55 | 282.63 t/s | 123 | 70.20 t/s | 1.616 s | 28,875 |
| PINQWEN | 54 | 287.60 t/s | 101 | 73.44 t/s | 1.399 s | 28,875 |
| Qwen2.5 Instruct | 50 | 72.72 t/s | 38 | 25.15 t/s | 4.700 s | 28,616 |
| Qwythos standard | 52 | 285.26 t/s | 89 | 70.63 t/s | 1.502 s | 28,901 |
| Qwythos Heretic | 54 | 302.58 t/s | 121 | 74.91 t/s | 1.403 s | 28,952 |
| GLM Q4_K_S | 1,194 | 148.84 t/s | 27 | 19.27 t/s | 14.179 s | 34,480 |

Cache source: Huihui Qwythos — ssd; PINQWEN — ssd; Qwen2.5 Instruct — ssd; Qwythos standard — ssd; Qwythos Heretic — ssd; GLM Q4_K_S — ssd.

## Answer after the real tool result

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 55 | 57.22 t/s | 62 | 70.10 t/s | 1.230 s | 29,052 |
| PINQWEN | 54 | 57.09 t/s | 80 | 73.64 t/s | 1.248 s | 29,029 |
| Qwen2.5 Instruct | 53 | 20.77 t/s | 16 | 25.21 t/s | 2.847 s | 28,703 |
| Qwythos standard | 52 | 45.01 t/s | 117 | 70.81 t/s | 1.404 s | 29,041 |
| Qwythos Heretic | 54 | 59.75 t/s | 84 | 75.12 t/s | 1.157 s | 29,126 |
| GLM Q4_K_S | 36 | 12.15 t/s | 17 | 19.26 t/s | 3.296 s | 35,700 |

Cache source: Huihui Qwythos — live; PINQWEN — live; Qwen2.5 Instruct — live; Qwythos standard — live; Qwythos Heretic — live; GLM Q4_K_S — live.

## Live rolling-cache follow-up

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 26 | 15.52 t/s | 76 | 70.19 t/s | 2.026 s | 29,168 |
| PINQWEN | 26 | 14.97 t/s | 110 | 73.19 t/s | 2.101 s | 29,162 |
| Qwen2.5 Instruct | 24 | 4.83 t/s | 16 | 24.61 t/s | 5.321 s | 28,771 |
| Qwythos standard | 26 | 15.32 t/s | 64 | 70.29 t/s | 2.049 s | 29,209 |
| Qwythos Heretic | 26 | 16.24 t/s | 88 | 75.10 t/s | 1.907 s | 29,263 |
| GLM Q4_K_S | 17 | 2.80 t/s | 15 | 19.33 t/s | 6.458 s | 35,752 |

Cache source: Huihui Qwythos — live; PINQWEN — live; Qwen2.5 Instruct — live; Qwythos standard — live; Qwythos Heretic — live; GLM Q4_K_S — live.

## Auxiliary chat-title response

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 23 | 63.30 t/s | 130 | 77.30 t/s | 0.401 s | 0 |
| PINQWEN | 23 | 55.29 t/s | 104 | 79.88 t/s | 0.420 s | 0 |
| Qwen2.5 Instruct | 21 | 10.00 t/s | 3 | 71.97 t/s | 2.130 s | 0 |
| Qwythos standard | 49 | 118.93 t/s | 231 | 76.54 t/s | 0.448 s | 0 |
| Qwythos Heretic | 100 | 209.84 t/s | 435 | 81.91 t/s | 0.514 s | 0 |
| GLM Q4_K_S | 15 | 6.37 t/s | 6 | 45.02 t/s | 2.376 s | 0 |

Cache source: Huihui Qwythos — none; PINQWEN — none; Qwen2.5 Instruct — none; Qwythos standard — none; Qwythos Heretic — none; GLM Q4_K_S — none.

## SSD rolling-cache follow-up after reload

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 105 | 54.01 t/s | 72 | 70.49 t/s | 3.233 s | 29,187 |
| PINQWEN | 139 | 66.71 t/s | 57 | 73.02 t/s | 3.305 s | 29,181 |
| Qwen2.5 Instruct | 41 | 9.02 t/s | 16 | 25.39 t/s | 7.760 s | 28,790 |
| Qwythos standard | 93 | 49.43 t/s | 66 | 70.38 t/s | 3.098 s | 29,228 |
| Qwythos Heretic | 117 | 61.10 t/s | 59 | 74.30 t/s | 3.061 s | 29,282 |
| GLM Q4_K_S | 29 | 4.29 t/s | 15 | 19.31 t/s | 11.130 s | 35,768 |

Cache source: Huihui Qwythos — ssd; PINQWEN — ssd; Qwen2.5 Instruct — ssd; Qwythos standard — ssd; Qwythos Heretic — ssd; GLM Q4_K_S — ssd.

## Original first request — no cached tokens

These recorded historical first requests reused zero tokens while snapshot construction was enabled. They are **not SSD-disabled controls**. The four 9B models then used q4_0/q3_1 and Qwen2.5 KVarN4/3; current presets use q4_0/q4_0 and KVarN4/4. GLM remains KVarN2/2. These are different preset generations, not a controlled before/after kernel benchmark.

| Model | New tokens prefilled | Prefill | Generated tokens | Decode |
|---|---:|---:|---:|---:|
| Huihui Qwythos | 29,161 | 429.29 t/s | 94 | 69.83 t/s |
| PINQWEN | 29,162 | 439.45 t/s | 104 | 72.64 t/s |
| Qwen2.5 Instruct | 28,483 | 401.75 t/s | 14 | 29.76 t/s |
| Qwythos standard | 29,187 | 423.72 t/s | 98 | 69.96 t/s |
| Qwythos Heretic | 29,237 | 455.60 t/s | 117 | 73.40 t/s |
| GLM Q4_K_S | 35,490 | 299.87 t/s | 12 | 21.39 t/s |

## Historical Windows model preset catalog (v0.2.2)

The Windows portable launcher now includes **32 configured per-model Q8_0
profiles**, exported from the saved model settings in
[`packaging/windows/presets/models.json`](../../packaging/windows/presets/models.json).
One is configured at 131,072 context, 28 at 262,144, and three at 500,000.
All use q8_0/q8_0 KV, temperature 0.4, eight CPU threads and 32,768 maximum
output tokens. The catalog preserves each model's GPU-layer count and required
projector filename. All 32 models were loaded at their configured settings.
That load coverage does not imply that every model passed the same workload;
the recorded accuracy outcomes remain separate.

### Historical v0.1.9 six-model Q8 qualification sample

This six-model table is the earlier benchmark sample, not the current portable
launcher catalog. Those six presets used Q8_0 weights and q8_0/q8_0 KV,
temperature 0.4, maximum output 32,768, batch 512, micro-batch 64, eight
CPU/batch threads, `load-mode=dio`, and enabled SSD caching. The first three
use directly measured 500,000-context profiles. The other three use the
reported 262,144-context profile; their chart rows have separate workload-test
scope.

| Model | Weights | K / V | Preset context | NGL | Vision |
|---|---|---|---:|---:|---|
| Qwythos v2 9B | Q8_0 | q8_0 / q8_0 | 500,000 | 22 | No |
| Qwen3.5 9B 3xMerge Heretic | Q8_0 | q8_0 / q8_0 | 500,000 | 22 | BF16 projector |
| Qwythos Mythos 1M Heretic | Q8_0 | q8_0 / q8_0 | 500,000 | 21 | BF16 projector |
| B1 9B | Q8_0 | q8_0 / q8_0 | 262,144 | 99 | No |
| DeepSeek Tema_Q Abliterated 9B | Q8_0 | q8_0 / q8_0 | 262,144 | 99 | No |
| DeepSeek Uncensored Heretic 9B | Q8_0 | q8_0 / q8_0 | 262,144 | 99 | No |

The chart and [detailed Q8 report](../../benchmarks/rx6800xt/q8-qualification.md) distinguish measured load, memory, prefill and decode values from metrics not captured. The workload smoke tests are not all complex-workload passes. No result is inferred for an unmeasured field.

## Historical v0.1.8 Q4/KVarN presets

These are the earlier v0.1.8 preset values and benchmark context; they are preserved for historical comparison. They are not the v0.1.9 release presets.

| Model | Weight quantization | K / V | Micro-batch | Context | Threads |
|---|---|---|---:|---:|---:|
| Huihui Qwythos | Q4_K | q4_0 / q4_0 | 16 | 750,000 | 8 |
| PINQWEN | Q4_K_S | q4_0 / q4_0 | 16 | 750,000 | 8 |
| Qwen2.5 Instruct | Q4_K_S | kvarn4 / kvarn4 | 64 | 750,000 | 8 |
| Qwythos standard | Q4_K_M | q4_0 / q4_0 | 16 | 750,000 | 8 |
| Qwythos Heretic | Q4_K_S | q4_0 / q4_0 | 16 | 750,000 | 8 |
| GLM Q4_K_S | Q4_K_S | kvarn2 / kvarn2 | 64 | 750,000 | 8 |

## Recorded CPU, system RAM and model readiness

CPU peaks below are sampled inside the measured response windows, normalized across all logical processors; eight threads were allowed. RAM uses decimal GB and the whole-sequence owned-process observations. Native preparation/reload durations are separate from HTTP-origin TTFT.

| Model | CPU peak | Owned RAM peak | Free RAM minimum | Native prepare/load | Native reload |
|---|---:|---:|---:|---:|---:|
| Huihui Qwythos | 7.00% | 3.458 GB | 4.010 GB | 8.729 s | 6.603 s |
| PINQWEN | 7.00% | 3.358 GB | 3.940 GB | 8.177 s | 6.336 s |
| Qwen2.5 Instruct | 10.00% | 5.800 GB | 3.085 GB | 6.333 s | 5.797 s |
| Qwythos standard | 7.00% | 3.350 GB | 3.971 GB | 9.487 s | 7.642 s |
| Qwythos Heretic | 8.00% | 3.338 GB | 3.941 GB | 8.424 s | 6.333 s |
| GLM Q4_K_S | 29.00% | 3.111 GB | 3.711 GB | 7.656 s | 9.238 s |

## Recorded first-token timing

First generated delta is the TTFT used above. First reasoning and first visible text are shown separately when emitted. Empty role events, HTTP headers and host-generated tool identifiers are not model tokens. This table includes only measured generated-output channels.

| Model | Response | Recorded event | Time from HTTP request |
|---|---|---|---:|
| Huihui Qwythos | 1 — Initial tool request | First generated delta | 1.616 s |
| Huihui Qwythos | 1 — Initial tool request | First reasoning | 1.616 s |
| Huihui Qwythos | 2 — Answer after the real tool result | First generated delta | 1.230 s |
| Huihui Qwythos | 2 — Answer after the real tool result | First reasoning | 1.230 s |
| Huihui Qwythos | 2 — Answer after the real tool result | First visible text | 1.874 s |
| Huihui Qwythos | 3 — Live rolling-cache follow-up | First generated delta | 2.026 s |
| Huihui Qwythos | 3 — Live rolling-cache follow-up | First reasoning | 2.026 s |
| Huihui Qwythos | 3 — Live rolling-cache follow-up | First visible text | 2.860 s |
| Huihui Qwythos | 4 — Auxiliary chat-title response | First generated delta | 0.401 s |
| Huihui Qwythos | 4 — Auxiliary chat-title response | First reasoning | 0.401 s |
| Huihui Qwythos | 4 — Auxiliary chat-title response | First visible text | 2.043 s |
| Huihui Qwythos | 5 — SSD rolling-cache follow-up after reload | First generated delta | 3.233 s |
| Huihui Qwythos | 5 — SSD rolling-cache follow-up after reload | First reasoning | 3.233 s |
| Huihui Qwythos | 5 — SSD rolling-cache follow-up after reload | First visible text | 4.014 s |
| PINQWEN | 1 — Initial tool request | First generated delta | 1.399 s |
| PINQWEN | 1 — Initial tool request | First reasoning | 1.399 s |
| PINQWEN | 2 — Answer after the real tool result | First generated delta | 1.248 s |
| PINQWEN | 2 — Answer after the real tool result | First reasoning | 1.248 s |
| PINQWEN | 2 — Answer after the real tool result | First visible text | 2.156 s |
| PINQWEN | 3 — Live rolling-cache follow-up | First generated delta | 2.101 s |
| PINQWEN | 3 — Live rolling-cache follow-up | First reasoning | 2.101 s |
| PINQWEN | 3 — Live rolling-cache follow-up | First visible text | 3.426 s |
| PINQWEN | 4 — Auxiliary chat-title response | First generated delta | 0.420 s |
| PINQWEN | 4 — Auxiliary chat-title response | First reasoning | 0.420 s |
| PINQWEN | 4 — Auxiliary chat-title response | First visible text | 1.672 s |
| PINQWEN | 5 — SSD rolling-cache follow-up after reload | First generated delta | 3.305 s |
| PINQWEN | 5 — SSD rolling-cache follow-up after reload | First reasoning | 3.305 s |
| PINQWEN | 5 — SSD rolling-cache follow-up after reload | First visible text | 3.908 s |
| Qwen2.5 Instruct | 1 — Initial tool request | First generated delta | 4.700 s |
| Qwen2.5 Instruct | 2 — Answer after the real tool result | First generated delta | 2.847 s |
| Qwen2.5 Instruct | 2 — Answer after the real tool result | First visible text | 2.847 s |
| Qwen2.5 Instruct | 3 — Live rolling-cache follow-up | First generated delta | 5.321 s |
| Qwen2.5 Instruct | 3 — Live rolling-cache follow-up | First visible text | 5.321 s |
| Qwen2.5 Instruct | 4 — Auxiliary chat-title response | First generated delta | 2.130 s |
| Qwen2.5 Instruct | 4 — Auxiliary chat-title response | First visible text | 2.130 s |
| Qwen2.5 Instruct | 5 — SSD rolling-cache follow-up after reload | First generated delta | 7.760 s |
| Qwen2.5 Instruct | 5 — SSD rolling-cache follow-up after reload | First visible text | 7.760 s |
| Qwythos standard | 1 — Initial tool request | First generated delta | 1.502 s |
| Qwythos standard | 1 — Initial tool request | First reasoning | 1.502 s |
| Qwythos standard | 2 — Answer after the real tool result | First generated delta | 1.404 s |
| Qwythos standard | 2 — Answer after the real tool result | First reasoning | 1.404 s |
| Qwythos standard | 2 — Answer after the real tool result | First visible text | 2.858 s |
| Qwythos standard | 3 — Live rolling-cache follow-up | First generated delta | 2.049 s |
| Qwythos standard | 3 — Live rolling-cache follow-up | First reasoning | 2.049 s |
| Qwythos standard | 3 — Live rolling-cache follow-up | First visible text | 2.760 s |
| Qwythos standard | 4 — Auxiliary chat-title response | First generated delta | 0.448 s |
| Qwythos standard | 4 — Auxiliary chat-title response | First reasoning | 0.448 s |
| Qwythos standard | 4 — Auxiliary chat-title response | First visible text | 2.882 s |
| Qwythos standard | 5 — SSD rolling-cache follow-up after reload | First generated delta | 3.098 s |
| Qwythos standard | 5 — SSD rolling-cache follow-up after reload | First reasoning | 3.098 s |
| Qwythos standard | 5 — SSD rolling-cache follow-up after reload | First visible text | 3.839 s |
| Qwythos Heretic | 1 — Initial tool request | First generated delta | 1.403 s |
| Qwythos Heretic | 1 — Initial tool request | First reasoning | 1.403 s |
| Qwythos Heretic | 2 — Answer after the real tool result | First generated delta | 1.157 s |
| Qwythos Heretic | 2 — Answer after the real tool result | First reasoning | 1.157 s |
| Qwythos Heretic | 2 — Answer after the real tool result | First visible text | 2.102 s |
| Qwythos Heretic | 3 — Live rolling-cache follow-up | First generated delta | 1.907 s |
| Qwythos Heretic | 3 — Live rolling-cache follow-up | First reasoning | 1.907 s |
| Qwythos Heretic | 3 — Live rolling-cache follow-up | First visible text | 2.905 s |
| Qwythos Heretic | 4 — Auxiliary chat-title response | First generated delta | 0.514 s |
| Qwythos Heretic | 4 — Auxiliary chat-title response | First reasoning | 0.514 s |
| Qwythos Heretic | 4 — Auxiliary chat-title response | First visible text | 5.788 s |
| Qwythos Heretic | 5 — SSD rolling-cache follow-up after reload | First generated delta | 3.061 s |
| Qwythos Heretic | 5 — SSD rolling-cache follow-up after reload | First reasoning | 3.061 s |
| Qwythos Heretic | 5 — SSD rolling-cache follow-up after reload | First visible text | 3.682 s |
| GLM Q4_K_S | 1 — Initial tool request | First generated delta | 14.179 s |
| GLM Q4_K_S | 2 — Answer after the real tool result | First generated delta | 3.296 s |
| GLM Q4_K_S | 2 — Answer after the real tool result | First visible text | 3.296 s |
| GLM Q4_K_S | 3 — Live rolling-cache follow-up | First generated delta | 6.458 s |
| GLM Q4_K_S | 3 — Live rolling-cache follow-up | First visible text | 6.458 s |
| GLM Q4_K_S | 4 — Auxiliary chat-title response | First generated delta | 2.376 s |
| GLM Q4_K_S | 4 — Auxiliary chat-title response | First visible text | 2.376 s |
| GLM Q4_K_S | 5 — SSD rolling-cache follow-up after reload | First generated delta | 11.130 s |
| GLM Q4_K_S | 5 — SSD rolling-cache follow-up after reload | First visible text | 11.130 s |

## Task adherence and accuracy

### Passed cache-function workload

The six models in the earlier rolling-cache test completed the bounded sequence: **three user prompts and five actual API responses per model, 30 responses total**. The initial prompt requested one real filesystem read. The model received the real tool result and answered; a later user prompt checked the remembered fact in the live slot. An auxiliary chat-title request then ran. After the model worker was unloaded/reloaded, a third user prompt checked the saved fact again through SSD restore. The tested saved facts were correct and the cache survived that lifecycle.

The main requests included the active persona, nine enabled skill catalogue entries and 123 offered tool definitions. **Offered definitions are not executed tool calls**: this sequence executed one filesystem read per model, rather than exercising every tool. The title response intentionally used its smaller auxiliary setup. Context was 750,000 requested / 750,080 allocated, with roughly 29k–36k input tokens populated, not a filled 750k prompt.

Earlier four-model q4_0/q4_0 checks separately passed two dependent filesystem reads, image recognition and title/follow-up lifecycle checks for the four 9B vision models. The original six-model rolling fact checks and those vision checks remain narrower evidence than a general autonomous-agent benchmark.

### Failed complex agent workload

The separate planned challenge used 24 CSV task rows, followed by a planned six-row delta. The first stage required seven eligibility conditions involving status, group, owner, cost, minutes, due date and blocked state; selected IDs, group aggregates, numeric sorting and the highest-cost task then had to be written as nested JSON and read back. **Every model failed that first baseline stage**, so delta and restart-continuation stages 2 and 3 were not performed.

Huihui, Qwen2.5 and Heretic reached the 12-request loop limit without a final answer. PINQWEN's preserved reply met 6/13 strict fields and its saved report 4/13, with wrong group/top-cost results and format issues. Qwythos standard met 5/13 in both reply and saved report, with incorrect required nesting/types and report structure. GLM did not supply the required structured final answer (0/13 reply fields, 1/13 saved-report fields). These are strict required-schema/key/type/value checks, not a pure arithmetic score; formatting and answer-content problems were distinguished in the detailed audit.

Some HTTP error bodies were lost in the first complex harness, a diagnostic limitation. An improved diagnostic was prepared but not run as a new qualification. These failures do **not** establish that the models are universally unusable, nor do they establish cache corruption as their cause. A separate two-response cached/cold control generated different outputs, executed no tools and did not assess answer quality; it proved neither numerical equivalence nor a universal quality benefit/loss. The successful cache sequence is not relabelled as a successful complex CSV task.


### Recorded complex stage-1 metrics

Totals below sum the recorded completed requests for the failed first stage; they are not completed-task throughput. Reused prefixes are counted again on every request. All models failed qualification before the planned delta and restart stages.

| Model | New tokens prefilled | Prefill | Generated tokens | Decode | Cached tokens, summed | Tool attempts | Reply / saved strict fields | Failure |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Huihui Qwythos | 20,635 | 348.17 t/s | 8,995 | 69.68 t/s | 394,910 | 12 | No final answer / No final answer | request loop limit; no final answer |
| PINQWEN | 18,953 | 384.87 t/s | 5,280 | 73.20 t/s | 203,765 | 6 | 6/13 / 4/13 | format adherence and strict structured-result accuracy failed |
| Qwen2.5 Instruct | 16,285 | 189.90 t/s | 1,909 | 24.12 t/s | 354,508 | 12 | No final answer / No final answer | request loop limit; no final answer |
| Qwythos standard | 19,150 | 415.23 t/s | 2,516 | 70.68 t/s | 198,718 | 6 | 5/13 / 5/13 | format adherence and strict structured-result accuracy failed |
| Qwythos Heretic | 21,141 | 434.60 t/s | 6,463 | 73.73 t/s | 381,673 | 12 | No final answer / No final answer | request loop limit; no final answer |
| GLM Q4_K_S | 18,655 | 267.45 t/s | 211 | 21.00 t/s | 89,951 | 2 | 0/13 / 1/13 | required structured final answer absent |
