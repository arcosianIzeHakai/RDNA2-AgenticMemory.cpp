# Complex multi-prompt workload results

**Qualification failed: zero models qualified; prompts 2 and 3 were not reached.**

These are separate complex workloads, not renamed single-tool smoke tests or historical initial-build benchmarks. Each model uses 750k configured context and eight CPU threads. Actual populated token counts are recorded per request below.

**Prefill includes synchronous durable snapshot I/O in the engine prompt-processing timer. Cached/new/generated totals in the overview are sums across requests within that user prompt; repeated cached prefixes are counted again.** These sums are not unique history size or a fully populated context. Request wall time also includes tool/client work.

| Model | Prompt | Cached tokens, sum | New tokens prefilled, sum | Prefill | Generated tokens, sum | Decode | Tool attempts | Field accuracy | Client TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Huihui Qwythos | 1 | 394,910 | 20,635 | 348.17 t/s | 8,995 | 69.68 t/s | 12 | —/— | N/A |
| PINQWEN | 1 | 203,765 | 18,953 | 384.87 t/s | 5,280 | 73.20 t/s | 6 | 6/13 | N/A |
| Qwen2.5 Instruct | 1 | 354,508 | 16,285 | 189.90 t/s | 1,909 | 24.12 t/s | 12 | —/— | N/A |
| Qwythos standard | 1 | 198,718 | 19,150 | 415.23 t/s | 2,516 | 70.68 t/s | 6 | 5/13 | N/A |
| Qwythos Heretic | 1 | 381,673 | 21,141 | 434.60 t/s | 6,463 | 73.73 t/s | 12 | —/— | N/A |
| GLM Q4_K_S | 1 | 89,951 | 18,655 | 267.45 t/s | 211 | 21.00 t/s | 2 | 0/13 | N/A |

## Task adherence and accuracy

Offline scoring of preserved replies; exact schema/key/type/value checks, not a pure arithmetic score. No answers repaired.

| Model | First-stage result | Reply fields | Saved-report fields | Exact JSON-only format | Prompts 2 / 3 |
|---|---|---:|---:|---|---|
| Huihui Qwythos | request loop limit; no final answer | No final answer scored | No final report scored | No final answer | Not reached |
| PINQWEN | format adherence and strict structured-result accuracy failed | 6/13 | 4/13 | Failed | Not reached |
| Qwen2.5 Instruct | request loop limit; no final answer | No final answer scored | No final report scored | No final answer | Not reached |
| Qwythos standard | format adherence and strict structured-result accuracy failed | 5/13 | 5/13 | Failed | Not reached |
| Qwythos Heretic | request loop limit; no final answer | No final answer scored | No final report scored | No final answer | Not reached |
| GLM Q4_K_S | required structured final answer absent | 0/13 | 1/13 | Failed | Not reached |

The simple rolling cache smoke passes remain separate. Cache hits do not establish planning or calculation accuracy. A cached/cold causal comparison, if performed, must be reported independently; these failures alone do not establish a cache or KV-quantization cause.

## Whole-case sampled resources

| Model | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum |
|---|---:|---:|---:|---:|
| Huihui Qwythos | 8.00% | 6.51% | 3.388 GB | 4.071 GB |
| PINQWEN | 8.00% | 6.38% | 1.300 GB | 5.586 GB |
| Qwen2.5 Instruct | 11.00% | 6.64% | 3.334 GB | 4.494 GB |
| Qwythos standard | 8.00% | 6.13% | 1.285 GB | 5.912 GB |
| Qwythos Heretic | 8.00% | 6.20% | 1.275 GB | 5.073 GB |
| GLM Q4_K_S | 42.00% | 23.13% | 0.975 GB | 6.095 GB |

## Sampled resources by user prompt

CPU percent is normalized across all logical processors; eight threads remain allowed. RAM uses decimal GB. Unavailable GPU counters are labelled **Not measured**, and earlier Q4 VRAM observations are not substituted for this run. Sampling cannot establish that unobserved peaks were absent.

| Model | Prompt | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum | Dedicated VRAM peak | VRAM samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 1 | Not measured | Not measured | Not measured | Not measured | 13.016 GB | 95 |
| PINQWEN | 1 | Not measured | Not measured | Not measured | Not measured | 12.738 GB | 62 |
| Qwen2.5 Instruct | 1 | Not measured | Not measured | Not measured | Not measured | 15.192 GB | 85 |
| Qwythos standard | 1 | Not measured | Not measured | Not measured | Not measured | 13.016 GB | 42 |
| Qwythos Heretic | 1 | Not measured | Not measured | Not measured | Not measured | 12.745 GB | 71 |
| GLM Q4_K_S | 1 | Not measured | Not measured | Not measured | Not measured | 15.176 GB | 41 |

## Huihui Qwythos — q4_0 / q4_0

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 8.00%; owned RAM peak 3.388 GB; free RAM minimum 4.071 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

12 tool-call attempts across 2 MCP services; verified fields **—/—**. Total observed prompt wall time: **192.141 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 12,288 | 17,035 | 428.60 t/s | 125 | 69.65 t/s | N/A |
| 2 | ssd | 28,875 | 885 | 247.98 t/s | 110 | 71.01 t/s | N/A |
| 3 | live | 29,869 | 130 | 114.90 t/s | 921 | 70.87 t/s | N/A |
| 4 | live | 30,919 | 589 | 265.79 t/s | 861 | 70.49 t/s | N/A |
| 5 | live | 32,368 | 590 | 252.76 t/s | 861 | 70.09 t/s | N/A |
| 6 | live | 33,818 | 590 | 248.59 t/s | 861 | 69.91 t/s | N/A |
| 7 | live | 35,268 | 136 | 108.56 t/s | 876 | 69.71 t/s | N/A |
| 8 | live | 36,279 | 136 | 108.25 t/s | 876 | 69.53 t/s | N/A |
| 9 | live | 37,290 | 136 | 105.65 t/s | 876 | 69.03 t/s | N/A |
| 10 | live | 38,301 | 136 | 100.92 t/s | 876 | 69.15 t/s | N/A |
| 11 | live | 39,312 | 136 | 99.73 t/s | 876 | 69.00 t/s | N/A |
| 12 | live | 40,323 | 136 | 97.85 t/s | 876 | 68.86 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

## PINQWEN — q4_0 / q4_0

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 8.00%; owned RAM peak 1.300 GB; free RAM minimum 5.586 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

6 tool-call attempts across 2 MCP services; verified fields **6/13**. Total observed prompt wall time: **123.703 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 12,288 | 17,035 | 429.79 t/s | 278 | 74.10 t/s | N/A |
| 2 | live | 29,600 | 312 | 211.57 t/s | 83 | 73.87 t/s | N/A |
| 3 | live | 29,994 | 130 | 117.63 t/s | 103 | 74.03 t/s | N/A |
| 4 | live | 30,226 | 778 | 293.64 t/s | 1,938 | 73.60 t/s | N/A |
| 5 | live | 32,941 | 273 | 177.98 t/s | 1,001 | 73.03 t/s | N/A |
| 6 | live | 34,214 | 184 | 137.14 t/s | 105 | 72.90 t/s | N/A |
| 7 | live | 34,502 | 241 | 160.20 t/s | 1,772 | 72.67 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

## Qwen2.5 Instruct — kvarn4 / kvarn4

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 11.00%; owned RAM peak 3.334 GB; free RAM minimum 4.494 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

12 tool-call attempts across 2 MCP services; verified fields **—/—**. Total observed prompt wall time: **170.749 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 14,720 | 14,340 | 273.43 t/s | 60 | 24.82 t/s | N/A |
| 2 | live | 29,118 | 315 | 90.59 t/s | 59 | 24.46 t/s | N/A |
| 3 | live | 29,491 | 132 | 48.06 t/s | 183 | 24.90 t/s | N/A |
| 4 | live | 29,805 | 190 | 64.58 t/s | 183 | 24.70 t/s | N/A |
| 5 | live | 30,177 | 190 | 64.15 t/s | 178 | 24.48 t/s | N/A |
| 6 | live | 30,544 | 190 | 67.99 t/s | 178 | 24.34 t/s | N/A |
| 7 | live | 30,911 | 190 | 57.02 t/s | 178 | 23.88 t/s | N/A |
| 8 | live | 31,278 | 190 | 58.54 t/s | 178 | 23.99 t/s | N/A |
| 9 | live | 31,645 | 137 | 46.61 t/s | 178 | 23.92 t/s | N/A |
| 10 | live | 31,959 | 137 | 45.51 t/s | 178 | 23.75 t/s | N/A |
| 11 | live | 32,273 | 137 | 49.27 t/s | 178 | 23.67 t/s | N/A |
| 12 | live | 32,587 | 137 | 44.45 t/s | 178 | 23.30 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

## Qwythos standard — q4_0 / q4_0

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 8.00%; owned RAM peak 1.285 GB; free RAM minimum 5.912 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

6 tool-call attempts across 2 MCP services; verified fields **5/13**. Total observed prompt wall time: **84.047 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 12,288 | 17,061 | 423.03 t/s | 128 | 69.79 t/s | N/A |
| 2 | ssd | 28,901 | 887 | 316.58 t/s | 109 | 71.08 t/s | N/A |
| 3 | live | 29,896 | 130 | 383.35 t/s | 714 | 70.98 t/s | N/A |
| 4 | live | 30,739 | 335 | 410.57 t/s | 682 | 70.80 t/s | N/A |
| 5 | live | 31,755 | 327 | 410.33 t/s | 402 | 70.61 t/s | N/A |
| 6 | live | 32,483 | 83 | 352.15 t/s | 91 | 70.55 t/s | N/A |
| 7 | live | 32,656 | 327 | 408.87 t/s | 390 | 70.25 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

## Qwythos Heretic — q4_0 / q4_0

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 8.00%; owned RAM peak 1.275 GB; free RAM minimum 5.073 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

12 tool-call attempts across 2 MCP services; verified fields **—/—**. Total observed prompt wall time: **140.079 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 12,288 | 17,112 | 446.23 t/s | 128 | 73.04 t/s | N/A |
| 2 | ssd | 28,952 | 887 | 330.24 t/s | 107 | 75.02 t/s | N/A |
| 3 | live | 29,945 | 130 | 396.20 t/s | 715 | 74.75 t/s | N/A |
| 4 | live | 30,789 | 192 | 411.46 t/s | 620 | 74.61 t/s | N/A |
| 5 | live | 31,600 | 337 | 424.96 t/s | 587 | 74.36 t/s | N/A |
| 6 | live | 32,523 | 337 | 421.84 t/s | 588 | 74.01 t/s | N/A |
| 7 | live | 33,447 | 386 | 419.07 t/s | 673 | 73.90 t/s | N/A |
| 8 | live | 34,505 | 329 | 419.60 t/s | 573 | 73.68 t/s | N/A |
| 9 | live | 35,406 | 386 | 411.03 t/s | 666 | 73.38 t/s | N/A |
| 10 | live | 36,457 | 329 | 415.02 t/s | 570 | 73.30 t/s | N/A |
| 11 | live | 37,355 | 386 | 404.28 t/s | 666 | 72.68 t/s | N/A |
| 12 | live | 38,406 | 330 | 396.18 t/s | 570 | 72.43 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

## GLM Q4_K_S — kvarn2 / kvarn2

Status: **Failed complex qualification**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.

Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak 42.00%; owned RAM peak 0.975 GB; free RAM minimum 6.095 GB; dedicated VRAM Not measured.

### Prompt 1 — not yet passed

2 tool-call attempts across 1 MCP services; verified fields **0/13**. Total observed prompt wall time: **84.704 s**.

Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.

| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | ssd | 17,536 | 18,517 | 268.17 t/s | 101 | 21.08 t/s | N/A |
| 2 | live | 36,153 | 64 | 208.41 t/s | 46 | 20.94 t/s | N/A |
| 3 | live | 36,262 | 74 | 187.63 t/s | 64 | 20.93 t/s | N/A |

Planned user prompts **2, 3 were not reached**. No metrics or success is invented for them.

The export contains no private prompt, persona, skill body, tool schema, arguments, expected/actual answer text, tool result or cache payload. Vision qualification and historical static-prefix results remain separate. No Windows reboot, full750k populated prompt or 12 GB snapshot stress test is implied.

### PINQWEN cached versus cold diagnostic

Two fresh-worker requests replayed the same saved input at temperature 0; only the cache flag changed. No tools were executed or generated calls followed, and response quality was not assessed.

| Mode | Input tokens | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Request wall time | Client TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| SSD cache | 31,004 | 28,875 | 2,129 | 431.22 t/s | 1,903 | 73.40 t/s | 32.203 s | N/A |
| Cache disabled | 31,004 | 0 | 31,004 | 505.11 t/s | 1,907 | 73.35 t/s | 87.672 s | N/A |

**The generated outputs differed**, excluding tool-call IDs. This is not an equivalence proof or a universal no-quality-loss result. It also does not prove SSD corruption or establish the cause of the complex task failures; restore/replay batching and numerical differences remain possible. The smaller cached suffix and full cold prefill are different amounts of computation, not a controlled GPU-kernel speed comparison.

### Client TTFT and stream latency

**Historical initial-build, setup/rolling smoke, complex-workload and cached/cold-control client TTFT was not measured.** Their streams lack client arrival timestamps. All such TTFT entries are N/A; engine prompt time and request wall time minus decode are not TTFT estimates.


The following are **separate small cached probes**, not new complex workload passes. HTTP clocks start immediately before the request; native prepare/load is reported separately. The prepare-to-delta clock starts at native preparation, not an observed UI click. A dash means that output channel was not observed in the probe, not zero delay. First-generated excludes empty role and host-generated tool-ID-only events. Tool announcement includes the API announcement, possibly an ID-only event, and is not necessarily a generated model token. HTTP open marks completed response-header parsing, not a token.

| Model | HTTP headers / open | First SSE event | First generated delta | First reasoning | First visible text | First tool announcement | Native model ready | Native prepare → first generated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | 1.305 s | 2.364 s | 2.364 s | 2.364 s | — | 6.951 s | 8.448 s | 10.832 s |
| PINQWEN | 1.071 s | 2.137 s | 2.137 s | 2.137 s | 4.774 s | 5.141 s | 6.596 s | 8.753 s |
| Qwen2.5 Instruct | 4.025 s | 5.469 s | 5.789 s | — | — | 5.789 s | 6.609 s | 12.419 s |
| Qwythos standard | 1.404 s | 2.479 s | 2.479 s | 2.479 s | — | 3.472 s | 10.020 s | 12.519 s |
| Qwythos Heretic | 1.325 s | 2.351 s | 2.351 s | 2.351 s | — | 3.276 s | 8.164 s | 10.535 s |
| GLM Q4_K_S | 5.922 s | 12.943 s | 18.927 s | — | — | 18.927 s | 7.371 s | 26.318 s |

Retried probe: **Qwen2.5 Instruct**. The earlier model-preparation HTTP 400 attempt is retained in the local evidence; this table reports the successful retry rather than inventing latency for the failed preparation.

Probe token accounting (kept separate from older requests):

| Model | Cache source | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Wall time | Client TTFT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Huihui Qwythos | ssd | 28,875 | 448 | 421.81 t/s | 379 | 70.56 t/s | 7.727 s | 2.364 s |
| PINQWEN | ssd | 28,875 | 448 | 419.04 t/s | 279 | 73.67 t/s | 5.915 s | 2.137 s |
| Qwen2.5 Instruct | ssd | 28,616 | 444 | 235.98 t/s | 60 | 24.88 t/s | 7.841 s | 5.789 s |
| Qwythos standard | ssd | 28,901 | 448 | 415.77 t/s | 128 | 68.04 t/s | 4.348 s | 2.479 s |
| Qwythos Heretic | ssd | 28,952 | 448 | 435.43 t/s | 128 | 73.29 t/s | 4.086 s | 2.351 s |
| GLM Q4_K_S | ssd | 34,480 | 1,573 | 195.62 t/s | 101 | 16.55 t/s | 18.989 s | 18.927 s |

Separate probe-window resources (includes native preparation where observed):

| Model | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum |
|---|---:|---:|---:|---:|---:|
| Huihui Qwythos | 7.00% | 3.25% | 3.401 GB | 4.166 GB |
| PINQWEN | 7.00% | 3.86% | 3.425 GB | 4.245 GB |
| Qwen2.5 Instruct | 8.00% | 3.25% | 3.615 GB | 4.832 GB |
| Qwythos standard | 7.00% | 1.30% | 3.401 GB | 3.956 GB |
| Qwythos Heretic | 8.00% | 2.86% | 3.397 GB | 4.138 GB |
| GLM Q4_K_S | 24.00% | 7.92% | 3.290 GB | 4.247 GB |
