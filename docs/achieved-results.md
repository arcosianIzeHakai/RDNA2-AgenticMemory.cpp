> **Historical baseline (`v0.1.2`):** These measurements record the earlier 6-model `v0.1.2` SSD-cache baseline. For current `v0.2.4` benchmarks and provenance, see [`docs/rdna2/metrics-2026-12-21.md`](rdna2/metrics-2026-12-21.md) and [`docs/releases/v0.2.4-windows-hip.md`](releases/v0.2.4-windows-hip.md).

# Achieved results with the custom automatic SSD implementation

**Designed for compatible 16 GB RDNA 2 GPUs; the results here were benchmarked on the RX 6800 XT.** The current `gfx1030` package targets the RX 6800 / 6800 XT / 6900 XT / 6950 XT family. Benchmark coverage identifies where these numbers were measured, rather than restricting the implementation to that card.

The implementation produced its intended result for all six models: a fresh model process restored the saved setup prefix, evaluated the changed suffix and completed the accepted response. This is measured custom SSD prefix persistence and automatic reuse implemented in the fork, rather than a claim that the unmodified upstream runtime provides this workflow.

**Use the achieved SSD-restored results below as the ongoing-performance view.** The first prefix computation/capture is an initial setup cost. It is not a pre-implementation measurement and should not be presented as the normal performance after restoration.

## Achieved cache-enabled operation

| Model | Cached tokens restored | New prompt tokens processed | Generated tokens | Request seconds | Input reused |
|---|---:|---:|---:|---:|---:|
| Huihui Qwythos | 28,704 | 500 | 159 | 5.97 | 98.29% |
| PINQWEN | 28,704 | 466 | 139 | 5.44 | 98.40% |
| Qwen2.5 Instruct | 28,445 | 46 | 14 | 4.04 | 99.84% |
| Qwythos standard | 28,730 | 464 | 83 | 4.71 | 98.41% |
| Qwythos Heretic | 28,781 | 503 | 308 | 7.78 | 98.28% |
| GLM Q4_K_S | 35,459 | 39 | 10 | 5.22 | 99.89% |

**98.28%–99.89% of the input prefix was reused.** Requests completed in **4.04–7.78 seconds** while retaining the persona, nine skill-catalogue entries and 123 tool definitions in the recorded prompt. Skill bodies were available on demand. These timed cache probes made no tool calls; the separate successful multi-tool workload is documented in the accuracy evidence.

| Model | New-token prefill, tokens per second | Generation, tokens per second | Derived total-input service rate, tokens per second |
|---|---:|---:|---:|
| Huihui Qwythos | 298.61 | 69.85 | 4,888.02 |
| PINQWEN | 301.23 | 72.79 | 5,363.46 |
| Qwen2.5 Instruct | 287.84 | 30.04 | 7,043.63 |
| Qwythos standard | 301.43 | 69.58 | 6,203.30 |
| Qwythos Heretic | 318.20 | 73.67 | 3,765.63 |
| GLM Q4_K_S | 214.85 | 21.55 | 6,803.75 |

The first rate counts only the new tokens actually evaluated. The generation rate counts generated tokens, including reasoning output. The third rate is explicitly **derived = (cached + new input tokens) / full request wall time**. It describes input serviced through caching across the whole request, including restoration and output time; it is neither the engine's raw prefill rate nor its generation rate. These rates must keep their separate labels.

## Initial creation cost and observed latency improvement

| Model | Initial prefix creation request, seconds | SSD-restored request, seconds | Observed request-time ratio |
|---|---:|---:|---:|
| Huihui Qwythos | 69.94 | 5.97 | 11.71× |
| PINQWEN | 68.44 | 5.44 | 12.58× |
| Qwen2.5 Instruct | 74.49 | 4.04 | 18.42× |
| Qwythos standard | 70.90 | 4.71 | 15.07× |
| Qwythos Heretic | 66.41 | 7.78 | 8.54× |
| GLM Q4_K_S | 123.37 | 5.22 | 23.65× |

The recorded initial-creation/restored-request wall-time ratios were **8.54–23.65×**, showing the practical gain from reusing the prefix. This is an observed request comparison: new suffixes and output lengths differed. It is not a like-for-like GPU-kernel ratio. The shorter request time is the intended outcome of skipping most prefix evaluation; it remains a real implementation benefit.

The saved records do not include an unmodified-upstream or current-setup SSD-disabled control. That limits those particular comparisons; it does not negate the successful restoration, avoided token work or achieved response times. The data also does not isolate how much of output-generation performance came from the HIP/cache-format patches versus other settings. The reported generation values are the achieved configured results.

## Evidence and release scope

The measurements used 750,000 requested / 750,080 allocated context, with actual inputs of approximately 28k–36k tokens. They do not represent a fully populated 750k prompt. GLM and Qwen2.5 had short 10/14-token restore generations. Earlier tool/vision results and two separately documented nonce omissions remain distinct from the accepted cache cases.

Version 0.1.2 distributes this custom implementation with automatic policy/storage selection and a rebuilt server DLL removing fixed-drive restrictions. HIP/common/core modules remain unchanged. No new model tests were run for that portable update or this documentation; all numbers above come from the saved accepted observations.

[v0.1.2 release](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.1.2-windows-hip-preview) · [Recorded measurements](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/blob/v0.1.2-windows-hip-preview/benchmarks/rx6800xt/cache-phases.csv)
