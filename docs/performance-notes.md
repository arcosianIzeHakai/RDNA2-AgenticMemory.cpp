> **Historical baseline (`v0.1.2`):** These measurements record the earlier 6-model `v0.1.2` SSD-cache baseline. For current `v0.2.4` benchmarks and provenance, see [`docs/rdna2/metrics-2026-12-21.md`](rdna2/metrics-2026-12-21.md) and [`docs/releases/v0.2.4-windows-hip.md`](releases/v0.2.4-windows-hip.md).

# Corrected performance notes — RDNA2 v0.1.2

**Project target: compatible 16 GB RDNA 2 GPUs. Benchmark host: RX 6800 XT.** Other compatible GPUs can use the runtime without having their own benchmark published first; this document attributes the recorded measurements to the hardware that produced them.

The custom automatic SSD implementation produced its intended outcome for all six models: successful saved-prefix restoration, evaluation of only the changed suffix and much shorter requests. **Lead with the achieved cache-enabled results**, not the initial cache-creation cost. [Current results and measured latency gains](achieved-results.md). The measurements used the custom runtime through the earlier Msty Studio integration; no model tests were rerun for the v0.1.2 portable update or this note.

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

## Hardware and measurement scope

The host has an RX 6800 XT with 16 GB VRAM, a Ryzen 7 7800X3D (8 cores / 16 logical processors), and 16 GB **DDR5-5200**, installed as two 8 GB DIMMs according to the local hardware audit. AMD specifies **up to 512 GB/s** GPU memory bandwidth, not 516 GB/s. The published observations do not record the GPU driver version. [AMD GPU specification](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6800-xt.html), [AMD CPU specification](https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7800X3d.html).

Every row requested 750,000 context tokens and allocated 750,080; actual prompts contained **28,483–35,498 tokens**. This does not establish performance, accuracy, or capacity with a populated 750k prompt. CPU affinity allowed eight logical processors. CPU percentages below use the whole 16-logical-processor machine as 100%.

## What the phases mean

- **Build:** automatic SSD caching enabled, no matching snapshot; the prefix was evaluated and a snapshot created. This is an enabled-cache miss, **not a cache-disabled control**.
- **SSD:** a fresh SSD restoration, followed by evaluation of the uncached suffix. Restored tokens are work avoided, not newly processed tokens.
- Request time is the recorded request duration, not end-to-end application startup/model loading. Prompt and decode rates use their respective native timing intervals; request time also includes other work.

### Initial creation and restore records — supporting detail

Rates are **tokens per second**. Times retain six decimal places from the recorded request measurements. Generated counts include reasoning and visible output.

| Model | Phase | Request seconds | Total prompt | Cached | New prefill | Generated | Prefill tokens per second | Decode tokens per second |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GLM Q4_K_S | Build | 123.367959 | 35,490 | 0 | 35,490 | 12 | 299.87 | 21.39 |
| GLM Q4_K_S | SSD | 5.217415 | 35,498 | 35,459 | 39 | 10 | 214.85 | 21.55 |
| PINQWEN | Build | 68.441190 | 29,162 | 0 | 29,162 | 104 | 439.45 | 72.64 |
| PINQWEN | SSD | 5.438651 | 29,170 | 28,704 | 466 | 139 | 301.23 | 72.79 |
| Qwen2.5 Instruct | Build | 74.490883 | 28,483 | 0 | 28,483 | 14 | 401.75 | 29.76 |
| Qwen2.5 Instruct | SSD | 4.044929 | 28,491 | 28,445 | 46 | 14 | 287.84 | 30.04 |
| Qwythos standard | Build | 70.904538 | 29,187 | 0 | 29,187 | 98 | 423.72 | 69.96 |
| Qwythos standard | SSD | 4.706201 | 29,194 | 28,730 | 464 | 83 | 301.43 | 69.58 |
| Qwythos Heretic | Build | 66.407349 | 29,237 | 0 | 29,237 | 117 | 455.60 | 73.40 |
| Qwythos Heretic | SSD | 7.776651 | 29,284 | 28,781 | 503 | 308 | 318.20 | 73.67 |
| Huihui Qwythos | Build | 69.935381 | 29,161 | 0 | 29,161 | 94 | 429.29 | 69.83 |
| Huihui Qwythos | SSD | 5.974608 | 29,204 | 28,704 | 500 | 159 | 298.61 | 69.85 |

These are short, unequal generations: GLM SSD produced only **10** tokens and Qwen2.5 **14**, versus Heretic **308** (267 reasoning, 41 visible). Such samples do not establish sustained decode throughput or a generally fastest model. Exact reasoning/visible counts are in the source CSV.

### Recorded resources

Each cell shows **Build / SSD**. Memory uses decimal GB (1 GB = 1,000,000,000 bytes). System RAM is the recorded concurrent aggregate; VRAM is the model-process allocation peak, not total adapter use or guaranteed free headroom. A dash means no valid VRAM samples.

| Model | CPU average % | CPU peak % | System RAM peak GB | Free system RAM minimum GB | Model-process VRAM peak GB | VRAM samples |
|---|---:|---:|---:|---:|---:|---:|
| GLM Q4_K_S | 29.12 / 5.84 | 47 / 9 | 0.914 / 1.553 | 6.455 / 6.211 | 15.141 / 15.124 | 122 / 5 |
| PINQWEN | 6.70 / 5.49 | 7 / 7 | 1.266 / 1.271 | 6.790 / 6.751 | 12.395 / 12.395 | 67 / 6 |
| Qwen2.5 Instruct | 6.81 / 7.22 | 12 / 10 | 1.087 / 1.076 | 6.078 / 6.419 | 14.967 / 14.956 | 73 / 4 |
| Qwythos standard | 6.39 / 5.60 | 7 / 7 | 1.402 / 1.213 | 3.502 / 7.288 | 12.674 / 12.674 | 70 / 4 |
| Qwythos Heretic | 6.63 / 6.52 | 7 / 7 | 1.252 / 1.198 | 6.766 / 6.779 | 12.403 / 12.403 | 65 / 8 |
| Huihui Qwythos | 6.37 / 5.14 | 7 / 7 | 3.025 / 1.186 | 3.411 / 6.966 | - / 12.674 | 0 / 6 |

CPU interval coverage is approximately 100% for these records, but sampling and new-process discovery can miss startup/transient peaks. Resource maxima describe these requests, not guaranteed future bounds. These historical requests used eight CPU threads and the then-configured **6.44 GB** aggregate system-RAM allowance, at least **2.15 GB** free system RAM and a **2.42 GB** early-stop margin. The current launcher source allows **14 GB decimal** across runtime-owned processes and preserves a **2,048 MiB** free-RAM floor (the former 10 GB ceiling and 2,304 MiB new-load stop are superseded); the benchmark requests were not rerun under that updated limit. Hardware keeps its conventional 16 GB capacity label; all usage figures here use decimal GB.

### Weight quantization is separate from KV-cache quantization

| Model | Original GGUF weight quantization | K / V cache | FP16 recent tail | Micro-batch |
|---|---|---|---:|---:|
| GLM Q4_K_S | Q4_K_S | kvarn2 / kvarn2 | 2048 | 64 |
| PINQWEN | Q4_K_S | q4_0 / q3_1 | 0 | 16 |
| Qwen2.5 Instruct | Q4_K_S | kvarn4 / kvarn3 | 0 | 64 |
| Qwythos standard | Q4_K_M | q4_0 / q3_1 | 0 | 16 |
| Qwythos Heretic | Q4_K_S | q4_0 / q3_1 | 0 | 16 |
| Huihui Qwythos | Q4_K | q4_0 / q3_1 | 0 | 16 |

The original GGUF weight quantizations were retained. These cache settings therefore cannot be described simply as changing the model to a different weight quantization. GLM and Qwen2.5 use different KVarN cache formats, while the four Qwythos-family entries use q4_0 keys / q3_1 values.

## Interpreting the metrics

| Interpretation | Supported reading |
|---|---|
| DDR4; approximately 516 GB/s GPU bandwidth | Installed memory is DDR5-5200; AMD specifies up to 512 GB/s GPU bandwidth. |
| SSD increases prompt-processing speed 4–6 times | Successful prefix reuse reduced the recorded request times from initial creation costs of 66.41–123.37 seconds to achieved restored requests of 4.04–7.78 seconds. The corresponding observed request-time ratios are 8.54–23.65×. This is a real cache implementation gain. The raw new-token rate and the total request-time gain are different measurements; a specific 4–6× GPU-kernel claim is not established. |
| GLM tail or KVarN quantization proves a bandwidth bottleneck | No profiler trace or controlled single-variable experiment establishes that cause. Architecture, prompt length, batching, precision, loading and request work differ. |
| VRAM saturation caused system-RAM use and slower decoding | Allocation counters alone do not prove spill, bandwidth contention, or the cause of a speed difference. |
| PIN is optimal; Heretic is the performance king or fastest possible | These short, unequal requests support only the listed local observations. They do not establish general rankings, sustained speed, multitasking headroom or best answer quality. |
| GLM has the highest CPU/RAM cost | Cost depends on phase: GLM build has the highest CPU average here, while Huihui build has the highest recorded system-RAM peak. Do not combine phase-specific peaks into a universal ranking. |
| Heretic has the highest CPU usage | Qwen2.5's selected SSD request has the highest average here: 7.22%, versus Heretic's 6.52%. Across build requests, GLM's average is 29.12%. These are separate request windows. |

## Functionality is separate evidence

The cache probes included the saved persona, nine enabled skill-catalogue entries and 123 tool definitions, but made **zero actual tool calls**. Skill bodies were available on demand rather than all embedded. Earlier tools-only baseline trials used 122 tool schemas and different prompts, without the active persona/skills system prefix: each retained model completed four real calls across three MCP service categories and a checked final answer. That does not mean every registered tool was exercised.

The four Qwythos-family models also passed the recorded vision checks; the GLM and Qwen2.5 entries are text-only in this evidence. Vision success does not turn every timed cache request into a vision-and-tools workload. Two additional restored-cache probes (Huihui and Heretic) omitted or confused a fresh nonce despite verified restoration/current-image recognition. They remain documented response-adherence failures, not hidden cache successes.

## Sources

- [Published observations and limitations](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/blob/v0.1.2-windows-hip-preview/benchmarks/rx6800xt/observations.json)
- [Exact cache-phase measurements](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/blob/v0.1.2-windows-hip-preview/benchmarks/rx6800xt/cache-phases.csv)
- [Separate task-accuracy evidence](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/blob/v0.1.2-windows-hip-preview/benchmarks/rx6800xt/task-accuracy.json) and [tools-only timing baseline](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/blob/v0.1.2-windows-hip-preview/benchmarks/rx6800xt/tools-baseline.csv)
- These notes explain the measurements; interpretations are not additional measurement sources.
