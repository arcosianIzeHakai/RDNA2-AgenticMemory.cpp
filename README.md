# RDNA2-AgenticMemory.cpp

Run local AI on Windows with compatible 16 GB AMD RDNA 2 GPUs. Reuse compatible KV cache across restarts, retrieve original sources from a durable memory archive, and let the runtime compact long conversations automatically.

[Project website](https://arcosianizehakai.github.io/RDNA2-AgenticMemory.cpp/) · [Download for Windows](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest) · [Installation](docs/install.md) · [Memory guide](docs/memory-quickstart.md) · [Benchmarks](#current-build-and-measured-results)

## Get started

Download the [latest published Windows HIP release](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest), extract the complete ZIP and run **Start-RDNA2.cmd**. It contains the runtime, required dependencies, launchers, presets and notices. Models, private app state, benchmarks and the SDK compiler are excluded. The package records its native build and dependency hashes.

Use the browser chat or connect an OpenAI-compatible Chat Completions client to the server. Native cache/archive/compaction behavior does not require Msty or an app adapter. Optional **Setup-Msty.cmd** adds Msty chat identity, model-selection auto-load and the MCP tool guard; Python 3.10+ is required only for the tool guard. [Installation](docs/install.md) · [Application guides](docs/app-integration.md) · [Build from source](docs/build-windows-hip.md).

**v0.2.4 is released** as [v0.2.4 RDNA2 Runtime](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.2.4-RDNA2-Runtime): the consolidated `/v1/runtime` dispatcher (84 ops), the in-app Logs panel, end-to-end vision and video, real GGUF LoRA adapters with adapter-aware SSD identity, the ReMoE router delta, the Argus HUD overlay, and the browser chat with optional Msty integration. The [v0.2.4 notes](docs/releases/v0.2.4-windows-hip.md) carry the full changelog and qualification scope.

**Use it from your phone (or another device):** start the launcher with `-Lan -ApiKey <key>`, then open `http://<PC-IP>:<port>/` on the device and type the key in **Settings -> General -> API Key**. The desktop itself needs no key. The chat is a PWA, so it can be added to the home screen, and the same server serves it over the LAN - keep both devices on the same network and allow the port through the firewall if Windows asks.

## Current build and measured results

The Windows qualification system used an AMD Radeon RX 6800 XT, a Ryzen 7 7800X3D, and 16 GB of DDR5 RAM.

**v0.2.3 adds Qwen4 support and RDNA 2 decode optimizations**, using the TheRock ROCm 10.2.0 toolchain for `gfx1030`. Its llama.cpp upstream pin is [`d521ac526c4ab4e6669b1ef66a8903282e026e21`](https://github.com/ggml-org/llama.cpp/commit/d521ac526c4ab4e6669b1ef66a8903282e026e21). The owner authorized release at approximately 90% based on the prior verified 90.403% cohort. Final native build `e616aae316cea8143792d0d2f131776cfea2697c` (llama.cpp 1.1.1, build 14426) completed N=5 with a 2,860.500 MB/s median restore, 89.379% of its own raw median. The exact result is below the technical 90% and original all-size 95% thresholds; neither is recorded as passed. The owner-authorized v0.2.3 release has no hardware/PCIe ceiling claim. [Release notes](docs/releases/v0.2.3-windows-hip.md) · [Integration plan](RDNA2-Integration-Plan.md).

The current sweep covers **38 downloaded main models**, using their configured context/offload settings, Q8 K/V, temperature 0.4 and maximum output 32,768. Workload accuracy, model tool-use errors and infrastructure failures are reported separately. Previously completed cache/archive/compaction checks are retained as separate evidence and are not repeated in this workload sweep.

**Completed: 38/38.** Ornith Uncensored and ZoomGain passed both stages, including computed reports, CSV edits and readbacks. The remaining outcomes were 10 report-accuracy failures, 18 missing-report failures, three incomplete tool workflows, one readback failure and four resource-limited runs left unscored. The report separates recovered tool mistakes, observed aggregate mismatches, ranking/selection errors and incomplete work.

![Current per-model complex-workload and throughput results](benchmarks/rx6800xt/all-model-qualification-2026-12-10.png)

[All-model report](benchmarks/rx6800xt/all-model-qualification-2026-12-10.md) · [SVG](benchmarks/rx6800xt/all-model-qualification-2026-12-10.svg) · [Every response: TTFT, tokens and timings](benchmarks/rx6800xt/all-model-qualification-2026-12-10.json).

### ROCm 7.x and 10.x comparison

![Published ROCm 7.x and current ROCm 10.x prefill measurements](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.png)

[Prefill SVG](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.svg) · [Comparison methods and data](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.md).

![Published ROCm 7.x and current ROCm 10.x decode measurements](benchmarks/rx6800xt/rocm7-vs-rocm10-decode-2026-12-10.png)

[Decode SVG](benchmarks/rx6800xt/rocm7-vs-rocm10-decode-2026-12-10.svg) · [Measured comparison data](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.json).

**RDNA 2 patches applied:** all **14 Navi 21 patches** are integrated, with current-upstream compatibility and kernel safety fixes. The build targets `gfx1030` and retains HIP graphs, Q8 Flash Attention and KVarN support. The charts compare published ROCm 7.x measurements with the current TheRock 10.x build; the compiler, runtime and source also changed, so differences cannot be attributed to an individual patch. Exact model filenames are paired, missing values remain unmeasured, and cold prefill is distinguished from cached or historically unconfirmed-cold samples. [Patch/build provenance](docs/build-windows-hip.md) · [Published historical data](benchmarks/rx6800xt/historical-metrics-index.json).

### Qwen4

![Qwen4 compatibility, throughput, first-token timing and memory](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.png)

The compatibility measurement used **500,000 configured context** (500,224 allocated), Q8 K/V, batch 512, micro-batch 64 and eight threads. Existing mixed-Q4 main weights and an external IQ4_NL PLE table were used under the owner's downloaded-weight exception; this is not a Q8-weight result. The CPU file-mapped PLE table used explicit lazy loading. Optional LoRA and MTP were not selected. [Report](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.md) · [SVG](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.svg) · [JSON](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.json).

Separate speculative trials verified SSD restart for ngram-mod and an official Q8 MTP head at that saved 500K target preset. Longer output samples failed adoption gates; speculation remains off by default. The hipBLASLt trial also established no qualifying dispatch gain, so its default remains unchanged. [Speculative findings and chart](benchmarks/rx6800xt/qwen4-spec-components-2026-12-10.md) · [hipBLASLt outcome](docs/rdna2/windows-release/v0.2.3-hipblaslt-qualification.json).

## SSD streaming results

![Previously published SSD pipeline and integrated restore cohort](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.png)

The chart and linked report retain earlier cohorts: build 14420 measured **2.887 GB/s** against **3.200 GB/s** raw (**90.224%**); build 14426 measured **2.860 GB/s** against its own **3.200 GB/s** raw (**89.379%**) across five READY SSD restores of 769,056,768 physical bytes. The final cohort ranged from **2.778 to 2.867 GB/s**, with a **268.854 ms** median operation time and 32,044 cached tokens per restore. The prior calibrated build-8a cohort measured **2.879 / 3.185 GB/s** (**90.403%**). Its raw summary was reconstructed from saved XML and lacks pre-run file identity and proof that the file stayed unchanged during the run; no disk-cold claim is made. The owner authorized release at approximately 90% based on that prior cohort. The final exact result is **below the technical 90% and original all-size 95% thresholds**; neither is recorded as passed. Small-file overhead remains unqualified. Automatic snapshots use 2 MiB authentication leaves and a 48 MiB transfer ring. The earlier CPU-only 3.2 GB component measured 2.765 GB/s save and 3.053 GB/s restore. **Part 2 remains open for strict all-size qualification; no hardware or PCIe ceiling is inferred.** [Earlier report and stages](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.md) · [SVG](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.svg) · [Data](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.json).

## Runtime features

**How to use them:** chat normally in the same conversation; send document text or let tools read it into the chat. The runtime archives received originals, retrieves relevant evidence and compacts the working prompt automatically. Ask a specific follow-up about earlier content, or use `/v1/memory/search` and `/v1/memory/get` to inspect exact saved sources. Keep the persistent data directory across restarts/upgrades. [Practical guide with copyable archive examples](docs/memory-quickstart.md).

| Feature | Behavior |
| --- | --- |
| Persistent SSD cache | Independent per-model setup, turn, rolling-history and interval checkpoints reuse compatible causal prefixes across requests and restarts. Snapshots use atomic replacement, identity checks, SHA-256 verification and bounded streaming I/O. |
| Durable memory archive | Original messages, tool results and document content are archived before prompt compaction. Exact evidence remains retrievable with source identity rather than relying only on a summary. |
| Automatic context compaction | Triggers at 85% of effective context, or earlier when the output allowance will not fit. It works at request/tool-result boundaries within long user turns. Oversized documents and tool outputs use bounded processing while retaining archived originals. |
| Prefix continuity | System/persona/skills/tool definitions remain the static prefix. Compaction restores a compatible checkpoint and evaluates the changed suffix; new or rewritten tokens still require evaluation. |
| Client integration | Native memory behavior accepts ordinary supported Chat Completions requests, including transcript-derived identity without custom headers. Clients provide conversation history and execute their advertised tools. Optional app patches add UI conveniences. |

[Memory implementation status](docs/memory-archive-adapter-status.md) · [SSD streaming and long prompts](docs/ssd-streaming.md) · [Cache identity and limits](docs/auto-ssd-limitations.md) · [Integration plan](RDNA2-Integration-Plan.md).

Each model has an independent **80 GB** snapshot allowance; this is a ceiling, not reserved disk space. Snapshot admission retains **20 GB** free SSD space and uses up to **192 MiB** I/O workspace with a **512 MiB** physical-RAM reserve. Archive originals and KV snapshots are separate stores. The current qualification guard limits runtime resident memory to **14 GB decimal**, retaining **2 GiB** Windows available memory and separate commit headroom. Model-specific context, NGL and projector requirements are recorded in the [preset catalog](packaging/windows/presets/models.json) and [qualification report](benchmarks/rx6800xt/all-model-qualification-2026-12-10.md).

**Mandatory follow-up:** model training with Unsloth Studio will follow the completed tests, including tool use and the failures recorded here, when requested by the owner. It is not included in this runtime release. The remaining master-plan phases remain separately tracked; this release does not claim they are complete.

## What the runtime includes

Grouped by what you would use it for. Every runtime feature is one op on `/v1/runtime` (84 ops); `GET /v1/runtime` lists them all with their arguments and summaries. The full per-op specification is in [features explained](docs/rdna2/features-explained.md).

| Area | What is there |
| --- | --- |
| Chat and UI | Browser chat (PWA) with the models manager, MCP/Skills import, Glass box runtime panels, Library search and Settings; voice input and transcription; Markdown, PDFs as images, image and video inputs. |
| Memory and archive | Durable archive of originals with exact source IDs and hash-verified citations; automatic retrieval; 85% compaction with frozen summaries; working state; branch isolation and restart continuity; `POST /v1/memory/search` and `/v1/memory/get` for exact manual recall. |
| SSD and checkpoints | Automatic SSD prefix cache, the KV checkpoint registry, rewind, durable game mode (real unload/reload) and the preemptive scheduler. |
| KV and attention | KVarN compression presets, standard low-bit KV types, precision tails, activation steering, cascade advisory and Whiflash routing state. |
| Speculation | SSSD suffix-automaton decoding (opt-in), MTP trials, DFlash adaptive draft-max, best-of-n and the Spork planner. |
| MoE | MoE expert cache, the fingerprinted placement planner, the ReMoE router delta and routing statistics. |
| Computer use | Screen capture, UIA glance, element search, HID input and browser control over CDP, with the on-screen border and agent cursor. |
| Tools and skills | Native tools, the MCP host, workspace skills with progressive disclosure, personas/adapters, capability packs, hooks, triggers and guarded tool evolution. |
| Agents | Argus missions with bounded sub-missions, Round Table multi-role review, the Definition of Done gate and the model board. |
| Safety | The two-key rule for destructive actions, taint tracking, standing orders, Springdrift normative checks, the approval queue and hidden probes. |
| Observability | The bounded per-feature/per-level log ring, the activity counter and SSE events, telemetry, the dashboard, receipts, the agent ledger and OpenTelemetry export. |
| Training | Trajectory recording, output-origin tagging, PIVOT refinement and the idle self-training loop (the shipped trainer is a stub - no weights are produced). |
| CPU helpers | Embedding (bge-small), reranking (jina) and small reasoning - all CPU-only beside the GPU model, with each slot configurable in Settings -> CPU models. |
| Clients | Any OpenAI-compatible Chat Completions client; an opencode provider; Msty hooks; the browser extension; VS Code and other editors through a custom base URL. |

The Argus HUD (`RDNA2.Hud.ps1`, started by the launchers or the `Argus HUD` shortcut) is a native always-on-top overlay with two bubbles - missions/DoD/board and the Library - that works over any client, since it reads the runtime's own activity stream. The browser extension and the HUD's Library search connect to the same `/v1/runtime` surface.

## Project goals and to-do

A condensed roadmap from the master instruction set. Existing features must keep working; the goals below include further work, not a claim that every capability ships today. See the [integration plan](RDNA2-Integration-Plan.md) for the remaining work and verification gates.

| Category | Goal and remaining work |
| --- | --- |
| Baseline and compatibility | Maintain pinned llama.cpp/ROCm builds, reviewed RDNA 2 patches, reproducible provenance, saved model presets and selection auto-load, with no feature or quality regressions. |
| Storage and resources | Calibrate SSD throughput; improve bounded streaming, snapshot layout and compression; measure Windows RAM/commit/VRAM pressure and scheduling while preserving usable OS and tool resources. |
| Durable memory | Never miss compatible reusable cache state. Harden append-only archives, exact facts/caveats/source IDs, temporal and working memory, branch/restart/stop recovery, and layered mid-turn/document compaction with a frozen prefix. |
| Decode and prefill speed | Profile dense Q8 kernels, Wave32 attention, GEMV/GEMM and dispatch; qualify n-gram/retrieval speculation, MTP and draft methods by measured end-to-end gains and exact verification. |
| Knowledge and awareness | Add incremental repository/document indexing, automatic relevant-evidence retrieval, recursive corpus processing and memory hierarchies; support context-aware visual, browser, desktop, audio/video and physical interaction. |
| Agent execution and reasoning | Build client-independent native tools, MCP/skills/routing, persistent workers/PTY/IPC and replay; improve planning, deterministic calculations, neuro-symbolic verification, structured results, repair and progress-aware loop control. |
| Training and adaptation | Make Unsloth Studio/LoRA training a required follow-up; use recorded trajectories, verified outcomes, self-play and replay to improve tool use, reasoning, skills, routing and measured adaptive control. |
| MoE placement | Investigate expert placement/reuse last, through M0–M3 only after Phases 1–7 pass and the owner approves. |
| Qualification and delivery | Keep phase gates, security/correctness checks, realistic preset workloads, repeated recall/compaction/lifecycle tests and measured charts; deliver clean installers, current launchers and clear releases, with obsolete work removed safely. |

## Earlier visual reports

These charts retain their original model, preset and workload scope. Full historical token/TTFT tables and detailed failure descriptions are in the [historical metrics](docs/history/runtime-metrics-through-v0.2.2.md), keeping them separate from current results.

<details>
<summary>View the earlier performance, cache and memory charts</summary>


![Memory archive and 262,144-context compaction](benchmarks/rx6800xt/memory-archive-compaction.png)

[Report](benchmarks/rx6800xt/memory-archive-compaction.md) · [SVG](benchmarks/rx6800xt/memory-archive-compaction.svg) · [Data](benchmarks/rx6800xt/memory-archive-compaction.json).

![Multiple documents larger than the context window](benchmarks/rx6800xt/oversized-multidoc-2026-12-07.png)

[SVG](benchmarks/rx6800xt/oversized-multidoc-2026-12-07.svg) · [Document data](benchmarks/rx6800xt/oversized-multidoc-2026-12-07.json) · [Tool-result data](benchmarks/rx6800xt/oversized-tool-result-2026-12-07.json).

![Fresh-reboot rolling-cache and compaction](benchmarks/rx6800xt/rolling-cache-reboot-2026-12-07.png)

[Report](benchmarks/rx6800xt/rolling-cache-reboot-2026-12-07.md) · [SVG](benchmarks/rx6800xt/rolling-cache-reboot-2026-12-07.svg) · [Data](benchmarks/rx6800xt/rolling-cache-reboot-2026-12-07.json).

![Headerless OpenAI-compatible client restoring history after restart](benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.png)

[Report](benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.md) · [SVG](benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.svg) · [Data](benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.json).

![Historical runtime performance](benchmarks/rx6800xt/runtime-performance-report.png)

[SVG](benchmarks/rx6800xt/runtime-performance-report.svg) · [Response timing data](benchmarks/rx6800xt/rolling-response-ttft.json).

![All 30 historical measured response tables](benchmarks/rx6800xt/rolling-response-ttft.png)

[SVG](benchmarks/rx6800xt/rolling-response-ttft.svg) · [Historical tables](docs/history/runtime-metrics-through-v0.2.2.md).

![Historical Q8 long-context qualification](benchmarks/rx6800xt/q8-qualification.png)

[Report](benchmarks/rx6800xt/q8-qualification.md) · [SVG](benchmarks/rx6800xt/q8-qualification.svg) · [Data](benchmarks/rx6800xt/q8-qualification.json).

![Exploratory higher-KV and maximum-context qualification](benchmarks/rx6800xt/model-qualification-update.png)

[Report](benchmarks/rx6800xt/model-qualification-update.md) · [SVG](benchmarks/rx6800xt/model-qualification-update.svg) · [Data](benchmarks/rx6800xt/model-qualification-update.json).

</details>

## Project foundations

RDNA2-AgenticMemory.cpp builds on [BeeLlama.cpp by Anbeeld](https://github.com/Anbeeld/beellama.cpp) and [llama.cpp by the ggml authors and contributors](https://github.com/ggml-org/llama.cpp). See the [MIT license](LICENSE) for copyright and license terms.
