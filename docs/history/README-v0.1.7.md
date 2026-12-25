# RDNA2 16GB Runtime

Windows HIP runtime improvements and custom automatic SSD prefix caching for **compatible 16 GB RDNA 2 GPUs**, **benchmarked on the AMD Radeon RX 6800 XT**. The current `gfx1030` package targets the architecture shared by the **RX 6800, RX 6800 XT, RX 6900 XT and RX 6950 XT**. The benchmark host had a Ryzen 7 7800X3D (8 cores / 16 logical processors), 16 GB DDR5 system RAM and an eight-thread allowance.

GPU compatibility and benchmark coverage are separate: the implementation has no RX 6800 XT model-name lock. Results below were measured on that card; other compatible cards can use the runtime, with their own performance and resource results. Other AMD architectures require matching kernel/library builds and supported cache paths; 16 GB capacity alone does not select a compatible binary.

Based on [Anbeeld's BeeLlama.cpp v0.5.1](https://github.com/Anbeeld/beellama.cpp/tree/6e10ebe3a87e712911b7c9e0f9f36d7abd2a3552). The original [upstream README](../../README.upstream.md), MIT license and author notices are preserved.

The native runtime follows the upstream MIT license; retain upstream notices and see `LICENSE`. I use Msty Studio, but, **Msty Studio is proprietary and is not distributed here.** Its application bundles, modified client code, local configuration/database, persona/skills contents and tool definitions are excluded. These runtime files and presets do not by themselves install the private integration or provide a one-click Msty setup.

## Prebuilt Windows HIP preview

**v0.1.7 warm-slot SSD reuse, confirmed in the actual Msty UI:** after a background title request left a two-token live common prefix, the next GLM request restored **36,619 of 36,630 input tokens** and prefilled only **11 new tokens**. SSD import took **2.21 seconds**. The runtime now prefers a validated saved prefix when it reuses more tokens than the live state, rather than requiring an empty slot. [Exact UI lifecycle observations and timing boundaries](../../docs/ui-lifecycle-validation.md). This is GLM-specific UI evidence; the historical six-model benchmark table is unchanged.

**v0.1.6 setup retention:** a smaller setup with a different tool schema (for example, a background title request with no tools) cannot replace a valid larger complete setup snapshot. Genuine same-schema edits and larger updated setups remain eligible. This is a native server fix; model presets are unchanged.

**The v0.1.5 policy fix is included.** It fixes a Windows PowerShell 5.1 file-replacement error when regenerating an existing automatic SSD cache policy. Policy creation and replacement were exercised under Windows PowerShell 5.1. All model presets remain unchanged.

[Download the Windows gfx1030 release](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/releases/tag/v0.1.7-windows-hip-preview) to run without compiling. Extract the whole ZIP to a folder on any Windows drive, install the Microsoft VC++ x64 runtime if missing, and double-click **Start-RDNA2.cmd**. Choose a preset and locate your exact model/projector files on any Windows drive; GLM also requires its external compatible Jinja adapter. Paths are remembered locally. The package includes six presets, HIP dependencies, a local text/vision chat interface and an eight-thread launcher with sampled RAM supervision.

**Automatic SSD save/restore is enabled for all six presets.** The launcher generates the selected model's local identity policy and chooses writable cache storage automatically, without a fixed drive. The native server derives eligible setup/history prefixes from ordinary OpenAI Chat Completions requests; client-specific cache fields and Msty files are not required. Version 0.1.4 adds bounded streaming file I/O in the core runtime and bounded-workspace admission in the server. HIP and common libraries remain unchanged. Quick start (../../docs/prebuilt-windows.md, *removed historical file*) · [App guides](../../docs/app-integration.md) · [Streaming and long prompts](../../docs/ssd-streaming.md).

**Version 0.1.4: 12 GB SSD snapshots with bounded RAM.** Serialized KV state is transferred in chunks of at most 8 MiB (0.0084 GB); it is not loaded into a 12 GB system-RAM buffer. Token/operation metadata and temporary staging have separate bounded costs. The launcher uses eight CPU threads, retains the existing **6 GiB** owned-system-RAM allowance (6144 MiB; 6.44 GB), and supervises a minimum **2 GiB** free-system-RAM reserve. The per-file ceiling is 12,000,000,000 bytes and the steady owned-cache budget is 34.36 GB. Snapshot size does not expand model context or raw-file ingestion. No full 12 GB snapshot stress test or new model benchmark is claimed.

## Achieved results with the custom SSD implementation

The custom server-side automatic SSD implementation successfully restored **28,445–35,459 cached tokens**, processed only **39–503 new prompt tokens**, and completed the six accepted restored requests in **4.04–7.78 seconds**. That reused **98.28–99.89%** of input. Initial cache creation is setup cost, rather than the ongoing restored-cache performance. The recorded initial-creation/restored-request time ratios were **8.54–23.65×**, with different suffix/output lengths; these are observed request comparisons rather than GPU-kernel ratios.

[Achieved token metrics and request times](../../docs/achieved-results.md) · [Performance interpretation and resources](../../docs/performance-notes.md) · [Correct hardware facts](../../docs/hardware-facts.md) · [App-specific and universal guides](../../docs/app-integration.md)

The measurements predate these packaging/runtime updates: v0.1.2 removed fixed-drive restrictions, v0.1.3 raised the disk ceiling while retaining whole-payload RAM admission, and v0.1.4 replaces that whole-payload requirement with bounded streaming. **The new core/server DLL identities require a one-time fresh cache build for each used prefix.** Existing identity checks remain enforced. Historical token speeds and accuracy results are unchanged; these updates do not constitute new inference or full-size snapshot qualification.

## What is measured

- **750,000 requested / 750,080 allocated context**, with approximately 28,000–36,000 tokens actually populated. A fully populated 750,000-token prompt was not benchmarked.
- **12 accepted cache probes:** six fresh enabled-cache misses and six fresh SSD restores. Each included an enabled persona, nine enabled skill catalogue entries and 123 tool definitions. Skill bodies are available for on-demand reads rather than embedded in the setup; these cache probes made no tool calls.
- **Two supplemental nonce omissions** remain in the exported data. They restored the measured static prefix and recognized the current image but did not satisfy the fresh-nonce response check; they are not counted as accepted responses.
- **Earlier tools-only accuracy:** six accepted challenges, four dependent real tool calls plus a final-answer turn per model. Those requests used 122 native tool schemas without the active persona/skills system prefix. They were **not rerun** under the corrected complete setup.
- **SSD disabled: not measured for the current complete setup.** An enabled-cache miss includes cache construction and must not be substituted for a disabled-cache control.

These are observations from a private Msty Studio 3.0.1 integration on Windows build 26300, not a portable benchmark suite or a universal model-accuracy claim. The private full prefix is not published. The sanitized prompt templates test mechanics; they cannot reproduce the recorded token counts or rates bit for bit.

## Results

| Model | Vision | Weight quantization | K / V cache | FP16 recent tail | Cold enabled miss, seconds | Fresh SSD restore, seconds | Restore cached / new / generated tokens | Restore VRAM / system RAM peak, GB |
|---|---|---|---|---:|---:|---:|---|---|
| Huihui Qwythos | Tested and passed | Q4_K | q4_0 / q3_1 | 0 | 69.94 | 5.97 | 28704 / 500 / 159 | 12.67 / 1.19 |
| PINQWEN | Tested and passed | Q4_K_S | q4_0 / q3_1 | 0 | 68.44 | 5.44 | 28704 / 466 / 139 | 12.40 / 1.27 |
| Qwen2.5 Instruct | Text model | Q4_K_S | kvarn4 / kvarn3 | 0 | 74.49 | 4.04 | 28445 / 46 / 14 | 14.96 / 1.08 |
| Qwythos standard | Tested and passed | Q4_K_M | q4_0 / q3_1 | 0 | 70.90 | 4.71 | 28730 / 464 / 83 | 12.67 / 1.21 |
| Qwythos Heretic | Tested and passed | Q4_K_S | q4_0 / q3_1 | 0 | 66.41 | 7.78 | 28781 / 503 / 308 | 12.40 / 1.20 |
| GLM Q4_K_S | Text model | Q4_K_S | kvarn2 / kvarn2 | 2048 | 123.37 | 5.22 | 35459 / 39 / 10 | 15.12 / 1.55 |

Memory uses decimal **GB = 1,000,000,000 bytes**; hardware retains its conventional 16 GB label. VRAM is measured model-process dedicated memory, not the entire desktop's allocation. System RAM conservatively includes owned resident memory plus GPU allocations in system RAM. CPU usage is normalized across 16 logical processors; eight were allowed. Request windows exclude model-selection/loading time.

| Model            | New tokens prefilled | Prefill | Generated tokens | Decode |
| ---------------- | -------------------- | ------- | ---------------- | ------ |
| Huihui Qwythos   | 500                  | 298.61  | 159              | 69.85  |
| PINQWEN          | 466                  | 301.23  | 139              | 72.79  |
| Qwen2.5 Instruct | 46                   | 287.84  | 14               | 30.04  |
| Qwythos standard | 464                  | 301.43  | 83               | 69.58  |
| Qwythos Heretic  | 503                  | 318.20  | 308              | 73.67  |
| GLM Q4_K_S       | 39                   | 214.85  | 10               | 21.55  |


| Model            | Tokens prefilled | Prefill | Generated tokens | Decode |
| ---------------- | ---------------- | ------- | ---------------- | ------ |
| Huihui Qwythos   | 29,161           | 429.29  | 94               | 69.83  |
| PINQWEN          | 29,162           | 439.45  | 104              | 72.64  |
| Qwen2.5 Instruct | 28,483           | 401.75  | 14               | 29.76  |
| Qwythos standard | 29,187           | 423.72  | 98               | 69.96  |
| Qwythos Heretic  | 29,237           | 455.60  | 117              | 73.40  |
| GLM Q4_K_S       | 35,490           | 299.87  | 12               | 21.39  |

![Observed cache performance](../../benchmarks/rx6800xt/performance-chart.png)

[Vector chart](../../benchmarks/rx6800xt/performance-chart.svg) · [Chart tables](../../benchmarks/rx6800xt/performance-chart.md) · [Measurement methods](../../docs/measurements.md) · [JSON observations](../../benchmarks/rx6800xt/observations.json) · [14 cache observation rows](../../benchmarks/rx6800xt/cache-phases.csv)

## Native changes represented by the observations

| Area | Scope |
|---|---|
| RDNA2 HIP attention | Bounded temporary dequantization windows and numerically checked attention-result merging for selected cache routes; context is not shortened |
| Dense KVarN paths | Selected low-bit cache formats with a bounded prefill route on this GPU |
| SSD prefix state | Actual formatted/tokenized causal prefixes; model/runtime/cache identity checks, streamed state files, integrity checks and atomic publication |
| Incremental prefix reuse | Tool/template changes are checked against actual matching prefixes; recurrent/hybrid state requires a valid saved checkpoint |
| Cold loader readiness | A native two-second readiness window when retiring cold-load work; warm requests avoid an unconditional delay |
| RAM admission | Payload plus operating reserve before cache operations; avoid charging the same resident saved payload twice |
| GLM compatibility | Observation-end token and native output parsing; the measured setup also used a model-specific external chat adapter |

The measured native base was `6e10ebe3a87e712911b7c9e0f9f36d7abd2a3552` with local patches. Recorded native binary identities are included in the JSON export. Measurements predate public publication and are not claims about an unmodified base commit or a branch containing only release-CI changes. Use the repository's final source/tag receipt for the published patch revision.

## Configuration and reproduction boundary

Model weight quantization and K/V cache quantization are separate. Original weight quants are retained. The complete per-model settings and native build instructions are in [presets](../../docs/presets.md), [Windows HIP build notes](../../docs/build-windows-hip.md) and [SSD integration limitations](../../docs/auto-ssd-limitations.md).

The recorded common settings were batch 512, one parallel slot, eight CPU and batch threads, Flash Attention on, direct I/O loading, maximum output 32,768, top-p 0.95, top-k 20, min-p 0, repeat penalty 1 and presence/frequency penalties 0. Per-model cache/micro-batch/temperature/tail choices appear above. Four vision models used matching Q8 projectors with an image-token limit of 512. Weights and projectors are not included.

For a synthetic mechanics check use [the cache-probe template](../../prompts/cache-probe-template.txt) or [the dependent-tool template](../../prompts/workflow-template.txt). Replace the fixture placeholders and supply your own permitted tool set. A full replay of the reported rates requires the original private prefix, exact schemas, model files, runtime and host conditions; these private inputs are not redistributed.

The observed safety envelope allowed at most 6.44 GB concurrent owned system RAM, kept at least 2.15 GB globally free, and used a 2.42 GB early-stop margin. The private client's process guard is not part of this native runtime distribution. Do not assume the repository alone enforces those application-level limits.

## Publication checks

The exported CPU codec/online-softmax fixture passed **460 assertions** against the measured runtime's `ggml-base.dll`, without loading a model or running a GPU test. [Validation receipt](../../docs/rdna2/publication-validation.json). The clean source patch, source provenance, JSON/CSV exports, image metadata and private-file exclusions were checked before publication. A clean unified native build and the sanitized GPU fixtures were not rerun for this upload.

See [native source and test scope](../../docs/rdna2/native-changes.md) and the [source manifest](../../docs/rdna2/native-source-manifest.json) for the exact reviewed runtime files and retained compatibility restrictions.
