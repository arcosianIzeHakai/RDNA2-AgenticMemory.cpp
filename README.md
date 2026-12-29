<div align="center">

# RDNA2-AgenticMemory.cpp

**Local AI runtime for Windows & 16 GB AMD RDNA 2 GPUs (`gfx1030`)**

[![Release](https://img.shields.io/badge/release-v1.1.0-e8501a)](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest)
[![Platform](https://img.shields.io/badge/Windows-ROCm%2010.2%20%7C%20gfx1030-0078D6)](docs/hardware-facts.md)
[![Runtime API](https://img.shields.io/badge/%2Fv1%2Fruntime-105%20ops-3a82f6)](docs/rdna2/features-explained.md)
[![Presets](https://img.shields.io/badge/presets-36%20models-2e7d32)](docs/presets.md)
[![Tests](https://img.shields.io/badge/ctest-421%2F424%20(%23188%20skipped)-brightgreen)](docs/releases/v0.2.8-windows-hip.md)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[**Download v1.1.0 (Windows)**](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v1.1.0-RDNA2-Runtime/RDNA2-16GB-Windows-HIP-gfx1030-v1.1.0.zip) ·
[**Linux Tarball**](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v1.1.0-RDNA2-Runtime/RDNA2-16GB-Linux-HIP-gfx1030-v1.1.0.tar.gz) ·
[**Quick Start**](#quick-start) ·
[**Features**](#features) ·
[**Performance**](#measured-performance) ·
[**API**](#runtime-api) ·
[**Docs**](#documentation) ·
[**Website**](https://arcosianizehakai.github.io/RDNA2-AgenticMemory.cpp/)

</div>

---

A **Windows-native** HIP fork of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) built on [`BeeLlama.cpp`](https://github.com/Anbeeld/beellama.cpp) and TheRock ROCm 10.2 — focused on **persistent agent memory** for 16 GB RDNA 2 GPUs (`gfx1030`), distinct from Linux-first low-bit MoE engines. Brings SSD KV-cache reuse, a durable memory archive, automatic 85% context compaction, and a unified 105-op runtime with local image, video, video+audio, audio, and speech generation for **any** OpenAI Chat Completions client.

## Quick Start

1. Extract **`RDNA2-16GB-Windows-HIP-gfx1030-v1.1.0.zip`** from [Releases](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest).
2. Run **`Start-RDNA2.cmd`** and pick a preset. For the **`RDNA2 Runtime`** GUI shortcut, first run **`Create-Shortcuts.ps1`**.
3. Point it at your local GGUF file(s) — models, projectors, and PLE tables are kept locally and not bundled.

| Option | Command |
| --- | --- |
| List presets | `Start-RDNA2.cmd -ListPresets` |
| Phone / LAN PWA | `Start-RDNA2.cmd -Lan -ApiKey <key>` |
| Disable Argus HUD | `Start-RDNA2.cmd -NoHud` |
| Standalone HUD | `Argus HUD` desktop shortcut (after `Create-Shortcuts.ps1`) |
| Optional Msty hooks | `Setup-Msty.cmd` (auto-load on select, identity, tool guard) |

## Features

Full op-by-op reference in [**Features Explained**](docs/rdna2/features-explained.md).

| Category | Capabilities |
| --- | --- |
| **Memory & Compaction** | Append-only archive of original messages, tool outputs, and documents with hash-verified source IDs; automatic evidence retrieval; 85% context compaction with frozen summaries; archive maintenance and related memory operations use `/v1/runtime` ops such as `archive/maintenance`, `experience`, and `rewind`. |
| **SSD Cache & Checkpoints** | Per-model prefix cache with atomic writes and SHA-256 verification; KV checkpoint registry, `rewind`, durable `game-mode` (unload/reload), and preemptive `scheduler`. |
| **KV, Attention & MoE** | `q8_0` K/V presets, KVarN precision tails (`--kv-tail-tokens`), activation steering (`steer`), cascade `advisory`/`whiflash`, automatic MoE placement planner & device cache (`--fit-plan on` / `--fit-apply` **ON by default**, `--fit-plan off` opts out; explicit `--moe-cache-mib N` wins), dynamic prompt RAM cache (`cache_ram_auto` **ON by default**, explicit `-cram N` wins), and `--moe-router-delta`. |
| **Speculation & Sampling** | DFlash2 (`--spec-type draft-dflash2`, **up to 2.0–4.2×** on VRAM-resident dense `Q8_0`; *speculative wins dense, loses on host-spilling MoE — keep off for that case*), SSSD suffix-automaton decoding (default off), `spork` planner, `speculative/plan`, and `best-of-n`. *(MTP & Palette KV remain default-off.)* |
| **Vision, Video & LoRA** | Local `mmproj` image input, ffmpeg-backed `input_video` decoding, multimodal `media-cache`, and `--lora` adapters with adapter- and scale-bound SSD cache identity. |
| **Media Generation** | Native HIP media workers for FLUX.2 images, Wan 2.2 video / audio-conditioned video, LTX-2.3 joint video+audio, Stable Audio 3 music/SFX, and Qwen3-TTS / Kokoro speech; server-owned `config/media-model-catalog.json` profile discovery, actions and defaults over `/v1/runtime`; one-click chat `+` composer, reference uploads, audible AVI preview, durable FIFO job queue with cancellation and opt-in retention/queue/output/disk policies (all `0` = unlimited by default), placement controls, and direct-job archive/ledger/log/telemetry records. |
| **Tools, Indexing & Skills** | All **68 tools** (`64` server + `4` browser built-ins) and **35/35** runtime features **enabled by default with zero flags** (opt out via `--tools none`, `--no-agent`, or `--no-*`); multi-step `tool/program`, MCP host + default-on `/cors-proxy` (localhost/LAN allowed), workspace indexing (search, embed, rerank, scan, HIE, coverage), `rlm/exec`, capability packs, hooks, triggers, personas, episodic anchors, generative skill authoring/macros/shootouts, and `tools/evolve`. |
| **Agents & Argus HUD** | **Argus** missions, **Round Table** multi-role review, **Model Board**, **Definition of Done** gate, and the native WPF **Argus HUD** overlay (missions + Library search bubbles reacting to any client). |
| **Safety & Observability** | Scoped destructive-action confirmation (owner approval, two independent human tokens, or one human grant plus a model second proposal reported as `model_second_key`; the OS sandbox is the enforcement boundary), taint tracking, standing orders, **Springdrift** normative checks, approval queue, probes; bounded per-feature log ring (`logs`), SSE activity stream (`events`), `telemetry`, hash-chained `ledger`, `receipts`, `otel`, and archived direct media jobs with ledger/log/telemetry records. |
| **CPU Helpers & Media Setup** | Side-by-side CPU-only helpers (`embed`: bge-small, `rank`: jina, `reason`: user-configured in **Settings -> CPU models**), plus **Settings -> Media generation** for local media profiles, defaults, reference uploads, and model scanning. |
| **UI & Clients** | Built-in PWA chat (Library, Glass Box, Logs, Runtime, CPU helpers, Media generation, one-click `+` media composer with server-owned job cards), `scripts/rdna2-media.py` CLI, `opencode`, optional **Msty Studio** hooks, **RDNA2 Runtime Connector** browser extension, and any OpenAI-compatible client. |

## Runtime API

All 105 runtime operations share **one** endpoint (`/v1/runtime`, 130 method combinations), including memory archive, maintenance, experience, and rewind ops. On the same server and port, inference and tools support **OpenAI** Chat Completions (`/v1/chat/completions`), Responses (`/v1/responses`), Completions (`/v1/completions`), Audio/Speech/Realtime (`/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/realtime`), Images (`/v1/images/generations` over `runtime.media.generate_image`, `b64_json`), Embeddings/Rerank (`/v1/embeddings`, `/v1/rerank`), **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`), **Ollama API** (`/api/version`, `/api/tags`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`), **Google Gemini REST** (`/v1beta/models`, `/v1beta/models/<model>:generateContent|:streamGenerateContent|:countTokens`), **Vertex AI compat**, and **MCP Streamable HTTP** (`/mcp` over the existing `/tools` registry) — with every chat protocol routed through the shared memory archive, compaction, auto-SSD, and tool pipeline. *(OpenAI Assistants/Threads intentionally excluded.)* Media generation, defaults, profile CRUD, model scanning, reference uploads, and media jobs all use `/v1/runtime` (refer to `docs/rdna2/media-generation-configuration.md` and `scripts/rdna2-media.py`).

```http
GET    /v1/runtime                                   # Op index {op, methods, args, summary}
GET    /v1/runtime?op=<name>&<args>                  # Query (e.g. ?op=status, ?op=logs, ?op=events)
POST   /v1/runtime  {"op":"<name>","params":{...}}   # Execute an op (bare name or runtime. prefix)
DELETE /v1/runtime?op=logs                           # Clear the in-process log ring
```

## Measured Performance

Target: **16 GB AMD RDNA 2 (`gfx1030`)** — RX 6800 / 6800 XT / 6900 XT / 6950 XT.  
Benchmark host: **RX 6800 XT · Ryzen 7 7800X3D · 16 GB DDR5-5200 · Windows · ROCm 10.2.0** (14 Navi 21 patches, upstream pin `d521ac526c4a`). Default launcher & runtime limits (`v0.2.5.2+`): RAM cap, free-RAM floor, and all software SSD/cache quotas and reserves **unlocked** (`0` = unlimited/disabled; opt-in via env vars or policy files), 8 CPU threads. *(Note: throughput, SSD-restore, SSSD, media-cache, and LoRA rows below were measured on **`v0.2.4`** binaries and have not yet been re-measured on `v0.2.5.2` with `GGML_OPENMP=OFF`.)*

| Metric | Workload | Result |
| --- | --- | --- |
| **Decode (dense)** | Qwen3.8-9B `Q8_0`, Q8 KV, FA (`llama-bench`) | **54.05 tok/s** median (52.81 @ 4K) |
| **Decode (MoE)** | Qwen4-35B-A3B-REAP25 (non-speculative; quant not listed in source row) | **78.15 tok/s** (72.31 w/ LoRA = `0.925×`) |
| **Prefill** | Ornith-1.0-9B `Q8_0`, 5,796-token prompt | **962.47 tok/s** (TTFT 6,022 ms) |
| **Effective bandwidth** | Q8_0 `mmvq` (31 VGPRs, 16/16 waves, 0 spills) | **458 GB/s** (89.5% of 512 GB/s nominal; ~5% headroom not ruled out) |
| **SSD restore** | 769 MB checkpoint (32,044 tokens, N=5) | **2.860 GB/s** median (89.38% of 3.200 GB/s matched raw; separate CPU 3.2 GB component: 3.053 GB/s) |
| **SSSD (default off; opt-in per preset)** | CPU-only suffix-automaton drafter (`v0.2.4` run) | **2.54×** replay (0.913) · **−4.3%** adversarial · **+20.6%** wall 5-turn (25–51% acc., above 10% gate) · **−7%** prose |
| **Media cache** | Repeat image encode vs cold | **276–282 ms** vs 2,068 ms |
| **LoRA adapter** | Qwen4-35B-A3B-REAP25 | **0.925×** decode (72.31 vs 78.15 tok/s), +697 MiB VRAM |
| **Argus HUD** | Windows PowerShell 5.1, live `/props` trigger | **127.71 MB** private / **141.93 MB** WS · **96.5 ms** trigger |
| **RAM pressure guard** | `-cram auto`, 6 GiB external pressure | **448 → 200.6 MiB** (no thrash, regrew on release) |
| **Model presets** | 36 profiles (`q8_0` K/V, temp `0.4`, 32K max out) | `131K × 3` · `262K × 29` · `500K × 4` (22 vision) |
| **Test suite** | Full 423-test `ctest` (`v0.2.6.1` run) + `v1.1.0` targeted, parity & live suites | **422/423** (`v0.2.6.1`, `#188` skipped) · `v1.1.0` `17/17` targeted, `1,269/1,269` R1/R2 + `806/806` regression parity (see [v1.1.0 notes](docs/releases/v1.1.0-windows-hip.md)) |

<details>
<summary><b>Charts</b> — all-model sweep, ROCm 7 vs 10, Qwen4, SSD pipeline</summary>

<br>

![All-model results](benchmarks/rx6800xt/all-model-qualification-2026-12-10.png)

[All-model report](benchmarks/rx6800xt/all-model-qualification-2026-12-10.md) · [JSON](benchmarks/rx6800xt/all-model-qualification-2026-12-10.json)

![ROCm 7.x vs 10.x prefill](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.png)
![ROCm 7.x vs 10.x decode](benchmarks/rx6800xt/rocm7-vs-rocm10-decode-2026-12-10.png)

[ROCm comparison](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.md) · [Data](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.json)

![Qwen4 compatibility](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.png)

[Qwen4 report](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.md) · [Spec trials](benchmarks/rx6800xt/qwen4-spec-components-2026-12-10.md)

![SSD pipeline throughput](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.png)

[SSD report](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.md) · [Historical v0.2.2 metrics](docs/history/runtime-metrics-through-v0.2.2.md)

</details>

## Documentation

| Guide | Contents |
| --- | --- |
| [Features Explained](docs/rdna2/features-explained.md) | Concise reference for all 105 `/v1/runtime` ops & client integrations |
| [Installation](docs/install.md) | Requirements, launch modes, checksums, and shortcuts |
| [Memory Quickstart](docs/memory-quickstart.md) | Archive search/get examples and automatic compaction |
| [Media Generation](docs/rdna2/media-generation-configuration.md) | Local media setup, `/v1/runtime` media ops, opt-in vs format-inherent bounds (`0` = unlimited), cache/offloading vs LLM MoE separation, model-family license matrix, and `scripts/rdna2-media.py` CLI |
| [Model-Family Licenses](docs/rdna2/model-family-license-matrix.md) | Per-family license/redistribution matrix for the 8 catalog families (no weights bundled); explicit unknowns where in-tree evidence is missing |
| [Cache/Offload vs MoE](docs/rdna2/cache-offload-vs-moe.md) | Media disk placement vs LLM auto-SSD/memory archive vs LLM MoE expert offloading (`--moe-cache-mib`) — separate processes, configs and caches |
| [Audio Licenses & Source](AUDIO-LICENSES.md) | Combined-work GPL-3.0-or-later notice for `audiocpp.dll` (static eSpeak-ng 1.52.0 + `audio.cpp`), MIT `rdna2-audio-worker.exe`, and `audio-compliance-source-v0.2.6.zip` written offer |
| [App Integration](docs/app-integration.md) | Msty Studio, `opencode`, browser extension, phone PWA, and OpenAI clients |
| [Model Presets](docs/presets.md) | The 36 configured model profiles |
| [Build from Source](docs/build-windows-hip.md) | Windows HIP / ROCm 10.2 build and patch provenance |
| [Measured Metrics](docs/rdna2/metrics-2026-12-21.md) | Full benchmark table and SVG charts |
| [SSD Streaming](docs/ssd-streaming.md) · [Cache Limits](docs/auto-ssd-limitations.md) | Storage pipeline and checkpoint-quantized prefix reuse |
| [Quant Kernels vs Baseline](docs/rdna2/quant-kernels-vs-baseline.md) | Plain-English guide ("do I have to change presets?"), exact per-fix benefits, measured tok/s / µs / VRAM / PPL deltas, zero-bloat proof, and `no_go` experiments |
| [v1.1.0 Release Notes](docs/releases/v1.1.0-windows-hip.md) | Latest release: native `gfx1030` quant formats (`IQ1_M` MMQ, `F8_E5M2`, `FITQ2`, `QTIP`, `AQLM`, `PTQ1_0`/`PQ2_0`/`TQ1_0`/`TQ2_0`), `MUL_MAT_ID` `n=8` cliff fixes (`1.86×–2.93×`), 16 MiB Windows stack fix, and non-recursive secret redaction |
| [v1.0.0 Release Notes](docs/releases/v1.0.0-windows-hip.md) | Previous release: full `v0.2.7.1 → v1.0.0` notes — Q8_0 FA fix (+38% @ 64K), DFlash2 Q8_0, streaming MoE, concurrent CPU Kokoro 54-voice TTS + Whisper Q8_0 STT, Voice Chat bar, Argus/Round Table steering, 26-file reliability audit hardening |
| [v0.2.9 Release Notes](docs/releases/v0.2.9-windows-hip.md) | Pre-1.0 milestone: concurrent offline CPU voice loop, steering op, Voice Chat bar, and audit hardening |
| [v0.2.8 Release Notes](docs/releases/v0.2.8-windows-hip.md) | Pre-1.0 milestone: Q8_0 FA fix, DFlash2 Q8_0, 9.9× lower 64-tool latency, zero-flag 60 GB streaming MoE, Group A defaults, compat/vision/FLUX.2 fixes |
| [v0.2.7.1 Release Notes](docs/releases/v0.2.7.1-windows-hip.md) | Previous release: Ollama, Gemini REST, OpenAI Images, and MCP Streamable HTTP compat APIs on the single server (no Assistants), plus README Anthropic/Responses sync |
| [v0.2.7 Release Notes](docs/releases/v0.2.7-windows-hip.md) | Previous release: Argus native tools, LTX native-HIP `fsr3_of`/`rife_hip`, computer use, storage-engine speedup, default-on zero-flag launchers, bundled FidelityFX/`heic-to`/RIFE-4.25 assets |
| [v0.2.6.2 Release Notes](docs/releases/v0.2.6.2-windows-hip.md) | Historical: TGA/WebP validation fix, bundled `scripts/rdna2-media.py` CLI, doc/link/status reconciliation |

---

Built on [**BeeLlama.cpp**](https://github.com/Anbeeld/beellama.cpp) and [**llama.cpp**](https://github.com/ggml-org/llama.cpp). Licensed under [**MIT**](LICENSE). Original upstream README: [`README.upstream.md`](README.upstream.md).
