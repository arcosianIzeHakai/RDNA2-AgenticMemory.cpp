<div align="center">

# RDNA2-AgenticMemory.cpp

**Local AI runtime for Windows & 16 GB AMD RDNA 2 GPUs (`gfx1030`)**

[![Release](https://img.shields.io/github/v/release/arcosianIzeHakai/RDNA2-AgenticMemory.cpp?label=release&color=e8501a)](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest)
[![Platform](https://img.shields.io/badge/Windows-ROCm%2010.2%20%7C%20gfx1030-0078D6)](docs/hardware-facts.md)
[![Runtime API](https://img.shields.io/badge/%2Fv1%2Fruntime-84%20ops-3a82f6)](docs/rdna2/features-explained.md)
[![Presets](https://img.shields.io/badge/presets-36%20models-2e7d32)](docs/presets.md)
[![Tests](https://img.shields.io/badge/pre--recovery%20ctest-416%2F416-yellowgreen)](docs/releases/v0.2.4-windows-hip.md#verification-status)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[**Download v0.2.4**](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v0.2.4-RDNA2-Runtime/RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip) ·
[**Quick Start**](#quick-start) ·
[**Features**](#features) ·
[**Performance**](#measured-performance) ·
[**API**](#runtime-api) ·
[**Docs**](#documentation) ·
[**Website**](https://arcosianizehakai.github.io/RDNA2-AgenticMemory.cpp/)

</div>

---

A **Windows-native** HIP fork of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) built on [`BeeLlama.cpp`](https://github.com/Anbeeld/beellama.cpp) and TheRock ROCm 10.2 — focused on **persistent agent memory** for 16 GB RDNA 2 GPUs (`gfx1030`), distinct from Linux-first low-bit MoE engines. Brings SSD KV-cache reuse, a durable memory archive, automatic 85% context compaction, and a unified 84-op runtime to **any** OpenAI Chat Completions client.

## Quick Start

1. Extract **`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip`** from [Releases](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest).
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
| **Memory & Compaction** | Append-only archive of original messages, tool outputs, and documents with hash-verified source IDs; automatic evidence retrieval; 85% context compaction with frozen summaries; `POST /v1/memory/search` & `/v1/memory/get`. |
| **SSD Cache & Checkpoints** | Per-model prefix cache (**80 GB** ceiling, 20 GB free-disk guard) with atomic writes and SHA-256 verification; KV checkpoint registry, `rewind`, durable `game-mode` (unload/reload), and preemptive `scheduler`. |
| **KV, Attention & MoE** | `q8_0` K/V presets, KVarN precision tails (`--kv-tail-tokens`), activation steering (`steer`), cascade `advisory`/`whiflash`, per-model MoE expert cache (`--moe-cache-mib`), placement planner (`--fit-plan`), and `--moe-router-delta`. |
| **Speculation & Sampling** | SSSD suffix-automaton decoding, `spork` planner, `speculative/plan`, and `best-of-n`. *(MTP & Palette KV remain default-off.)* |
| **Vision, Video & LoRA** | Local `mmproj` image input, ffmpeg-backed `input_video` decoding, multimodal `media-cache`, and `--lora` adapters with adapter- and scale-bound SSD cache identity. |
| **Tools, Indexing & Skills** | Native tool dispatch, multi-step `tool/program`, MCP host, workspace indexing (search, embed, rerank, scan, HIE, coverage), `rlm/exec`, capability packs, hooks, triggers, personas, skill authoring/macros/shootouts, and `tools/evolve`. |
| **Agents & Argus HUD** | **Argus** missions, **Round Table** multi-role review, **Model Board**, **Definition of Done** gate, and the native WPF **Argus HUD** overlay (missions + Library search bubbles reacting to any client). |
| **Safety & Observability** | Two-key destructive confirmation, taint tracking, standing orders, **Springdrift** normative checks, approval queue, probes; bounded per-feature log ring (`logs`), SSE activity stream (`events`), `telemetry`, hash-chained `ledger`, `receipts`, and `otel`. |
| **CPU Helpers** | Side-by-side CPU-only workers (`embed`: bge-small, `rank`: jina, `reason`: user-configured in **Settings → CPU models**) keeping the GPU dedicated to the primary model. |
| **UI & Clients** | Built-in PWA chat (Library, Glass Box, Logs, Runtime & CPU settings), `opencode`, optional **Msty Studio** hooks, **RDNA2 Runtime Connector** browser extension, and any OpenAI-compatible client. |

## Runtime API

All 84 runtime operations share **one** endpoint (`/v1/runtime`, 109 method combinations). Inference uses OpenAI Chat Completions (`/v1/chat/completions`, `/v1/models`, `/props`, `/health`) plus `/v1/memory/*` *(no Anthropic Messages / Responses / TTS / image-gen endpoints)*.

```http
GET    /v1/runtime                                   # Op index {op, methods, args, summary}
GET    /v1/runtime?op=<name>&<args>                  # Query (e.g. ?op=status, ?op=logs, ?op=events)
POST   /v1/runtime  {"op":"<name>","params":{...}}   # Execute an op (bare name or runtime. prefix)
DELETE /v1/runtime?op=logs                           # Clear the in-process log ring
```

## Measured Performance

Target: **16 GB AMD RDNA 2 (`gfx1030`)** — RX 6800 / 6800 XT / 6900 XT / 6950 XT.  
Benchmark host: **RX 6800 XT · Ryzen 7 7800X3D · 16 GB DDR5-5200 · Windows · ROCm 10.2.0** (14 Navi 21 patches, upstream pin `d521ac526c4a`). Default launcher limits: 14 GB decimal RAM cap, 2,048 MiB free-RAM floor, 8 logical CPUs.

| Metric | Workload | Result |
| --- | --- | --- |
| **Decode (dense)** | Qwen3.8-9B `Q8_0`, Q8 KV, FA (`llama-bench`) | **54.05 tok/s** median (52.81 @ 4K) |
| **Decode (MoE)** | Qwen4-35B-A3B-REAP25 (`UD-Q4_K_XL`, non-speculative) | **78.15 tok/s** (72.31 w/ LoRA = `0.925×`) |
| **Prefill** | Ornith-1.0-9B `Q8_0`, 5,796-token prompt | **962.47 tok/s** (TTFT 6,022 ms) |
| **Effective bandwidth** | Q8_0 `mmvq` (31 VGPRs, 16/16 waves, 0 spills) | **458 GB/s** (89.5% of 512 GB/s nominal; ~5% headroom not ruled out) |
| **SSD restore** | 769 MB checkpoint (32,044 tokens) | **2.86–3.05 GB/s** (89.4–95.5% of matched raw) |
| **SSSD (all 36 presets)** | CPU-only suffix-automaton drafter | **2.54×** replay (0.913) · **−4.3%** adversarial · **+20.6%** wall 5-turn (pre-gate) · **−7%** prose |
| **Media cache** | Repeat image encode vs cold | **276–282 ms** vs 2,068 ms |
| **LoRA adapter** | Qwen4-35B-A3B-REAP25 | **0.925×** decode (72.31 vs 78.15 tok/s), +697 MiB VRAM |
| **Argus HUD** | Windows PowerShell 5.1, live `/props` trigger | **127.71 MB** private / **141.93 MB** WS · **96.5 ms** trigger |
| **RAM pressure guard** | `-cram auto`, 6 GiB external pressure | **448 → 200.6 MiB** (no thrash, regrew on release) |
| **Model presets** | 36 profiles (`q8_0` K/V, temp `0.4`, 32K max out) | `131K × 3` · `262K × 29` · `500K × 4` (22 vision) |
| **Test suite** | Pre-recovery dirty tree (`build\phase7-rocm102`, 2026-12-22) | **416/416 passed** *(not yet rerun on recovered HEAD `3a84639` — see [provenance](docs/releases/v0.2.4-windows-hip.md#provenance--tag-status))* |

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
| [Features Explained](docs/rdna2/features-explained.md) | Concise reference for all 84 `/v1/runtime` ops & client integrations |
| [Installation](docs/install.md) | Requirements, launch modes, checksums, and shortcuts |
| [Memory Quickstart](docs/memory-quickstart.md) | Archive search/get examples and automatic compaction |
| [App Integration](docs/app-integration.md) | Msty Studio, `opencode`, browser extension, phone PWA, and OpenAI clients |
| [Model Presets](docs/presets.md) | The 36 configured model profiles |
| [Build from Source](docs/build-windows-hip.md) | Windows HIP / ROCm 10.2 build and patch provenance |
| [Measured Metrics](docs/rdna2/metrics-2026-12-21.md) | Full benchmark table and SVG charts |
| [SSD Streaming](docs/ssd-streaming.md) · [Cache Limits](docs/auto-ssd-limitations.md) | Storage pipeline and checkpoint-quantized prefix reuse |
| [v0.2.4 Release Notes](docs/releases/v0.2.4-windows-hip.md) | Release summary, provenance status, and asset hashes |

---

Built on [**BeeLlama.cpp**](https://github.com/Anbeeld/beellama.cpp) and [**llama.cpp**](https://github.com/ggml-org/llama.cpp). Licensed under [**MIT**](LICENSE). Original upstream README: [`README.upstream.md`](README.upstream.md).



### Primary Download
- **Primary:** `RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip` (`219,435,913` bytes, SHA-256: `b2f427b1b43c27542de99152f3a035bfde2a1cd590130783b7e030670736730d`)
- **Superseded:** `RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4.zip` (`220,651,174` bytes, SHA-256: `6aa079efd280a776df8a48a475347a5fa7ff207427805567e9817c431000ef2b`)

### Provenance & Verification Status
- **Tag drift notice:** Tag `v0.2.4` points to `10e779ec` (prior to docs reconciliation and the updated ZIP). Both ZIPs were built from the pre-recovery dirty tree (`build\phase7-rocm102`, 2026-12-22), where sequential `ctest` passed **416/416** (`test-kv-palette` #276 passed in `0.36 s`).
- Commit `3a846396` later restored 47 Argus/UI/test/packaging files into `main` without a fresh ROCm GPU rebuild (`fresh_rocm_build: false`; CPU configure + syntax + 42 component checks passed). Re-tagging to a single rebuilt commit requires a fresh clone and ROCm 10.2 toolchain.
- See `docs/releases/v0.2.4-windows-hip.md` for full provenance, KV codec source inventory (13 modules in tree; `ActiveKV` not standalone), and API scope (Chat Completions + `/v1/runtime` + `/v1/memory/*`).

### Key Metrics (RX 6800 XT / gfx1030, Windows HIP)
- **Qwen4-35B-A3B-REAP25:** `78.15 tok/s` non-speculative (`72.31 tok/s` w/ LoRA = `0.925×`)
- **Measured bandwidth:** `458 GB/s` (`89.5%` of nominal 512 GB/s, max occupancy, zero spills; ~5% headroom not ruled out)
- **SSSD (CPU-only single-path suffix-automaton drafter, enabled in all 36 presets):** `2.54×` high-acceptance replay (`0.913`), `−4.3%` adversarial low-acceptance (post-gate), `+20.6%` wall time (slower) on 5-turn agent replay pre-gate, `−7%` prose
