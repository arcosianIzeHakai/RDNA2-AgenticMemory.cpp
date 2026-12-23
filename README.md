<div align="center">

# RDNA2-AgenticMemory.cpp

**Local AI inference for Windows & 16 GB AMD RDNA 2 GPUs (`gfx1030`)**  
Persistent SSD KV-cache reuse · Durable memory archive · Automatic context compaction · Client-agnostic runtime

[![Release](https://img.shields.io/github/v/release/arcosianIzeHakai/RDNA2-AgenticMemory.cpp?label=release&color=e8501a)](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest)
[![Platform](https://img.shields.io/badge/Windows-ROCm%2010.2%20%7C%20gfx1030-0078D6)](#hardware-target)
[![Runtime Ops](https://img.shields.io/badge/%2Fv1%2Fruntime-84%20ops-3a82f6)](docs/rdna2/features-explained.md)
[![Presets](https://img.shields.io/badge/presets-36%20models-2e7d32)](docs/presets.md)
[![Tests](https://img.shields.io/badge/ctest-416%2F416%20passing-brightgreen)](docs/releases/v0.2.4-windows-hip.md)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[**Download v0.2.4**](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest) ·
[**Quick Start**](#quick-start) ·
[**Features**](#features) ·
[**Runtime API**](#runtime-api) ·
[**Benchmarks**](#measured-performance) ·
[**Docs**](#documentation) ·
[**Website**](https://arcosianizehakai.github.io/RDNA2-AgenticMemory.cpp/)

</div>

---

A Windows HIP fork of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) built on [`BeeLlama.cpp`](https://github.com/Anbeeld/beellama.cpp) and ROCm 10.2 (`gfx1030`). It turns any OpenAI-compatible chat client into a persistent, restart-safe local workspace without requiring custom headers or client adapters.

- **Persistent SSD KV cache** — Save and restore compatible prefix checkpoints across turns and full restarts with SHA-256 verification and atomic replacement.
- **Durable memory archive** — Archive original messages, tool results, and documents before compaction so exact evidence stays retrievable with source IDs.
- **Automatic context compaction** — Trigger compaction at **85%** of effective context (or earlier to preserve output headroom) while keeping system/tool prefixes stable.
- **One runtime surface + Argus HUD** — 84 runtime operations consolidated on `/v1/runtime`, paired with a lightweight always-on-top WPF overlay that reacts to activity from any client.

---

## Quick Start

1. Download **`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4.zip`** from [Releases](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/latest) and extract the full folder.
2. Run **`Start-RDNA2.cmd`** (console launcher) or **`RDNA2 Runtime`** (GUI launcher, after running `Create-Shortcuts.ps1`).
3. Pick one of the **36 pre-configured presets**, point it at your local GGUF file(s), and wait for `Ready:`.

> **Note:** Model weights, vision projectors, and optional PLE tables are **not** bundled — keep your GGUFs where they are.

| Usage | Command / Option |
| --- | --- |
| Console launcher | `Start-RDNA2.cmd` |
| GUI launcher | `RDNA2 Runtime` shortcut (or `RDNA2.Gui.ps1`) |
| Phone / LAN access | `Start-RDNA2.cmd -Lan -ApiKey <your-key>` (PWA installs to home screen) |
| Disable floating HUD | `Start-RDNA2.cmd -NoHud` (or uncheck **Show Argus HUD** in GUI) |
| Standalone HUD | `Argus HUD` desktop shortcut (for headless `llama-server` runs) |
| Optional Msty hooks | `Setup-Msty.cmd` (adds chat identity, auto-load on select, and tool guard) |

---

## Features

All runtime features are grouped by category below and documented op-by-op in [**Features explained**](docs/rdna2/features-explained.md).

| Category | What's included |
| --- | --- |
| **Chat & UI** | Built-in PWA chat with model manager, Library search, Glass Box panels, Settings (General, Logs, Runtime, CPU models), Markdown, voice input, image/video inputs, and PDF-as-images. |
| **Memory & Archive** | Append-only archive of original messages/tools/documents, hash-verified citations, automatic retrieval, 85% compaction with frozen summaries, branch/restart continuity, plus `POST /v1/memory/search` & `/v1/memory/get`. |
| **SSD & Checkpoints** | Per-model SSD prefix cache (**80 GB** ceiling, 20 GB free-disk guard), KV checkpoint registry (`checkpoints`, `restore`, `delete`), `rewind`, durable `game-mode` (unload/reload), and preemptive `scheduler`. |
| **KV & Attention** | `q8_0` default presets, KVarN precision tails (`--kv-tail-tokens`), activation steering (`steer`), cascade `advisory`, and `whiflash` routing state. *(Palette stays default-off — see [Limits](#known-limitations).)* |
| **Speculation** | SSSD suffix-automaton decoding (2.54× agent replay), `spork` planner, `best-of-n`, and `speculative/plan`. *(MTP stays off on 16 GB cards.)* |
| **MoE** | Per-model expert cache (`--moe-cache-mib`), placement planner (`--fit-plan`), routing stats, and identity-bound router deltas (`--moe-router-delta`). |
| **Computer Use & Media** | Screen capture, UIA glance/find, HID input, Edge CDP automation with on-screen overlay, plus multimodal `media-cache` for images and ffmpeg-decoded video (`input_video`). |
| **Tools, Indexing & Skills** | Native tool dispatch, multi-step `tool/program`, MCP host, workspace indexing (search, embed, rerank, scan, HIE, coverage), `rlm/exec`, capability packs, hooks, triggers, personas, skill authoring/macros/shootouts, and guarded `tools/evolve`. |
| **Agents** | **Argus** missions (bounded sub-missions, governments, sweeps), **Round Table** multi-role review, **Model Board**, **Definition of Done** completion gate, and **Argus HUD** floating overlay. |
| **Safety** | Two-key destructive confirmation (`confirm-key` + `confirm-owner`), taint tracking, standing orders, **Springdrift** normative checks, approval queue, and hidden probes. |
| **Observability** | Bounded per-feature/per-level log ring (`logs`), client-agnostic activity counter & SSE stream (`activity`, `events`), `telemetry`, `status`, `guard`, `dashboard`, `receipts`, hash-chained `ledger`, `flight-recorder`, and `otel` export. |
| **CPU Helpers** | Side-by-side CPU-only workers (`embed`: bge-small, `rank`: jina, `reason`: user-configured) selectable in **Settings → CPU models** — keeps the full GPU free for the primary model. |
| **Training** | Trajectory recording, copy-vs-generated `output-origin` tagging, `pivot` refinement, and the idle `self-training` scaffold *(trainer stub — no weights produced)*. |
| **Clients** | Works with **any** OpenAI-compatible client, plus built-in support for `opencode`, optional **Msty Studio** hooks, and the **RDNA2 Runtime Connector** browser extension. |

---

## Runtime API

Every runtime operation lives behind **one** HTTP endpoint, `/v1/runtime` (**84 ops**, **109 method combinations**):

```http
GET    /v1/runtime                                    # Full op index {op, methods, args, summary}
GET    /v1/runtime?op=<name>&<args>                   # Read/query an op (e.g. ?op=status, ?op=logs, ?op=events)
POST   /v1/runtime  {"op":"<name>","params":{...}}    # Invoke an op (bare name or runtime. prefix)
DELETE /v1/runtime?op=logs                            # Clear the bounded log ring
```

Legacy per-path routes (`/v1/runtime/status`, etc.) return `404`. Standard inference uses OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`, `/props`, `/health`).

---

## Model Presets

The launcher ships **36 ready-to-use profiles** in [`packaging/windows/presets/models.json`](packaging/windows/presets/models.json) — all using `q8_0` K/V cache, temperature `0.4`, 8 threads, and `32,768` max output tokens:

| Context | Presets | Notes |
| ---: | ---: | --- |
| `131,072` | 3 | 131K configured profiles |
| `262,144` | 29 | Primary long-context profiles |
| `500,000` | 4 | 1M-class models verified at 500K |

Includes **22 vision presets** (with matching mmproj requirements) spanning `qwen35`, `qwen4exp` (lazy PLE), `bailingmoe3`, `mellum`, and `llama`. Run `Start-RDNA2.cmd -ListPresets` to inspect without loading a model.

---

## Measured Performance

Qualified on **AMD Radeon RX 6800 XT (16 GB GDDR6, `gfx1030`) · Ryzen 7 7800X3D · 16 GB DDR5-5200 · Windows · ROCm 10.2.0** (upstream pin `d521ac526c4a`, 14 Navi 21 patches integrated). Full data in [`docs/rdna2/metrics-2026-12-21.md`](docs/rdna2/metrics-2026-12-21.md).

| Metric | Workload | Measured |
| --- | --- | --- |
| **Decode** | Qwen3.8-9B `Q8_0`, Q8 KV, FA (`llama-bench`) | **54.05 tok/s** median (52.81 @ 4K) |
| **Prefill** | Ornith-1.0-9B `Q8_0`, 5,796-token prompt | **962.47 tok/s** (TTFT 6,022 ms) |
| **Effective bandwidth** | Q8_0 `mmvq` (31 VGPRs, 16/16 waves, 0 spills) | **458 GB/s** (**89.5%** of 512 GB/s peak) |
| **SSD restore** | 769 MB checkpoint (32,044 tokens) | **2.86–3.05 GB/s** (89.4–95.5% of matched raw) |
| **SSSD speculation** | Qwen3.8-9B, agent replay vs adversarial | **2.54×** (107.12 vs 42.11 tok/s) / **−4.3%** adversarial |
| **Media cache** | Repeat image encode vs cold encode | **276–282 ms** vs 2,068 ms |
| **LoRA adapter** | Qwen4-35B-A3B-REAP25 | **0.925×** decode (72.31 vs 78.15 tok/s), +697 MiB VRAM |
| **Argus HUD** | Windows PowerShell 5.1, live `/props` trigger | **127.71 MB** private / **141.93 MB** WS · **96.5 ms** show · **101.1 ms** exit |
| **RAM pressure guard** | `-cram auto` under 6 GiB external pressure | **448 → 200.6 MiB**, no thrash, regrew on release |

<details>
<summary><b>View benchmark charts</b> (all-model sweep, ROCm 7 vs 10, Qwen4, SSD pipeline & history)</summary>

<br>

![All-model complex-workload and throughput results](benchmarks/rx6800xt/all-model-qualification-2026-12-10.png)

[All-model report](benchmarks/rx6800xt/all-model-qualification-2026-12-10.md) · [JSON](benchmarks/rx6800xt/all-model-qualification-2026-12-10.json)

![ROCm 7.x vs 10.x prefill comparison](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.png)
![ROCm 7.x vs 10.x decode comparison](benchmarks/rx6800xt/rocm7-vs-rocm10-decode-2026-12-10.png)

[Prefill report](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.md) · [Data](benchmarks/rx6800xt/rocm7-vs-rocm10-prefill-2026-12-10.json)

![Qwen4 compatibility](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.png)

[Qwen4 report](benchmarks/rx6800xt/qwen4-compatibility-2026-12-10.md) · [Spec trials](benchmarks/rx6800xt/qwen4-spec-components-2026-12-10.md)

![SSD pipeline throughput](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.png)

[SSD report](benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.md) · [Earlier v0.2.2 metrics](docs/history/runtime-metrics-through-v0.2.2.md)

</details>

---

## Hardware Target

Targets **compatible 16 GB AMD RDNA 2 GPUs (`gfx1030`)**: RX 6800, RX 6800 XT, RX 6900 XT, and RX 6950 XT.  
Default launcher limits: **14 GB decimal** runtime RAM ceiling, **2,048 MiB** free-RAM floor, **8 logical CPUs** (`affinity 255`), full **16 GB VRAM** available to the model + KV cache. See [`docs/hardware-facts.md`](docs/hardware-facts.md).

---

## Documentation

| Guide | Purpose |
| --- | --- |
| [**v0.2.4 Release Notes**](docs/releases/v0.2.4-windows-hip.md) | What changed, test status, and upgrade notes |
| [**Features Explained**](docs/rdna2/features-explained.md) | Concise reference for all **84** `/v1/runtime` ops + client integrations |
| [**Installation**](docs/install.md) | Requirements, launch modes, LAN/phone PWA, shortcuts, and verification |
| [**Memory Quickstart**](docs/memory-quickstart.md) | Practical examples for archive search/get and automatic compaction |
| [**App Integration**](docs/app-integration.md) | Msty Studio, `opencode`, RDNA2 Runtime Connector, VS Code, and generic clients |
| [**Model Presets**](docs/presets.md) | Summary of the 36 pre-configured profiles |
| [**Build from Source**](docs/build-windows-hip.md) | Windows HIP / ROCm 10.2 build instructions and patch provenance |
| [**Measured Metrics**](docs/rdna2/metrics-2026-12-21.md) | Current charts and exact benchmark table |
| [**SSD Streaming**](docs/ssd-streaming.md) · [**Cache Limits**](docs/auto-ssd-limitations.md) | Storage pipeline, identity rules, and design boundaries |
| [**Hardware Facts**](docs/hardware-facts.md) | Benchmark host specs and launcher memory policy |
| [**Integration Plan**](RDNA2-Integration-Plan.md) | Roadmap, remaining phases, and qualification gates |

---

## Known Limitations

- **Checkpoint-quantized prefix reuse:** Restores the longest compatible checkpoint rather than exact token-level LCP trim; editing mid-prompt re-evaluates from the prior checkpoint.
- **MTP stays off:** Companion head achieved 62.7% acceptance, but ran at `0.535×` decode speed because it cannot stay fully resident alongside the main model on 16 GB VRAM.
- **Palette KV stays off:** `P≥32` measured `2.58` / `1.80` tok/s vs `52.08` off (20–29× slower) and remains experimental.
- **`prefill_embedding_index` is opt-in:** Off by default because capture lowers cold prefill (`538` vs `1,672` tok/s on Ornith-1.5-9B at 262K).
- **Self-training loop is a scaffold:** Trajectory capture and gating exist, but the shipped trainer is a stub (no weights are trained yet).
- **Strict SSD all-size gate:** Final cohort measured `89.379%` of matched raw (`2.860 GB/s` vs `3.200 GB/s`), below the original 90%/95% targets; released under documented owner acceptance.

---

## Credits & License

Built on [**BeeLlama.cpp**](https://github.com/Anbeeld/beellama.cpp) by Anbeeld and [**llama.cpp**](https://github.com/ggml-org/llama.cpp) by the ggml authors and contributors. Packaged with TheRock **ROCm 10.2.0**.  
Licensed under the [**MIT License**](LICENSE). See [`README.upstream.md`](README.upstream.md) for the original upstream `llama.cpp` README.
