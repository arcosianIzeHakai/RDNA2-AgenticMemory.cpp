# SSD Weight Streaming, Audio Generation, and Next-Generation Video+Audio Feasibility (`v0.2.6.2-HIP-Runtime`)

Date: 2026-12-24. Hardware target: AMD Radeon RX 6800 XT (`gfx1030`, 16 GB VRAM / 16 GB DDR5), TheRock ROCm `10.2.0`.
All `v0.2.6.1` evidence (`evidence/closure-manifest.json`) is preserved untouched.

## 1. Proven Live SSD-Backed Weight Streaming (RX 6800 XT)

All three tests used explicit `placement`:
`params_backend="diffusion=disk,te=disk"`, `segmented_compute="on"`, `disable_prefetch=false`, `enable_mmap=false`, `auto_fit=false`.

| Model | On-disk Weight Set | Cap (`VRAM` / `RAM`) | `read_bytes_delta` | Per-step Read (steps 2–4) | Peak VRAM | Peak Private / RSS | Time | Unload RSS / VRAM | Receipt |
|---|---|---|---|---|---|---|---|---|---|
| **FLUX.2 Klein 9B Q8** + Qwen3-8B Q8 | `18.95 GiB` | `6 / 4 GiB` | `29.29 GiB` (`7.68M` ops) | `4.93 GB` flat | `6.45 GiB` | `3.81 / 2.89 GiB` | `24.44 s` | `271 MiB / 180 MiB` | `v0262-flux2-ssd-streaming-matched-1798165383172406700` (**exact byte match `aeadf592…`, `0/786,432` pixel diff**) |
| **Wan 2.2 S2V 14B Q8** + UMT5-XXL + `wav2vec2` + `wan_2.1_vae` | `~25 GiB` | `8 / 6 GiB` | `45.67 GiB` (`11.97M` ops) | `8.58 GB` flat (`0.01 ms` prefetch wait) | `8.27 GiB` | `2.87 / 2.61 GiB` | `28.13 s` | `258 MiB / 180 MiB` | `v0262-wan22-s2v-ssd-streaming-1798166246089247200` (33 frames @ 16 fps, embedded `16 kHz` mono PCM16 `auds`) |
| **LTX-2.3 22B distilled 1.1 Q8_0** + Gemma 3 12B Q8 + connectors + video/audio VAEs | **`36.68 GiB`** | `8 / 6 GiB` | **`75.15 GiB`** (`19.71M` ops) | **`13.99 GB` flat** | **`8.41 GiB`** | **`6.84 / 3.87 GiB`** | **`51.89 s`** | **`159 MiB / 180 MiB`** | `v0262-ltx23-ssd-streaming-1798167172954326300` (25 frames @ 24 fps, **`48 kHz` stereo PCM16 `auds`, `rms=0.0395`**) |

## 2. Proven Live Standalone Audio & Audiobook (`deps/audio.cpp` @ `e52def58`, Apache-2.0, `GGML_HIP_HIPBLASLT=OFF`)

Receipt: `data/v0262-audio-audiobook-1798166168458501700/receipt.json` (total `23 s` on RX 6800 XT HIP `gfx1030`):

| Case | Model (`audio-cpp/audio.cpp-gguf` @ `b0cc520b36eb`) | License | Format | Duration | RMS | Wall Time |
|---|---|---|---|---|---|---|
| Music (light) | `stable-audio-3-small-music-q8_0.gguf` (`1.57 GiB`) | Stability AI Community | `44.1 kHz` stereo | `6.0 s` | `0.0859` | **`3.582 s`** |
| SFX (light) | `stable-audio-3-small-sfx-q8_0.gguf` (`1.57 GiB`) | Stability AI Community | `44.1 kHz` stereo | `4.0 s` | `0.0084` | **`3.052 s`** |
| Music (preferred) | `stable-audio-3-medium-q8_0.gguf` (`3.34 GiB`) | Stability AI Community | `44.1 kHz` stereo | `6.0 s` | `0.1370` | **`6.277 s`** |
| Narration seg 1 | `qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf` (`2.62 GiB`, `Ryan`) | **Apache-2.0** | `24 kHz` mono | `2.72 s` | `0.0765` | **`5.855 s`** |
| Narration seg 2 | `qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf` (`2.62 GiB`, `Ryan`) | **Apache-2.0** | `24 kHz` mono | `5.44 s` | `0.0682` | **`3.913 s`** |
| Assembled Chapter 1 | Built-in mixer (`rdna2_audiobook.h` / Python WAV) + `sa3_medium` bed @ `0.14` gain | — | `24 kHz` mono | **`10.66 s`** | `clipped=0` | `<0.2 s` |

Note on `Kokoro-82M`: downloaded (`0.18 GiB`, Apache-2.0) and present in `models/audio/`, but requires GPL-3.0 `espeak-ng` phonemizer (not installed). **`Qwen3-TTS-12Hz-1.7B-CustomVoice`** (Apache-2.0) provides real spoken-word narration with zero `espeak-ng` / GPL dependency.

## 3. Phase 5 Feasibility Matrix (Next-Generation Joint Video+Audio Models)

| Model | Graph Support in Pinned `sd.cpp` | License | Access / Blockers | Decision |
|---|---|---|---|---|
| **LTX-2.3 22B distilled 1.1 Q8_0** | Native (`ltx2` + video/audio VAEs + connectors + Gemma 3) | LTX-2.x Community License (< \$10M USD rev) | **Ungated — downloaded & PROVEN LIVE** (`51.89 s`, `75.15 GiB` streamed, `48 kHz` stereo!) | **GO — Qualified Live** |
| **LTX-2.5 22B** | Native (`ltx2` + conv video VAE + audio VAE + LTX Gemma 4 12B w/ proj) | LTX-2.x Community License (< \$10M USD rev) | **Gated on HF** (`Lightricks/LTX-2.5` = `gated=auto`, `elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF` = `gated=auto`, `gatilin/ltx-2.5-audio-video-vae` = `gated=manual`; `HF_TOKEN` not set). Same streaming architecture proven on LTX-2.3. | **GATED (HF license acceptance + token required)** |
| **Stable Video Infinity (SVI)** | Optional LoRA-chaining workflow on Wan 2.1/2.2 | Upstream LoRA license | Not requested/supplied; no native audio synthesis (external conditioning only). | **Optional / Deferred** |
| **JoyAI-Echo 1.5** | Not in pinned `sd.cpp` (requires causal 8-step DMD rollout + 7 ordered cross-modal memory slots) | **Restricted academic / non-commercial** | Restricted license; no approved weights or graph authorization. | **R&D Deferred (license-gated)** |
| **TaoMate-HD / MiniMax H3** | 33B dense progressive-resolution chunk graph | **Regional license restrictions (US/EU/UK/KR)** | Regional license restrictions; no approved weights. | **Deferred (license-gated)** |

## 4. Remaining External Blockers (Cannot Be Bypassed)

1. **Native Windows VHDX disk-full park test:** requires administrator elevation (`IS_ADMIN=False`, `status=gated`, exit `77`).
2. **LTX-2.5 gated companions:** requires owner HF account license acceptance + `HF_TOKEN` (`Lightricks/LTX-2.5` / `elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF`).
3. **Strict release packaging (`create_portable_release.py` without `--allow-pending`):** requires explicit commit authorization, final `--baseline-manifest`, notice package (`dependency-license-manifest.json` + `THIRD_PARTY_NOTICES.md`), and gate receipt.
4. **Restricted-license models (JoyAI-Echo 1.5, TaoMate-HD / MiniMax H3):** require explicit legal/license approval before download or graph porting.
5. **Existing `v0.2.6.1` evidence preserved untouched:** `evidence/closure-manifest.json` remains frozen at `df709ff822858f4d648742a0e633fe784db0743ea15f382a0640eaf55c295300`.
