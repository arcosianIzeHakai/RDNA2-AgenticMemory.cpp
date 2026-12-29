# RDNA2 (`gfx1030`) Quant Kernels & Fixes vs. Baseline `llama.cpp`

Exact, evidence-backed breakdown of every quantization and kernel fix in **RDNA2-AgenticMemory.cpp (`v1.1.0-RDNA2-Runtime`)** compared against **baseline `llama.cpp` on AMD RDNA 2 (`gfx1030`, RX 6800 XT 16 GB, ROCm 10.2.0)**.

---

## Plain-English Guide: Do I Have to Change Any Settings?

**Short answer: No.** All major speedups and crash fixes in `v1.1.0` are **100% automatic**. You do not need to edit presets, type command-line flags, or be a power user. Open the launcher, pick a model, and chat.

### What do `n=7`, `n=8`, `n=32`, and `n=128` mean?
`n` is simply **how many word-pieces (tokens) the GPU processes at the same time in one step**:
- **`n=1`:** Normal reply speed — generating 1 word-piece at a time.
- **`n=7` / `n=8`:** Checking a small batch at once (for example, short prompts, tool calls, or verifying a draft batch).
- **`n=32` / `n=128`:** Reading a bigger chunk of your prompt.

Some modern AI models (**MoE / Mixture-of-Experts**) are split into many smaller "experts" and only wake up a few per word (for example, 4 out of 32). Before `v1.1.0`, hitting `n=8` accidentally switched the GPU from the fast **small-batch** math mode (`MMVQ`) to the slower **big-batch** math mode (`MMQ`) too early — making that step **2× to 3× slower**. **`v1.1.0` fixes that automatically.**

### What happens automatically vs. what is optional?

| Feature / Speedup | Do I have to do anything? | What it means in plain English |
| --- | :---: | --- |
| **Faster long-chat speed (`+38%` @ 64K, `+13%` @ 24K)** | **No — Automatic** | All 36 built-in presets already turn on FlashAttention and `q8_0` memory cache. The fix is baked into the GPU library. |
| **MoE small-batch fix (`1.86×–2.93×` faster @ `n=8`)** | **No — Automatic** | Built into the GPU dispatcher. Works automatically for `Q8_0`, `Q4_0`, and `IQ4_XS` MoE models. |
| **MoE bigger-batch speedup (`+9%` to `+89%`)** | **No — Automatic** | Built into the GPU dispatcher; kicks in automatically as batches get larger. |
| **Long pasted-document crash fix (24K–64K)** | **No — Automatic** | Raised the Windows app stack from 1 MiB to 16 MiB so pasting huge docs no longer crashes. |
| **Faster 64-tool chat startup (`9.9×` faster)** | **No — Automatic** | Built into the server — stops re-rendering the same tool template repeatedly. |
| **New model format support (`PTQ1_0`, `PQ2_0`, `TQ1_0`, `TQ2_0`, `IQ1_M`, `F8_E5M2`, `FITQ2`, `QTIP`, `AQLM`)** | **No — Automatic** | If you ever download a model saved in one of those formats, your GPU can run it directly instead of crashing. They do **not** slow down or alter normal `Q8_0` models. |
| **Smaller model files (`Q6_K` or `IQ4_XS` instead of `Q8_0`)** | *Optional — just download that file* | Same presets work as-is. On `Qwen3.5-9B`: `Q6_K` saves ~22% VRAM and runs ~24% faster (`+0.3%` perplexity loss); `IQ4_XS` saves ~46–50% VRAM and runs ~68% faster (`+2.7%` perplexity loss vs same `Q8_0` checkpoint). |
| **4-bit conversation memory (`-ctk q4_0 -ctv q4_1`)** | *Optional setting* | Cuts conversation-history VRAM by **44%** and speeds up long chats by **+4.5% to +6.6%** with essentially the same accuracy. `q8_0/q8_0` stays the default so quality always comes first. |
| **DFlash2 turbo decoding (`--spec-type draft-dflash2`)** | *Optional — needs matching drafter file* | **2×–4× faster** replies on normal (dense) models that fit in VRAM when paired with that model's exact small drafter `.gguf`. Keep it off for huge MoE models that spill into system RAM. |

---

## Technical Reference (Detailed Receipts & Measurements)

Each item below is explicitly labeled by what it actually delivers — **throughput gain**, **VRAM/context gain**, **correctness/crash fix**, **new format enablement**, or **rejected / no-go** — so format-enablement work is never misread as a free speedup, and **Invariant 1** (runtime translation parity) is kept strictly separate from **Invariant 2** (model intellect / capability).

---

## Executive Summary Table (vs. Baseline `llama.cpp` RDNA2)

| Fix / Kernel | What Baseline `llama.cpp` (`gfx1030`) Did | What This Fork Changed | Exact Measured Benefit | Category |
| --- | --- | --- | --- | --- |
| **`GGML_CUDA_FA_QUANTS` (`q8_0`/`q4_0`/`q4_1` FA)** *(v0.2.8+)* | Omitted `q8_0-q8_0`, `q8_0-q4_0`, `q8_0-q4_1`, `q4_0-q4_0`, `q4_0-q4_1` from build config | Enabled all 5 combos directly in `ggml-hip.dll` (`4,951/4,951` `FLASH_ATTN_EXT` PASS) | `Qwen3.5-9B.Q8_0`: **`+38.2%` @ 64K** (`29.51 → 40.77 tok/s`), **`+12.6%` @ 24K** (`40.22 → 45.30 tok/s`), `Moon-Beam-2` `pp512` **`+6.5%`** | **Measured tok/s gain** |
| **`MUL_MAT_ID` `n=8` (`avg_tpe=1.0`) cliff fix** *(v1.1.0)* | Previous `avg_tpe >= 1.0` switch flipped to `MMQ` too early, causing `1.86×–2.93×` slowdown at `n=8` | Raised RDNA2 `Q8_0`/`Q4_0`/`IQ4_XS` crossover to `avg_tpe >= 2.0` (`min_tpe_x2 = 4`) in `ggml-cuda.cu` | **`q4_0`: `106.50 → 37.03 us` (`2.88×`)**, **`iq4_xs`: `132.97 → 45.33 us` (`2.93×`)**, **`q8_0`: `120.18 → 64.64 us` (`1.86×`)**; `n=32`/`128` stay fast on `MMQ` (`~7.7–7.8 TFLOPS`) | **Measured MoE latency gain** |
| **`Q8_0` `MUL_MAT_ID` `MMQ` crossover** *(v0.2.8+)* | Kept `Q8_0` MoE matmuls on `MMVQ` even at large batch token counts | Switches to `MMQ` above the `avg_tpe` threshold (`17/17` parity PASS) | `e8_k2`: **`+9.0%` / `+42.7%` / `+88.7%`** at `nt=4/6/8` (paired with v1.1.0 `min_tpe_x2 = 4` fix above) | **Measured MoE throughput gain** |
| **Opt-in `q4_0`/`q4_1` KV tier** *(B3)* | Default `q8_0/q8_0` KV consumes ~1.79× the bytes | Uses already-compiled `q4_0-q4_1` RDNA2 FA kernels (opt-in; `q8_0/q8_0` stays default) | **`−44.1%` KV bytes**, `PPL 14.1925 → 14.1786` (`−0.10%`), **`+4.5%` @ 24K** (`46.67 → 48.75`), **`+6.6%` @ 64K** (`42.20 → 44.99 tok/s`) | **Measured VRAM + tok/s gain** |
| **`PQ2_0` HIP fix** *(v0.2.8 / B2b)* | Aborted at `mmq.cu:334` / mis-permuted tiles on HIP | Fixed `ggml_hip_perm` + added explicit RDNA2 `MMQ` configs | **`125/125` HIP parity PASS** (`1,683/1,683` `MUL_MAT_ID` PASS across 3/3 backends); eliminates abort | **Crash / correctness fix** |
| **`PTQ1_0` HIP port** *(B2b)* | Excluded on HIP via `#if !defined(GGML_USE_HIP)` | Removed exclusion, enabled `ggml_hip_perm` + explicit RDNA2 `MMQ` configs | **`125/125` HIP parity PASS**; runs natively on `gfx1030` `MMQ` | **Format enablement (HIP port)** |
| **`TQ1_0` & `TQ2_0` HIP kernels** *(B2b)* | No HIP `vec_dot_tq*_q8_1` / `MMQ` tile loaders on RDNA2 | Added register-only base-3 / 2-bit ternary `MMVQ` + `MMQ` + RDNA2 configs | **`TQ1_0 18/18`**, **`TQ2_0 51/51` HIP parity PASS** | **Format enablement (HIP port)** |
| **`IQ1_M` `MMQ` prefill** *(R1)* | `MMVQ`-only on HIP (`mmq-instance-iq1_m.cu` missing) | Added `mmq-instance-iq1_m.cu`, exact `IQ1M_DELTA = 1/8` tile loader, fixed `MMQ_DP4A_TXS_Q8_0_16` | **`61/61` HIP parity PASS**; native prefill `MMQ` instead of fallback | **Format enablement (MMQ completion)** |
| **`F8_E5M2` (`ggml_type` slot `50`)** *(R1)* | Absent from `ggml_type` enum | Direct register unpack → FP32 FMA (`MMVF`) preserving full `2^-14..57344` range (no silent `int8` clipping) | **`399/399` HIP parity PASS** | **Format enablement (new type)** |
| **`FITQ2` / `QTIP` / `AQLM` (slots `51..53`)** *(R2/R3)* | Absent from `llama.cpp` | Standalone isolated `.cu` TUs (`r2-standalone-formats.cuh`), zero global dequant buffers, `constexpr bool HasFWHT`, `fusion.cu` & `expert < 0` guards; `pack_fitq2_gguf.py` for `FITQ2` | **`254/254` PASS each** (`762/762` total); `FITQ2` packer `cos=0.995860`. *Real-LLM tok/s not yet benchmarked; no external `QTIP`/`AQLM` checkpoint converters yet.* | **Experimental format foundation** |
| **`FWHT-128` + `AB+S` (`compensation.cuh`)** *(B0/B2c/R3)* | Absent from `llama.cpp` | Register-only `FWHT-128` (`constexpr bool HasFWHT`, zero overhead when `false`) + split-K-safe `AB+S` | Offline eval on `Qwen3.5-9B`: crest factor **`−33%` to `−56%`**, `Q4_0` error **`−1.61%` to `−3.32%`**; 16-level codebook **`−7.45%`** on `ffn_gate`. | **Quality-preservation primitive** |
| **16 MiB Windows EXE stack fix** *(v1.1.0)* | `if (MSVC)` skipped under `clang++.exe` + `lld-link.exe` → **1.00 MiB** stack → `0xC00000FD` crash on 24K–64K `process_long` turns | Switched to `if (WIN32)` + `-Xlinker /STACK:16777216` for Clang/`lld-link` | **5/5 arms `25/25 PASS`** (was `0/5` crashing on `recall-24k`/`64k` across all models incl. `Q8_0`) | **Critical crash fix** |

---

## 1. Zero-Bloat Proof on Existing `Q8_0` & `IQ4_XS` Kernels

Adding `PTQ1_0`, `PQ2_0`, `TQ1_0`, `TQ2_0`, `IQ1_M` MMQ, `F8_E5M2`, `FITQ2`, `QTIP`, `AQLM`, and `constexpr bool HasFWHT` caused **zero VGPR growth, zero LDS growth, zero register spills (`scratch=0`), and zero throughput regression** on the hot `Q8_0` and `IQ4_XS` kernels (`evidence/vram-savings/r5-vgpr-lds-diff-final.json`):

| Kernel Group | Kernel Count | VGPR (before → after) | LDS Bytes (before → after) | Scratch Spills |
| --- | ---: | :---: | :---: | :---: |
| `Q8_0_mmvq` | 33 | `39 → 39` | `3072 → 3072` | `0` |
| `Q8_0_mmq` | 132 | `256 → 256` | `512 → 512` | `0` |
| `IQ4_XS_mmvq` | 18 | `70 → 70` | `3072 → 3072` | `0` |
| `IQ4_XS_mmq` | 133 | `253 → 253` | `512 → 512` | `0` |

`llama-bench` (`evidence/vram-savings/r5-bench-regression.json`, `-fa 1 -ctk q8_0 -ctv q8_0`):
- **`Qwen3.5-9B.Q8_0.gguf`:** `pp512 1,774.80 tok/s`, `pp2048 1,853.65 tok/s`, `tg128 50.68 tok/s`
- **`Qwen3.5-9B-IQ4_XS.gguf`:** `pp512 1,825.98 tok/s`, `pp2048 1,808.27 tok/s`, `tg128 85.97 tok/s`

---

## 2. `MUL_MAT_ID` MoE Crossover Cliff (`n=8` Fix, RX 6800 XT)

Shape: `n_mats=32, n_used=4, m=1792, k=2048, type_b=f32` (`evidence/vram-savings/b2-mmid-crossover-all.log` vs `evidence/vram-savings/r1-mmid-crossover-v2.log`):

| Type | `n=7` (`MMVQ`) | `n=8` before (`MMQ`) | `n=8` after (`MMVQ`) | Speedup @ `n=8` | `n=32` (`MMQ`) | `n=128` (`MMQ`) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `q4_0` | `33.27 us` | `106.50 us` (`2.21 TFLOPS`) | **`37.03 us` (`6.34 TFLOPS`)** | **`2.88×`** | `323.68 us` | `489.64 us` (`7.68 TFLOPS`) |
| `iq4_xs` | `40.69 us` | `132.97 us` (`1.77 TFLOPS`) | **`45.33 us` (`5.18 TFLOPS`)** | **`2.93×`** | `367.21 us` | `486.39 us` (`7.73 TFLOPS`) |
| `q8_0` | `56.33 us` | `120.18 us` (`1.95 TFLOPS`) | **`64.64 us` (`3.63 TFLOPS`)** | **`1.86×`** | `362.35 us` | `483.21 us` (`7.78 TFLOPS`) |

**Why it matters:** In MoE models routing 4 experts out of 32, a prompt/verify batch of 8 tokens hits `avg_tpe = 8 × 4 / 32 = 1.0`. Launching `MMQ` at `avg_tpe = 1.0` under-fills 64-wide tiles and pays tile-setup overhead for just 1 token/expert. Keeping `Q8_0`/`Q4_0`/`IQ4_XS` on `MMVQ` until `avg_tpe >= 2.0` removes the cliff completely with zero impact on `n=32` or `n=128` prefill.

---

## 3. Real-GPU Quant & KV Ladder (`Qwen3.5-9B`, RX 6800 XT)

Measurements from `evidence/vram-savings/phase0-and-ladder-bench.json`, `phase0-populated-depths.json`, `phase-b-ppl-ladder.json`, and `r0-self-iq4xs-ppl.json` (`-fa 1 -ctk q8_0 -ctv q8_0` unless noted). **`Q8_0 + q8_0/q8_0 KV` stays the default quality floor.**

| Quant / Source | Size (GiB) | vs `Q8_0` | `pp512` | `pp2048` | `tg128` | `PPL` (±err) | `2K` | `24K` | `64K` | `128K` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q8_0` (local baseline) | `8.87` | `0.0%` | `1,784.47` | `1,846.57` | `51.11` | `24.85 ± 1.21` | `50.60` | `46.67` | `42.20` | — |
| `SELF-Q6_K` *(from local `Q8_0`)* | `6.85` | `−22.7%` | — | — | — | `24.94 ± 1.22` (`+0.34%`) | — | — | — | — |
| `SELF-IQ4_XS` *(from local `Q8_0`)* | `4.43` | `−50.0%` | — | — | — | `25.53 ± 1.24` (`+2.74%`) | — | — | — | — |
| `unsloth Q6_K` *(diff. rev.)* | `6.95` | `−21.7%` | `1,279.08` | `1,268.85` | `63.44` | `22.62 ± 1.07` | `62.47` | `57.46` | `50.18` | — |
| `unsloth Q5_K_M` *(diff. rev.)* | `6.13` | `−30.9%` | `1,349.77` | `1,337.78` | `70.25` | `22.69 ± 1.08` | — | — | — | — |
| `unsloth UD-Q4_K_XL` *(diff. rev.)* | `5.56` | `−37.4%` | `1,465.94` | `1,451.91` | `75.07` | `22.90 ± 1.09` | — | — | — | — |
| **`unsloth IQ4_XS` *(diff. rev.)*** | **`4.81`** | **`−45.8%`** | **`1,824.34`** | **`1,805.68`** | **`85.94`** | `22.90 ± 1.09` | **`83.90`** | **`75.26`** | **`63.33`** | **`50.10`** |
| `unsloth UD-IQ2_XXS` *(diff. rev.)* | `2.97` | `−66.6%` | `1,733.65` | `1,713.86` | `120.06` | `31.18 ± 1.49` | — | — | — | — |

> **Forensic catch (`phase-b1-q6k-frontier.json`):** Comparing `unsloth Q6_K` against our older local `Q8_0` initially made it look like `74–93%` of quant error lived in rank ≤ 32. Self-quantizing our exact local `Q8_0 → Q6_K` proved true intrinsic `Q6_K` error is isotropic (`svdE(32) = 1.1–4.6%`, PPL `+0.34%`) — the rank-32 spike was a checkpoint revision mismatch (`24.85` vs `22.62`).

### KV Cache Tier Trade-offs (`Qwen3.5-9B.Q8_0`, `-fa on`)

| KV Pair (`ctk`/`ctv`) | KV Bytes vs `q8_0/q8_0` | `PPL` (±err) | `tg128` @ `8K` | `24K` | `64K` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q8_0 / q8_0` *(default)* | `100.0%` | `14.1925 ± 0.461` | `49.78` | `46.67` | `42.20` |
| `q8_0 / q4_1` | `79.4%` (`−20.6%`) | `14.2036 ± 0.462` (`+0.08%`) | `49.84` | `47.07` | `41.79` |
| `q8_0 / q4_0` | `76.5%` (`−23.5%`) | `14.2147 ± 0.462` (`+0.16%`) | `49.84` | — | — |
| **`q4_0 / q4_1`** *(opt-in)* | **`55.9%` (`−44.1%`)** | **`14.1786 ± 0.461` (`−0.10%`)** | **`50.36`** | **`48.75` (`+4.5%`)** | **`44.99` (`+6.6%`)** |
| `q4_0 / q4_0` | `52.9%` (`−47.1%`) | `14.2015 ± 0.461` (`+0.06%`) | `50.26` | — | — |
| `q5_0 / q5_0` | — | `14.2158 ± 0.462` | `47.95` (`−3.7%`) | — | — |
| `q5_1 / q5_1` | — | `14.2097 ± 0.462` | `47.96` (`−3.7%`) | — | — |

---

## 4. Measured Negatives & Closed `no_go` Experiments (Do Not Re-Enable)

| Experiment | Measured Result | Disposition |
| --- | --- | --- |
| **Track A: `Q8_0E` entropy coding** | `H0 = 7.668 bpw`, max ideal saving **`6.92%`** (practical Huffman+raw `3.61%`; gate `≥ 15%`) | Closed: `no_go_entropy_gate` |
| **Phase B2d: sub-8bpw byte entropy (13 formats)** | `0.29%` (`Q5_K`) to `4.61%` (`Q4_0`), all far below `15%` | Closed: `no_go_entropy_gate` |
| **`rocBLAS HH_HPA` / `HH` vs `Q8_0 × Q8_1` `sdot4` `MMQ`** | `HH_HPA` **`4.3×–6.8×` slower** across all 14 generic 9B/35B shapes | Rejected (keep `sdot4` `MMQ`) |
| **`dp4a` dense prefill** | **`−15%`** vs `dot2` | Rejected |
| **`VEC_MAX_COLS = 16` FA tweak** | **`−3.9%`** on `dflash2 d24k` | Reverted |
| **`fattn-rdna2-tile.cuh` prototype** | **`−17.3%` / `−29.1%`** prefill regression | Reverted & deleted |
| **DFlash2 on host-spilling MoE (`Qwen4-35B-A3B-Q8_0`)** | Hit rate `81.4% → 75.2%`, evictions `12,720 → 23,425`, `2.79–4.92 tok/s` | Off for spilling MoEs (wins `1.66×–4.17×` on VRAM-resident dense `Q8_0`) |

---

## 5. Parity Receipts Summary (Invariant 1)

- **R1/R2 new & completed types (`evidence/vram-savings/r1-r2-translation-receipt.json`):** **`1,269/1,269 PASS`**, `0 FAIL` (`aqlm: 254`, `f8_e5m2: 399`, `fitq2: 254`, `iq1_m: 61`, `qtip: 254`).
- **Existing-types `MUL_MAT` regression (`evidence/vram-savings/r5-existing-types-parity.log`):** **`806/806 PASS`**, `0 FAIL` (`q8_0`, `q6_k`, `q4_0`, `iq4_xs`, `mxfp4`, `nvfp4`, `pq2_0`, `ptq1_0`, `tq1_0`, `tq2_0`, `f8_e4m3`).
- **Prior `B2a` / `B2b` parity:** `B2a` `439/439 PASS` (29 dispatched types) + `B2b` `562/562 PASS` (`PTQ1_0 125`, `PQ2_0 125`, `TQ1_0 18`, `TQ2_0 51`, `F8_E4M3 243`).
- **Live 5-arm capability suite on 16 MiB stack (Invariant 2):** **`25/25 PASS`** across `Q8_0 q8/q8`, `SELF-Q6_K q8/q8`, `SELF-IQ4_XS q8/q8`, `UNSLOTH-IQ4_XS q8/q8`, and `Q8_0 q4_0/q4_1` (see [`v1.1.0` release notes](../releases/v1.1.0-windows-hip.md)).
