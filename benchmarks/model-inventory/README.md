# Model Evidence Inventory

This directory holds the Phase A evidence ledger required by `RDNA2-Integration-Plan.md` §5.1 and milestone A. It preserves the distinction between local measurements, local file identity, third-party estimates, and session-reported failures.

## Current inventory

- The supplied Local Model Explorer table contains **264 rows** and **236 distinct model names**. The repeated names are retained as separate quant/repository rows.
- The workbook and CSV each contain 264 data rows and the same 13 columns. Their canonical values match after normalizing numeric cells; the apparent differences are spreadsheet number serialization such as `9.800000000000001` versus `9.8`.
- The table labels 263 rows “Fits on GPU” and one “Fits on GPU (est.)”. Those are Explorer estimates, not local load or quality results. The exported files do not record the active filters or estimate context, so no local fit claim is inferred from those labels.
- The local artifact manifest records **8 model weights and 5 projectors** by GGUF header metadata, size, and SHA-256. The Mellum Q8 candidate is stored separately under the task-owned model directory; user-specific absolute paths are omitted.
- Six models have historical local cache measurements. Their older q4_0/q3_1 or KVarN presets are kept separate from later q4_0/q4_0 rolling results. The complex workload artifact records **0 of 6 qualified**, even though the separate rolling cache sequences passed.
- Earlier reported q8 attempts remain session-summary evidence only; their original per-run logs were not retained. New controlled Q8 KV probes and their raw server stderr are preserved separately in [the exploratory Q8 record](q8-kv-load-probes-v1.json). Explicit allocation failures are distinguished from HIP launch failures and timeouts.
- The live router currently advertises the seven model entries as unloaded. Its API returns model-specific planned launch options (750,000 context for the six original models; 262,144 for Huihui Qwen3.5), but no worker was loaded. The router build identifies as `b0-unknown-dirty`. The on-disk provider INI has an 8,192-token shared default and was modified after the running router started, so neither it nor the advertised options prove the effective settings of a loaded worker.
- The active launcher protection state now confirms a **10,000,000,000-byte runtime-owned RAM limit**, with a 2,048 MiB minimum-free target and 2,304 MiB early-stop threshold. This confirms the guard configuration, not peak memory behavior under a loaded model.

## Exploratory Q8 KV load probes

These short load probes used the already downloaded weights and requested 750,000 context for the six original models; Mellum used its 131,072-token native context. They tested **KV cache precision** (`KVarN8` or `q8_0`), not weight quantization. Successful probes generated a short `READY` response. They do not establish long-context task quality, peak resource usage, TTFT, or operation under the launcher's RAM guard. A 750,000-token requested context is not a 750,000-token populated prompt: generic load probes contained only tens of prompt tokens, while the Heretic marker conversation reached 202.

| Model | KVarN8 | q8_0 | Evidence |
| :--- | :--- | :--- | :--- |
| Huihui Qwythos | HIP unspecified launch failure | Loaded and generated at 18 GPU layers | [raw logs](raw/q8-kv-loads-2026-12-05/) |
| PINQWEN | Loaded and generated at 30 GPU layers | Not tested | [raw log](raw/q8-kv-loads-2026-12-05/sweep-PINQWEN.stderr.log) |
| Qwen2.5 Instruct | CPU/ROCm_Host compute-buffer allocation failure | Loaded and generated at 14 GPU layers | [raw logs](raw/q8-kv-loads-2026-12-05/) |
| Qwythos Standard | HIP unspecified launch failure | Loaded and generated at 17 GPU layers | [raw logs](raw/q8-kv-loads-2026-12-05/) |
| Qwythos Heretic | SSD restore observed across fresh server processes at a tiny populated prompt | Not tested | [cache logs](raw/q8-kv-loads-2026-12-05/) |
| GLM Q4_K_S | Explicit 12,281.38 MiB GPU allocation OOM | HIP launch failure at 14 GPU layers; 8-layer probe was inconclusive after 45 seconds | [raw logs](raw/q8-kv-loads-2026-12-05/) |
| Mellum2.1-12B-A2.5B-Instruct Q8_0 | Loaded and generated at 131,072 context | Not tested | [raw log](raw/q8-kv-loads-2026-12-05/sweep-Mellum2-1-Instruct-Q8-0.stderr.log) |

The standard `q8_0` row for GLM is not called an OOM: the captured diagnostic was a HIP launch failure. The 8-layer run did not reach readiness in its 45-second window, so its result is inconclusive. Neither failure class justifies silently changing the model's reviewed preset. No presets or production configuration were changed by this sweep.

## Selected non-six MoE candidate

The selected candidate for the plan’s first non-six MoE qualification is **Mellum2.1-12B-A2.5B-Instruct** (`explorer-0013`). It is in the supplied Explorer table with score 74 and a Q6_K estimate; the fork source contains a dedicated Mellum architecture and model graph. JetBrains reports 131,072 native context tokens and the official GGUF repository offers Q8_0 (12.9 GB) as well as its recommended Q6_K (10.9 GB). The Q8_0 file is downloaded with GGUF metadata and SHA-256 recorded. A no-allocation fit estimate retained the requested 131,072 context and 99 GPU layers; this is not a worker load. The first actual qualification attempt remains Q8_0 at 131,072 context, with Q6_K kept as a distinct follow-up if Q8_0 cannot qualify. See [the qualification record](moe-candidate-qualification-v1.json).

## Model-specific sampling research

The primary-source sampler values below are **candidates for controlled testing**, not automatic presets or local coherence results. The baseline configurations remain unchanged until exact-checkpoint tests pass. The source excerpts, missing fields and test limits are preserved in [sampling-guidance-candidates-v1.json](sampling-guidance-candidates-v1.json) and the generated evidence ledger.

| Model family | Source-derived candidate | Evidence and limit |
| :--- | :--- | :--- |
| Huihui Qwythos, Qwythos Standard, Qwythos Heretic | `temperature=0.6`, `top_p=0.95`, `top_k=20`, `repeat_penalty=1.05` | Qwythos author recommendation and controlled factual-recall retest; not the repository's complex agent workload. |
| Huihui Qwen3.5 | Thinking/general: `1.0 / 0.95 / 20`, `min_p=0`, `presence=1.5`, `repeat=1.0` | Inherited from Qwen3.5; the exact Huihui derivative has no sampler recommendation recorded. |
| PINQWEN | Precise coding: `0.6 / 0.95 / 20`, `min_p=0`, `presence=0`, `repeat=1.0`; isolate presence `0.5` and `1.0` arms | PINQWEN's card provides no sampler values; this inherits the Qwen3.5 base profile. |
| Qwen2.5 Instruct | `temperature=0.7`, `top_p=0.8`, `top_k=20`, `repeat_penalty=1.05` | Official generation config defaults; not an agent-task evaluation. |
| GLM Q4_K_S | `temperature=0.8`, `top_p=0.8` | Official GLM-4-9B-Chat-1M generation config; other fields are unspecified there. |

Qualification must use the A1 error-delivery baseline, the unchanged 24-row CSV and 13-field rubric, actual effective sampler logging, fixed seeds, and separate completion/structure/value/recovery scoring. A model-card default is not evidence that the setting improves this local workload. Preserve maximum output and required context; the candidate values do not authorize lowering either.

## Priority candidate

`explorer-0001` is the top-listed Q8_0 candidate in the supplied table: `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic` from mradermacher. The Explorer row estimates 9.8 GB file size, 15.6 GB GPU use, and 2.1 GB RAM use. The [model card](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) independently lists a 9.79 GB Q8_0 file and a Qwen3.5 (`qwen35`) architecture; it describes that quant as “fast, best quality,” which is the maintainer’s characterization, not a local quality result. The card does not provide a context length in the captured page. The model is not present in the captured local inventory and has not been loaded here. The GPU estimate leaves little headroom on a 16 GB card and does not establish fit at the runtime’s 750K requested context or the model’s native maximum.

## Regeneration and verification

The CSV snapshot, local artifact manifest, q8 session summary, controlled Q8 probe record and raw logs, model-specific sampling-source record, and raw benchmark JSON/CSV files are inputs to `scripts/build-model-evidence-ledger.py`.

```powershell
python scripts/build-model-evidence-ledger.py
python scripts/build-model-evidence-ledger.py --check
```

The generated `evidence-ledger-v1.json` includes checksums for the source measurement artifacts and records all 30 response records from the six-model rolling sequence, including the client time-to-first fields when they were measured. `null` remains null; missing measurements are not estimated or filled in.

The launcher protection state confirms a 10 GB runtime-owned RAM cap. The live Msty router's model workers were unloaded, so their effective per-model launch settings and loaded behavior remain unverified. No model preset or downloaded model file was changed to create the Q8 probe record.
