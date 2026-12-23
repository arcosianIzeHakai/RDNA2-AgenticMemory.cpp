# Exploratory model qualification update (2026-12-06)

![Exploratory model qualification metrics](model-qualification-update.png)

Hardware: RX 6800 XT 16 GB, Ryzen 7 7800X3D, 16 GB system RAM. Tests used an isolated runtime and cache root. 8 CPU threads, batch 512, max output 32768, Flash Attention, SSD cache enabled; isolated test runtime.

This is a supplementary exploratory record. It preserves the existing 750k results in the main README. Candidate context values below are allocated windows from GGUF metadata; they are not claims that the full context was populated. The table reports the latest measured response per candidate, which may occur at a different workflow stage for each model. TTFT is request-to-first generated model delta, including reasoning when it is the first generated channel.

## User-selected candidate set: q8 KV load and complex task

| Model | Weight | KV | Allocated context | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cache | Task outcome |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Mellum2.1 Instruct | Q6_K | q8_0/q8_0 | 131,072 | 31,239 | 152 | 80.10 t/s | 96 | 109.43 t/s | 2.906 s | ssd | PASS AFTER RETRIES |
| Mellum2.1 Thinking | Q6_K_L | q8_0/q8_0 | 131,072 | 35,885 | 452 | 166.13 t/s | 531 | 98.72 t/s | 4.035 s | live_plan | PARTIAL |
| Moon-Beam Research | Q8_0 | q8_0/q8_0 | 131,072 | 30,808 | 689 | 363.73 t/s | 185 | 155.61 t/s | 2.869 s | ssd | PASS ON TARGETED POST-GUARD RETEST |
| Moon-Beam-2 | Q8_0 | q8_0/q8_0 | 2,350,000 | 38,090 | 506 | 225.91 t/s | 384 | 29.76 t/s | 3.594 s | ssd | PASS |
| Moon-Beam Preview | Q8_0 | q8_0/q8_0 | 131,072 | 33,281 | 66 | 67.78 t/s | 356 | 142.04 t/s | 1.499 s | live | FAILED COMPLEX TASK |
| Moon-Beam 8B A1B | Q8_0 | q8_0/q8_0 | 131,072 | 32,785 | 271 | 380.61 t/s | 390 | 152.30 t/s | 1.195 s | live | FAILED COMPLEX TASK |
| LFM Qwen3.8 NEO MAX | Q8_0 | q8_0/q8_0 | 128,000 | 29,492 | 2,588 | 792.36 t/s | 2557 | 121.63 t/s | 3.506 s | ssd | FAILED COMPLEX TASK |
| LFM Hermes v3 | Q8_0 | q8_0/q8_0 | 128,000 | 29,314 | 46 | 44.56 t/s | 243 | 94.16 t/s | 3.797 s | live | FAILED COMPLEX TASK |
| Qwen3.6 FableVibes | Q5_K_M | q8_0/q8_0 | 262,144 | 31,145 | 503 | 157.28 t/s | 146 | 85.65 t/s | 4.633 s | ssd | PASS WITH VISION CAVEAT |
| LFM2.5 Base | Q8_0 | q8_0/q8_0 | 128,000 | 30,814 | 1,170 | 525.25 t/s | 1359 | 126.97 t/s | 3.261 s | ssd | FAILED COMPLEX TASK |
| LFM Hermes v2 | Q8_0 | q8_0/q8_0 | 128,000 | 29,324 | 229 | 152.70 t/s | 50 | 133.25 t/s | 2.383 s | ssd | FAILED COMPLEX TASK |

### Complex-workload findings

| Model | Result | Observed failure or qualification limit |
|---|---|---|
| Mellum2.1 Instruct | PASS AFTER RETRIES | Exact CSV totals after tool corrections; post-reload fact recall passed. |
| Mellum2.1 Thinking | PARTIAL | CSV values were corrected after retries, but an initial final answer omitted requested facts; SSD fact restore was later verified. |
| Moon-Beam Research | PASS ON TARGETED POST-GUARD RETEST | The guarded PowerShell workflow returned exact CSV totals and regions in one calculation call. After a fresh server process, SSD restored 30,808 cached tokens; the model recalled all requested facts exactly. Earlier pre-fix attempts failed, so this is a targeted retest, not a broad model qualification. |
| Moon-Beam-2 | PASS | Completed the multi-call CSV task with exact totals and regions; SSD reload recalled the saved fact. |
| Moon-Beam Preview | FAILED COMPLEX TASK | Returned SQL/plain text and wrong headers; forced tool call did not yield a validated result. |
| Moon-Beam 8B A1B | FAILED COMPLEX TASK | Invalid property/sum commands continued across retries; no validated final answer. |
| LFM Qwen3.8 NEO MAX | FAILED COMPLEX TASK | Returned shell/PowerShell code as prose, then incorrect grouping; no successful native tool result. |
| LFM Hermes v3 | FAILED COMPLEX TASK | Repeated an earlier READY answer, then requested an unavailable memory tool. |
| Qwen3.6 FableVibes | PASS WITH VISION CAVEAT | CSV totals, image topic, and SSD-reloaded facts passed; specific model names in the image were inaccurate. |
| LFM2.5 Base | FAILED COMPLEX TASK | Produced code as prose and invalid PowerShell; the runtime repetition guard stopped the output loop. |
| LFM Hermes v2 | FAILED COMPLEX TASK | The required-tool attempt generated about 29k tokens without a tool call; after restart the SSD cache restored and the fact was recalled. |

## Original six: maximum-context allocation checks

All six current KV formats loaded at the GGUF context metadata shown below, using their existing microbatch settings. These were allocation/load checks only; the six saved Msty profiles remain configured at 750,000 context. No long-context prompt or complex workload was run at the larger allocated windows.

| Model | K / V | Allocated context | Ubatch | Load | Process working set peak | Minimum free RAM |
|---|---|---:|---:|---:|---:|---:|
| GLM Q4_K_S | KVarN2 / KVarN2 | 1,048,576 | 64 | 6.75 s | 3.60 GB | 6.73 GB |
| Huihui Qwythos | q4_0 / q4_0 | 1,048,576 | 16 | 5.28 s | 1.03 GB | 9.51 GB |
| PINQWEN | q4_0 / q4_0 | 1,048,576 | 16 | 5.28 s | 1.03 GB | 9.53 GB |
| Qwen2.5 Instruct | KVarN4 / KVarN4 | 1,010,000 | 64 | 5.29 s | 5.43 GB | 4.83 GB |
| Qwythos Heretic | q4_0 / q4_0 | 1,048,576 | 16 | 5.28 s | 1.03 GB | 9.45 GB |
| Qwythos standard | q4_0 / q4_0 | 1,048,576 | 16 | 6.66 s | 1.03 GB | 9.45 GB |

## Original six: q8_0/q8_0 at maximum context

| Model | Context | Ubatch | Outcome | Observed resource boundary |
|---|---:|---:|---|---|
| GLM Q4_K_S | 1,048,576 | 64 | GPU KV allocation failure | GPU KV allocation failed: 43,520 MiB requested. |
| Huihui Qwythos | 1,048,576 | 16 | Stopped by configured host-memory guard | 10 GB host guard stopped load; 8.86 GB process working set, 1.53 GB free RAM minimum. |
| PINQWEN | 1,048,576 | 16 | Stopped by configured host-memory guard | 10 GB host guard stopped load; 8.59 GB process working set, 2.02 GB free RAM minimum. |
| Qwen2.5 Instruct | 1,010,000 | 64 | GPU KV allocation failure | GPU KV allocation failed: 29,348 MiB requested. |
| Qwythos Heretic | 1,048,576 | 16 | Stopped by configured host-memory guard | 10 GB host guard stopped load; 8.59 GB process working set, 1.99 GB free RAM minimum. |
| Qwythos standard | 1,048,576 | 16 | Stopped by configured host-memory guard | 10 GB host guard stopped load; 8.87 GB process working set, 1.65 GB free RAM minimum. |

## Heretic: observed tool-error retry sequence

The isolated prompt used one `execute_command` tool and did not reproduce the full Msty persona plus 123-tool schema. It still demonstrates the loop mechanism: the model guessed CSV columns, then generated new but invalid PowerShell after each detailed error. The dataset columns were `order_id`, `region`, `units`, and `unit_price`.

| Request | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Wall | Cache | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Cold first tool request | 0 | 2,447 | 569.26 t/s | 899 | 78.32 t/s | 4.611 s | 16.077 s | none | Guessed CSV headers and emitted invalid PowerShell. |
| Tool-error retry 1 | 2,345 | 1,152 | 481.49 t/s | 565 | 77.91 t/s | 2.449 s | 9.688 s | ssd | Retried with guessed UnitPrice and invalid .Sum.ToString(). |
| Tool-error retry 2 | 3,503 | 709 | 405.72 t/s | 412 | 77.96 t/s | 1.800 s | 7.072 s | ssd | Changed the expression but misused grouped output and totals. |
| Tool-error retry 3 | 4,623 | 134 | 183.50 t/s | 394 | 77.43 t/s | 0.778 s | 5.854 s | live | Still shadowed the group variable and used an invalid sum expression; not executed. |

## Moon-Beam Research: post-guard rolling retest

The earlier run failed after repeated PowerShell syntax errors. After updating the bridge guidance and CSV checks, the isolated Q8_0/Q8_0 candidate completed the exact CSV task with one read and one calculation tool call. The server was then restarted, and the same conversation identity restored the snapshot from SSD before the model repeated the tool-returned facts without tools. This is one targeted candidate retest; it does not qualify the other models or reproduce the full Msty tool suite.

Allocated context: 131,072; load time: 11.04 s; process working set peak during startup: 0.52 GB; minimum free RAM during startup: 9.55 GB. These resource values cover startup sampling only, not peak workload usage.

| Response | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Visible TTFT | Cache |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CSV read | 12,288 | 17,878 | 1043.02 t/s | 55 | 154.26 t/s | 17.890 s | not observed before tool call | ssd |
| PowerShell calculation | 30,220 | 113 | 228.52 t/s | 406 | 155.05 t/s | 0.966 s | not observed before tool call | live |
| Final answer | 30,738 | 80 | 155.54 t/s | 617 | 155.95 t/s | 1.017 s | 4.327 s | live |
| After process reload; SSD recall | 30,808 | 689 | 363.73 t/s | 185 | 155.61 t/s | 2.869 s | 3.635 s | ssd |

Verified tool result: 6 rows; 21 units; gross sales $398.50; South highest at $137.00 (8 units). After restart, the SSD restore reported 30,808 cached tokens and 689 new prompt tokens. The model returned the ticket and all requested values correctly.

## Preset decision

No new model preset is promoted. The post-guard retest demonstrates that the updated PowerShell guidance and guard can support a successful targeted CSV calculation and SSD-restored fact recall on Moon-Beam Research. Six earlier candidate runs failed, one was partial, and three had positive or caveated results; only Moon-Beam Research was rerun against the updated bridge. The six original models still have their configured 750k context in Msty; their q4/q4 maximum-context runs were allocation/load checks only. The separate original six-model 750k complex CSV stage remains failed as documented in the existing README.

The exploratory q8 results do not establish that q8 KV improves coherence. No candidate preset was promoted because the combined compatibility, cache, and complex-workload qualification did not pass for most candidates.
