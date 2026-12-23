# Rolling cache after a fresh reboot — 2026-12-07

![Rolling cache after fresh reboot](rolling-cache-reboot-2026-12-07.png)

This report separates a **new patched-build rolling-snapshot test** from the earlier 262,144-context compaction run. The large run completed compaction and exact recall, but a review of its full logs found two SSD-restore admissions refused under the available-RAM reserve.

## Test setup

| Item | Value |
| :--- | :--- |
| Model | Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf |
| Device | AMD Radeon RX 6800 XT (ROCm0) |
| Allocated context | 262,144 tokens |
| KV cache | q8_0/q8_0 |
| Runtime path | Direct local llama-server; no Msty UI or launcher changes |
| TTFT definition | Request start to first non-empty client-visible content delta |
| Build and fixtures | llama-server build exited 0; 71 rolling namespace/policy and 28 common-JSON checks passed |

## Patched-build streamed rolling sequence

The isolated cache started empty. The first request seeds it; follow-ups request the planted record live and after a server restart.

| Response | Prompt tokens | Cached | New | Generated | TTFT | Total request | Cache source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Cold cache seed | 5,000 | 0 | 5,000 | 4 | 10.039 s | 10.641 s | Empty isolated cache |
| Live follow-up | 5,028 | 4,996 | 32 | 54 | 1.201 s | 2.734 s | Live prefix; exact recall |
| After server restart | 5,106 | 5,024 | 82 | 54 | 3.106 s | 4.848 s | SSD restore; exact recall |

Exact recall passed live and after restart: code ORBIT-7316, path D:\plant\records\orbit_7316.csv, caveat “readings drift by 0.25 bar after a cold start.” The restored SSD snapshot was 141,284,100 bytes. The small test had no RAM-reserve refusals.

The server synchronously saved completed rolling snapshots after generation: **0.547 s** for 5,003 tokens, **0.786 s** for 5,081 tokens, and **1.017 s** for 5,159 tokens. These saves occur after the first visible token and therefore add to response completion time, not measured TTFT.

## Earlier 262,144-context compaction run

This run used the same model and q8_0/q8_0 KV at 262,144 context, but predates the completion-snapshot patch; its binary hash was not recorded. It tests the earlier compaction path, not the patched build at full context.

| Stage | Prompt | Cached | New | Engine prompt time | Decode | Source |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Turn 1 cold | 27,730 | 0 | 27,730 | 55.548 s | 69.35 tok/s | None |
| Turn 2 | 99,426 | 190 | 99,236 | 259.507 s | 55.24 tok/s | SSD setup |
| Turn 3 | 170,968 | 26,663 | 144,305 | 500.243 s | 44.92 tok/s | SSD turn |
| Turn 4 | 172,427 | 98,213 | 74,214 | 317.127 s | 44.40 tok/s | SSD turn |
| Turn 5 compacted | 76,255 | 190 | 76,065 | 197.011 s | 57.66 tok/s | SSD setup |
| Recall before restart | 72,933 | 187 | 72,746 | 176.861 s | 59.48 tok/s | Live checkpoint |
| Recall after restart | 72,490 | 71,740 | 750 | 10.100 s | 59.26 tok/s | SSD |

The 85% compaction trigger ran repeatedly, including compacted projections of 39,929 and 32,882 tokens. Exact recall passed before and after restart: ZETA-9918, C:\plant\valves_262k.json, and +/-0.4 bar cold drift.

The complete log audit found **two** SSD restore admissions refused under the available-RAM reserve at requested sizes **39,937** and **72,933** tokens. Standard prefill/live-prefix fallback preserved the full prompt, but these were cache-reuse fallbacks. Exact free RAM at the two timestamps was not recorded. This is a compaction and recall pass with two restore refusals, not a zero-fallback result. TTFT and peak RAM were not measured; engine prompt times are not TTFT.

## Fresh-reboot memory baseline

Before Msty or a model process was running, Windows reported 16.000 GiB installed and 15.114 GiB visible. Available RAM was **9.509 GiB** at 18:15:34, **9.279 GiB** at 18:17:24, and **9.710 GiB** at 18:19:43. These are separate samples. Hardware-reserved/UMA memory and driver-tag attribution were not measured.

## Interpretation

- The first request to an empty cache was cold by construction.
- The patched build captured completed rolling prefixes; the restart request restored 5,024 tokens from SSD and processed 82 new tokens.
- Live and SSD reuse are verified for this short request sequence. Compaction rewrites the prompt, so its changed suffix must be evaluated.
- The two low-RAM refusals remain a long-context limitation. The small patched-build test did not reproduce them; it does not prove zero refusals at long context.
- No Msty UI, launcher, preset, or other model was changed or tested.

Machine-readable results: [JSON](rolling-cache-reboot-2026-12-07.json). Previous long-context record: [memory archive compaction report](memory-archive-compaction.md).
