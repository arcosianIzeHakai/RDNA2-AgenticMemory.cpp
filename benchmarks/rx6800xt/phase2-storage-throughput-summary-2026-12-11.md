# Phase 2 SSD throughput: owner-authorized release result

The owner authorized release at approximately 90% based on the prior 90.403% cohort. Final source `e616aae31` / build 14426 produced an N=5 restore median of **2.860 GB/s** (**89.37885%** of its own matched raw median). The exact final result is below the technical 90% and original all-size 95% thresholds; neither is recorded as passed. All five restores returned READY from SSD with 32,044 cached tokens. The small-file overhead criterion remains unqualified.

| Final run | Full operation (ms) | Restore (MB/s) |
| --- | ---: | ---: |
| 1 | 276.813 | 2778.254 |
| 2 | 268.271 | 2866.716 |
| 3 | 268.854 | 2860.500 |
| 4 | 275.667 | 2789.804 |
| 5 | 268.295 | 2866.460 |
| Median | 268.854 | 2860.500 |

Minimum restore: 2778.254 MB/s. Physical size `S` = 769,056,768 B; read block = 1,048,576 B, QD = 8, mode = 1. Matched raw N=5 median = 3200.421 MB/s, minimum = 3168.720 MB/s. Raw measurements are steady 3-second reads on a later same-content generation; OS cache state is uncontrolled, so this is not a disk-cold claim.

## Scope and integrity

The operation timer includes candidate discovery, selected-reader open, token/checkpoint parsing, prepare, copy, commit, reader destruction, HIP unregister and ring release. It excludes status/log serialization and diagnostic-only controls. Older cohorts omitted teardown; do not interpret cross-build bars as controlled per-patch speedups. All requests retain the full persona/skills/134-tool payload and saved 500K Qwen4 target settings, Q8 K/V, ub64, b512, 8 threads, temperature 0.4 and 32768 output allowance. These are READY storage components, separate from the preserved 38-model workload sweep.

Each final restore registered 48 MiB of storage staging; shared 192 MiB accounting, authenticated chunks, exact generation pinning, final flush and transactional publication remain enabled. Reader reservations prevent reuse while a waiting/active consumer owns a leaf. New automatic snapshots use 2 MiB integrity leaves; old formats retain checked readers. No installed launcher, preset or app cache was changed.

## Production cohorts

| Source | N | Median (MB/s) | Minimum (MB/s) | Own raw median (MB/s) | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2d469b505 | 5 | 2085.912 | 1983.224 | 2718.346 | 76.73% |
| 2a13bb73c | 5 | 2410.629 | 2395.506 | 3207.856 | 75.15% |
| 473a869e6 | 5 | 2886.926 | 2818.906 | 3199.724 | 90.22% |
| 8a7112b16 | 5 | 2879.219 | 2749.302 | 3184.875 | 90.40% |
| e616aae31 | 5 | 2860.500 | 2778.254 | 3200.421 | 89.38% |

The 8a7112 cohort raw report was recovered from saved XML after a report-writing error; pre-run file identity and exit-code fields are unavailable. Raw denominators remain tied to their own size/mode/geometry. The owner-authorized release status does not turn either the technical 90% result or the original 95% target into a measured pass.

## Separate read/hash/copy control

Same-build N=1: 3549 trace events, 0 drops; W = 280.868 ms. This is one controls-primed diagnostic; it does not replace production N=5. Stage intervals overlap and must not be summed as a critical path.

- candidate scan: 19.532 ms.
- diagnostic reader open: 2.206 ms.
- raw read control: 283.417 ms.
- hash-only control: 240.410 ms.
- chosen reader open: 2.279 ms.
- native prepare: 160.444 ms.
- native commit: 2.434 ms.
- full restore: 258.709 ms.
- reader cleanup, unregister and free: 2.087 ms.

## Remaining limitations

The CPU 3.2 GB component previously measured 2.765 GB/s save / 3.053 GB/s restore. Smaller CPU rows and the original 95% matrix remain below target; they are not relabeled as passes. Another drive type is unavailable. No hardware/PCIe cause is proven. The owner authorized release at approximately 90% based on the 90.40% prior cohort, while the final measured cohort was 89.38% and below the technical 90% threshold.

A bounded metadata read-ahead experiment (`a7694f908`) completed four restores but failed on the fifth native storage read. It was reverted; its results are excluded from accepted throughput. The release includes the prior verified behavior. Exact failed traces, metrics, logs, archive evidence and module hashes are preserved locally.
