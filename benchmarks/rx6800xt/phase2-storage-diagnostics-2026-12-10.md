# Phase 2 storage diagnostic trials

![Recorded diagnostic samples](phase2-storage-diagnostics-2026-12-10.png)

[SVG](phase2-storage-diagnostics-2026-12-10.svg) · [All samples, stages, guards and recorded provenance](phase2-storage-diagnostics-2026-12-10.json)

**Component diagnostics only. Native ≥95% save/restore acceptance and GPU model acceptance remain unqualified.**

The CPU engine runs use finite data, hash/integrity verification, synchronous CPU producers/consumers and durable final flush. Engine MB/s uses logical payload bytes; finite raw MB/s uses actual physical bytes, and DiskSpd uses actual repeated transferred bytes. Save rates include the recorded publication interval. A second restore reuses the same saved generation; its repeated save value is not another save sample.

| Engine trial | Logical bytes | Save MB/s | First restore MB/s | Second restore MB/s |
|---|---:|---:|---:|---:|
| Initial finite engine | 104,857,600 | 2285.494 | 2468.673 | not recorded |
| Initial finite engine | 1,073,741,824 | 2436.486 | 3090.758 | not recorded |
| Initial finite engine | 3,221,225,472 | 2407.591 | 3151.667 | not recorded |
| Trace instrumentation | 104,857,600 | 2354.001 | 2416.502 | 2644.166 |
| Allocation / EOF experiment | 104,857,600 | 2376.266 | 2483.006 | 2803.134 |
| 20 ms guard-query batching | 104,857,600 | 2429.040 | 2429.400 | 2709.556 |
| Selected schema 3 profile | 104,857,600 | 2251.363 | 2091.844 | 2338.473 |
| Selected schema 4 median profile | 104,857,600 | 2598.608 | 720.035 | 2634.025 |

The schema 4 first-restore outlier is retained at **720.035 MB/s**. Recorded IOCP completion wait was 132.9853 ms and setup was 3.9672 ms; these observations do not establish its cause. Sequential single samples do not prove a profile speedup.

The 20 ms guard-batching diagnostic recorded 2 save guard queries / 0.161 ms, versus 103 / 2.3732 ms in the trace run. Thresholds were unchanged. These are guard-query observations, not an end-to-end percentage claim.

| Independent finite WriteFile geometry (QD8) | Fresh CREATE_NEW MB/s | Initialized overwrite MB/s |
|---|---:|---:|
| 262,144 bytes/block | 1869.049 | 3207.081 |
| 1,048,576 bytes/block | 1397.510 | 2464.792 |
| 2,097,152 bytes/block | 2879.868 | 3168.352 |
| 4,194,304 bytes/block | 2952.668 | 2693.065 |

Fresh first-touch includes file creation and completion-port setup; overwrite reuses the same initialized file/handle. Both use final flush and 104,865,792 physical bytes. Geometry/order/noise affect individual observations; no best sample is promoted to a hardware ceiling.

Both original-logical-size and framed-size DiskSpd sweeps are retained in the JSON. DiskSpd repeatedly transfers bytes for five seconds, with its final flush timed separately. Its read/write numbers are not substituted as a matching finite durable denominator. [Initial independent raw report](phase2-initial-raw-storage-2026-12-10.md).

Calibration schema 4 receipt records 114 checks, 46 candidates/trials, 64 MiB fresh writes and 32 MiB independent reads, a shared 32 MiB reservation with 16 MiB backing, three finalists per direction and three-repeat medians. A 3% median noise band prefers deeper queues, then larger blocks. The 8-second limit is a scheduling deadline; OS flush/drain can extend wall time. The historical Step 2.1 98-check receipt is preserved and is not rewritten as this later protocol.

Recorded candidate values and finalist medians from selected-profile stderr are retained. Individual finalist repeat rates were not emitted; they are not reconstructed or invented. Missing per-run source pins remain explicitly null. Recorded worktree HEAD is distinct from a clean compiled-source commit.

[Separate CPU CNG hash scaling](storage-cng-hash-scaling-2026-12-10.md).

- CPU finite engine serialization/hash/IO/verification/copy only; no native KV or GPU model acceptance.
- Sequential single-save/two-restore diagnostics are not randomized repeated A/B trials. Reused save values are not additional saves.
- The 720.035 MB/s first restore is retained. Its recorded completion wait is 132.9853 ms; the cause is unproven.
- Fresh CREATE_NEW first-touch includes file creation/port setup; initialized overwrite reuses the same handle. Neither is a repeated DiskSpd time window.
- DiskSpd uses 5-second repeated sweeps. Its final flush is separate; finite engine/raw-write durable timing includes final flush.
- Software outstanding counts requests submitted until completion dequeue, not physical SSD queue occupancy.
- Stage intervals overlap. Submission-to-hash-callback latency is not hash CPU time; missing hash CPU time remains null.
- Individual finalist repeat values were not recorded in stderr; recorded medians/candidate values are retained without inventing the underlying trials.
- Per-run binary hashes are recorded. Source pins are included only where a source-provenance receipt exists; the shared comparison receipt is not assigned to every binary.
- Resource values are observed samples and recorded guard verdicts, not an inferred continuous peak.
- No convenient raw denominator or percentage qualification is selected from these different protocols.
