# CPU CNG SHA-256 / Merkle scaling component

![CPU hash scaling](storage-cng-hash-scaling-2026-12-10.png)

[SVG chart](storage-cng-hash-scaling-2026-12-10.svg) | [All48actual rows, lifecycle/waits/resources/provenance](storage-cng-hash-scaling-2026-12-10.json)

**Measured CPU component, not end-to-end 95% acceptance.**

Identical 128 MiB system-RNG-generated resident input within the corrected matrix; ordinary input SHA and initialization/stamping outside timers.8/16 MiB chunks, 1/2/4/8 workers, 3 samples each. Completed 24 corrected cases, all guard checks passed. Root consistent across repeats/worker counts within each chunk size; changingchunksize deliberately changes the bound Merkle root.

| Chunk | Workers | Median MB/s [min–max] | Setup ms | Submit ms | Backpressure wait ms | Finish wait ms | Teardown ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 MiB | 1 | 2323.420 [2311.142–2353.042] | 0.094 | 28.738 | 28.735 | 28.368 | 0.003 |
| 8 MiB | 2 | 4320.322 [4292.248–4365.230] | 0.162 | 16.240 | 16.234 | 14.722 | 0.003 |
| 8 MiB | 4 | 8067.278 [7834.649–8076.356] | 0.254 | 8.555 | 8.553 | 8.148 | 0.004 |
| 8 MiB | 8 | 15207.774 [15004.609–15583.157] | 0.434 | 4.437 | 4.424 | 4.389 | 0.004 |
| 16 MiB | 1 | 2330.642 [2225.855–2366.772] | 0.078 | 0.000 | 0.000 | 57.588 | 0.002 |
| 16 MiB | 2 | 4593.116 [4285.395–4722.435] | 0.132 | 0.000 | 0.000 | 29.221 | 0.003 |
| 16 MiB | 4 | 9082.819 [9082.328–9350.676] | 0.232 | 0.002 | 0.000 | 14.775 | 0.002 |
| 16 MiB | 8 | 15476.244 [15178.193–17254.076] | 0.384 | 0.004 | 0.000 | 8.668 | 0.004 |

Setup includes provider, object and worker initialization; teardown closes/releases the builder after finish/drain. Hash wall includes submission, backpressure, hashing/reduction and finish. Overlapping wait/stage intervals cannot be added as independent costs. ProcessCPU is retained per actualcase but is a coarse whole-process counter, not a precise SHA-worker timer. Context creation counts and per-worker CPU remain null.

The preliminary 24-row run is retained in JSON with its own source/executable pin and input hash. Its unnotified 100 us sleep requests incurred ~15 ms waits, confounding 8 MiB / 4–8-worker scaling; none of those rows are pooled into corrected medians. The corrected producer waits on completion-notified CV; no global timer changes were made.

CNG 4-worker resident throughput 8.067/9.083 GB/s (8/16 MiB chunks) exceeds the nearby independent SSD raw component, but this does not rule out export, producer, copy, hash-queue scheduling, guard queries, codec, flush or publication costs in the native save path. Finish-wait alone is not an attribution proof.

- CPU-only warm resident 128 MiB RNG input, identical within each matrix; CPU cache state uncontrolled. No disk/model/GPU activity.
- CNG input stamping occurs before matrix timers and warms the SHA provider; setup is not first-ever cold process/provider startup.
- Process CPU counters are aggregate submission/reduction/hash/sampler accounting, observed in15.625 ms increments. They are not fine per-worker SHA CPU time; initial diagnostic zero readings do not mean zero CPU.
- Context-creation counts/per-worker CPU are NOT instrumented and stay null; no hardware SHA instruction trace or hardware-instruction guarantee.
- Setup/teardown excluded from hash-only throughput bars; full raw lifecycle and wait fields retained.
- Completion-CV main matrix replaces a diagnosed unnotified 100 us sleep benchmark artifact; initial24 actual rows retained separately, not pooled into medians.
- Neither resident hash headroom nor finish-wait alone rules out producer/export/copy/queue/guard/codec stalls in an end-to-end pipeline.
- No runtime95percent acceptance or default worker/chunk adoption follows from this component.
