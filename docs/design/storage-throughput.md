# Phase 2 storage pipeline: implementation and acceptance

Status: the owner accepted roughly 90% throughput on 2026-12-11 and authorized publication after an error-free build. The final build completed all five restart restores and the separated-stage control without native errors. Its exact median is 2,860.50 MB/s against 3,200.42 MB/s raw (89.379%); the prior same-runtime-code cohort reached 90.403%. Neither the strict 90% numeric target nor the original 95% all-size gate is relabeled as passed. This is an owner-authorized release, with exact results and limitations retained.

## Phase 2 measurements

The CPU native 3.2 GB state-I/O diagnostic measured a 2,765.10 MB/s save median and 3,053.32 MB/s restore median across three runs. Compared with the matched raw maxima (2,848.00 MB/s save; 3,195.58 MB/s restore), those medians are 97.1% and 95.5%. Raw maxima are used here as the conservative denominator; the complete matched raw sample set remains in the evidence source.

A historical integrated GPU rolling-state pair measured 2,599.06 MB/s save and 1,410.86 MB/s restore for a 769 MB state. It is one integrated-runtime pair without a matched raw matrix. It does not establish a PCIe ceiling or attribute a bottleneck to PCIe.

The isolated 8 MiB `hipHostRegisterPortable` capability probe passed. Repeated integrated restores now register the full 48 MiB staging ring successfully. The `8a7112b16` production cohort completed five SSD restores with zero repeated payload bytes: median 2,879.22 MB/s, minimum 2,749.30 MB/s, with the operation timer including reader destruction, HIP unregistration and ring release. Its matched-size raw median was 3,184.87 MB/s: 90.4%, below the 95% target. The raw XML report was recovered after a report-writing error; its unrecorded pre-run file identity and exit-code fields remain unavailable. This is not a hardware-ceiling claim.

A 2 ms small-file fixed-overhead allowance remains illustrative and unverified; it has not replaced the current gate. The CPU storage diagnostic is not loaded-model inference. See the [Phase 2 throughput summary](../../benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.md), [data and provenance](../../benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.json), [PNG](../../benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.png), and [SVG](../../benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.svg).

## Ordered gates

1. Implement and verify automatic per-volume calibration: stable volume identity, logical/physical alignment, several block sizes and queue depths, independent read/write choices, bounded cancellation and persisted profile validation. Calibration is a short sample, not the independent raw-drive ceiling.
2. Integrate adaptive overlapped I/O with one process-wide workspace account. Compare buffered and unbuffered transfers; use measured settings, handle aligned tails, and preserve normal I/O priority.
3. Pipeline export, parallel chunk integrity, writes and verification. Durably flush before atomic publication. Integrate reads, integrity checks and device copies without publishing incomplete restored state.
4. Measure the same volume independently, with matching file sizes and access settings. Report raw and end-to-end runtime rates at approximately 0.1, 1 and 3 GB, stage timings, sustained behavior, memory bounds and integrity results. Each save and restore must reach 95% of its matched raw ceiling. Device-copy limits are reported separately.
5. Expose selected settings, volume profile, recent transfers and limiting stages on status; publish the measured table and PNG/SVG charts. The owner authorizes this release at roughly 90%; the strict all-size, all-sample 95% gate is unpassed. All five final restores registered the 48 MiB ring successfully. Remaining throughput work stays tracked in Phase 2.

## Invariants

- Cache setup, turn, rolling and interval coverage stays active. A storage fallback reports its cause and preserves the existing compatible state; it must not silently disable caching.
- The 192 MiB workspace limit is process-wide, including calibration, queued I/O, export buffers, hash workers, digest tables and restore descriptors. It is not a per-worker allowance. Keep the current resident-memory limit and physical/commit reserves.
- Pin the cache directory and input file generation. Refuse unsafe path changes, reparses, truncated frames, oversized metadata, unsupported formats and inconsistent identities. Preserve exclusive publication locking.
- Store the full serialized state, including recurrent checkpoints and owned draft/speculative components. Validate all required components before publishing their logical state together.
- Version the new integrity representation. Retain a checked legacy reader and report migrations or incompatible identities explicitly. Raw archive source IDs and exact-content SHA-256 semantics must remain stable.
- Keep model presets, output allowance, sampling, precision and GPU offload unchanged. Storage-only tests are components; they are not model throughput measurements.

## Restore atomicity is a real design constraint

The current file reader records tensor destinations and defers writes until commit. Its metadata clone does not reserve a separate physical KV generation. Copying verified early chunks into those live destinations can still damage the previous state if a later chunk fails. Deferring metadata callbacks alone does not fix that.

A single-pass path therefore requires unpublished destinations. A completely empty destination may permit writes to preallocated but logically unused storage, with publication only after every component validates. This must mean every affected physical target/draft/recurrent/KVarN destination is unused or exclusively reserved; one empty sequence in a shared context does not establish that condition. A nonempty destination needs genuinely unused physical cells/extents and private maps; it cannot reuse cells belonging to any published generation. Every memory implementation and target/draft pair must explicitly support the capability under generation locks. The qualified empty-generation path is implemented behind native capability checks and was exercised by the Qwen4 SSD restart restore. Arbitrary nonempty/shared destination reservations are not implied; those retain the checked fallback.

When physical reservations are unavailable, keep the checked verify-then-copy path and report the limitation. With storage as the bottleneck, two full reads have an ideal end-to-end ceiling near half the raw read rate. Neither renaming that ceiling nor using warm page-cache reads satisfies the 95% raw-drive requirement. No acceptance row may hide such a shortfall.

## Evidence and coverage

Independent measurements use the pinned, Microsoft-signed DiskSpd executable against newly owned regular files on D:. They do not target a raw device or the installed application's cache. Initial block/queue trials are provisional until they match the runtime-selected profile and final framed sizes. Initialization, warmup, final durability flush and measured intervals are recorded separately.

Available inventory identifies D: as an NVMe SSD. No second SSD interface type is currently available on the authorized test volume; that conditional coverage remains explicitly unavailable. Short trials cannot establish that an SSD never exhausts its write cache or thermally throttles. Report actual burst/sustained intervals and unavailable temperature data.

The earlier 38-model/447-request baseline and ROCm 7.x comparisons remain unchanged. Phase 2 evidence identifies its own source, binaries and configuration. The earlier 419.8 ms (1.83 GB/s) observation had raw/hash controls before it and is retained as historical evidence, not the current production rate. The owner requires the complete Phase 2 evidence before publication; the all-size 95% gate remains open. See the [measured report](../../benchmarks/rx6800xt/phase2-storage-throughput-summary-2026-12-11.md).
