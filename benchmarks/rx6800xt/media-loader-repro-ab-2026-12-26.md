# Media-output reproducibility + tensor-loader A/B closure (2026-12-26)

Successor to `media-loader-followup-2026-12-25.md/.json`. No historical manifest was
modified; the earlier follow-up is retained unchanged except for an appended pointer.
No numerics were changed anywhere in this investigation.

## Binaries, commits, identity

- Baseline (published v0.2.6.2): `release\v0.2.6.2\...\bin\rdna2-media-worker.exe`
  SHA-256 `85f4717a8f9985db2842ef4ac5acdfa9514136adf7b8eee621e99c974aec52c0`.
- Candidate (local tensor-reader patch only): `build\worker-hip\rdna2-media-worker.exe`
  SHA-256 `c1579f8c8b58d26f14af85fdaacd6d34fd430a2be01ec53217da1972bb732f34`.
- Source repo `506954095775042f2de9c6f6b08409d3e4283818`; deps/stable-diffusion.cpp `d38b39e93e556918208dbebd7c749d957ade1ed8` (with its pre-existing local mods + tensor-loader patch preserved; nothing reset).
- Case: LTX-2.3 joint video+audio, 512x320, 25 frames, 24 fps, 4 steps, guidance 1.0, seed 42, prompt "gentle ocean waves crashing on rocks at sunset" (harness `scratch/benchmark_media_loader_fixed.py:run_case`).

## Validity audit (what counts)

Every run launched **without** `LLAMA_RAM_CEILING_BYTES`/`LLAMA_RAM_FLOOR_BYTES` in the
worker child env is **superseded-evidence** (kept on disk, never counted below):
all 2026-12-25 `loader-*`/`repro-*` receipts, 2026-12-26 uncapped `iso26-*` repeats,
the same-process triple, and `evidence/ab-interleaved-2026-12-26.json` seq1.
They remain useful only as historical divergent/canonical observations.

Counted runs are the **valid-capped** sets, each with env read from the installed
`user-data/settings.json` (`limits.MaxSystemRamBytes=14000000000`,
`MinFreeRamMiB=2048` → `LLAMA_RAM_CEILING_BYTES=14000000000`,
`LLAMA_RAM_FLOOR_BYTES=2147483648`), exclusive `scratch/worker.lock`, pre-launch
zero-worker + ≥3 GiB free-RAM gate, and per-run pre/post RAM snapshots
(harness: `scratch/capped_env.py`, `scratch/repro_isolate.py`,
`scratch/benchmark_ab_interleaved.py`).

## RAM-cap trace: where 14 GB is enforced, and where it was bypassed

Resolved-budget path (worker, `source/tools/stable-diffusion-worker/worker.cpp:380-396`):

```
ram_floor = max(2 GiB, LLAMA_RAM_FLOOR_BYTES);  ceiling = LLAMA_RAM_CEILING_BYTES
ram = min(avail_phys - floor, avail_pagefile - floor)
if ceiling: ram = min(ram, ceiling - working_set)     # worker.cpp:385 — skipped when 0
ram -= 1 GiB reserve;  ram = min(ram, placement.max_ram_bytes);  quantize 256 MiB
```

Enforcement points, in order:

1. **Launcher** (`packaging/windows/RDNA2.Launcher.ps1:474-475`): forwards
   `LLAMA_RAM_CEILING_BYTES`/`LLAMA_RAM_FLOOR_BYTES` to `llama-server.exe`
   **only if** the settings values are > 0; otherwise it removes them (`$null`).
   Fresh defaults are `0/0` = unlocked (`New-Rdna2Settings`, line 122;
   `server-phase3-guard.h` likewise defaults both to `0`).
2. **Server self-heal** (`server-media-gen.cpp:861-872`, `ensure_ram_ceiling_env`):
   if the server process was started without the ceiling env, it sets
   `LLAMA_RAM_CEILING_BYTES=14000000000` for itself so worker spawns (which inherit
   the server env) resolve a capped budget. It heals **ceiling only** — there is
   no floor self-heal (worker floor coincidentally defaults to the same 2 GiB).
3. **Worker** (`worker.cpp` above): the only place the budget is actually computed.

Bypasses that produced the earlier uncapped/overflow conditions:

- **Direct worker spawn** (all scratch harnesses, and any direct `bin\` launch)
  skips both the launcher and the server self-heal: env unset → `ceiling=0` →
  the `if (ceiling)` min() is silently skipped. Absence of the env var **is**
  the uncapped state; nothing warns.
- **Fresh-settings defaults are 0 = unlocked** (launcher line 122; phase3-guard
  defaults). The installed `settings.json` values (14e9/2048) only take effect
  through the launcher or the server ceiling self-heal. The media-policy
  `0 = unlimited` defaults (queue depth, retention, output-size caps in
  `media-profiles.json`/server config) are a separate mechanism and never set
  the RAM env vars; they did not cause this bypass, but they mean "0" everywhere
  reads as disabled unless a human opted in.
- **Concurrency**: two `rdna2-media-worker.exe` processes at once (observed
  2026-12-26, one orphaned from a harness shell killed at the 600 s tool timeout,
  one from the streaming-path subagent's `measure_streaming_closure.py resident-ltx`)
  sum their private memory against the same 15.11 GiB machine and caused the
  restarts. The E2E anomalous run's "higher resolved RAM budget" is the
  avail-dependent resolution at `worker.cpp:384`: with more RAM free at load,
  the resolved budget rises toward the placement cap (5.1→5.6 GiB observed in
  auto/15 GiB placements), enlarging resident/prefetch batches.

**Enforcement used for every counted run below:** both env vars exported to the
worker child from installed `settings.json`; exclusive lock
(`scratch/worker.lock`, PID-checked, released marker — never deleted);
pre-launch gate: zero `rdna2-media-worker`/`llama-server` processes system-wide
and ≥3 GiB available physical RAM (observed ≥8.24 GiB before every counted run);
post-run RAM snapshot; resolved `ram_budget_bytes` recorded per run.
One worker at a time; the streaming subagent's worker was waited out, never killed
(the only worker terminated was my own hung candidate, exit `0xC0000135`
DLL-not-found, fixed by prepending the published `bin\` to `PATH` for both arms —
candidate build dir carries no ROCm DLLs).

## Root cause

Divergence is intermittent, small at frame/sample 0 in **both** video and audio
(e.g. capped-on seq4 vs canonical: frame0 mean |Δ| 1.41/255, max 87;
audio0 RMS Δ 110/32768), each divergent hash unique. Ruled out with evidence:

- **Seed/settings/components**: identical in divergent receipts; seed path
  (worker → options → PhiloxRNG, Euler CPU-side) deterministic.
- **Placement / resolved RAM budget value**: capped-on divergent seq4/6/8 had the
  identical resolved budget (6 GiB cap) as canonical seq2/10; capped-off repeats
  with budgets varying 4.5–6 GiB are byte-identical. Budget value is not causal.
- **Segment plan / residency decisions**: 255 segment executions in every run;
  prepared/released counts vary widely among canonical runs (7…207). The
  oft-quoted "69 vs 7" is a timing symptom, not a discriminator: canonical
  capped-on runs have 68–77 prepares, divergent 68–72.
- **Flash-attention auto probe**: `on` in every run, >35% timing margin.
- **Load-time tensor corruption / process state**: same-process load-once
  generate×3 (superseded-uncapped) was byte-identical; candidate and baseline
  both produce canonical and divergent outputs under prefetch-on.
- **RAM cap/env by itself**: capped-on still diverged (below) with env set,
  single worker, lock held, ≥8.6 GiB free. Capping is necessary for safety and
  validity; it does not by itself remove the divergence.

Implicated, remaining mechanism: the **segmented prefetch pipeline's async
upload submission ordering** (`SegmentWeightPipeline::enqueue_ahead` +
reader-thread `submit_file_upload` vs execution-thread `PrefetchJob::submit`,
on a separate transfer stream; `defer_sync` async segment submissions in
`execution_engine.cpp`). Divergent runs show more execution-thread-submitted
segment uploads (`queued segment prefetch`: 42–44 capped-on divergent vs
26–39 canonical; historical published divergent 58 vs 26 canonical at the same
placement family), while normalized residency/segment logs are otherwise
identical. A raced small tensor (e.g. the per-block 0.38 MiB prepared tensors)
or conditioning-stage upload perturbs the joint latent slightly at step 0 and
propagates to both branches — consistent with the observed diff magnitude.
The candidate's faster large-block reads shift this timing, hence its higher
trigger rate under prefetch-on (3/5 vs baseline 0/5 capped-on; baseline also
diverged once historically, uncapped).

**Pinning that eliminates it (one variable vs catalog):**
catalog placement with **`disable_prefetch: true`** only. This disables
`SegmentWeightPipeline` (`enqueue_ahead`) and makes `segment_start` prepare
weights synchronously (`prefetch_upload=false`); no reader-thread uploads race
the compute submissions. Numerics are unchanged (same canonical hash).

Exact pinning for all counted off runs:
`params_backend=diffusion=disk,te=disk, max_vram_bytes=16106127360,
max_ram_bytes=6442450944, segmented_compute=on, disable_prefetch=true,
enable_mmap=false, auto_fit=false` (catalog LTX placement,
`packaging/windows/config/media-model-catalog.json:160-168` =
`server-media-gen.cpp:364-366`, sole override `disable_prefetch true`),
plus env `LLAMA_RAM_CEILING_BYTES=14000000000`,
`LLAMA_RAM_FLOOR_BYTES=2147483648`, lock, single worker.
Catalog identity recorded per receipt (catalog SHA-256 in
`evidence/ab-capped-off-2026-12-26.json`).

Reproducibility proof under this pinning: **12/12 valid-capped runs byte-identical**
`dfee9e4e248a8c21b67dee9d332d315533a4ae1e570b94114c26be80ff0098e5`
(qualified A/B below: A×5 + B×5, plus capped candidate probe ×2
`evidence/repro-capped-cand-off-r1/r2` in `evidence/repro-capped-session.json`).

## Five-pair interleaved A/B (qualified set, prefetch-off pinning)

Receipt: `evidence/ab-capped-off-2026-12-26.json` (+ per-run `evidence/aboff26-*.json`).
Order ABABABABAB, fresh process per run, standardized pinning above.
All 10 outputs: `dfee9e4e248a8c21b67dee9d332d315533a4ae1e570b94114c26be80ff0098e5`.

| seq | pair | arm | wall s | load s | gen s | gen read ops | gen read GiB | total read GiB | peak WS GiB | tel peak priv GiB | tel peak VRAM GiB | resolved RAM GiB | hash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | A_baseline | 116.64 | 56.42 | 60.22 | 14,888,511 | 56.76 | 93.73 | 2.54 | 2.83 | 14.15 | 5.75 | dfee9e4e |
| 2 | 1 | B_candidate | 109.03 | 53.87 | 55.15 | 20,237 | 56.76 | 93.73 | 2.36 | 2.08 | 14.15 | 6.00 | dfee9e4e |
| 3 | 2 | A_baseline | 100.92 | 44.23 | 56.68 | 14,888,601 | 56.76 | 93.73 | 2.54 | 2.34 | 14.15 | 6.00 | dfee9e4e |
| 4 | 2 | B_candidate | 99.76 | 45.78 | 53.98 | 20,237 | 56.76 | 93.73 | 2.55 | 2.49 | 14.15 | 6.00 | dfee9e4e |
| 5 | 3 | A_baseline | 109.41 | 51.63 | 57.78 | 14,888,549 | 56.76 | 93.73 | 3.34 | 2.91 | 14.15 | 6.00 | dfee9e4e |
| 6 | 3 | B_candidate | 110.51 | 52.12 | 58.38 | 20,237 | 56.76 | 93.73 | 2.55 | 2.37 | 14.20 | 6.00 | dfee9e4e |
| 7 | 4 | A_baseline | 109.07 | 46.57 | 62.46 | 14,888,557 | 56.76 | 93.73 | 2.54 | 2.27 | 14.20 | 6.00 | dfee9e4e |
| 8 | 4 | B_candidate | 103.29 | 45.48 | 57.77 | 20,237 | 56.76 | 93.73 | 2.55 | 2.38 | 14.15 | 4.50 | dfee9e4e |
| 9 | 5 | A_baseline | 110.40 | 44.67 | 65.72 | 14,888,468 | 56.76 | 93.73 | 2.18 | 2.22 | 14.15 | 5.00 | dfee9e4e |
| 10 | 5 | B_candidate | 101.27 | 45.46 | 55.80 | 20,237 | 56.76 | 93.73 | 2.54 | 2.38 | 14.15 | 6.00 | dfee9e4e |

Medians (exact per-run values in the receipt JSON; † = arm median):
A wall 109.4 s, load 46.6 s, gen 60.2 s, gen ops 14,888,549;
B wall 103.3 s, load 45.8 s, gen 55.8 s, gen ops 20,237.
Same read bytes both arms (generate ≈60.9 GB, total ≈100.6 GB);
peak WS ≈2.54 GiB and tel. peak private ≈2.3 GiB both arms (off pinning),
peak VRAM ≈14.15 GiB both arms. Load-stage ops are identical (~9.69M) because
that stage is dominated by the unpatched component-hashing reads; the
candidate's benefit in this table is in generate-phase tensor reads:
~735× fewer read ops at identical bytes, median wall −6.1 s (−5.6%) and
median generate −4.4 s. No claim beyond this table.

## Diagnostic capped-on set (catalog, prefetch on) — why the pinning is required

Receipt `evidence/ab-capped-2026-12-26.json`, same env/lock/gates, 10/10 executed:
A (baseline) 5/5 canonical `dfee9e4e…`; B (candidate) seq2/10 canonical,
seq4 `60899a5d…`, seq6 `a371cb0e…`, seq8 `35aa033f…` divergent (unique hashes,
frame0/audio0 small-diff signature). Median wall A 107.3 s vs B 93.4 s —
faster but output-unstable. Phase-A capped-on baseline repeats ×3 were canonical.
Conclusion: prefetch-on remains nondeterministic under the cap, mostly for the
candidate; the shipped catalog default (`disable_prefetch=false`) must not be
used for LTX joint jobs until the pipeline ordering is fixed. The candidate is
**not** qualified on the prefetch-on path; it is qualified only under the
prefetch-off pinning above, where it is output-identical in 7/7 counted runs.

## Candidate verdict

Under the proven pinning (catalog + `disable_prefetch=true` + settings.json
RAM env + single-worker lock), the tensor-reader candidate is byte-identical
to the published baseline in all 10 interleaved runs and reduces generate-phase
read operations ~735× at identical bytes with a modest median wall/generate
gain in this table. Under prefetch-on it diverges in 3/5 capped runs (baseline
0/5 in the same series, 1 historical uncapped divergence) — the loader patch
does not change numerics (proven off-pinning), but its timing shift exposes
the pre-existing async prefetch-pipeline race more often. Ship/qualify the
candidate only with the prefetch-off pinning for this workload; the pipeline
race itself is a separate upstream fix (submit/wait ordering for
execution-thread segment uploads), not masked here.

---

## Addendum: Prefetch-ON race root-cause fix and final verification (2026-12-26)

### Binaries and cleanliness
- Baseline (published v0.2.6.2): `release\v0.2.6.2\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6.2\bin\rdna2-media-worker.exe`
  SHA-256 `85f4717a8f9985db2842ef4ac5acdfa9514136adf7b8eee621e99c974aec52c0`.
- Uninstrumented fixed candidate: `build\worker-hip\rdna2-media-worker.exe`
  SHA-256 `d9063d4f52be5fa1acdc2614ffef9cc0e3d6a5846aa84ee061080fdea7600f5e`.
- Loader patch intact (`src/model_io/model_file_reader.h` + `src/model_loader.cpp`).
- All `SD_PREFETCH_PROBE` / `PROBE-` instrumentation removed (`0` matches in `src/weights/*`, `src/model_loader.cpp`, `src/model_io/*`).
- No commit, push, tag, or publication performed. All 6 historical manifests untouched and hash-verified:
  - `closure-manifest.json`: `df709ff822858f4d648742a0e633fe784db0743ea15f382a0640eaf55c295300`
  - `v0262-manifest.json`: `518a4525d0bacbb48266c6ede9072d265aa08e17c862a68de8efad9348aef525`
  - `v0263-manifest.json`: `78394be5f124f8a53590ea565f81b596a86c94bf1542fbfac59aeebfcc7dab41`
  - `v0263-final-manifest.json`: `180e10ab853b283a71b11f31e7456cee3deab6f04a366d2a5027bc48eacc6dfc`
  - `v0264-final-manifest.json`: `849ca64eb4336be9d94ea0cb930e27d7ba90695de7bee1ca743bd8d9e80897c4`
  - `v0265-final-manifest.json`: `5f693ee1879110a05017e235469d16c1d6eba3f00c9571d6a7fb4055d0e487b5`

### Root cause
Two defects in `deps/stable-diffusion.cpp/src/weights/prefetch_job.cpp`:
1. **Concurrent `hipHostRegister()` vs `ReadFile()` on `host_->buffer` (primary corruption mechanism):**
   - `prepare_file()` (`prefetch_job.cpp:491-492`) deliberately skips `policy.pin_host()` for `ROCm` so distant read-ahead batches stay pageable until they have a destination, then starts the background `FileReadQueue` reader (`prefetch_job.cpp:514`), which executes `ModelFileReader::read_at()` (`ReadFile`) directly into `host_->buffer`.
   - `prepare_uploads()` previously called `policy.pin_host(*upload.front(), host_->buffer.get(), host_->pin)` unconditionally while the background reader was still writing into `host_->buffer` (calling `hipHostRegister(ptr, bytes, hipHostRegisterPortable)` at `src/core/ggml_extend_backend.cpp:461`).
   - Diagnostic `probe6` caught the exact corruption at `model_loader.cpp:1553` (`PROBE-LOADERDIFF`) in both divergent runs (`r10`: `text_encoders.llm.model.layers.0.self_attn.o_proj.weight`, `16,711,680 B`, with `prepare_file` returning immediately before `prepare_uploads`; `r08`: `model.diffusion_model.transformer_blocks.12.ff.net.0.proj.weight`, `71,303,168 B`, with `0` overlapping allocations across the entire run). Standalone 4-thread `ReadFile(8 MiB)` verification passed `bad=0` on both exact offsets.
2. **Reader-thread vs execution-thread upload submission ordering:**
   - The background reader previously called `submit_file_upload()`, allowing transfer-stream copy submissions to interleave non-deterministically with execution-thread `submit()`.

### Fix summary (`deps/stable-diffusion.cpp/src/weights/prefetch_job.{h,cpp}`)
- Added `std::function<void()> pin_when_ready` on `PrefetchJob::HostBatch` (`prefetch_job.cpp:113`).
- In `prepare_uploads()` (`prefetch_job.cpp:592-600`), under `upload_mutex_`: on `ROCm`, call `policy.pin_host()` immediately only when `host_->ready` is already `true`; otherwise store the registration in `host_->pin_when_ready`.
- Replaced `submit_file_upload()` with `mark_file_read_ready()` (`prefetch_job.cpp:525, 532-536`): the reader only sets `host_->ready = true` under `upload_mutex_` and never submits uploads or pins.
- Both `submit()` (`prefetch_job.cpp:646-661`) and `wait_host()` / `commit()` (`prefetch_job.cpp:696-714, 779-820`) execute on the execution thread under `upload_mutex_`, strictly after `host_->ready == true`: they synchronize any `previous_read` event, move out and invoke `host_->pin_when_ready()`, and then call `uploader.submit(...)` in deterministic segment order.

### Final verification results (uninstrumented, valid-capped, locked)
All runs exported `LLAMA_RAM_CEILING_BYTES=14000000000` and `LLAMA_RAM_FLOOR_BYTES=2147483648`, held `scratch/worker.lock` exclusively (released cleanly: `released 1716 2026-12-26T12:49:53`), and ran with zero stray `rdna2-media-worker`/`llama-server` processes.
Exact job: LTX-2.3 joint video+audio, seed `42`, steps `4`, `512×320`, `25` frames, `params_backend="diffusion=disk,te=disk"`, `max_ram_bytes=6442450944`, `max_vram_bytes=16106127360`, `segmented_compute="on"`, `enable_mmap=false`, `auto_fit=false` (prefetch-ON for `on10`/`ab2`, prefetch-OFF for `off1`).
Canonical output SHA-256: `dfee9e4e248a8c21b67dee9d332d315533a4ae1e570b94114c26be80ff0098e5`.
Receipts: `evidence/prefetch-fix-final-*.json`.

| tag | worker | sha8 | wall s | load s | gen s | gen read ops | gen GiB | total GiB | peak WS GiB | priv GiB | ram budget GiB | qsp | reader lines | seg exec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final-on-r01 | `d9063d4f` | `dfee9e4e` | 95.557 | 50.632 | 44.821 | 20,616 | 57.91 | 94.88 | 4.85 | 0.85 | 4.75 | 47 | 160 | 255 |
| final-on-r02 | `d9063d4f` | `dfee9e4e` | 99.913 | 55.095 | 44.791 | 20,616 | 57.91 | 94.88 | 4.86 | 0.84 | 4.50 | 23 | 160 | 255 |
| final-on-r03 | `d9063d4f` | `dfee9e4e` | 104.175 | 59.438 | 44.734 | 20,616 | 57.91 | 94.88 | 4.84 | 0.84 | 4.50 | 41 | 160 | 255 |
| final-on-r04 | `d9063d4f` | `dfee9e4e` | 100.685 | 54.807 | 45.876 | 20,616 | 57.91 | 94.88 | 4.84 | 0.85 | 4.50 | 54 | 158 | 255 |
| final-on-r05 | `d9063d4f` | `dfee9e4e` | 137.801 | 92.122 | 45.676 | 20,616 | 57.91 | 94.88 | 4.29 | 0.84 | 3.75 | 61 | 160 | 255 |
| final-on-r06 | `d9063d4f` | `dfee9e4e` | 108.168 | 60.202 | 47.964 | 20,616 | 57.91 | 94.88 | 4.18 | 0.83 | 4.25 | 44 | 160 | 255 |
| final-on-r07 | `d9063d4f` | `dfee9e4e` | 115.382 | 70.723 | 44.655 | 20,616 | 57.91 | 94.88 | 5.27 | 0.84 | 5.00 | 36 | 160 | 255 |
| final-on-r08 | `d9063d4f` | `dfee9e4e` | 116.825 | 65.631 | 51.191 | 20,616 | 57.91 | 94.88 | 5.53 | 0.83 | 4.75 | 44 | 160 | 255 |
| final-on-r09 | `d9063d4f` | `dfee9e4e` | 102.323 | 52.433 | 49.887 | 20,616 | 57.91 | 94.88 | 5.48 | 0.86 | 5.75 | 39 | 160 | 255 |
| final-on-r10 | `d9063d4f` | `dfee9e4e` | 112.644 | 52.935 | 59.706 | 20,589 | 57.71 | 94.68 | 4.53 | 0.57 | 4.50 | 48 | 156 | 255 |
| final-ab-p1-A | `85f4717a` | `dfee9e4e` | 106.333 | 52.600 | 53.701 | 15,189,332 | 57.91 | 94.88 | 5.52 | 0.84 | 4.50 | 52 | 160 | 255 |
| final-ab-p1-B | `d9063d4f` | `dfee9e4e` | 92.310 | 47.309 | 44.993 | 20,616 | 57.91 | 94.88 | 5.56 | 0.89 | 5.25 | 68 | 160 | 255 |
| final-ab-p2-A | `85f4717a` | `dfee9e4e` | 129.727 | 59.528 | 70.195 | 15,189,348 | 57.91 | 94.88 | 4.73 | 0.81 | 4.75 | 23 | 160 | 255 |
| final-ab-p2-B | `d9063d4f` | `dfee9e4e` | 115.154 | 64.910 | 50.239 | 20,616 | 57.91 | 94.88 | 4.53 | 0.84 | 4.75 | 24 | 160 | 255 |
| final-off-r01 | `d9063d4f` | `dfee9e4e` | 109.073 | 47.542 | 61.527 | 20,237 | 56.76 | 93.73 | 2.55 | 0.75 | 5.50 | 0 | 2 | 255 |

- **`on10` medians (candidate, prefetch-ON):** wall `106.172 s`, load `57.267 s`, generate `45.776 s`, gen read ops `20,616`, gen read `57.91 GiB`, peak WS `4.85 GiB`.
- **`ab2` interleaved prefetch-ON vs baseline (`85f4717a`):** candidate canonical `2/2` (pair 1 `−14.0 s`, pair 2 `−14.6 s` faster wall; `~737×` fewer generate-phase read ops: `20,616` vs `15,189,332–15,189,348` at identical `57.91 GiB`). Baseline was also canonical `2/2` in this pair.
- **`off1` prefetch-OFF spot-check:** candidate canonical `1/1` (`109.073 s`, `20,237` gen read ops, `56.76 GiB`).
- **Updated verdict:** Uninstrumented fixed candidate (`d9063d4f…`) is **`13/13` canonical** (`12/12` prefetch-ON spanning `qsp=23..68` + `1/1` prefetch-OFF). The prefetch-ON race is fixed without disabling prefetch or altering numerics. No commit/push/tag/publication performed pending owner authorization.
