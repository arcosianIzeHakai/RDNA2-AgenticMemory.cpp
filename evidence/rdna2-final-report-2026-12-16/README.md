# RDNA2 pass final report - 2026-12-16

Candidate tree: `D:\Codex\work\RDNA2-16GB-Runtime\source\main`, git HEAD
`ee7d75722f00ef42fd400373b1d7aca941666e10` (branch `phase4/archive-compaction`,
dirty worktree; no commit or push was made). The workspace root is **not** a git
repository; the source subtree carries the git metadata. Because no commit was
made, binary-to-source provenance is recorded as the source-state fingerprint
(HEAD + tracked diff SHA-256 + untracked path-list SHA-256) plus a per-run
binary SHA-256 - see
`../rdna2-phase9-final-2026-12-16/provenance.json` and `docs/measurements.md`.

The tree was edited and rebuilt by another session during this pass, so single
binary hashes went stale within minutes. Every run records the hash it actually
used; the values quoted in older sections of this report are superseded unless
they match the run's own evidence file.

## Decisions

| # | Decision | Evidence |
| --- | --- | --- |
| 1 | The AVX-512 CPU backend is **delivered** through runtime dispatch: the portable bundle contains 14 x86 variants and on this Zen 4 host the shipped dispatcher loads `ggml-cpu-zen4.dll`. The standalone `-march=native` AVX-512 artifact is **redundant** (the dispatcher already ships those kernels) and is excluded for packaging simplicity - not deferred with a lost gain. | `docs/release.md`; `evidence/rdna2-phase9-final-2026-12-16/cpu-variant-dispatch.log` |
| 2 | Corrected pinned CPU data (9B Q8_0, ngl 0, 5 reps, pinned): decode **6.54 +/- 0.02** (zen4) vs **6.55 +/- 0.05** tok/s (haswell) = parity; prefill **61.88 +/- 3.66** vs **48.86 +/- 0.34** tok/s = **+26.6%** for AVX-512. The earlier 4.85 +/- 2.54 decode figure is **superseded**. Dispatch should follow measured speed per (ISA x model class); no per-class dispatcher ships. | `evidence/rdna2-cpu-isa-rerun-2026-12-16/` |
| 3 | The +69%, +50% and -28.7% SSSD numbers are all real but from different prompts/depths/implementations; the +69% was an unmatched comparison and the -28.7% was the old suffix-array rebuild at ~43K populated tokens. After the incremental automaton the depth points are at parity. | Reconciliation in `docs/measurements.md` and `../rdna2-phase9-final-2026-12-16/README.md` |
| 4 | The suffix-array rebuild is replaced by an incremental suffix automaton over a capped corpus window; drafting suspends below 10% rolling acceptance and re-probes with backoff. | `common/speculative.cpp`; sweep in `docs/measurements.md` |
| 5 | SSSD is **opt-in** (code default `none`; all 44 preset entries `spec-type: none`). Benefit is content-dependent; mixed agent replay shows **+20.6% wall cost** (86.627 s vs 71.853 s; the rounded operands 86.6/71.9 give +20.4%, the exact values +20.56%). Enable per request for known-repetitive workloads. | Agent replay evidence |
| 6 | `llama_memory_seq_pos_max_any` is the required guard/extent query for composite memories; hybrid `seq_pos_max` remains the documented conservative minimum. | Audit table below; `tests/rdna2/test-hybrid-restore-fidelity.cpp` |
| 7 | 500K remains a configured/allocated compatibility result only, unqualified for long requests; the README limitation is kept. | `README.md` measurement labels |

## seq_pos_max audit

`llama_memory_hybrid::seq_pos_max` is `min(attn, recr)`. Any caller that treats it
as "highest occupied position" can miss stale attention rows above a rewound
recurrent state. Audit of every caller in the tree:

| caller | use | disposition |
| --- | --- | --- |
| `src/llama-batch.cpp:1641` | auto position continuation | switched to `seq_pos_max_any` |
| `common/common.cpp:2554` | `common_batch_get_one` position continuation | switched |
| `common/speculative.cpp` (8 sites) | draft/target extents, Jacobi and KnapSpec start positions | switched |
| `common/sampling.cpp:183` | SPECTRACE diagnostic print | unchanged (display only) |
| `tools/server/server-context.cpp` (13 sites) | probe extent, prefix guards, restored-prefix trim verify, preemption/compaction/decode/spec checkpoint ranges, auto-SSD capture guards | switched |
| `tools/server/server-realtime.cpp` (2) | next position and capacity check | switched |
| `tools/mtmd/mtmd.cpp:3747` | multimodal prefix extent check | switched |
| `tools/llama-bench/llama-bench.cpp:2683` | bench position continuation | switched |
| `examples/passkey` (3), `examples/simple-chat` (2), `examples/speculative-simple` (1) | position continuation | switched |
| `src/llama-kv-cache-*.cpp` internals | single-cache metadata (not composite) | unchanged |
| `src/llama-memory-hybrid.cpp`, `llama-memory-hybrid-iswa.cpp` | definition | now also implement `seq_pos_max_any` = max(attn, recr) |
| `tests/*` extent assertions | test reads of the documented min | unchanged |

Regression coverage: `test-hybrid-restore-fidelity` now also checks extent
agreement after partial restore, checkpoint range capture and the shared
speculative suffix-rollback helper (`common_memory::seq_rm_suffix`, used by SSSD
and n-gram replay); its lookahead case still requires full-state byte equality.
The SSSD rollback probe runs in `test-sssd-qualification` (ornith CPU: 45/45
drafts accepted, 0/48 token differences, zero KLD). The n-gram path shares the
same removal helper; its rollback probe was also rerun on the final binary
(0/96 greedy token differences with 3 rejected drafts).

## Phase 9 system-test matrix (master Part 9)

The master gate requires all 13 tests on the final binary with the full persona,
nine skills and 123-tool manifest at the real 262,144 and 500,000 presets, with
PNG/SVG charts per test. The retried matrix, with restored/new token counts and
the exact failure for every blocked test, is maintained in
[`../rdna2-phase9-final-2026-12-16/README.md`](../rdna2-phase9-final-2026-12-16/README.md).
This pass did **not** close the gate: several tests are blocked or not run, and
nothing that was not run is claimed as a pass.

## Test counts

- **Full CPU suite** (`build/storage-cpu-tests`, ctest): the earlier 325-test
  run (290 passed / 32 failed / 3 skipped) was on a prior build and is **not
  confirmed on the current binary**. The current-tree run is recorded in
  `../rdna2-phase9-final-2026-12-16/README.md` with its exact counts, and every
  non-waived failure was retried.
- **n-gram rollback probe** (final ROCm binary, 8K context, greedy, 96
  generated): 0/96 token differences between no-spec and `ngram-simple`;
  75 drafts, 72 accepted (3 rejected, so the rollback path was exercised);
  decode 107.29 vs 50.42 tok/s.
