# Phase 6 handoff — 2026-12-13

This is a continuation instruction set, not Phase 6 completion or release approval. The owner asked this agent to fix the current restore defect and pause, then another agent to finish Phase 6 and continue the later master phases. That continuation is authorized within the existing master scope; do not wait for this paused agent to grant routine permission. Read the **entire** authoritative master file, verify its hash, inspect the dirty tree and newest run receipt, and take ownership after checking no other agent/process is using the same files, build tree or GPU. Do not infer a pass from a source diff, component test, CLI check, or accepted draft count.

## Authoritative instructions and owner rules

- Full master: `C:\Users\nahsh\Downloads\master_agent_instructions.md`
- SHA-256 at this handoff: `CE2FC5EF750B9BFF7221FB2103B45E823D15CB54F79D4F8C7BC6F79DCBABAD96`
- Project: `D:\Codex\work\RDNA2-16GB-Runtime\source\main`
- Phase 6 evidence: `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213`

Read the whole master file, not just Phase 6: later phases impose order and approval gates. Phase 6 is at lines 411–474; Phase 7 at 477–1277; Phases 8–10 at 1278–1330. This handoff maps status but does not replace those requirements.

Keep new scratch/build/report output on D:, use `D:\Codex\work` by default, and preserve shared installations, app caches, credentials, models, reference binaries, required evidence, and other agents’ work. Do not change presets, launcher, installed app, or shared configuration. For cleanup, move only verified stale candidates to the permanent holding folder `D:\RDNA2-Delete-Pending`; first resolve exact paths, check references/active processes, and use native filesystem operations. Never delete from the holding folder or bypass a filesystem-review rejection. Do not make printer, shared-tool, or credential changes as part of this work.

Additional standing requirements:

- Use three subagents on **gpt-6-luna, high reasoning**, with nonoverlapping file ownership and one writer per shared build/configuration. Work headlessly; do not use the computer skill. Continue after routine command failures by fixing their cause. Keep the owner informed of meaningful progress.
- Work on HIP/ROCm for the **RX 6800 XT / gfx1030**. Do not test Vulkan or use the iGPU for the main model. Do not merge unrelated upstream work or weaken the fork to suit an official Msty build.
- Keep all existing cache, archive, compaction, autoload and preset behavior intact. Every reusable, valid prefix/checkpoint must be used across turns, tools, stops, unload/reload and restarts. First-ever evaluation of uncached text is distinct from losing reusable state. Never fake a hit, change identity hashes to admit incompatible KV, silently disable a snapshot category, or hide a failed mandatory restore behind a cold fallback.
- Preserve the static setup and frozen summary-layer checkpoints. Archive original documents, tool results, partial output, exact values/identifiers and caveats before replacing prompt text. Compaction triggers at 85% or earlier for output reserve, including during ongoing tool/document workflows at safe request/chunk boundaries. Multiple documents larger than context must be processed through bounded chunks and recall, with no document-size context-overflow termination. Test repeated compaction, branching, stop/restart and exact recall; do not promise literal unlimited lossless information inside a finite window.
- Use saved profiles. Current Qwen4 test: `c=500000` (actual rounded slot `500224`), `ngl=99`, `b=512`, `ub=64`, eight threads, Q8 K/V, DIO, lazy PLE, temperature `0.4`, highest supported reasoning (`xhigh` here), output allowance `32768`, full persona, nine skills and **134 tools**. Phase 6 also requires the isolated `262144` capacity. Never reduce output/context or alter saved settings to make an experiment pass.
- General model context rule remains 750K for 1M+ models, with already verified 500K exceptions retained; lower-context models use their supported maximum. Already downloaded non-Q8 weights may be tested with Q8 KV under the owner's later exception. Do not start model downloads or an all-model speculative sweep. Do not retest previously passing workloads without a new relevant failure/change.
- Runtime-owned resident memory allowance is **14,000,000,000 bytes**; shared SSD I/O workspace **192 MiB**. Preserve the current guard and its accounting: private commit is not RSS. No new OS/Defender/pagefile/global PATH tuning. Do not impose product-wide SSD quotas from this owner's device limits. Preserve the 100 GB Codex-parent storage rule and all protected material (Verified Oracle, r192 closure, current recomp work, v0.2.2 reference).
- Validate tools/schema/PowerShell execution paths before blaming a model. Keep syntax/tool/harness failures separate from reasoning, calculation and genuine repeated-plan failures. Never delete weights for setup/harness/cache faults. No model deletion is part of this handoff.
- Audit imported patches/dependencies for unintended execution, data loss, exfiltration, hidden toggles and regressions. Do not expose credentials or private persona/tool payloads in public reports. Windows TOML/JSON configuration edits, if later required, must be atomic UTF-8 bytes, raw-byte validated and checked with the real application parser; never overwrite an owner-renamed `.broken` file.

## Current source/build state

The source worktree is deliberately dirty and shared. At the last status snapshot it was based on HEAD `ee7d75722f00ef42fd400373b1d7aca941666e10` with 698 changed/untracked status entries across earlier phases and current integration. Do **not** reset, clean, cherry-pick over, or treat HEAD alone as the compiled source identity. Recheck status before any edits.

The narrow replay restore repair is now built and live-verified. All owned model processes are unloaded, both build trees are released, and this agent is pausing by owner request. The next agent takes ownership after checking for any newly active work. Preserve the current repair; do not repeat its completed cold seed or restart merely to rebuild the status ledger.

- Current candidate source areas include `tools/server/server-context.cpp`, `tools/server/server-memory-archive.{h,cpp}`, `tools/server/server-archive-index-*`, `tools/server/server-replay-memo.{h,cpp}`, and `common/speculative-replay.{h,cpp}`. Re-read the actual diff; ownership and source may have advanced since this note.
- CPU fixture tree: `D:\Codex\work\RDNA2-16GB-Runtime\build\storage-cpu-tests`.
- Native ROCm candidate build tree: `D:\Codex\work\RDNA2-16GB-Runtime\build\live-rocm102` (root-owned; do not configure/build it without coordination).
- Keep the known working/reference binaries and installed runtime untouched. Any candidate/reference distinction must be captured by exact binary/module hashes in the run receipt, not inferred from a directory name.
- The repair adds `common_speculative_validate_replay_memo_state` in `common/speculative.{h,cpp}`. Only a validated replay envelope may be nonempty in the portable optimizer-rebuild appendix; target KV/native-draft checks remain unchanged. Fresh-process optimizers discard request-local provider/cursor state, then rehydrate proposals from the authenticated archive after ordinary speculative begin. Same-flight epoch/scope checks remain strict.
- Fresh CPU repair gate: build target `test-speculative-replay-provider`, then CTest `-R '^test-speculative-replay-provider$' --output-on-failure`: **PASS, 1/1, exit 0**. Log: `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\replay-provider\portable-fix-ctest.log`. Assertions are enabled even in Release. The repaired HIP/ROCm server build also completed successfully. Final focused live outcome is recorded below.

Exact executable/dependency/model paths:

```text
Candidate: D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\runtime-replay-memo\llama-server.exe
Reference: D:\Codex\work\RDNA2-16GB-Runtime\build\live-rocm102\bin
ROCm SDK/dependencies: D:\Codex\work\RDNA2-16GB-Runtime\toolchain\rocm-10.2.0-gfx103x\bin
Qwen4: D:\models\Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf
PLE table: D:\models\Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file
MTP head: D:\models\mtp-Qwen4-35B-A3B-Q8_0.gguf_file
Preset catalog: D:\Codex\work\RDNA2-16GB-Runtime\source\main\packaging\windows\presets\models.json
Runtime env: D:\Codex\work\RDNA2-16GB-Runtime\source\main\packaging\windows\config\runtime-env.json
Canonical setup: D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\inputs\canonical-request.private.json
Pinned 3-row sample: D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\inputs\speed-bench-selected.private.json
```

The reference's nine binaries were hashed before the isolated build and confirmed unchanged afterwards. Use `build-archive-native.cmd replay-memo` in the Phase 6 evidence folder to place incremental output in the isolated candidate and restore CMake output overrides afterwards. Do not run a plain build into the reference inadvertently. The scripts use VS 18 Build Tools plus Windows SDK `10.0.26100.0` (`mt.exe` must be on the process PATH), with caches/temp on D:. Do not replace the SDK or global PATH.

A separate restricted-head test was staged at `tests/rdna2/test-lm-head-slice.cpp` during prior work. It is unregistered, uncompiled, and not part of the replay candidate. Root directed that work to stop; do not compile or integrate it during replay finalization.

## Completed Phase 6 evidence (component or diagnostic only)

- Archive-backed replay-memo facade and common replay/provider components pass focused CPU tests. The facade test passed 54 checks; `test-speculative-replay` and `test-speculative-replay-provider` also passed. Receipt: `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\replay-memo-cpu-receipt.md`; promoted summary: `D:\Codex\work\RDNA2-16GB-Runtime\source\main\benchmarks\rx6800xt\phase6-replay-memo-component-2026-12-13.md`. These do not show native live speed or quality. Root/retained_report own the final capture/restore, provider, and portable-appendix checks.
- Grammar-forced mode passed CPU checks and completed one 500K natural-tool pilot, accepting 6/6 proposals per request. It was slower than control (about 19–20 vs 43–45 decode tok/s and slower request wall), so it remains off and rejected by the performance gate. Do not repeat the same pilot as a new result.
- Archive-suffix/disk-corpus components passed extensive CPU validation and native build/CLI checks. Full-corpus paging, integrity, bounded workspace, source metadata, storage publication, provider lifecycle and current-branch verification have component coverage. This is not full SSSD tree retrieval/verification and is not itself model-level qualification.
- One 500K archive-suffix probe produced valid calls and 32 accepted of 104 proposed tokens, but candidate decode was slower (35–37 vs 52 tok/s) and rendered prompts differed by 17 archive-reference tokens. Treat it as diagnostic, not matched speedup.
- A later 500K source-copy control repeated generated text; its archive-suffix candidate arm never ran. Native pre-parser capture showed repetition was model-generated, before response parsing. Do not call it a cache/parser defect or claim the speculative arm failed.
- Qwen4 persistent HC prototype was rejected at its eight-token numerical parity gate in Phase 5. Keep the rejected kernel/profiler out of the active runtime.
- Old ngram/MTP restart smoke evidence exists, but usable-output and current-control gates remain unqualified.

## Remaining Phase 6 matrix

| Method/gate | Status at handoff | Do not repeat / next evidence needed |
|---|---|---|
| 6.1.1 zero-model ngram-mod / SSSD | Earlier ngram restart proof exists; Qwen4 usable-output/current-control qualification remains open. Full SSSD is not implemented: suffix automaton is not SSSD’s suffix-array plus prompt/self-output tree verifier. | No all-model sweep. Use one controlled representative workload after the current replay issue closes; record useful output and cost. |
| 6.1.2 MTP/compatible draft | Official Q8 MTP head and draft K/V loaded/restored a short READY request; longer code trial was not useful. | Require nontrivial completed output and headroom before performance testing. |
| 6.1.3 SPEED-Bench, 262K/500K | Not complete. Repository samples/client are not a full run. | Exact effective presets, matched prompt/quality, useful end-to-end output, draft/target counters, acceptance, RAM/VRAM, and both capacities. |
| 6.1.4 cache/checkpoint/restart/compaction | Focused component/restart tests exist; full live interaction for a passing speculative mode remains open. | Test only a mode that passes earlier correctness and speed gates. |
| Grammar-forced fast-forward | Implemented and measured; slower; rejected/off. | No repeat of the same 500K natural-tool pilot. |
| Restricted `lm_head` rows | Not implemented; source/design audit only. `tests/rdna2/test-lm-head-slice.cpp` is paused/unregistered and untested. Production’s `grammar_first=false` path is not qualified by a grammar-first component test. | Resume only after replay and ordered §6.1 gates, with explicit root coordination. |
| Archive-wide suffix retrieval | Native index/provider path has CPU and compile evidence; live probe is slower and prompt-mismatched; a later candidate was not run after control quality failure. | Keep opt-in/off; no speed or quality claim. Generation/orphan lifecycle and matched live cost remain outstanding unless newer root evidence closes them. |
| Replay drafts / decision memo | Facade/provider CPU checks and one native completion-replay restart regression pass; source authentication, provider installation and target verification observed. | No paired speed/adoption gate yet. Native decision-memo selection remains to be wired/qualified separately; the facade supports both kinds. Keep defaults off. |
| Trained draft heads, adaptive/fused trees, loose accept, speculative tool results, envelope prefill, reasoning classifier, alternate attention/KV layouts, confidence precision, CPU-offload crossover, Nexus | Unimplemented or unqualified. | Preserve owner defaults and exact-verification policy. Do not broaden active replay fix. |

Keep Phases 6 methods distinct: accepted drafts are not useful-output quality; component timings are not model speed; SSD page-cache reads are not model KV/prompt-cache reuse; SAM is not full SSSD; a candidate build is not adoption.

## Replay helper-source provenance

The probe harness dynamically imports helper modules from the working source tree. Bind hashes for every helper in each run receipt; never treat a recovered copy as the exact source used unless the hash matches.

- Recovered/improved `tests/rdna2/qwen4_spec_support.py` SHA-256: `EA0F0481BA5B0D6B18959DD149679E9423F80F232D7E43F157A301CE547D32FA`; matches retained `runner-source-recovery/qwen4_spec_support.current-improved.py`.
- Current `tests/rdna2/run-qwen4-spec-ab.py` SHA-256: `01315FAEC9EFE07501A899B0E63B991B7EEDB25B3B022921CA1D483F88DEC0E9`; matches retained `runner-source-recovery/run-qwen4-spec-ab.current-improved.py`.
- The grammar/native-probe helpers were subsequently fixed. Their exact final loaded bytes, all four helper hashes and copies are in `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\native-replay-probe\portable-fixed\helper-source\manifest.json`. Use that manifest, not an earlier helper hash, for the final focused check.
- `runner-source-recovery/qwen4_spec_support.pre-edit-exact.py` has a distinct SHA-256 `295CFA37E61C4A8A0E8B178DBE441AB48A035786163AECB013EBA055FA0F61B8`; it is a historical recovery, not the current helper. Preserve it as provenance evidence. The harness emits private request/prompt data; do not put that content in this handoff or public benchmark reports.

Current replay probe evidence is under `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\native-replay-probe\current`. Preserve raw requests, SSE, cache roots, and failed attempts. Do not infer results from directory names or access the private prompt content unless needed for the authorized root-owned run.

The first attempt (`run-20261213T175019Z`) failed before a prompt because the new runner passed nonexistent storage-arm TEMP/cache paths to HIP. The same binary reports valid GPU memory with existing D: paths. `grammar.make_dirs(arm)` now creates those paths, and shared `start_server` rejects missing/outside-D temporary/cache directories before spawning. This is a harness failure, not a model failure or backend patch justification.

The next run (`current\run-20261213T175551Z`) completed both control requests and the candidate seed; candidate restart exposed the real replay appendix defect. The helpers were edited on disk after Python imported them: the old support source was recovered exactly, but the old runner's loaded SHA `1b73f2d6a7bcc5a2482f7d8b5ae2e609d1a74babcc5f20051d40419d426920e0` could not be recovered to exact bytes. Preserve this run as a diagnostic with that provenance gap; do not promote it to strict matched qualification. Never edit imported helpers during a live run again. The final repair check uses separately frozen helper copies and `--candidate-only`, so it is a restore regression check, not a paired speed benchmark.

## Verified repair checkpoint — do not repeat

The final focused check passed at `500000` requested / `500224` actual context, Q8 K/V and the full 134-tool setup. It restored **32,404 tokens from SSD**, processed only **243 new tokens**, reauthenticated and installed the **201-token** archived completion proposal, and returned the expected `read_text_file` call with strict continuation validation. There was no cold fallback or stream error. Target verification accepted **1 of 8** proposed tokens. This is not speed/default-adoption qualification.

- Cold seed: **384.188 tok/s prefill**, **46.949 tok/s decode**. It made the correct call but added prose; preserve its strict-format failure separately.
- Restart: **4.002 s first model delta**, **49.589 tok/s decode**, **12.982 s request wall**, **438 generated tokens**. The 165.909 tok/s reported for the 243-token suffix is a short warm-suffix measurement, not cold prefill.
- Exact private receipt: `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\native-replay-probe\portable-fixed\run-20261213T180814Z\portable-restore-regression.private.json`.
- Native restore log: the same run's `candidate\process-002\server.stderr.log`; both `auto_ssd restored` and `replay_memo provider: ... restored=1 installed=1` are present.
- Public numeric report, source/module hashes, PNG/SVG: restore repair report (../../benchmarks/rx6800xt/phase6-replay-restore-fix-2026-12-13.md, *removed historical file*).
- Driver: `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\native-replay-probe\portable-fixed\resume-restore.py`. It reused the existing seed snapshot without another cold evaluation. Do not rerun it blindly: `process-002` already exists and is preserved evidence.
- Executable SHA-256: `53cee92946e86389c38e7e8dd3ad8652b3830dfbdabd0f9afb22151ae50b6f33`. The public JSON lists the other loaded-module/source hashes. Candidate files remain isolated; reference and installed files were not replaced.

All helper bytes for this focused check were frozen before execution. The earlier helpers' live-edit provenance gap does not apply to this check. The native probe's seed-format gate still stops on extra prose; do not misclassify that as failed SSD restore. The separate resume driver independently validated the correct seed call, kept the format failure, and required a committed SSD restore and a correct continuation.

Only three official SPEED-Bench rows are retained locally, not the full dataset. The improved `run-qwen4-spec-ab.py` and SSE helper are preserved/current but have only syntax/limited integration evidence, not a full benchmark qualification. Fetch/audit the pinned official data on D: when needed, preserve licensing/provenance, and keep full-dataset claims false until actually run. Do not download more model weights.

## Dependency order after replay

1. The narrow portable-appendix repair, CPU regression and live SSD restart check are complete below. Reuse this evidence. Begin with the remaining ordered Phase 6 method gates; do not repeat the repair test.
2. Close/decide ordered Phase 6 §6.1: zero-model ngram-mod/SSSD first, then MTP/compatible draft; only then exact-quality SPEED-Bench at 262,144 and 500,000, and cache/checkpoint/restart/compaction interaction for candidates that survive. Keep speculative defaults unchanged unless all gates pass.
3. Complete or explicitly disposition remaining §6.2–6.3 methods. Record each as implemented/measured, rejected, or unimplemented; do not equate the full-corpus SAM prototype with SSSD. Preserve the user-approved Q8 K/V, xhigh reasoning, temperature/output and tool setup.
4. Phase 7 begins only after core cache/compaction/speed baselines are verified. Follow its ordered sub-stages: **7A** storage/context hygiene and archive intelligence; **7B** tool suppression, reasoning verification/planning; **7C** indexing/push context/RLM; **7D** native execution/OS/IPC/training; **7E** candidate catalog and benchmarks. Treat the master’s listed subprojects as required scope to audit, not presumed implementation.
5. Phase 8 is gated last: do not start until Phases 1–7 are verified complete and the user explicitly approves. If approved, execute M0 inventory/branch, M1 cherry-pick #29887 only and benchmark, M2 `--fit` planning/persistence, M3 bounded flash/SSD tier—in that order.
6. Phase 9 is the final system gate: all 13 tests against the final released binary, with hash and commit per run, real 262,144 and 500,000 presets (131,072 only for output-reserve rule), required PNG/SVG charts, plus physical interaction, neuro-symbolic, proactive awareness and circuit breaker tests. Phase 9 tests are not replaced by earlier component suites.
7. Phase 10 requires a truthful final report separating component/system tests and recording missing data honestly. Do not publish, tag, push, or start client integration. Stop for owner authorization.

## Next runnable checks (after checking active ownership)

- First inspect the working tree, last run receipt and active processes. Reuse valid completed evidence; do not rerun the model merely because a summarized log is missing. The next agent may make that determination from the preserved artifacts without waiting for this paused agent.
- The CPU tree was released at pause. The existing D: build helper is `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213\build-archive-scan.cmd`. It sets TEMP/TMP to D:. Build only the explicitly requested CPU target(s), then run their exact binary and preserve raw output. Do not edit shared CMake or build during another owner’s run.
- Any replay live probe must use `D:\Codex\work\RDNA2-16GB-Runtime\source\main\tests\rdna2\run-native-replay-probe.py`, current pinned source/binary/helper hashes, existing workspace/available-memory guard, no execution of generated tool calls, and raw evidence under the Phase 6 D: evidence tree. Other master workloads may execute their authorized tools through the proper harness. Routine continuation/testing is already authorized by the owner; coordinate only genuinely active shared owners/processes.

## Current pause point

This thread pauses after the current restore repair and focused check. The next agent should finish Phase 6, then continue Phase 7 and subsequent master work in order. The owner's explicit Phase 8 approval and final publication gates remain in force. No release/default adoption or installed-app/launcher/preset change follows from this handoff alone.
