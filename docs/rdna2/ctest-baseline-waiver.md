# Candidate full-ctest baseline-failure waiver

Status: **candidate waiver requested in review item 6; owner countersignature
required before publication.** Date: 2026-12-24. Scope: the isolated
`RDNA2-Media-Generation` candidate tree built in `build/runtime-prod-hip` and
`build/worker-hip` against the unmodified published `v0.2.5.2` baseline
(`source/docs/rdna2/windows-release/v0.2.5.2-ctest.txt`). This waiver does
**not** authorize a commit, tag, package publication, or installation.

## Waived set

The full production `ctest` run on the final frozen candidate binaries
(`evidence/runtime-prod-ctest-final.log`,
`evidence/runtime-prod-ctest-final.exit`) reports **423 tests, 412 passed,
11 failed, 0 skipped** (`1057.31 s`, exit 8). All 11 failures are present, with the same
test names and failure text, in the published `v0.2.5.2` baseline 420-test
run (which had 14 failures; see below). None exercises the media-generation
path.

| # | Test | Observed failure | Baseline `v0.2.5.2` | Why outside the media path |
|---|---|---|---|---|
| 1 | `test-storage-chain` | `create_directory: The system cannot find the path specified: "D:\Codex\work\RDNA2-16GB-Runtime\work\storage-chain-fixture-..."` (hardcoded prior-workspace absolute path) | #1 | CPU storage fixture path; no media worker/runtime handoff involvement |
| 29 | `test-upstream-merge-keepers-static` | static assertion: `fork security reports must not be directed to the upstream repository` | #29 | repository-static text check |
| 188 | `test_golden_trace_gate` | `FileNotFoundError: ...\source\evidence\rdna2-phase9-final-2026-12-16\phase9_critical.py` | #188 | Python CPU golden-trace fixture file absent from the repository |
| 199 | `test-sinq-optimizer-blockwise` | `ValueError: conflicting installed distribution versions for pip` (`tools/sinq/optimizer/implementation.py`) | #199 | SINQ CPU/Python optimizer test; environment package-version conflict |
| 200 | `test-sinq-optimizer-fisher` | same `conflicting installed distribution versions for pip` | #200 | SINQ CPU/Python optimizer test |
| 210 | `test-sinq-optimizer-optimizer-integrity` | same `conflicting installed distribution versions for pip` | #210 | SINQ CPU/Python optimizer test |
| 211 | `test-sinq-optimizer-score-context` | same `conflicting installed distribution versions for pip` | #211 | SINQ CPU/Python optimizer test |
| 216 | `test-sinq-optimizer-threading` | same `conflicting installed distribution versions for pip` | #216 | SINQ CPU/Python optimizer test |
| 353 | `test-native-tool-replay` | `create_directory: The system cannot find the path specified: "D:\Codex\work\RDNA2-16GB-Runtime\work\native-tool-replay-..."` (hardcoded prior-workspace path) | #350 | CPU replay fixture path |
| 385 | `test-isolated-tool-evolution-host` | HTTP 409 `trusted toolchain/header location unresolved; configure LLAMA_TOOL_* operator paths` | #382 | tool-evolution host test without `LLAMA_TOOL_*` operator environment |
| 386 | `test-mediated-tool-evolution-host` | same unresolved `LLAMA_TOOL_*` operator paths | #383 | tool-evolution host test without `LLAMA_TOOL_*` operator environment |

Baseline reference: `source/docs/rdna2/windows-release/v0.2.5.2-ctest.txt`
(420 tests, 14 failed). Its 14 failures were #1, #11, #29, #188, #199, #200,
#210, #211, #216, #333, #345, #350, #382, #383. In this candidate tree:

- #11 `test-release-workflow-static` now **passes** because
  `packaging/windows/version.json` carries the unpublished candidate identity
  `v0.2.6.1-HIP-Runtime` with a matching leading CHANGELOG entry and release
  notes.
- Baseline #333 `test-memory-archive-storage` and #345
  `test-archive-index-store` now **pass** in the full run (the v0.2.5.2
  release notes record their targeted rerun pass).
- The remaining 11 are identical to baseline failures once test renumbering
  from newly added media tests is accounted for (#350→#353, #382→#385,
  #383→#386).

## Explicitly not waived

- All three media tests: `test-queue-media-handoff`,
  `test-media-gen-handoff`, and `test-early-dispatch-safety` must pass.
- `test-release-workflow-static`, media profile tests, and any newly added
  test must pass.
- Any failure not listed above, any media-path failure, or any change in the
  failure text/count beyond these 11 blocks release qualification and
  requires a fresh review rather than coverage by this waiver.
- The waiver does not mark these tests skipped or expected-fail; the tests
  still run and report their real failures in every ctest log.

## v0.2.6.3 final production `ctest` update (2026-12-25)

The full production `ctest` rerun on the final `v0.2.6.3-HIP-Runtime` binaries
(`evidence/v0263-ctest-prod-final.log`, `evidence/v0263-ctest-prod-final.exit`)
reports **423 tests, 410 passed, 13 failed, 0 skipped** (`987.01 s`, exit `8`):

- All 4 mandatory media/workflow tests **passed**: `#11 test-release-workflow-static`,
  `#229 test-queue-media-handoff`, `#230 test-media-gen-handoff`, and
  `#231 test-early-dispatch-safety`.
- **11 failures** match the exact waived baseline set below
  (`#1, #29, #188, #199, #200, #210, #211, #216, #353, #385, #386`).
- **2 new failures (EXPLICITLY NOT WAIVED — open known issue):**
  - `#388 test-runtime-extended-tools` (`exit -1073741502` / `0xC0000142` `STATUS_DLL_INIT_FAILED`)
  - `#391 test-code-exec` (`receipt.at("exit_code") == 0` failed with same `0xC0000142`)
  - Root cause: `tools/server/server-tools.cpp:449` (changed in `v0.2.6.2` Phase 1
    hardening) spawns `python`/`powershell.exe` with `CREATE_NO_WINDOW` under
    `CreateRestrictedToken(DISABLE_MAX_PRIVILEGE | LUA_TOKEN)` and
    `JOB_OBJECT_UILIMIT_ALL`, failing restricted console initialization. By
    contrast, `server-os-ipc.cpp:521` uses `DETACHED_PROCESS` and
    `#361 test-workspace-os-ipc` passed in `5.56 s` in the same session.
  - Kept unpatched in `v0.2.6.3` to preserve the frozen qualified binary
    hashes (`9f7c1bae…` / `3c7c4a70…`); fix in a follow-up rebuild by switching
    `CREATE_NO_WINDOW` to `DETACHED_PROCESS` (and re-qualifying).

## Limitations

- The hardcoded-path and `LLAMA_TOOL_*` failures are environment/source-tree
  issues in this isolated workspace, not evidence that the underlying
  storage/replay/tool-evolution features work. They are not qualified by this
  candidate.
- The SINQ optimizer failures are a Python distribution-metadata conflict in
  the qualification environment; no SINQ optimizer behavior is qualified here.
- Windows-native VHDX disk-full park coverage and the packaging-commit gate
  remain separate limitations documented in `media-generation-progress.md`.


## v0.2.6.4 state (2026-12-25)

Full production ctest was **not rerun on `v0.2.6.4`**. On final `v0.2.6.4`
binaries the targeted security/isolation/run_job suite passed **18/18**
(`evidence/v0264-targeted-security-ctest.log`, `37.52 s`), including
`#388 test-runtime-extended-tools` and `#391 test-code-exec`, which failed on
`v0.2.6.3` due to the restricted-token console-init regression and are now
fixed. The parent `v0.2.6.3` full run remains historical at 410/423 (11 waived
baseline + those two open issues); no full-run pass is claimed for `v0.2.6.4`.
