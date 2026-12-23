# BeeLlama.cpp release process

This is BeeLlama's release automation, not upstream llama.cpp's release process.
The workflows in `.github/workflows` separate the source being released from the
CI definition that builds it:

- A push to a `v*` branch triggers `release-preview-dispatch.yml`, which sends a
  `workflow_dispatch` to `release.yml` on `main` with the exact source ref and
  SHA, using `preview-${source_ref}` as the preview tag.
- A push of a `v*` tag triggers `release-dispatch.yml`, which dispatches the
  stable release to the same main-owned workflow.
- `release.yml` builds, packages, and publishes that exact source commit. Source
  checkouts use the resolved source SHA; workflow-owned helpers are checked out
  separately at `github.workflow_sha` under `.ci-workflow`. Historical source
  therefore still uses the main-owned CI definition rather than its old helpers.

The workflow validates the requested version against the source's
`CMakeLists.txt`. A preview branch must still point to the requested SHA. For a
stable release, the source ref must match the tag, the tag must resolve to the
requested SHA and be reachable from `origin/main`, and the matching release
branch must be an ancestor of that tag. Publication rechecks the source identity;
packages and container metadata use the same resolved SHA.

## Windows launcher/runtime identity

Every Windows release must package `Start-RDNA2.cmd`, `Start-RDNA2.ps1`, the
launcher helpers, `package-manifest.json`, `build-provenance.json`, and the
matching `bin` directory together. The launcher resolves `bin/llama-server.exe`
relative to its own package directory; it must not use a versioned absolute
runtime path. Before opening the preset workflow, it verifies that the package
release ID and source commit agree and that every packaged EXE/DLL under `bin`
matches the package manifest. A missing or mismatched release binary stops
startup with an error instead of silently loading an older build. Release
archives are complete versioned bundles; do not overlay a new launcher onto an
older `bin` directory.

## Portable Windows archive contents

The user-facing Windows ZIP is a curated runtime bundle, not a copy of the
source checkout or benchmark workspace. Keep only the runtime `bin` DLLs/EXE,
HIP `.kpack` data, `config/runtime-env.json`, `presets/models.json`, the static
`webui`, the portable launcher and its helpers, the one-click `Setup-Msty.cmd`
and required `scripts/msty` patcher files, required license notices, the short
first-run README, and the package/provenance manifests. Do not put source
documentation, benchmark reports/images, historical packages, test fixtures,
or build-audit scratch files in the user ZIP. Those remain in the GitHub source
repository and linked release notes. Create the Windows ZIP with
`packaging/windows/Create-PortableRelease.ps1`; it rejects a mismatched tested
baseline, copies the current native and matching SDK dependency closure, regenerates
the package manifest, and emits an external SHA-256 file.

The fork's versioned Windows HIP bundle is published by
`.github/workflows/portable-windows-release.yml`. That manual workflow validates the staged
versioned archive, exact source commit, every manifest hash and a measured-pass or
documented owner-accepted qualification receipt before publishing the curated ZIP and SHA-256. The historical qualification measured 89.379% of matched raw; the owner-accepted receipt keeps `strict_storage_gate_passed=false`. It never
reuses the old v0.2.1 binaries or rebuilds a different native runtime. `release-dispatch.yml` excludes `*-HIP-Runtime` tags so these
fork packages do not enter the upstream multi-platform llama.cpp build matrix.

## Windows CPU variant policy (portable runtime dispatch only)

**Owner decision (2026-12-16): the AVX-512 native artifact is NOT part of the
release.** The portable runtime-dispatch bundle is the only shipped CPU form
and already contains the Zen 4 (AVX-512) kernels: on this Zen 4 host the shipped
dispatcher loads `ggml-cpu-zen4.dll` by default (verified; hiding the AVX-512
variants loads `ggml-cpu-haswell.dll`). The standalone `-march=native` artifact
is therefore **redundant**, and it is excluded for packaging simplicity - it is
not "deferred with a lost gain". The corrected pinned comparison (9B Q8_0,
ngl 0, 5 repetitions, `-t 8 -C 0x5555 --cpu-strict 1`) is decode parity
(6.54 +/- 0.02 vs 6.55 +/- 0.05 tok/s) with prefill +26.6% for AVX-512
(61.88 +/- 3.66 vs 48.86 +/- 0.34 tok/s at pp512); the earlier 4.85 +/- 2.54
decode figure was noise-dominated and is superseded. The native
`-march=native` build stays a local development artifact (`bin/native-avx512/`
was the old staging name) and is not staged by
`packaging/windows/create_portable_release.py`.

- **Portable default (`bin/`):** built with `GGML_NATIVE=OFF`,
  `GGML_CPU_ALL_VARIANTS=ON` and `GGML_BACKEND_DL=ON` (build directory
  `build/release-portable`). It is a `ggml-cpu.dll` dispatcher plus one
  `ggml-cpu-<variant>.dll` per x86 ISA level (`x64`, `sse42`, `sandybridge`,
  `ivybridge`, `piledriver`, `haswell`, `skylakex`, `cannonlake`,
  `cascadelake`, `icelake`, `cooperlake`, `zen4`, `alderlake`,
  `sapphirerapids`). At load time it picks the highest variant the host CPU
  supports, so the same archive runs on an SSE2-only machine and uses AVX-512
  VNNI on Zen 4/5. Verified on the RX 6800 XT host: the default run loads
  `ggml-cpu-zen4.dll`; hiding the AVX-512 variants loads `ggml-cpu-haswell.dll`;
  hiding everything but `x64` loads the baseline, all without a crash. On the
  15M test model pp512 was 31338 tok/s (zen4), 23763 (haswell) and 3444 (x64).
- **Native AVX-512 artifact (development only, NOT shipped):** the
  `-march=native` build for CPUs with AVX-512 VNNI/BF16 (Zen 4/5, Ice Lake and
  newer). It was staged as `bin/native-avx512/` with a clearly named executable
  (`llama-server-avx512.exe`) and its own DLL set. Per the owner decision above
  it is excluded from the release as redundant (the portable dispatcher loads
  the same Zen 4 kernels); do not add it back without a new owner decision.
  If used locally it must not run on a CPU without AVX-512 VNNI: it is compiled
  with the build host's ISA (`-march=native` on Zen 4).
- The native build stays local-only in the development tree.
  `packaging/windows/create_portable_release.py` packages the single `bin/`
  tree from the tested build; there is no second artifact to wire and no
  `RDNA2_CPU_VARIANT` launcher selection in the release (recorded in the
  progress ledger).

## Version

The BeeLlama version is set by `LLAMA_VERSION_MAJOR`, `LLAMA_VERSION_MINOR`, and
`LLAMA_VERSION_PATCH` at the top of `CMakeLists.txt`. Read those fields at the
intended source commit rather than assuming the current `main` version applies
to an older release.

Builds configured with `LLAMA_BUILD_IS_DEV=ON` report a `-dev` suffix. The
release workflow passes `-DLLAMA_BUILD_IS_DEV=OFF` for previews and
stable packages, and rejects a requested `vX.Y.Z` that does not match the source
version fields. Here and below, `vX.Y.Z` denotes the intended release version.

## Release preparation

1. Create the `vX.Y.Z` branch from the intended `main` commit.
2. Update the version in `CMakeLists.txt` and add the matching section to `CHANGELOG.md`.
3. Complete the release build, test, runtime, and benchmark gates on that branch.
4. Push the branch to produce the rolling `preview-vX.Y.Z` build.
5. Merge the validated branch into `main`, then create and push the matching `vX.Y.Z` tag to dispatch the stable release.

Do not publish from a moved branch, an unmerged tag, or a locally inferred source
SHA. The workflow validation is part of the release contract.

## Compilation checkpoints and cache ownership

The compilation matrix has 14 lanes across 11 job definitions. Checkpointing does
not change their toolkits, matrix entries, compiler flags, or packaging steps.
Each lane configures once, then uses the workflow-owned
`.github/actions/build-with-ccache` composite for up to three 110-minute active
compilation slices (1h50 each, up to 5h30 total). Setup and cache upload time do
not count toward a slice.

At a slice deadline, the helper stops the compiler process tree before saving
ccache. After either of the first two deadlines, it resumes the existing build
directory without reconfiguring. After the third deadline, it saves the cache,
emits an explicit incomplete-build marker, and fails the job. A translation unit
interrupted at a deadline may need to compile again.

If compilation succeeds sooner, the composite makes the final cache save and
continues to the existing smoke tests, packaging, and artifact upload. A real
compilation error fails without an additional cache save; any checkpoints saved
earlier remain available. Lane archive creation and artifact upload remain
inside the compile jobs, before the retry gate.

Each lane keeps a `3G` ccache. Checkpoint and successful final saves use the
unchanged `save-rolling-ccache` action: evict files older than `1d`, delete the
previous exact key, and save the refreshed cache under that same key on
`refs/heads/main`. Keys use the release branch channel and platform lane, for
example `release-vX.Y.Z-macos-arm64`; previews and stable releases for that
channel share the cache.

Restore first uses the channel's own key, with a parent-channel fallback. The
parent resolver chooses the highest lower semantic-version branch whose tip is
an ancestor of the requested source SHA. Metadata setup prunes `release-`
caches outside `refs/heads/main` or without a live version-branch channel.

GitHub-hosted jobs still have a six-hour platform cap, including setup, cache
uploads, packaging, and artifact uploads. Checkpointing cannot remove that cap,
so fewer than three checkpoints may fit. Runner loss also loses unsaved work:
a dead runner cannot upload its cache. A fresh run restores saved compiler
outputs, not the previous runner's build directory.

## Retry gate and publication

The dedicated `retry-builds` job depends on publication metadata and every
compilation job, and runs with `if: always()` at their terminal boundary. It is
not an external `workflow_run` controller. Aggregate `package-assets`,
`docker-build`, and publication jobs are held behind its decision. The gate
outputs `proceed=true` only when all required jobs succeeded and the run is
neither cancelled nor superseded.

An incomplete build can trigger a fresh workflow run when the gate finds:

- the explicit marker after three compilation checkpoints;
- the known observed hosted-runner lost-communication annotation; or
- a hard hosted-job timeout.

Unknown failures and ordinary build failures alone do not trigger retries. If
one lane has a real compilation error while another has an incomplete-build
signal, the mixed result does trigger a retry. It does not allow the failed run
to publish.

A fresh run rebuilds all lanes with the original source SHA and inputs, the same
matrix and flags, and the usual main-owned workflow definition. Internal
`retry_attempt` values are `0`, `1`, and `2`: at most two automatic retries, or
three runs total. `retry_root` carries the root run ID, and run titles end with
`[chain <root> attempt <n>]` so the controller can identify successors and
suppress duplicate dispatches. Manually rerunning the original after a successor
exists must not create another successor.

Newer preview commits cancel and replace older runs as before. The controller
checks both the current branch SHA and newer preview runs; cancelled or
superseded runs must not resurrect an older preview. Reaching the retry limit
leaves the build failed and publication blocked rather than extending the chain.

## Troubleshooting and verification

When publication is blocked, inspect the compilation jobs and `retry-builds`
first. Distinguish an ordinary compiler error from an incomplete-build marker,
a lost-communication annotation, or a hosted-job timeout. Check the title's
chain and attempt before manually rerunning a job, and confirm that the branch
still points to the requested source SHA. For cache misses, inspect the lane's
channel key, selected parent channel, restore log, and last successful save;
runner loss cannot preserve work after that save.

Run these targeted local checks when changing the checkpoint or retry machinery:

```sh
python tests/test-cache-build-deadline.py
python tests/test-release-workflow-static.py
node --test tests/test-release-retry.cjs
python tests/test-release-cache-parent.py
```

These commands are verification steps, not a statement that the checks have
passed. Local tests also do not demonstrate a hosted runner interruption or a
complete release publication; those require observing the corresponding Actions
run.

## v0.2.3 owner-tested Windows package (historical)

The v0.2.3 recipe accepts the tested build directory, matching TheRock 10.2 SDK, verified notice-text package, eleven-artifact final native build receipt, a fresh D: output directory and the exact packaging commit. It never builds or starts a model. It checks the baseline hashes, follows native PE imports, adds explicitly dynamic COMGR/HIPRTC libraries, and copies matching gfx1030 rocBLAS/kernel-pack data with their relative layout. Older package DLLs are never copied. The notice package supplies verified license texts only.

Example (PowerShell; paths are deliberately explicit):

```powershell
./packaging/windows/Create-PortableRelease.ps1 -BuildDirectory D:/Codex/work/RDNA2-16GB-Runtime/build/live-rocm102 -SdkDirectory D:/Codex/work/RDNA2-16GB-Runtime/toolchain/rocm-10.2.0-gfx103x -NoticePackage D:/Codex/RDNA2-16GB-Windows-HIP-gfx1030-v0.2.2 -BaselineManifest D:/Codex/work/RDNA2-16GB-Runtime/evidence/phase1-20261210/phase2-verification/final-native-build-receipt.json -OutputDirectory D:/Codex/work/release-v0.2.3-fresh -SourceCommit <full-packaging-commit>
```

Python 3.10+ is required on the packaging machine. No model/projector/PLE weights are included. Without a GateReceipt, build-provenance explicitly marks the package pending; this allows construction while qualification runs, but is not release approval. A final JSON GateReceipt identifies the actual native build source. Use status=passed only for a measured strict pass. Explicit owner acceptance uses status=owner_accepted with authorization, date, scope, limitations, and strict_storage_gate_passed=false; it must not relabel a deferred throughput target as passed. Regenerate to a fresh directory with -GateReceipt after the final packaging commit and gates. The publication workflow is manual-only: it takes a staged prepared asset, verifies its checksum, all manifest hashes, source commit and measured-pass or explicit owner-acceptance gate; it cannot silently reuse v0.2.1 binaries or trigger the old upstream build matrix. Root owns commit, staging and publication.

The package-only runtime environment removes the stale GGML_CUDA_DISABLE_GRAPHS=1 override to match current tested graph reuse. The exact removed value is recorded in provenance; no installed launcher configuration or saved preset is edited. A qualified package also requires clean, committed packaging inputs; pending preparation records packaging_source_dirty explicitly.
