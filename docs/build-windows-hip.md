# Windows HIP build provenance

## v0.2.4: Windows HIP runtime

The portable v0.2.4 release targets gfx1030 with TheRock ROCm 10.2 and
Clang 24. Its LLVM OpenMP 22 runtime is a separate dependency from the HIP
compiler. Keep the matching runtime DLL and its license notices with the
portable package. The v0.2.3 configure receipt below records OpenMP as
unavailable in that earlier build and does not describe the effective
OpenMP dependency of v0.2.4.

The December 22 full rebuild passed the sequential C++ suite (416/416).
The December 23 final relink was a separate build step. See the
[v0.2.4 release notes](releases/v0.2.4-windows-hip.md) for verification scope.
The [published artifact receipt](rdna2/windows-release/v0.2.4-published-artifacts.json) records the shipped native hashes. The [source recovery receipt](rdna2/windows-release/v0.2.4-source-recovery.json) records restored inputs and explicitly identified wiring repairs. The historical configure fields below do not establish a byte-identical rebuild. See the [publication review](publication-review-2026-12-23.md) for validation scope.

## Historical v0.2.3: Qwen4 support and RDNA 2 decode optimizations

The final native build pins llama.cpp upstream to [`d521ac526c4ab4e6669b1ef66a8903282e026e21`](https://github.com/ggml-org/llama.cpp/commit/d521ac526c4ab4e6669b1ef66a8903282e026e21), with the fork's cache/archive/compaction code and all 14 Navi 21 patches integrated. Its clean source is `e616aae316cea8143792d0d2f131776cfea2697c`; it identifies itself as llama.cpp `1.1.1`, build `14426`. The final N=5 measured a 2,860.500 MB/s median restore against its own 3,200.421 MB/s raw median (89.379%); all five restores returned READY from SSD. The owner authorized release at approximately 90% based on the prior 90.403% cohort. The final exact result is below the technical 90% and original strict all-size 95% thresholds, neither of which is recorded as passed; small-file overhead remains unqualified. The completed 38-model workload baseline retains its earlier source/binary identity in its report. The packaging commit is recorded separately in the release manifest.

The Windows toolchain is TheRock ROCm **10.2.0** (`10.2.0rc2` package), Clang **24**, targeting **gfx1030**. TheRock source pin is `9a27442c51d1857d642a0990bdd5de19a55226aa`; LLVM pin is `bdc35841c97ff51400273b91d7bc05c96e19c2d9`. The package carries matching ROCm dependencies and gfx1030 kernel assets, rather than the prior release's ROCm 7.2 libraries. HIP graphs are compiled and were observed in the measured runs. The stale package-only `GGML_CUDA_DISABLE_GRAPHS=1` override is removed. [Exact configure fields, effective features and artifact hashes](rdna2/windows-release/v0.2.3-build-provenance.json) distinguish requested options from compiled features, including unavailable OpenMP/OpenSSL support.

Q8 K/V, DIO loading, batch 512, micro-batch 64, eight threads, temperature 0.4 and maximum output 32,768 remain fixed during qualification. Qwen4 uses its accepted 500,000-context fallback and explicit lazy loading for the external PLE table; the previously attempted 750K profile did not meet the test's free-RAM reserve and was removed (the catalog has no 750K preset). Qualification uses an owned-process guard with a **14 GB decimal resident-RAM ceiling**, **2 GiB Windows Available reserve** and **192 MiB commit headroom** for I/O. These test limits do not assert that the future Phase 3 system-wide guard has been implemented.

The recorded current operator and runtime checks are distinct from historical build receipts below. No new Vulkan testing or generic upstream merge is part of this release. No new ROCm 7.x tests are run: comparisons use the published data, with missing and nonmatching measurements explicitly identified. Integrating the 14 patches is not, by itself, a measurement attributing a percentage speedup to them.

The older sections retain their version-specific quotas, memory limits and artifact identities as historical records.

## Per-model SSD allowance — v0.1.9

Snapshot policy may set optional `max_model_bytes` and `max_file_bytes` caps and a `reserve_disk_bytes` free-space floor. Omitted or zero values add no policy cap/reserve; physical disk availability, RAM/workspace admission and storage-format limits still apply. There is no universal 80 GB cache limit. Model identity and actual token-prefix checks still isolate restore compatibility.

Policy caps and reserves are ceilings/floors, not physical reservations. A save can be refused when the configured policy or actual disk/RAM/workspace admission does not allow it. Existing cache data is not cleaned up or moved as part of policy configuration.

Streaming uses transfers of at most **8 MiB** and budgets up to **192 MiB** for bounded snapshot I/O workspace. A policy byte cap does not require a same-sized RAM buffer or add model context. The current protected launcher allows up to **14 GB decimal** (14,000,000,000 bytes) for runtime-owned processes and preserves a **2,048 MiB** free-RAM floor; the former 10 GB ceiling and 2,304 MiB new-load stop are superseded. These are shared limits, not pre-reserved memory. Eight CPU threads and the model presets are unchanged. No maximum-size snapshot stress test is claimed.

The older 32 GiB (34.36 GB) directory budget and 12 GB file ceiling below are historical. The v0.1.8 installed per-model implementation passed all six rolling-cache sequences and all 30 recorded responses. The separate complex-workflow results and limitations are documented in the historical reports; cache success does not establish general agent accuracy.

## v0.1.9 Windows runtime artifact identity

The v0.1.9 release uses the six Q8_0 presets documented in the [Q8 qualification report](../benchmarks/rx6800xt/q8-qualification.md). Its seven current server/core artifacts were SHA-256 matched to the active launcher runtime; the HIP provider and supporting dependency payload remain from v0.1.8. The exact artifact hashes and scope are recorded in the [v0.1.9 runtime manifest](rdna2/windows-release/v0.1.9-runtime-manifest.json). Packaging did not perform a clean full rebuild or GPU rerun, so this is artifact identity evidence, not a reproducible-build claim.



## 2026-12-04 Q4 pair and rolling snapshot source

The complete historical build records and configure matrix below are preserved. For the current Q4 candidate, append **q4_0-q4_0** to the original explicit Flash Attention matrix:

```text
GGML_CUDA_FA_QUANTS=f16-f16,q4_0-q3_0,q4_0-q3_1,q4_0-q2_0s,q3_1-q2_1,q3_1-q2_0s,q4_0-q4_0
```

Recompile the affected attention translation unit and newly enabled vector-pair object, then relink the compatible HIP backend. The qualified bounded prefill adapter now accepts q4_0 values with the same 1,024-row chunks and unchanged one/two-query decode selection. This change does not enable unsafe math, alter WMMA eligibility, reduce context or change model weights. [New model results and scope](q4-and-rolling-cache.md).

Rolling-history support rebuilds server context against the updated `server-auto-ssd.h`. A clean unified reproducible build is not claimed by these targeted records. Runtime identity, state integrity and actual causal token-prefix matching remain required.

The standalone Windows fixtures `tests/rdna2/test-q4-window-gpu.cpp` and `tests/rdna2/test-rolling-cache.cpp` cover independent FP64 attention comparison and small policy/atomic-publication checks. Build them against this checkout's compatible ggml/HIP and vendor hash libraries. The rolling fixture requires one explicit writable scratch-directory argument on any Windows drive, not a model or private request. The GPU fixture loads no model and checks free-RAM/GPU-memory admission. Neither fixture measures long-context model quality.


The final server additionally uses exact Windows CNG SHA-256 with portable fallback, skips redundant prior-generation hashing when the retention decision cannot use it, and captures formatter-marked stable input boundaries. The checked standalone sources `tests/rdna2/test-cng-sha.cpp` and `tests/rdna2/test-rolling-common-json.cpp` accompany the policy and GPU fixtures. The public synthetic actual-wrapper fixture was compiled and passed 23 checks without private requests or model calls.

## v0.1.7 warm-slot restore selection

Only the server implementation was rebuilt for the warm-slot SSD selection fix; the core, HIP and common modules are unchanged. The isolated build recompiled `server-context.cpp` and `server-models.cpp` and relinked the existing server libraries. Twenty-seven small CPU eligibility/preference checks passed. The actual GLM Msty UI sequence then confirmed setup restore, title-request retention and a follow-up restore of 36,619 tokens despite a two-token live common prefix. [UI observations and timing scope](ui-lifecycle-validation.md). This does not extend the historical six-model benchmark qualification or establish a full-size snapshot result.

## Historical v0.1.4 bounded streaming SSD state

The core file-state reader/writer now uses at most 8 MiB transfer chunks instead of retaining the serialized snapshot payload in RAM. The reader retains bounded operation/token metadata and stages required additional payload on disk; preparation validates state structure before commit. Server admission accounts for bounded workspace and operating reserve instead of requiring free RAM equal to the file length. That version retained its 12 GB per-file ceiling, atomic publication, payload hashing and causal-prefix checks. The current v0.1.8 quotas are described above.

This change requires rebuilding core state-I/O translation units plus the server context/models translation units. The isolated build retains the qualified HIP/common modules and other existing objects. Build output and receipts identify the current DLLs; a clean unified reproducible build is not claimed. The launcher uses eight threads, the then-existing 6144 MiB owned-RAM limit (6 GiB; 6.44 GB) and a 2 GiB free-system-RAM target [superseded: the launcher now allows 14 GB decimal with a 2,048 MiB free-RAM floor]. **New core/server module identities require a one-time cache rebuild.** No full 12 GB snapshot stress test, model rerun or new performance benchmark was claimed for v0.1.4; current v0.1.8 response measurements are reported separately. See [long-prompt and fallback behavior](ssd-streaming.md).

## Historical v0.1.3 SSD snapshot ceiling

Version 0.1.3 raised the per-file serialized KV snapshot ceiling from the measured build's 0.81 GB to **12 GB** (12,000,000,000 bytes). The server implementation was rebuilt in an isolated source overlay by recompiling `server-context.cpp` and `server-models.cpp` and relinking against the existing qualified objects/libraries. HIP, common and core DLLs remained unchanged. One build job, eight logical processors, BelowNormal priority and a 2.68 GB available-RAM floor were used. Fifteen CPU-only cap and RAM-admission boundary checks passed; no app or model was launched. [Build receipt](rdna2/windows-release/cache-cap-build.json).

That version retained the whole-payload RAM admission requirement. A 12 GB disk ceiling did not mean a 12 GB snapshot could be restored within the launcher's 6.44 GB RAM limit: unsafe saves/restores were refused. The limit was serialized KV state, not a source-file upload allowance or an increase in context. Runtime identities changed with the DLL, requiring normal cache rebuilding; identity checks were not bypassed. That release had no new inference or full-size snapshot benchmark.

## v0.1.2 portable cache paths

The Windows release now includes a server implementation rebuilt to remove fixed-drive admission checks in `server-auto-ssd.h` and `server-auto-ssd-readiness.h`, plus the arbitrary 90-character cache-directory guard. `server-context.cpp` and `server-models.cpp` were recompiled through the recorded toolchain in an isolated source overlay, then linked with the existing qualified libraries/objects. HIP, common and core DLLs were retained. The build used one job, eight logical processors, BelowNormal priority and an available-RAM reserve. No model runs or runtime checks were performed, following the user's instruction. [Build receipt](rdna2/windows-release/portable-paths-build.json).

The sections below describe the earlier measured base and are retained as historical provenance. Its server DLL hash is not the current v0.1.2 server hash. Cache algorithms, state formats and resource/integrity limits are unchanged; the new path admission and portable launcher wiring are not a new six-model qualification.

The measured runtime was BeeLlama0.5.1, pinned to base commit prefix `6e10ebe3a`, with the native patches in this repository. The GPU is an RX6800XT, architecture **gfx1030**. The installed TheRock toolchain identified itself as AMD clang24.0.0git, LLVM source commit `bdc35841c97ff51400273b91d7bc05c96e19c2d9`, targeting `x86_64-pc-windows-msvc`.

The earlier measured package combined a separately built HIP backend, common/core changes and a separately built CPU server DLL. A new clean unified build from this public checkout has not been run. `build-provenance.json` retains those earlier artifact hashes; the v0.1.9 payload hashes are listed in the [v0.1.9 runtime manifest](rdna2/windows-release/v0.1.9-runtime-manifest.json). Neither record is a promise of bit-identical rebuilds.

## Prerequisites and directories

Use Visual Studio2022BuildTools with the x64 developer environment and WindowsSDK, CMake, Ninja, and a compatible Windows TheRock SDK. The observed SDK provided `lib/llvm/bin/clang.exe`, `lib/llvm/bin/clang++.exe`, `bin/hipcc.exe`, HIP/hipBLAS CMake packages, and `lib/llvm/amdgcn/bitcode`. Do not substitute CUDA or assume every stock AMD package has this layout.

Set these environment variables to your own directories. None is an inherited machine path:

```powershell
$source = (Get-Location).Path
$work = $env:RUNTIME_BUILD_ROOT
$rock = $env:THEROCK_ROOT
$vs = $env:VS_BUILD_TOOLS_ROOT
if (!$work -or !$rock -or !$vs) { throw 'Set RUNTIME_BUILD_ROOT, THEROCK_ROOT and VS_BUILD_TOOLS_ROOT first.' }
New-Item -ItemType Directory -Force -Path "$work/tmp" | Out-Null
$env:TEMP = "$work/tmp"
$env:TMP = $env:TEMP
$env:CCACHE_DIR = "$work/ccache"
$env:ROCM_PATH = $rock
$env:HIP_PATH = $rock
$env:HIP_PLATFORM = 'amd'
$env:HIP_CLANG_PATH = "$rock/lib/llvm/bin"
$env:CMAKE_BUILD_PARALLEL_LEVEL = '1'
$env:CL = '/MP1'
$self = [Diagnostics.Process]::GetCurrentProcess()
$self.ProcessorAffinity = [IntPtr]255
$self.PriorityClass = 'BelowNormal'
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$cmake = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"
$env:PATH = "$rock/bin;$rock/lib/llvm/bin;$env:PATH"
```

Affinity255 uses eight logical processors on the measured16-logical-processor host; choose an appropriate mask for another machine. Native model threads and build job count are separate controls. The recorded full backend build used two jobs; later targeted compiles and server links used one. Use a resource monitor and leave adequate free system RAM; these commands do not implement the original application's process-tree guard.

## HIP backend: recorded configure flags

The following argument values are transcribed from the successful configure script and effective CMake cache. Only source, SDK and output directories have been parameterized:

```powershell
& $cmake -S $source -B "$work/hip" -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_C_COMPILER=$rock/lib/llvm/bin/clang.exe" `
  "-DCMAKE_CXX_COMPILER=$rock/lib/llvm/bin/clang++.exe" `
  "-DCMAKE_PREFIX_PATH=$rock" `
  "-DCMAKE_CXX_FLAGS=--rocm-path=$rock --rocm-device-lib-path=$rock/lib/llvm/amdgcn/bitcode" `
  -DGPU_TARGETS=gfx1030 -DAMDGPU_TARGETS=gfx1030 `
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON `
  -DGGML_CPU=OFF -DGGML_HIP=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENMP=OFF `
  '-DGGML_CUDA_FA_QUANTS=f16-f16,q4_0-q3_0,q4_0-q3_1,q4_0-q2_0s,q3_1-q2_1,q3_1-q2_0s' `
  -DGGML_CUDA_KVARN=ON `
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
& $cmake --build "$work/hip" --target ggml-hip --parallel 1
```

The effective cache also recorded `GGML_HIP_NO_VMM=ON`, `GGML_CUDA_FA=ON` and `HIP_PLATFORM=amd`. Those came from the configured source/defaults and environment; they are not evidence that unrelated release versions use identical defaults. The HIP backend intentionally shares CUDA-named quantization and attention switches in this source tree.

The final standard-cache change recompiled only `ggml-cuda/fattn.cu`, then linked the existing199-object backend. The older KVarN window implementation had previously required the full HIP backend build. The final opt-in standard route covers q4_0 K with q3_0 or q3_1 V, D256/GQA4 and3â€“16 query rows on the reviewed RDNA2 path. Query rows1â€“2 retain the original direct quantized decode path. Its scratch chunk is1024, not the earlier unqualified4096 experiment.

## Common and server: recorded separate build

The successful common/server configure used a small CMake wrapper which called `add_subdirectory(<runtime-source> bee)` and registered CPU parser test programs. The flags were:

```text
CMAKE_BUILD_TYPE=Release
CMAKE_C_COMPILER=<THEROCK_ROOT>/lib/llvm/bin/clang.exe
CMAKE_CXX_COMPILER=<THEROCK_ROOT>/lib/llvm/bin/clang++.exe
BUILD_SHARED_LIBS=ON
GGML_BACKEND_DL=ON
GGML_CPU=OFF
GGML_HIP=OFF
GGML_CUDA=OFF
GGML_VULKAN=OFF
GGML_OPENMP=OFF
GGML_NATIVE=OFF
LLAMA_BUILD_COMMON=ON
LLAMA_BUILD_TESTS=OFF
LLAMA_BUILD_TOOLS=ON
LLAMA_BUILD_SERVER=ON
LLAMA_BUILD_APP=OFF
LLAMA_BUILD_EXAMPLES=OFF
LLAMA_BUILD_UI=OFF
LLAMA_USE_PREBUILT_UI=OFF
LLAMA_CURL=OFF
LLAMA_CONNECT=OFF
```

The final server changes compiled `server-models.cpp` from its recorded compile command and `server-context.cpp` through the `server-context.lib` target. The final DLL was linked against these existing objects/libraries:

```text
server.cpp.obj, server-connect.cpp.obj, server-http.cpp.obj,
server-models.cpp.obj, server-models-sched.cpp.obj,
server-context.lib, llama-ui.lib, cpp-httplib.lib,
llama-common.lib, llama-common-base.lib, mtmd.lib,
llama.lib, ggml.lib, ggml-base.lib, vendor-hash.lib
```

The clang link used `-shared -fuse-ld=lld-link`, the generated `exports.def`, Release optimization, the dynamic MSVC runtime, and the configured Windows system libraries. No HIP translation units were rebuilt for the final six-model admission change. The native common/core/HIP DLLs were retained and static import/export compatibility was checked before packaging.

This is provenance for the measured mixed package, not an unverified one-command public server build. The historical wrapper also referenced private test inputs; it is deliberately not copied wholesale. The public native tests are under `tests/rdna2/`. Register/build them against the corresponding fork libraries and supply external model templates where required. The KVarN fixture needs the separately exported timing patch to `tests/test-kvarn.cpp`. Synthetic bias/policy fixtures are not model-inference qualifications. See the native test manifest for what was adapted and what has not been rerun publicly.

## Runtime closure and qualification

Keep compatible TheRock HIP, hipBLAS/rocBLAS and runtime dependencies beside the built package or on its process-local search path. Do not mix unrelated core/common/backend DLLs solely because filenames match. A fresh build must generate new automatic-SSD runtime identities from its actual module files; measured local hashes cannot be copied into a new policy.

The recorded backend qualification included360 bounded GPU comparison cases and460 CPU assertions. The final count-only server change passed178 admission,289 readiness,113 synthetic-seven-policy and109 real-six-policy CPU assertions. These are historical test results for the measured implementation; exporting source is not a new GPU or clean-build pass.
