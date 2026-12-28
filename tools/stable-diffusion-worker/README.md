# HIP media worker

The worker is a standalone process with its own ggml ABI. Build it separately from
the language runtime. Its standard input and output carry protocol v1 NDJSON.
Diagnostics go to standard error. The contract is in
`docs/design/media-generation-worker.md`.

## Dependencies

Use stable-diffusion.cpp commit `d38b39e93e556918208dbebd7c749d957ade1ed8`
and its pinned ggml submodule `26f3353cd91d165d3668419079b8e79e33454747`.
Apply `stable-diffusion-conditioning.patch` and then
`stable-diffusion-features.patch`, followed by `stable-diffusion-loader.patch`, to the pinned upstream checkout using
`git apply --check` followed by `git apply` before configuring. The
conditioning patch adds a guarded text-encoder cache hook supplied by this
worker. The features patch adds deterministic Euler sampling
checkpoint/resume options, frozen first-frame `init_latent` injection for the
separate VAE-latent cache, and the C-API option plumbing for both.
The loader patch uses Windows `ReadFile` calls of up to 8 MiB for non-mapped
tensor payloads. It avoids the MSVC `basic_filebuf` path that divides large
reads into 4,095-byte `fread` calls. Each loading thread retains its own file
handle. Mapped and ZIP loading paths and the non-Windows stream path retain
their existing behavior. No model format or numerical operations change.
An isolated LTX-2.3 comparison measured 9.8% lower median total time and 16.5%
lower median generation time with byte-identical output. Two runs per arm and
variable system/cache conditions limit the timing conclusion. The
[benchmark report](../../benchmarks/rx6800xt/media-loader-2026-12-25.md)
contains the settings, exact worker hashes and process I/O measurements.
Later runs also found output-hash variation in the unchanged published worker.
The [follow-up diagnostics](../../benchmarks/rx6800xt/media-loader-followup-2026-12-25.md)
record that unresolved reproducibility limit. Hash-startup experiments were
removed from active source, and no broader performance qualification is claimed.

The Windows build uses AMD TheRock 10.2.0 gfx103X, clang 24, VS 2022
Build Tools and Ninja. Configure with the SDK extracted to an isolated D: path.
Set ROCM_PATH and HIP_PATH to that SDK. The C and C++ compilers must both
be from the same Clang distribution on Windows.

For an example configuration in a VS 2022 developer command prompt, set
`SDK`, `SD` and `BUILD` to the isolated SDK, dependency and build paths.

```bat
cmake -S tools/stable-diffusion-worker -B "%BUILD%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="%SDK%/lib/llvm/bin/amdclang.exe" ^
  -DCMAKE_CXX_COMPILER="%SDK%/lib/llvm/bin/amdclang++.exe" ^
  -DCMAKE_CXX_FLAGS="--rocm-path=%SDK% --rocm-device-lib-path=%SDK%/lib/llvm/amdgcn/bitcode --offload-arch=gfx1030" ^
  -DCMAKE_PREFIX_PATH="%SDK%" -DSD_SOURCE_DIR="%SD%" -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "%BUILD%" --target rdna2-media-worker --parallel 8
```

Ensure the SDK bin and lib/llvm/bin directories are on PATH for compilation
and execution. Set TEMP and TMP to the isolated D: scratch directory.

Timing-only test hooks: `BEELLAMA_MEDIA_TEST_HOLD_WRITE_MS=<n>` holds the
written temp file for deterministic mid-write kill tests, and
`BEELLAMA_MEDIA_TEST_HOLD_CACHE_TMP_MS=<n>` holds a conditioning-cache temp
file so a worker kill can be placed inside the cache write window. They are
inert unless explicitly set and do not inject failures. Genuine OS ENOSPC
behavior is exercised on a small NTFS loop image hosted by WSL `ntfs-3g` and
exposed through `\\wsl.localhost`; this is not the Windows native `ntfs.sys`
driver. Native Windows VHDX disk-full park refusal is defined as an elevated,
gated test (`scratch/qualify_feature_diskfull_vhdx.py`, exits 77 with a
`status=gated` receipt when not elevated) and remains unrun here.

The runtime's auto-SSD restore path verifies a one-row logits fingerprint
captured with each `turn` snapshot. For hybrid/recurrent memory where the probe
row cannot be removed with a tail rollback, a state-save/probe/state-restore
fallback is used by default and writes the reference fingerprint beside the
auto-SSD cache; a mismatch discards the restored KV and falls back to cold
prefill. Set `LLAMA_AUTO_SSD_FINGERPRINT_HYBRID=0` only to skip that
verification overhead. The same fallback is used for in-memory checkpoint
fingerprints.

The runtime assigns worker and model-child processes to kill-on-close Windows
Job Objects (workers are created suspended, assigned, then resumed), so a hard
runtime termination reaps children instead of orphaning them. Per-job durable
records (`jobs/<id>/job.json`) let a restarted runtime reconcile an unfinished
job as `interrupted` and remove stale partial artifacts; no process is ever
terminated by PID alone. The service reports its observed memory, cache and
last stage transitions per job. The worker status reports its in-process
`hipMemGetInfo` sample and a separate `vae_cache` counter object. On this WDDM
driver an external one-shot `hipMemGetInfo` is process-local/flat, so
independent external memory measurement uses the Windows GPU adapter dedicated
and shared memory counters; qualification records both the worker in-process
readings and the independent adapter counters.

## Optional generation features

- Diffusion-step caches: a request may include
  `"cache": {"mode": "easycache"|"dbcache"|"taylorseer"|"cache_dit"|"spectrum"|"ucache", ...}`
  (same option names as the upstream `cache.*` keys). The mode is recorded in
  artifact settings/provenance. These caches are approximate and opt-in.
- Mid-sampling checkpoint/resume: `checkpoint_path` names an absolute file
  where the worker atomically saves the deterministic Euler latent after each
  completed step (`checkpoint_every` defaults to 1). `resume_checkpoint` loads
  a checkpoint bound to the same request key and schedule, and resumes from
  the saved step. On success the checkpoint file is removed. Checkpoint/resume
  requests cannot be combined with a non-disabled diffusion-step cache and are
  rejected explicitly, because the step cache does not carry checkpoint state.
- Separate persistent VAE-latent cache: with a persistent profile cache,
  frozen first-frame Wan2.2 TI2V conditioning (`reference_image`) caches the
  VAE-encoded DiT latent under `<cache_dir>/vae-latents/` with its own
  hits/misses/writes/errors counters in worker status and provenance. Corrupt
  entries are repaired by re-encoding.
- Audio output: if `sd_result_get_audio()` returns a valid soundtrack, the
  worker embeds interleaved PCM16 samples as an AVI audio stream and records
  sample rate/channels/sample count in artifact settings. Video-only models
  produce audio=null.

## Packaging, context spill and qualification

The Windows package contract (`packaging/windows/create_portable_release.py`,
`validate_portable_release.py`, `RDNA2.Launcher.ps1` `Test-Rdna2PackageRuntime`,
and `tests/test-tool-worker-package.py`) requires
`bin/rdna2-media-worker.exe` in the native baseline artifact set and in the
package manifest/provenance. Because the worker statically links its own
ggml/ROCm backend, `worker.cpp` checks `ggml_backend_dev_by_name("ROCm0")`
before calling `ggml_backend_load_all()` so running from a shared `bin/`
directory containing `llama-server`'s `ggml-base.dll` does not double-load
ggml. The worker imports the packaged ROCm/HIP runtime
(`amdhip64_7.dll`, `hipblas.dll`, `libhipblaslt.dll`, and their transitive
dependencies), which are copied beside it in `bin/`; its only non-system VC
runtime prerequisite outside the package is `msvcp140_codecvt_ids.dll` alongside
the other VC redistributable DLLs. Because the current build uses
`GGML_OPENMP=OFF`, the packager does not require `libomp.dll` or LLVM OpenMP
license files.

The Qwen3.5-9B Q8 full-context preset (`ctx-size=262144`, `q8_0` K/V, batch
and ubatch 512) fits in dedicated VRAM only by using Windows WDDM shared
memory: adapter counter sweeps measured shared usage rising by 2.423 GiB at
262144 versus 1.283-1.440 GiB at 16K-128K contexts. The shared spill costs
about 4.7% decode throughput (44.94 vs 47.14 tok/s at <=65536) and about 3.0%
prefill throughput (1642 vs 1692 tok/s). The VRAM preflight now reports this
WDDM shared component separately (fixed 1408 MiB plus 20% of KV+compute,
fitted to the sweep) alongside the dedicated weights/KV/compute/overhead need,
and requires the spill to fit free host memory while gating dedicated need
against free VRAM. The full-context preset is retained unchanged.

## Qualification

Health does not load models. A loaded profile requires absolute diffusion,
encoder and VAE paths, backend `hip`, device 0 and architecture `gfx1030`.
Memory conditioning is opt-in through `cache_mode` and a positive
`conditioning_cache_size`. Persistent conditioning is opt-in through `cache_mode: "persistent"` and an absolute `cache_dir`. A zero RAM capacity disables the upstream RAM cache while SSD entries remain enabled. No SSD quota or eviction is applied. Entries bind complete conditioner inputs to component, worker, SDK and loaded HIP library hashes. The binary format checks tensor types, shapes and SHA256 before reuse. Corrupt entries are treated as misses and replaced after encoding. Real-model restart reuse passed on gfx1030; see [the progress record](../../docs/rdna2/media-generation-progress.md).
Image output is PNG. Video output uses uncompressed RGB24 AVI. When the model
returns a soundtrack, the worker converts the F32 samples to interleaved PCM16
and embeds them as an AVI audio stream, recording audio metadata in artifact
settings. The standalone `rdna2-media-writer-test` target verifies the
video-only and PCM16 audio AVI writer without loading a model or GPU.
Capabilities are qualified only for the hardware and models recorded in live
receipts. Real Wan2.2-TI2V-5B Q8 video generation and cross-process persistent
conditioning reuse passed on gfx1030 HIP, and real FLUX.2 Klein 9B Q8 image
generation passed standalone and through integrated runtime media.generate_image;
see [the qualification progress record](../../docs/rdna2/media-generation-progress.md).
FLUX.2 Klein 9B passed with the Qwen3-8B Q8 text encoder; no compatible
Qwen3-8B was present on disk. Diffusion-step caches, deterministic Euler
mid-sampling checkpoint/resume, and the separate persistent VAE-latent cache
for Wan frozen first-frame conditioning were qualified live on gfx1030 HIP.
For FLUX.2 the Q8 validator allows the model's named BF16 native projections
(attention/modulation/input layers) in addition to Q8_0 matrices; arbitrary
floating matrices remain rejected. 512x512 / 4 steps / guidance 1.0 / euler /
flux2 scheduler passed with seed 424242. The local isolated FLUX.2 Klein 9B Q8
component sources, revisions, LFS object IDs and licenses are recorded in
`evidence/flux2-model-provenance.json`: diffusion from
`unsloth/FLUX.2-klein-9B-GGUF` under the FLUX Non-Commercial License, and the
Qwen3-8B encoder and FLUX.2 VAE under Apache-2.0. Weights are not bundled or
redistributed.
The worker does not acquire a GPU lease itself. The host must
hold the shared runtime lease before loading a model.

## Placement and checks

Loading validates Q8_0 GGUF matrix metadata for diffusion and encoder weights.
The native VAE may use its native precision. HIP device 0 must report
`gfx1030`. The worker measures available host RAM, commit and VRAM, respects
the runtime RAM guard environment variables and tightens budgets with optional
`max_ram_bytes` and `max_vram_bytes` profile limits. It enables upstream
auto-fit and mmap, disables prefetch, and reserves headroom for other allocations.
Placement budgets are bounded allocation limits and are excluded from the
persistent cache key; measured host headroom can vary between processes.
`max_ram_bytes` and `max_vram_bytes` likewise limit placement, not cache identity.

Build the `rdna2-conditioning-store-test` target and run
`python test_conditioning_store.py <test-exe> <isolated-scratch>` to verify
cross-process reuse, identity and input separation, and corruption rejection.
The script leaves its test directory in the supplied scratch location.
Run `python test_protocol.py <worker-exe> --sdk <sdk-root>` for protocol checks.
Neither test loads a model or initializes a GPU.
The worker streams cache entries and hashes in 1 MiB blocks. Tensor allocation
is bounded by measured safe host headroom and the configured RAM budget.
There is no SSD entry-size or capacity quota. Health includes a model-free HIP
device and runtime fingerprint. Use `{"probe_device":false}` to skip the device
probe in CPU-only protocol tests.

## Gated real-model smoke test

`smoke_real_model.py` never downloads assets. Without `--run-gpu` it exits 77
as skipped. After the host has established a safe exclusive GPU window, run
the script with `--run-gpu --worker <exe> --profile <json> --sdk <root>
--output <D:\isolated-output>`. It verifies the pinned component manifest,
generates the same seeded PNG in two separate worker processes, checks unload
and persistent conditioning reuse, and writes a receipt and logs under a new
run directory. A skipped run is not qualification.
