# Integrated media generation: worker contract v1

Status: implementation contract; capabilities are not qualified until their receipts pass.
Baseline: fork main `62def68e9c1b265cf8f008ec9898a4c6dcabcfcf` (v0.2.5.2 lineage).

## Isolation and ownership

All development, build output, temporary files, downloaded dependencies/models and test data live under `D:\Codex\work\RDNA2-Media-Generation`.
Do not modify or stop installed RDNA2/Msty applications, desktop shortcuts, existing presets, caches, archives, models or shared SDKs.
Only stop child PIDs started by the isolated experiment. Use independent data roots and loopback ports. Never connect tests to an installed server's control API.
Production target is Windows ROCm/HIP gfx1030. No Vulkan work or fallback. Use Q8 generation/encoder weights where supported and matching native VAE weights.
SSD storage has no implicit size quota or automatic capacity eviction. Bounded RAM workspace and an exclusive GPU ownership lease are separate from SSD policy.

## Transport

An internal child executable uses UTF-8 newline-delimited JSON on stdin/stdout.
Stdout carries protocol frames only; diagnostics go to stderr. Concurrent input processing must allow status/cancel while generation runs.
Each request is `{ "protocol": 1, "id": "opaque-request-id", "command": "COMMAND", "params": {} }`.
Every request ends in exactly one terminal result frame: `{ "protocol": 1, "id": "...", "event": "result", "ok": true|false, "artifacts": [], "metrics": {}, "error": null|{"code":"...","message":"..."} }`.
Progress frames use `{ "protocol":1, "id":"...", "event":"progress", "stage":"loading|encoding|sampling|decoding|writing", "current":0, "total":1 }`.
Malformed commands fail with a structured error. Successful health is not proof of generation readiness.

## Commands

- `health`: protocol/build/backend versions, supported commands and qualified capabilities; must not load model weights.
- `status`: loaded profile, current job, actual stage, cache counters and residency state.
- `load_model`: `profile` object containing an ID, image/video kind, diffusion/encoder/VAE component paths, backend/device, optional RAM/VRAM placement options and cache settings. Missing/incompatible files are explicit errors. No silent CPU/Vulkan substitution for requested GPU generation.
- `unload_model`: cancel/drain owned generation if explicitly requested, release the generation context/owned GPU resources and acknowledge release.
- `generate_image`: prompt, optional negative prompt, width, height, steps, sampler/scheduler, guidance, optional explicit seed and reference/edit inputs. Omitted/random seed resolves to a fresh seed and cannot hit result deduplication.
- `generate_video`: equivalent job fields plus frame count/FPS and supported image/video conditioning. Audio-capable models return a soundtrack; the worker converts it to interleaved PCM16 and embeds it in the AVI.
- `cancel`: target request/job ID; must not cancel another job or the agent's server process. Target generation still gets a terminal cancelled result.
- `shutdown`: drains/cancels only this worker's owned work and exits cleanly.

Only one load/generation/unload operation owns the worker GPU at a time. Health, status and cancellation remain available.
Artifact records contain `{path,mime,sha256,width,height,frames,seed,settings}`. Files must be generated below the configured output root, published atomically, and checked before a success receipt. Settings record effective options, component/input identities and executable/version identity, not merely requested defaults.

## Cache semantics

The adapter uses an explicit cache mode: `disabled`, `memory`, or `persistent`.
Upstream `conditioning_cache_size=0` means disabled, not unlimited. A positive in-memory conditioning capacity is a RAM policy, never an SSD quota.
Persistent cache entries are model/encoder/VAE/version/input-specific; an exact hit must never use mismatched conditioning. No fixed SSD entry/byte cap is introduced. Do not advertise persisted conditioning until export/injection and restart reuse actually work.
Result replay is byte-exact retrieval of an existing checked artifact, keyed by the full effective request, explicit seed, component/input hashes and backend/build configuration. New variations use fresh seeds. Keep generation provenance with the archived artifact.
Approximate diffusion-step caches are opt-in, requested explicitly, and identified in provenance. Mid-sampling checkpoint/resume is supported for deterministic Euler sampling with a request/seed-bound checkpoint file and is identified in provenance; a mismatch or unsupported sampler is rejected rather than resumed blindly. A non-disabled diffusion-step cache cannot be combined with checkpoint/resume because the cache does not persist latent checkpoint state; config validation, the runtime and the worker reject that combination explicitly. A separate persistent VAE-latent cache may cache frozen first-frame latents in its own namespace with its own counters, distinct from the text conditioning store. Reference-image inputs must be existing supported image files whose canonical paths stay beneath the runtime workspace, the configured media output root or explicit absolute `reference_roots` in the profiles config; the server validates this before creating a job.

## Runtime integration

Use the existing scheduler and durable park/unload/restore lifecycle, with one shared GPU lease. Do not create a second independent GPU scheduler.
Handoff order: fence active inference; durably checkpoint completed tool call and parked agent state; release the agent GPU; generate; durably publish media/provenance; release generator GPU; restore the agent; append the tool result. If the durable checkpoint write fails (for example disk full or denied access), park must refuse quickly with the durability-barrier reason reported to the media job, without unloading the model or sleeping; the model remains resident and usable for later requests.
Synthetic `turn` snapshot boundaries are moved to the nearest multiple of the effective prefill cadence (LCM of `n_batch`/`n_ubatch`) strictly inside the prompt before prefix hashing and verification, while `setup` and `tools_append` boundaries keep their exact rendered identities (the media-handoff turn boundary 6034 at batch/ubatch 512 aligns to 6144 = 12 x 512). Off-grid non-`turn` splits ahead of a canonical `turn` boundary are skipped (`auto_ssd_skip_offgrid_for_turn`) so cold and restored evaluations stay on the same prefill grid. Restored prefixes then match cold greedy logprobs at exact `0.0` in both the 862-aligned multi-probe control, the production 512-aligned multi-probe run, and the production `closure-release-main` archived-tool handoff.
The Windows package contract requires `bin/rdna2-media-worker.exe` in the native artifact set, package manifest/provenance, and `Test-Rdna2PackageRuntime`. Because the worker statically links its own ggml/ROCm backend, it probes `ggml_backend_dev_by_name("ROCm0")` before calling `ggml_backend_load_all()` so co-location with `llama-server`'s `ggml-base.dll` does not double-load ggml. The worker resolves its ROCm/HIP DLLs from the package `bin/` directory; `msvcp140_codecvt_ids.dll` is treated as a Visual C++ redistributable prerequisite. OpenMP packaging is conditional on the build shipping `libomp.dll` (`GGML_OPENMP=OFF` requires none).
Windows WDDM shared-memory spill is reported by the VRAM preflight in addition to the dedicated weights/KV/compute/overhead estimate; dedicated need is gated against free VRAM and the predicted shared spill against free host memory. Full-context presets remain unchanged.
Cancellation, worker failure and generation errors must still run the restore path. Cache hits can return before acquiring GPU ownership.
Expose `media.status`, `media.models`, `media.generate_image`, `media.generate_video`, and `media.cancel` on the existing runtime op surface, plus native tools `generate_image` and `generate_video` through the current tool dispatch/auth policy.
No model weights are bundled with the release. New development configuration must not alter the installed application's data or defaults.

## File ownership during implementation

- Worker owner: `tools/stable-diffusion-worker/`, optional top-level worker build wiring, external dependency and worker builds below the isolated parent `deps/` and `build/`.
- Runtime owner: `tools/server/server-media-gen.*`, runtime hub/model lifecycle wiring, `tools/server/CMakeLists.txt`, dedicated runtime handoff tests.
- UI/config owner: chat UI, new isolated profile/config scripts, docs and dedicated UI/contract tests. No existing installed files and no server/worker internals.
- Coordinator: integration evidence/progress, resolving cross-owner interfaces and final integration/build/test registration.

The initial HIP build and one real Q8 image establish the backend qualification gate. Runtime/UI design and deterministic component tests may proceed meanwhile; no live GPU handoff claim is permitted before qualification. Video qualification follows the working image round trip.
