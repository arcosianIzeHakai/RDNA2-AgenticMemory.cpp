# Media generation configuration

Media generation is opt-in. The runtime reads the path in
`BEELLAMA_MEDIA_PROFILES_CONFIG`, or `media-profiles.json` in the server workspace
when the variable is unset. With no workspace file, no profiles are available.
The example at `packaging/windows/examples/media-profiles.example.json` contains
placeholder paths. Replace them with absolute paths to an isolated worker,
an output directory and the matching model components before use. No weights
are bundled or downloaded by the configuration tools.

Use a process-local environment variable for an isolated test instance. Keep
the configuration, outputs and scratch data under the isolated D: work tree.
The installed launcher and its presets need no changes.

## Profile fields

Each profile has a unique `id` and an image or video `kind`. Supply
`diffusion_path`, `encoder_path` and `vae_path` for the matching components.
The supported configuration specifies `weight_format` as `q8`, `backend` as
`hip`, `architecture` as `gfx1030` and `device` as 0. The VAE must use the
format required by the selected model. These fields do not establish hardware
or model qualification.

The optional `defaults` object supplies generation options such as width,
height, steps, sampler, scheduler, guidance, video_frames and fps. A request or
profile default may also include:
- `cache`: an opt-in approximate diffusion-step cache object, for example
  `{"mode":"easycache","reuse_threshold":1.0,"start_percent":0.0,"end_percent":1.0}`.
  Modes are `disabled`, `easycache`, `ucache`, `dbcache`, `taylorseer`,
  `cache_dit` and `spectrum`; option names follow the upstream `cache.*` keys
  (`reuse_threshold`, `start_percent`, `end_percent`, `residual_diff_threshold`,
  `max_warmup_steps`, `max_cached_steps`, `max_continuous_cached_steps`,
  `scm_mask`, `spectrum_*`, `taylorseer_*`). The requested cache settings are
  recorded in provenance and are approximate.
- `checkpoint`: boolean (requires an explicit seed); stores a deterministic
  Euler mid-sampling checkpoint under `output_root/checkpoints/<key>.ckpt`.
- `resume`: boolean (requires the same explicit seed/request); resumes from
  that checkpoint if present. The checkpoint is removed after a successful
  publish; a missing checkpoint or schedule mismatch is an explicit error.
  Checkpoint/resume cannot be combined with a non-disabled diffusion-step cache:
  the validator rejects that profile-default combination, and the runtime and
  worker reject it explicitly for requests so the approximate step cache is
  never mixed with exact resumed latent state.
- `latent_interp_2x` (boolean, default `false`), `latent_interp_alpha` (number in
  `[0,1]`, default `0.70`), `latent_interp_mode` (`slerp`, `lerp`, `cog`,
  `block_flow`, `dis_flow`, `fsr3_of` or `rife_hip`,
  default `slerp`),
  `interp_flow_scale` (one of `0.25`, `0.5` or `1.0`, default `0.5`; motion
  pyramid working resolution for the flow modes) and `interp_rife_weights`
  (string, default `""`): opt-in
  LTX-2.x video-only latent interpolation. When enabled,
  a latent midpoint is inserted between adjacent latent frames, the doubled
  latent sequence is decoded, and each odd output frame blends the decoded
  midpoint with the pixel midpoint of its neighbors
  (`alpha * decoded + (1-alpha) * pixel_midpoint`, clamped to `0..1` and
  quantized last); even frames are the base decode. `slerp` preserves latent
  norm per pair, `lerp` is the plain `0.5*(z0+z1)` midpoint, and `cog` is the
  correlation-aware Gaussian midpoint (`w = 1/sqrt(2*(1+dot))` with the cosine
  clamped as in slerp). The motion modes (`block_flow`, `dis_flow`, `fsr3_of`)
  estimate forward/backward optical flow between adjacent base frames and warp
  a bidirectional midpoint at `t=0.5`; `rife_hip` runs the native HIP RIFE
  interpolator over the base frames and uses `slerp` for its
  latent midpoint. With a motion mode and `alpha > 0`, the blend is per-pixel
  adaptive: `alpha_eff(x,y) = clamp(alpha + (1-alpha)*(1-w_occ(x,y)), 0, 1)`
  with `w_occ = clamp(1-(err_fb-1.5)/4, 0, 1)` the forward-backward consistency
  weight (`err_fb` in pixels), so clean rigid motion keeps the base alpha toward
  the motion midpoint while occluded edges (`w_occ` near 0) shift fully to the
  latent midpoint. With a motion mode and `alpha == 0`, the doubled latent is
  not decoded at all: a single base decode produces the output, with odd frames
  taken directly from the motion midpoint (pure-motion short-circuit). `fsr3_of`
  is a native HIP port in this build (no Vulkan SDK needed; gate
  `RDNA2_ENABLE_FSR3_OF` defaults ON for HIP builds, `SD_HIPBLAS=ON`); a
  CPU-only build fails the request fast with that error and never silently
  falls back. The vendored FidelityFX optical-flow headers/shaders live under
  `thirdparty/fidelityfx`.
  `rife_hip` requires `interp_rife_weights` to name an existing packed
  flat-binary weights file (produced by `tools/pack_rife_weights.py`;
  validated before sampling — existence, magic, tensor table and shapes — and
  fails fast rather than silently falling back). The packed weights are a
  local-only runtime input; see `thirdparty/rife/README.md` for provenance.
  Frame math (LTX causal temporal stride 8, anchor frame
  1): `T_lat_dbl = 2*T_lat - 1` and `N_dec_dbl = 8*(T_lat_dbl-1)+1 =
  2*N_base - 1` (for example 25 base frames become 49), and the result fps
  doubles (for example 24 becomes 48, 30 becomes 60). At least 2 latent frames
  are required. Memory: interpolation decodes the base latent sequence first,
  copies those frames to host RAM, frees the activations, then decodes the
  doubled sequence, so peak host memory holds one base frame set plus the
  doubled decode. Absent fields or `false` leave output unchanged; the LTX
  catalog profiles carry the fields defaulting off (`false`/`0.70`/`slerp`).
  Through Argus, these fields ride `request_options` on the canonical native
  `argus_mission_start` path, which preserves and merges them into member
  generation requests at parity with the legacy start (deprecated alias).
  The `rdna2-media.py` CLI exposes `--latent-interp-2x` /
  `--no-latent-interp-2x`, `--latent-interp-alpha`, `--latent-interp-mode`
  (all seven modes), `--interp-flow-scale` and `--interp-rife-weights`.
  Through Argus `request_options`, all seven modes and
  the interp keys survive native `argus_mission_start` end-to-end (stored
  and merged into member requests); an unknown mode is refused loudly there too.
  Non-LTXAV models, a non-video request, an out-of-range alpha or an unknown
  mode are rejected before sampling.

Supported options depend on the model and worker. Profile defaults and runtime
media API requests can set these options; the chat form overrides the standard
generation fields. A reference image can be supplied as an existing absolute
path to a supported image file (PNG, JPEG, GIF, BMP, PNM, PSD, HDR/RGBE
or TGA; WebP is rejected because the bundled `stb_image` decoder lacks WebP support) that canonicalizes beneath the runtime workspace, the configured
`output_root`, or an optional absolute-path `reference_roots` array in the
profiles config. The server canonicalizes the path and rejects missing files,
non-image files and paths outside those roots before creating a job; the worker
receives the canonical path for models that support image conditioning. The
form does not upload the file. FLUX.2 Klein 9B Q8 passed image generation at
512x512, 4 steps, guidance 1.0, sampler `euler`, scheduler `flux2`;
Wan2.2-TI2V-5B Q8 passed video generation with the default `auto`
sampler/scheduler. A fresh seed is recorded per artifact. The local isolated
FLUX.2 Klein 9B Q8 weights are sourced from
`unsloth/FLUX.2-klein-9B-GGUF` (FLUX Non-Commercial License), plus the
Apache-2.0 `unsloth/Qwen3-8B-GGUF` encoder and `Comfy-Org/Flux-2-Klein-4B`
VAE at the revisions recorded in `evidence/flux2-model-provenance.json`; no
model weights are bundled or redistributed.

For a persistent profile cache, Wan2.2-TI2V-5B frozen first-frame
conditioning also uses a separate persistent VAE-latent cache under
`<cache_dir>/vae-latents/`. Its counters appear separately in worker status
(`vae_cache`) and artifact provenance (`settings.vae_cache`); corrupt entries
are treated as misses and repaired. Live qualification verified a miss/write,
a cross-process hit with byte-identical output, and corrupt-entry repair.

The `cache.mode` field accepts the names `disabled`, `memory` and `persistent`.
The upstream `conditioning_cache_size` is an in-memory capacity. Zero disables
it and a positive value enables it. It is never an SSD quota.

Persistent mode requires an explicit absolute `cache.cache_dir` path. It
can use a zero RAM capacity while SSD conditioning remains enabled. Entries
are bound to the relevant inputs and component and backend identities. There
is no implicit SSD capacity limit or automatic capacity eviction. The example
video profile demonstrates this opt-in. Real-model restart reuse passed on
gfx1030 HIP with the Wan2.2-TI2V-5B Q8 profile (two worker processes, second
process cache hit, byte-identical output; see
[the qualification progress record](media-generation-progress.md)).

Timing-only test hooks (not needed for normal operation):
`BEELLAMA_MEDIA_TEST_HOLD_WRITE_MS=<n>` holds the written temp file for
deterministic mid-write kill tests, and
`BEELLAMA_MEDIA_TEST_HOLD_CACHE_TMP_MS=<n>` holds a conditioning-cache temp
file. They are inert unless set and only widen the window for placing a real
worker kill; they never inject a failure. Genuine OS ENOSPC behavior for the
worker publish path and the runtime durable job-record path is qualified on a
small NTFS loop image mounted by WSL `ntfs-3g` and exposed to Windows through
`\\wsl.localhost` (not the Windows native `ntfs.sys` driver), without any
failure-injection environment variable. The media park checkpoint refusal is
additionally exercised on local NTFS by denying create/write access beneath the
auto-SSD chain scope with real ACLs; that park case is a permission denial
(`failure_kind=acl_write_denied`, `disk_full=false`), not a full-volume park
test. Native Windows VHDX disk-full park refusal is defined as an elevated,
gated test (`scratch/qualify_feature_diskfull_vhdx.py`); it records
`status=gated` and exits 77 without elevation and was not run on this host.
The prepared package includes `bin/rdna2-media-worker.exe` in the required
runtime set; a staging fixture package (`staging_fixture=true`,
`release_gate=pending`) was validated (`validate_portable_release.py --allow-pending`,
`Test-Rdna2PackageRuntime`) and live-smoked under a stripped `PATH` because
the strict release builder requires a committed clean packaging tree and
final owner build receipt not present in this uncommitted candidate tree.
When co-located in the shared `bin/` directory, `rdna2-media-worker.exe`
checks `ggml_backend_dev_by_name("ROCm0")` before calling
`ggml_backend_load_all()` so its statically linked ggml/ROCm backend does not
load a second copy of `ggml-base.dll`.
The Qwen3.5-9B Q8 full-context preset (`ctx-size=262144`, `max_tokens=32768`)
uses WDDM shared memory as well as dedicated VRAM; see
[the qualification progress record](media-generation-progress.md) for the
measured context sweep and preflight update.

Security and restore notes: approval checks combining one human grant with a
model proposal are reported as `model_second_key` (not independent two-human
control); the OS sandbox/restricted-token job boundary is the enforcement
mechanism. Non-Windows SSD policy path resolution degrades cleanly instead of
throwing; other helper throws outside the Windows SSD policy path and
code-density/TODO cleanup are explicit non-claims. Restore hashing is
reported as a separate verification phase; historical `v0.2.3` `2.86 GB/s`
restore figures are not claimed as current media-handoff throughput.

During a media job the runtime verifies component, worker executable and
worker-library SHA-256 digests against a per-runtime cache keyed by volume,
file ID, size and NTFS change time. It keeps deny-write handles open for those
files until the job ends and passes the verified component and worker digests
to the worker, which skips re-reading the same file contents for identity.
The worker still validates Q8_0 GGUF metadata and tensor shapes before use,
and its hashing and validation loops observe cancellation. The digest cache is
in memory only and starts empty in a new runtime process; the first job in a
runtime pays the full hashing pass. Conditioning-cache keys still exclude
volatile placement budgets, and stale temporary cache entries from a dead
worker PID are removed when the next worker configures that directory.

## Validation

Run the validator from the isolated source tree.

    python -B packaging/windows/validate_media_profiles.py packaging/windows/examples/media-profiles.example.json

Add `--check-files` to check that the configured worker and component paths
exist. This check reads file metadata and does not load weights. Validation
does not prove that the worker can use those files or that HIP generation has
been qualified.

## Chat

Open Settings, Advanced, Media generation to see the configured profiles and
service state. Reading settings and listing profiles do not load model weights.
Invalid profiles are unavailable for generation. A generation can be cancelled
while it is active. The runtime attempts to restore the parked agent after
generation or cancellation. If restoration requires recovery, the page
reports the blocked state and disables further generation.

The form resolves a fresh seed when the seed field is blank. Replay uses the
recorded seed and the original request. It retrieves a matching verified
artifact when one exists and otherwise generates it. Fresh variation chooses
a new seed. Native tool calls can also return a job receipt that the chat
displays.

Images and video are previewed on request and can be downloaded. The worker's
uncompressed AVI is played using a constrained canvas preview. The browser
fetches AVI in chunks and limits its preview buffer to 512 MiB. Other inline
previews are subject to the runtime's 64 MiB limit. Larger artifacts remain in
the configured output directory with their provenance. Video generation
embeds PCM16 audio when the selected model returns a soundtrack; video-only
models produce no audio stream.

## Client-agnostic `/v1/runtime` API

Every media operation is an op on the single `/v1/runtime` endpoint; no
separate image, video, or audio HTTP route exists. `media.models` is the
authoritative catalog: it returns validated profiles (`capabilities`),
canonical `actions` (id, label, capability, op, required/optional fields,
output MIME, default profile, availability), family `schemas`, and resolved
`defaults`. Clients should render setup and generation UI from that response.

Examples (replace `http://127.0.0.1:8080` with your server base URL and add an
`Authorization: Bearer <key>` header when an API key is configured):

**curl**

```sh
BASE=http://127.0.0.1:8080
# Discover actions/profiles/defaults
curl -s -X POST "$BASE/v1/runtime" -H 'Content-Type: application/json' \
  -d '{"op":"media.models"}'
# Scan a local model folder and add a profile from a JSON file
curl -s -X POST "$BASE/v1/runtime" -H 'Content-Type: application/json' \
  -d '{"op":"media.scan_models","directory":"D:/Codex/work/RDNA2-Media-Generation/models"}'
curl -s -X POST "$BASE/v1/runtime" -H 'Content-Type: application/json' \
  -d "{\"op\":\"media.add_profile\",\"profile\":$(cat profile.json)}"
# Generate with the server default for the capability, then poll status
curl -s -X POST "$BASE/v1/runtime" -H 'Content-Type: application/json' \
  -d '{"op":"media.generate_image","action":"create_image","prompt":"a red teapot","conversation_id":"demo-1","branch_id":"main"}'
curl -s -X POST "$BASE/v1/runtime" -H 'Content-Type: application/json' \
  -d '{"op":"media.status","job_id":"<job_id>"}'
```

`media.generate_image`, `media.generate_video`, `media.generate_audio`, and
`media.generate_speech` accept `profile_id` to override the server default for
one request; omit it to use the persisted default. `media.set_default` and
`media.defaults` manage the shared defaults; `media.upload_reference` /
`media.list_references` stage and list local reference images or WAVs;
`media.attach_conversation` migrates draft jobs to a real conversation ID.
Completed direct jobs are archived in the workspace memory archive as
`media_generation_result_v1`, appended to the agent ledger as `media_job`,
logged under feature `media`, and counted in the `media` section of
`status` and `telemetry`.

**PowerShell**

```powershell
$base = 'http://127.0.0.1:8080'
function Invoke-Runtime($op, $params = @{}) {
  $body = @{ op = $op } + $params | ConvertTo-Json -Depth 20
  Invoke-RestMethod -Method Post -Uri "$base/v1/runtime" -ContentType 'application/json' -Body $body
}
Invoke-Runtime 'media.models' | ConvertTo-Json -Depth 8
Invoke-Runtime 'media.generate_speech' @{ action = 'generate_speech'; prompt = 'Hello from PowerShell'; conversation_id = 'demo-1' }
Invoke-Runtime 'media.status' @{ job_id = '<job_id>' }
```

**Python (standard library)**

```python
import json, urllib.request

BASE = 'http://127.0.0.1:8080'
def op(name, **params):
    body = json.dumps({'op': name, **params}).encode()
    req = urllib.request.Request(BASE + '/v1/runtime', body, {'Content-Type': 'application/json'}, method='POST')
    return json.loads(urllib.request.urlopen(req, timeout=120).read())

catalog = op('media.models')
print(catalog['actions'])
submitted = op('media.generate_image', action='create_image', prompt='a red teapot', conversation_id='demo-1')
print(submitted['job_id'])
```

**Local CLI wrapper**

`scripts/rdna2-media.py` (bundled in the release package under `scripts/`) is a standard-library wrapper over the same
ops (it reads the catalog from `media.models` and never adds an HTTP route):

```sh
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 models
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 scan "D:/Codex/work/RDNA2-Media-Generation/models"
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 add-profile profile.json
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 generate create_image "a red teapot" --out ./generated
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 upload image ./ref.png
python -B scripts/rdna2-media.py --base http://127.0.0.1:8080 generate create_video_from_audio "speaking portrait" --param reference_image=D:/path/ref.png --param ref_audio=D:/path/voice.wav --out ./generated
```

Set `LLAMA_API_KEY` (or pass `--api-key`) when the server requires
authentication. Without a UI, use `media.models` to discover valid profiles
and add one with `media.add_profile` or `media.scan_models` plus a profile
JSON file; see `features-explained.md` for all 22 media/media-cache ops.

## Server-owned model catalog, queue, retention, and resource controls

`config/media-model-catalog.json` (shipped in the package) is the single
server-owned model bundle catalog. It declares each bundle family, component
fields, extension/token matchers, defaults, cache settings, and placement.
`media.scan_models` matches local files against that catalog only; it never
downloads or inspects filenames with hardcoded family branches. The catalog is
resolved in this order: `model_catalog` in the media config, the
`BEELLAMA_MEDIA_MODEL_CATALOG` environment variable, `media-model-catalog.json`
next to the media config, `<package>/config/media-model-catalog.json`, then the
workspace. `media.models` reports `model_catalog` metadata and the catalog path.

Server-owned policy keys in `media-profiles.json`:

```json
{
  "version": 1,
  "worker_path": "bin/rdna2-media-worker.exe",
  "audio_worker_path": "bin/rdna2-audio-worker.exe",
  "output_root": "user-data/media-output",
  "model_catalog": "config/media-model-catalog.json",
  "queue": {"max_jobs": 0},
  "retention": {"max_jobs": 0, "max_age_hours": 0, "max_total_bytes": 0},
  "limits": {"max_output_bytes_per_job": 0, "min_free_disk_bytes": 0, "max_reference_upload_bytes": 0},
  "profiles": []
}
```

### Opt-in policy caps vs. format/protocol-inherent bounds

Every **policy** cap defaults to `0` (unlimited/disabled) with **no hidden
secondary ceiling**:

| Key / Parameter | Default | Kind | Notes |
|---|---|---|---|
| `queue.max_jobs` | `0` (unlimited) | Opt-in policy | No hidden clamp (positive values honored verbatim); `max_concurrent` is `1` (single GPU job at a time). |
| `retention.max_jobs`, `max_age_hours`, `max_total_bytes` | `0` (disabled) | Opt-in policy | No pruning unless positive; no hidden clamp. |
| `limits.max_output_bytes_per_job` | `0` (unlimited) | Opt-in policy | Rejects verified artifacts exceeding a positive value. |
| `limits.min_free_disk_bytes` | `0` (disabled) | Opt-in policy | Fails submissions when free space drops below a positive reserve. |
| `limits.max_reference_upload_bytes` | `0` (unlimited) | Opt-in policy | Replaces the former hardcoded 32 MiB upload cap; empty/invalid-header files are always rejected, and HTTP JSON/base64 transport buffers uploads in host RAM. |
| Audio `duration` / `duration_seconds` | positive finite | Format/math bound | Former 600 s soft ceiling removed; output is bounded only by the **RIFF WAV 32-bit `data` chunk limit (`UINT32_MAX - 44` ≈ 4 GiB)** in `rdna2-audio-worker.exe`. |
| Audio `format` / `channels` | `"wav"`, `1..8` | Format bound | `rdna2-audio-worker` writes PCM16 RIFF WAV (`1..8` channels). |
| Image/video `width`, `height` | `>= 16`, multiple of `8`, safe `int64` | Model/format bound | Required by diffusion VAE latent downsampling; former 4096 soft ceiling removed. |
| `steps`, `video_frames`, `fps`, `guidance` | positive `int32` / finite `>= 0` | Protocol/math bound | Former soft ceilings (`steps<=200/1000`, `video_frames<=1000`, `fps<=120`, `guidance<=100`) removed. |
| Inline browser preview buffers | `64 MiB` inline / `512 MiB` AVI | UI preview bound | Larger artifacts remain intact on disk with full provenance. |

## Cache, offloading mechanics & relationship to LLM MoE

For the dedicated explanation of how media disk placement differs from LLM
MoE expert offloading (`--moe-cache-mib`, `--fit-plan`) and from the LLM
auto-SSD/memory archive, see [`cache-offload-vs-moe.md`](cache-offload-vs-moe.md).
The placement mechanics recorded here are:

Media generation maintains **separate** cache and offloading layers from the
main LLM runtime:

1. **Persistent weight disk streaming (`placement`):**
   - `params_backend`: per-component weight residence (e.g. `"diffusion=disk,te=disk"` keeps transformer and text-encoder weights on NVMe/SSD and streams slices into a bounded VRAM working set).
   - `enable_mmap`: `false` uses explicit buffered/aligned disk reads (avoiding Windows WDDM/OS page-cache pressure and standby-list inflation); `true` maps files into virtual address space (faster warm OS cache, higher working-set pressure on 16 GiB RAM systems).
   - `segmented_compute`: `"on"` partitions denoising/encoder execution into VRAM-bounded segments; `"off"` runs unsegmented; `"auto"` lets the worker pick based on detected free VRAM.
   - `disable_prefetch`: `false` overlaps next-segment SSD reads with GPU compute; `true` serializes reads for minimal peak host RAM.
   - `auto_fit`: `false` enforces explicit `max_vram_bytes` / `max_ram_bytes` budgets verbatim; `true` derives budgets from live free device memory.
   - Measured tradeoffs (`RX 6800 XT`, 16 GiB VRAM / 16 GiB DDR5): FLUX.2 Klein 9B Q8 + Qwen3-8B Q8 (`18.95 GiB`) under `6/4 GiB` `disk_nommap` streamed `29.29 GiB` (`4.93 GB`/step flat) with **exact byte match** `aeadf592…` (`0/786,432` pixel diff). LTX-2.3 22B (`36.68 GiB`) under `disk_nommap_15p0g` fits on 16 GiB without WDDM crash, whereas unsegmented `mmap` risks heavy host paging.
2. **Conditioning cache (`cache.mode=memory|persistent`):** caches encoded text/image conditioning tensors keyed by inputs, component digests, and backend identity (`conditioning_cache_size` is in-memory only; persistent SSD mode has no implicit quota).
3. **VAE-latent cache (`<cache_dir>/vae-latents/`):** caches frozen first-frame VAE latents for Wan TI2V conditioning separately from text conditioning.
4. **Approximate diffusion-step caches (`easycache`, `ucache`, `dbcache`, `taylorseer`, `cache_dit`, `spectrum`):** skip/reuse intermediate denoising steps; incompatible with deterministic checkpoint/resume.
5. **Auto-SSD LLM prefix cache & storage checkpoints:** owned by the main `llama-server` process; used to park and restore the LLM conversation state cleanly around media jobs.
6. **Resident/unload handoff:** media workers unload weights on completion and release VRAM back to baseline before the parked LLM restores.

**Explicit MoE separation:** LLM Mixture-of-Experts offloading uses the main
runtime's own mechanisms (`--moe-cache-mib`, `--moe-cache-cpu-share`,
`--fit-plan` / `--fit-apply` / `--fit-remeasure`, documented in
[`features-explained.md`](features-explained.md)). The media worker's
`placement` / `disk_streaming` subsystem serves diffusion/video/audio workers
only. Both share design concepts (bounded VRAM working sets, host/disk staging,
prefetch, per-step read telemetry), but they do **not** share runtime caches or
automatically reuse each other's allocations.

## Model-family license matrix

> **No model weights are bundled or redistributed** in the runtime package or
> in `audio-compliance-source-v0.2.6.zip`. Runtime support is **not** a license
> grant. Users must obtain weights directly under each model's own license.

The authoritative per-family matrix — every `media-model-catalog.json`
family, its components, license as verifiable in-tree, redistribution status,
source/revision evidence, and explicit unknowns — is
[`model-family-license-matrix.md`](model-family-license-matrix.md). Summary:
FLUX.2 Klein 9B Q8 is the only fully pinned family (FLUX Non-Commercial
diffusion; Apache-2.0 Qwen3-8B encoder and FLUX.2 VAE); Wan 2.2, LTX-2.3,
Stable Audio 3, Qwen3-TTS and Kokoro weights carry in-tree license
assertions without in-tree license texts or revision pins; Qwen-Image's
per-checkpoint license is not verifiable in-tree. LTX-2.5 is gated
(HF license acceptance + `HF_TOKEN`); JoyAI-Echo 1.5 and TaoMate-HD / MiniMax
H3 are deferred/not supported. Kokoro speech additionally uses the statically
linked **GPL-3.0-or-later eSpeak-ng 1.52.0** runtime phonemizer in
`audiocpp.dll` (see [`AUDIO-LICENSES.md`](../../AUDIO-LICENSES.md)).

- **Queue:** one active media job at a time; additional `media.generate_*`
  calls are accepted into a durable FIFO queue and return `queue_position`
  (0 for the active job). `queue.max_jobs` defaults to `0` (no queue-depth
  limit); set a positive integer to opt into a cap. `media.status` reports
  `active_job_id`, `queue`, `queue_length`, and per-job `queue_position`.
  `media.cancel` cancels the active job or immediately cancels and removes a
  queued job. Profile edits and removals are refused while any job is active or
  queued.
- **Retention:** terminal jobs older than `max_age_hours`, beyond `max_jobs`, or
  pushing total terminal artifact bytes over `max_total_bytes` are pruned with
  their job directories after each job and before submissions. Active and
  queued jobs are never pruned. All three default to `0` (unlimited/disabled,
  so nothing is pruned unless you opt in with positive values); `0` disables
  each dimension independently.
- **Limits:** `max_output_bytes_per_job` and `min_free_disk_bytes` both default
  to `0` (no per-job output cap and no free-disk reserve). Set a positive value
  to opt in: the output cap rejects verified artifacts whose total size exceeds
  it, and the free-disk reserve fails submissions when the output volume lacks
  that much free space. Both are enforced server-side.
- **Placement UI:** **Settings -> Media generation** exposes placement controls
  for every profile (`params_backend`, max VRAM/RAM in GiB, segmented compute,
  prefetch, mmap, auto-fit). They are validated server-side and passed to the
  media worker with the profile. The service status panel shows catalog path,
  live queue depth, and the active retention/limit policy from `media.models`
  (unlimited defaults render as no depth limit and no automatic pruning).
- **Native tool schemas:** the `generate_image`, `generate_video`,
  `generate_audio`, and `generate_speech` tool declarations are generated from
  the same action catalog as `media.models` (`server_media_gen::tool_schemas()`),
  not maintained as a second hand-written schema.

## Offline and air-gapped behavior

The runtime is offline by default: media profiles reference local files only,
there is no model download path, and the UI's remote MCP recommendations and
remote model catalog URL are empty. Hugging Face Hub and Models Manager settings
default to `false`; while disabled, every `HuggingFaceService` request path
returns empty/null without calling `fetch`, and the bundled `heic-to` decoder
loads from `/vendor/heic-to/heic-to.js` only. The release-gate runner at
`source/tests/rdna2/acceptance/run_release_gate.py` (quick mode) runs an
air-gapped Playwright smoke that aborts every non-loopback request and fails on
any external attempt or console error, alongside package validation, the media
profile/catalog validator, `test-media-gen-handoff`, and offline UI unit tests.
`--full` adds the GPU all-six browser, HEIC, clean E2E, draft migration, and
full setup acceptance scripts.
