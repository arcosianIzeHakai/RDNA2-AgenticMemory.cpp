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

Supported options depend on the model and worker. Profile defaults and runtime
media API requests can set these options; the chat form overrides the standard
generation fields. A reference image can be supplied as an existing absolute
path to a supported image file (PNG, JPEG, GIF, BMP, WebP, PNM, PSD, HDR/RGBE
or TGA) that canonicalizes beneath the runtime workspace, the configured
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

`source/scripts/rdna2-media.py` is a standard-library wrapper over the same
ops (it reads the catalog from `media.models` and never adds an HTTP route):

```sh
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 models
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 scan "D:/Codex/work/RDNA2-Media-Generation/models"
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 add-profile profile.json
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 generate create_image "a red teapot" --out ./generated
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 upload image ./ref.png
python -B source/scripts/rdna2-media.py --base http://127.0.0.1:8080 generate create_video_from_audio "speaking portrait" --param reference_image=D:/path/ref.png --param ref_audio=D:/path/voice.wav --out ./generated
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
  "limits": {"max_output_bytes_per_job": 0, "min_free_disk_bytes": 0},
  "profiles": []
}
```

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
