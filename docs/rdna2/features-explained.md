# Runtime Features Explained

Concise reference for every operation registered in `runtime_op_routes()` (`tools/server/server-runtime-hub.cpp`): **105 runtime ops** (**130 method combinations**) plus **4 client integrations**.

## Contents

- [API Surfaces](#api-surfaces)
- [Memory & Archive](#memory--archive) (9 ops)
- [SSD & Checkpoints](#ssd--checkpoints) (4 ops)
- [KV Cache & Activations](#kv-cache--activations) (6 ops)
- [Speculative Decoding](#speculative-decoding) (4 ops)
- [MoE](#moe) (CLI/runtime options)
- [Media Generation & Computer Use](#media-generation--computer-use) (22 ops)
- [Logs, Activity & Telemetry](#logs-activity--telemetry) (15 ops)
- [Tools, Indexing & Skills](#tools-indexing--skills) (31 ops)
- [Agents & Orchestration](#agents--orchestration) (4 ops)
- [Safety & Policy](#safety--policy) (8 ops)
- [Training & Refinement](#training--refinement) (2 ops)
- [Client Integrations](#client-integrations) (4 integrations)

---

## API Surfaces

- **llama.cpp C API (`include/llama.h`):** Core models, contexts, KV caches, batching, state save/restore, samplers, and LoRA adapters.
- **Unified HTTP surface (`/v1/runtime`):** Single endpoint served by `RuntimeHub` inside `llama-server`. Legacy per-path forms return **404**, unknown ops return **400**, unsupported methods return **405**.

```http
GET    /v1/runtime                                   # List all ops {op, methods, args, summary}
GET    /v1/runtime?op=<name>&<args>                  # Query an op (bare name or runtime. prefix)
POST   /v1/runtime  {"op":"<name>","params":{...}}   # Invoke an op (flat fields forwarded)
DELETE /v1/runtime?op=logs                           # Clear the bounded log ring
```

Shared identity fields: `profile_id`, `conversation_id`, and `branch_id`.

---

## Memory & Archive

| Op | Methods | What it does |
| --- | --- | --- |
| `experience` | `GET, POST` | Reads or updates conversation experience records (`status`, `select`, `record`) feeding habit-prefetch and replay. |
| `vault` | `POST` | Handle for durable at-rest storage without exposing raw bytes to callers. |
| `edit` | `POST` | Stages, applies, and records a single atomic edit transaction over stored content (rollback on failure). |
| `workspace/checkpoint` | `POST` | Snapshots workspace files and index state so a task can be rewound via `rewind`. |
| `tool_output/page` | `POST` | Returns one bounded page of an oversized tool output by page index with next offset. |
| `duplex` | `POST` | Cancels or redirects a running generation mid-stream. |
| `replay` | `POST` | Replays recorded draft/verify decisions through the replay provider. |
| `archive/maintenance` | `POST` | Runs housekeeping (mirror export, habit prefetch, quota work); `action="status"` inspects the epoch. |
| `rewind` | `POST` | Rewinds a conversation to a checkpoint and restores its paired KV state. |

## SSD & Checkpoints

| Op | Methods | What it does |
| --- | --- | --- |
| `checkpoints` | `GET, POST` | Lists registered KV checkpoints or creates one from the live slot (capped at 1,024 entries; pinned never evicted; thinned by `--checkpoint-min-step`). |
| `checkpoints/restore` | `POST` | Restores a checkpoint into a slot, supporting fork fields (`fork_branch`, `diff_against`, `parent_branch`, `settings`). |
| `checkpoints/delete` | `POST` | Deletes a checkpoint by ID (refused if pinned). |
| `game-mode` | `GET, POST` | Durable game mode (`evaluate`, `snapshot_complete`, `unload`, `restore`, `status`) that unloads and reloads the model around games. |

## KV Cache & Activations

| Op | Methods | What it does |
| --- | --- | --- |
| `sssd` | `GET` | Reports suffix-automaton speculative decoder state (`transactional_restores`, `sssd_requests`, acceptance streaks, gate state). |
| `knapspec` | `GET` | Reports decoupled sub-block skip mask and timings (default-off; skipping was slower on 9B). |
| `advisory` | `GET` | Read-only cascade-recommended KV tier, observations, and game-mode context (cannot modify presets). |
| `scheduler` | `GET, POST` | Inspects and controls the preemptive ubatch-boundary scheduler (priority, leases, preemption). |
| `whiflash` | `GET` | Reports per-request KV cascade tier routing decisions. |
| `steer` | `POST` | Stores and validates a residual-stream activation-steering vector applied from the first generated token (prompt KV remains byte-identical). |

### KV Codecs & Memory Modules (in source tree)

Shipped presets use `q8_0` K/V by default. The following modules exist in `main` source with unit tests in `tests/rdna2/` (opt-in / research status unless noted). **Source and unit-test presence does not imply full GPU or workload qualification.**

| Module | Core / Server Source | Test |
| --- | --- | --- |
| **KVarN precision tails** | `src/llama-kv-cache-kvarn.*`, `src/llama-kv-cache-tail.*` | `tests/test-kvarn.cpp`, `tests/test-kv-cache-tail.cpp` |
| **Palette KV** *(default-off; 20–29× slower at P≥32)* | `ggml/src/ggml-cuda/palette.*`, `src/llama-kv-palette*.h` | `tests/rdna2/test-kv-palette.cpp` |
| **PalQuant** | `ggml/src/ggml-cuda/palquant-attn.*`, `tools/server/server-palquant*` | `tests/rdna2/test-palquant-format.cpp` |
| **BitDecoding** | `src/llama-kv-bitdecoding.*`, `tools/server/server-bitdecoding.*` | `tests/rdna2/test-kv-bitdecoding.cpp` |
| **H1B-KV** | `src/llama-kv-h1b.*`, `tools/server/server-h1b-kv.*` | `tests/rdna2/test-h1b-kv.cpp` |
| **PrismKV** | `src/llama-kv-prism.*`, `tools/server/server-prism-kv.*` | `tests/rdna2/test-prism-kv.cpp` |
| **xKV** | `src/llama-xkv.*`, `tools/server/server-xkv.*` | `tests/rdna2/test-xkv.cpp`, `tests/rdna2/test-kv-xkv-shared.cpp` |
| **KV Merge** | `src/llama-kv-merge.*`, `tools/server/server-kvmerge.*` | `tests/rdna2/test-kvmerge.cpp` |
| **BeaconKV** *(FPS selector + recent window in `src/llama-beacon-kv.cpp`, ~70 lines; attention-mass scoring and `evict_low_mass()` in `tools/server/server-beacon-kv.cpp`, 360 lines, non-FA path only)* | `src/llama-beacon-kv.*`, `tools/server/server-beacon-kv.*` | `tests/rdna2/test-beacon-kv.cpp` |
| **Paged KV** | `tools/server/server-paged-kv.*` | `tests/rdna2/test-paged-kv.cpp` |
| **Emergency Eviction** | `src/llama-kv-eviction.*` | `tests/rdna2/test-kv-emergency-evict.cpp`, `tests/rdna2/test-kv-eviction.cpp` |
| **Agent KV** | `tools/server/server-agent-kv.*` | `tests/rdna2/test-agent-kv.cpp` |
| **HVKV** | `src/llama-kv-hvkv.*`, `tools/server/server-hvkv.*` | `tests/rdna2/test-hvkv.cpp`, `tests/rdna2/test-kv-hvkv.cpp` |

*(Inherited BeeLlama/llama.cpp speculative paths also exist in source — `src/models/eagle3.cpp`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`. Additional unit-test modules present in `tests/rdna2/` include `test-activation-sparsity.cpp`, `test-shape-autotune.cpp`, `test-hidden-probes.cpp`, `test-weight-scrubber.cpp`, `test-jacobi-lookahead.cpp`, `test-goose-adjacency.cpp`, `test-edge-cdp.cpp`, `test-vault-at-rest.cpp`, `test-block-sparse.cpp`, and `test-k-block-sparse-attn.cpp` — unit tests existing is not the same as full workload qualification. **`ActiveKV`** is not present as a standalone module in `main`.)*

## Speculative Decoding

| Op | Methods | What it does |
| --- | --- | --- |
| `spork` | `GET` | Reads current Spork speculative tool-planner state. |
| `spork/observe` | `POST` | Feeds an observation into the Spork planner and dispatches its resulting probe plan. |
| `speculative/plan` | `POST` | Computes the speculative draft plan for a request without executing it. |
| `best-of-n` | `POST` | Generates `n` candidates for a prompt (with optional JSON `schema` / `expected`) and returns the winner plus per-candidate outcomes. |

## MoE

No dedicated runtime op — configured via CLI/env and reported through `telemetry` / `status`:

- `--moe-cache-mib` / `--moe-cache-cpu-share`: device cache for host-resident experts (per-model; `qwen4exp` measured `24.33 → 32.60 tok/s` at 2,048 MiB).
- `--fit-plan` / `--fit-apply` / `--fit-remeasure`: fingerprinted expert placement planner.
- `--moe-router-delta PATH` (`LLAMA_MOE_ROUTER_DELTA`): identity-bound logit delta applied before gating (off by default; zero delta is bit-identical).

## Media Generation & Computer Use

All media generation uses the same `/v1/runtime` endpoint. Model weights are never bundled or downloaded by these operations; profiles reference local files and the server-owned media catalog (`media.models`) advertises the six capabilities (`image`, `video`, `video_audio_conditioned`, `video_audio_joint`, `audio`, `speech`) and canonical actions.

| Op | Methods | What it does |
| --- | --- | --- |
| `media.models` | `POST` | Returns validated profiles with derived `capabilities[]`, canonical `actions[]` (required/optional fields, output MIME, default profile, availability), resolved `defaults`, family `schemas[]`, server-owned `model_catalog` metadata, resolved `policy` (queue/retention/limits), live `queue` state, worker paths, and approved model roots. |
| `media.defaults` | `POST` | Returns the persisted per-capability default profile map and configured overrides. |
| `media.set_default` | `POST` | Validates and persists the default profile for a capability/action; rejects unknown, invalid, or incompatible profiles. |
| `media.add_profile` | `POST` | Validates and atomically adds a local model profile to the workspace `media-profiles.json`; server-owned worker/output fields cannot be overridden by clients. |
| `media.update_profile` | `POST` | Atomically updates an existing profile; refused while a media job is active. |
| `media.remove_profile` | `POST` | Atomically removes a profile and reconciles stale defaults; refused while a media job is active. |
| `media.scan_models` | `POST` | Discovers local model bundles by matching files against the server-owned `config/media-model-catalog.json` (8 families: FLUX.2, Qwen-Image, Wan TI2V/S2V, LTX-2, Stable Audio 3, Qwen3-TTS, Kokoro-TTS) without loading weights; accepts a directory or configured model roots and returns catalog version/source. |
| `media.upload_reference` | `POST` | Magic-byte validates and stages a local reference image or WAV under the output root for use in generation requests. |
| `media.list_references` | `POST` | Lists staged reference files under the output root. |
| `media.attach_conversation` | `POST` | Migrates completed or active direct media jobs from a draft conversation ID to a real conversation ID. |
| `media.generate_image` | `POST` | Submits a direct image job (FLUX.2 / Qwen-Image); omitted `profile_id` resolves to the server default. |
| `media.generate_video` | `POST` | Submits a direct video job for plain video, S2V audio-conditioned video (`action=create_video_from_audio`), or LTX joint video+audio (`action=create_video_with_audio`). |
| `media.generate_audio` | `POST` | Submits a direct Stable Audio 3 music/SFX job. |
| `media.generate_speech` | `POST` | Submits a direct Qwen3-TTS or Kokoro-TTS speech job. |
| `media.status` | `POST` | Returns `active_job_id`, `queue`/`queue_length`, `recovery_required`, per-job `queue_position`, and job records filtered by `conversation_id`/`draft_id`; terminal direct jobs are archived to the memory archive, appended to the ledger, logged under feature `media`, and counted in `status`/`telemetry` under `media`. |
| `media.cancel` | `POST` | Requests cancellation of the active media job or removes/cancels a queued job immediately (emits its terminal callback). |
| `media.artifact` | `POST` | Returns a base64 preview or a bounded 8 MiB chunk of a verified artifact by job ID and index. |
| `media.lease_park` | `POST` | Internal router media-lease park step (token-protected; called by the media service while the LLM is parked). |
| `media.lease_restore` | `POST` | Internal router media-lease restore step (token-protected). |
| `media.local_park` | `POST` | Internal local-mode park step (token-protected; used by the local media lifecycle). |
| `media.local_restore` | `POST` | Internal local-mode restore step (token-protected). |
| `media-cache` | `GET, POST` | Manages the multimodal embedding cache (`status`, `clear`, `clear-orphans`, `shrink-memory`) keyed by encoder ID, content ID, ordinal, and shape. |

Direct media jobs (`media.generate_*`) are first-class runtime events: completed jobs are archived as `media_generation_result_v1` auxiliary events (profile `default` unless a native tool scope supplied a profile, branch `main` unless supplied), appended to the persistent agent ledger as `media_job`, emitted to the `media` log-ring feature, and counted in `/v1/runtime?op=status` and `?op=telemetry` under `media` (`total`, `completed`, `failed`, `cancelled`, `archived`, `archive_failed`, `last`). The local CLI wrapper at `scripts/rdna2-media.py` uses these same `/v1/runtime` ops only.

Direct jobs also share one durable FIFO queue with one active GPU job at a time; queued jobs are persisted, cancellable, and report `queue_position`. Server-owned `queue.max_jobs`, `retention` (`max_jobs`, `max_age_hours`, `max_total_bytes`), and `limits` (`max_output_bytes_per_job`, `min_free_disk_bytes`, `max_reference_upload_bytes`) all default to `0` (unlimited/disabled): no queue-depth cap, no automatic pruning, no per-job output cap, no free-disk reserve, and no reference-upload size cap unless you opt in with positive values in `media-profiles.json`. Only format/protocol-inherent bounds remain (such as VAE latent divisibility, `int32`/`int64` overflow guards, and the RIFF WAV 4 GiB header ceiling). Profile `placement` fields (`params_backend`, `max_vram_bytes`, `max_ram_bytes`, `segmented_compute`, `disable_prefetch`, `enable_mmap`, `auto_fit`) are editable in **Settings -> Media generation** and passed to the worker with the profile.

For the full **cache/offloading mechanics & separation from LLM MoE (`--moe-cache-mib`, `--fit-plan`)**, see [`cache-offload-vs-moe.md`](cache-offload-vs-moe.md) and [`media-generation-configuration.md`](media-generation-configuration.md); for the **model-family license matrix**, see [`model-family-license-matrix.md`](model-family-license-matrix.md) and [`AUDIO-LICENSES.md`](../../AUDIO-LICENSES.md).

Computer-use actions (`capture_screen`, `glance`, `uia_find`, `hid_input`, `browser_cdp`) live on the **tool** surface. The 6-px border and orange `AI` cursor display automatically during actions (`LLAMA_COMPUTER_USE_OVERLAY=0` disables; `LLAMA_COMPUTER_USE_BORDER_RGB=auto` syncs with RGB software).

## Logs, Activity & Telemetry

| Op | Methods | What it does |
| --- | --- | --- |
| `logs` | `GET, DELETE` | Reads (`feature`, `level`, `after`, `limit`) or clears the bounded in-process log ring (20,000 entries / 8 MiB / 8,192 chars per entry). Media lifecycle events use feature `media`. |
| `activity` | `GET` | Client-agnostic activity latch and counters for API requests (`/v1/*`, `/tools/*`, `/props`, status `< 400`), excluding static assets, `/health`, and `X-Argus-Hud: 1`. |
| `events` | `GET` | SSE stream (`text/event-stream`): initial `snapshot`, coalesced `activity` (250 ms), `mission`/`dod` updates, and 15 s heartbeats. Max 8 clients (503 beyond). |
| `telemetry` | `GET` | Memory, DXGI VRAM, DVFS phase, game mode, cascade routing stats, guard decisions, and media job counters (`media`). |
| `status` | `GET` | Effective tool policy, preflight block, RAM-guard decision ring, scheduling-backoff state, and media job counters (`media`). |
| `guard` | `GET` | RAM guard status, recent decisions, and game-mode state. |
| `dashboard` | `GET` | Glass-box UI projection covering indexing, injection/taint, archive, and ledger state. |
| `config` | `GET` | Effective runtime configuration (e.g. `igpu_offload`, helper worker models). |
| `capabilities` | `GET` | Lists every runtime tool, its capability class, dispatcher availability, and dual-key requirement. |
| `ledger` | `GET` | Reads the persistent, redacting, hash-chained JSONL agent ledger with replay support. |
| `receipts` | `GET` | Bounded ring of per-request response receipts. |
| `trajectories` | `GET` | Stored agent trajectories (steps, tools, outcomes) for replay and verification. |
| `output-origin` | `POST` | Inspects copy-vs-generated token provenance tags (`status`, `list`). |
| `flight-recorder` | `POST` | Writes metadata-only anomaly receipts to the archive (no prompt text or tool args). |
| `otel` | `GET, POST` | Reads or updates OpenTelemetry export configuration (`{enabled, endpoint}`). |

## Tools, Indexing & Skills

| Op | Methods | What it does |
| --- | --- | --- |
| `tool` | `POST` | Dispatches a single runtime tool by name and arguments. |
| `tool/program` | `POST` | Executes a bounded multi-step chain of tool calls as one program. |
| `index/search` | `POST` | Hybrid lexical/embedding search across the workspace index with source IDs and ranges. |
| `index/embed` | `POST` | Embeds workspace content into the index using the CPU embedding worker. |
| `index/check` | `POST` | Reports workspace index health and coverage. |
| `index/rerank` | `POST` | Reranks a bounded candidate set using the CPU reranker worker. |
| `index/manifest` | `POST` | Returns the index file manifest (paths, versions, hashes). |
| `index/range` | `POST` | Returns a byte/token range of an indexed source after verifying chunk digests. |
| `index/prefix` | `POST` | Incrementally updates the index for a changed prefix. |
| `index/scan` | `POST` | Scans the workspace and rebuilds/updates the index explicitly. |
| `index/hie` | `GET` | Serves the project-state block (Hierarchical Index Extension). |
| `index/coverage` | `GET` | Reports sources and bytes covered by the last index read. |
| `rlm/exec` | `POST` | Runs an RLM program (`llm_query`, `llm_map`) against the workspace. |
| `mcp` | `GET, POST` | Reports MCP host state (`native_host`, `canonical_schemas`, `native_server`) and executes actions like `rpc`. |
| `cpu/models` | `GET, POST` | Lists or configures (`set`, `load`, `unload`) CPU-only workers (`embed`, `rank`, `reason`) inside the models directory (`n_gpu_layers=0`, `uses_igpu=false`). |
| `features` | `GET, POST` | Lists registered feature flags or toggles/configures one. |
| `features/status` | `GET, POST` | Reads or updates detailed status for a single feature. |
| `features/trigger` | `GET, POST` | Fires a registered feature trigger on demand. |
| `prompt-compiler` | `GET, POST` | Reads compiler status or renders tail context and standing-order prompt sections. |
| `triggers` | `GET, POST` | Manages scheduled, file-watch, and event-driven mission triggers. |
| `hooks` | `POST` | Registers and invokes runtime event hooks. |
| `capability-pack` | `POST` | Loads a capability pack (tools, skills, and manifests). |
| `personas` | `GET, POST` | Lists and switches persona adapters. |
| `skills/route` | `POST` | Routes a request to the closest skill by embedding similarity (paraphrase cosine 0.911 measured on shipped catalog). |
| `skills/catalog` | `GET, POST` | Reads, reloads, or updates the workspace skill catalog. |
| `skills/resource` | `POST` | Reads a declared skill resource bounded by manifest `allowed_paths`. |
| `skills/script` | `POST` | Runs a registered skill script (refused pre-execution if `allow_script_exec` is false). |
| `skills/author` | `POST` | Stages a new skill proposal (`content_sha256`) pending explicit review/admission. |
| `skills/macro` | `POST` | Creates, lists, and promotes skill macros for a `profile_id`. |
| `skills/shootout` | `POST` | Runs/records skill shootouts (`status`, `record`, `ratings`, `model_rating`, `recommend`, `finish`). |
| `tools/evolve` | `POST` | Drives the guarded tool-evolution loop (discover, replay, review, promote). |

## Agents & Orchestration

| Op | Methods | What it does |
| --- | --- | --- |
| `board` | `GET, POST` | Manages Model Board router runs (sequential load/generate/unload of members, restoring the main model afterwards). |
| `argus` | `GET, POST` | Drives Argus missions — lifecycle, role capabilities, reviewer-only admission, governments, and sweeps. |
| `roundtable` | `POST` | Runs multiple roles over one request and returns the winning answer plus pairwise agreement. |
| `dream` | `POST` | Runs the idle maintenance pass (tail render, mirror export, DoD-gated promotion). |

## Safety & Policy

| Op | Methods | What it does |
| --- | --- | --- |
| `approvals` | `GET, POST` | Lists pending confirmation requests and approves or denies them. |
| `taint` | `GET, POST` | Marks untrusted content and tracks sinks it reaches. |
| `probes` | `GET, POST` | Exposes internal safety/verification probe results. |
| `safety/confirm-key` | `POST` | Scoped single-use first grant for a destructive action/target pair. A second independent grant, an owner token, or a model proposal (reported as `model_second_key`) can complete the gate; this is not two-human-key verification and the OS sandbox remains the enforcement boundary. |
| `safety/confirm-owner` | `POST` | Owner token that authorizes the scoped destructive action by itself. |
| `standing-orders` | `GET, POST` | Manages durable policy rules enforced on tool and final-response paths. |
| `springdrift` | `GET, POST` | Evaluates compiled-in normative axioms (SHA-256 rooted) with bounded case memory, returning `SAFE` / `VIOLATION`. |
| `definition-of-done` | `GET, POST` | Tracks task completion criteria consulted by the final-response guard. |

## Training & Refinement

| Op | Methods | What it does |
| --- | --- | --- |
| `self-training` | `GET, POST` | Drives the idle self-training loop (collect, export, train handoff, serve, log). *Produces a small logistic or one-hidden-layer tanh MLP scoring model (`tools/server/server-self-trainer.h`); does not automatically fine-tune the main generative model.* |
| `pivot` | `POST` | Refines a recorded agent trajectory via PIVOT. |

## Client Integrations

| Integration | How it connects | What it adds |
| --- | --- | --- |
| **Msty Studio** (`msty-auto-load`) | Optional `Setup-Msty.cmd` patcher | Managed local-model auto-load on select, durable chat identity, and optional MCP tool guard. |
| **opencode** (`opencode-provider`) | `providers.beellama` in `opencode.json` | OpenAI-compatible provider listing all 36 preset aliases (context, output cap, tools enabled). |
| **RDNA2 Runtime Connector** (`browser-extension`) | MV3 extension in `tools/browser-extension/` | Side-panel chat, translate selection, describe screenshot, and runtime card via `/v1/runtime`.|
| **Any OpenAI client** (`generic-client`) | Base URL `http://127.0.0.1:<port>/v1` | Full SSD prefix reuse, memory archive, 85% compaction, and transcript-derived rolling identity with zero adapter required. |

---

*Coverage: **105/105** ops from `runtime_op_routes()` (**130** method combinations) + **4** client integrations.*
