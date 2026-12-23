# Runtime features explained - all 84 ops

This document specifies the intended behavior of every operation of the runtime HTTP surface,
grouped by area. It starts from the op table in `tools/server/server-runtime-hub.cpp`
(`runtime_op_routes()`), so the op names and methods below are the ones the server registers.
Every entry follows the owner's convention: **mechanism** (what exists in the code) and
**observable behavior** (what a user or agent sees). Where a number appears it is a recorded
measurement from the ledger, the catalog or a worker report - nothing is extrapolated.

## The two surfaces

- **The llama.cpp C API** (`source/main/include/llama.h`): models, contexts, KV caches,
  batching, state save/restore, samplers, adapters. It is what an embedding client uses and what
  `llama-server` is built on.
- **The runtime HTTP surface** (`/v1/runtime`): the memory archive, SSD/checkpoints, KV and
  speculative controls, tools and skills, safety, training and telemetry, served by
  `RuntimeHub` inside `llama-server`.

There is exactly **one runtime path**. `GET /v1/runtime` returns the index of every op as
`{op, methods, args, summary}`; an op is selected with `?op=<name>`:

```
GET    /v1/runtime                          # the index
GET    /v1/runtime?op=<name>&<args>          # an op from the query
POST   /v1/runtime  {"op":"<name>","params":{...}}   # an op with arguments (flat fields forwarded)
DELETE /v1/runtime?op=logs                   # the DELETE method of an op that has it
```

Op names accept the bare name (`telemetry`) or the `runtime.` prefix. An unknown op returns
**400** with the allowed list; an unsupported method returns **405**; the old per-path forms
return **404**. Shared identity arguments are `profile_id`, `conversation_id` and `branch_id`;
op-specific JSON fields pass through unchanged.

## Memory and archive

**experience - conversation experience store**
Intended behavior: the `runtime.experience` op is registered in the hub op table with GET and POST (both on the single `/v1/runtime` path). The GET reads the experience recorded for a conversation identity; the POST takes `action=status`, `select` or `record` and selects or records entries that feed the habit-prefetch and replay consumers. Observable: a JSON view of the stored experience, updated only by explicit actions.

**vault - at-rest storage**
Intended behavior: the `runtime.vault` op (POST) is the runtime handle for the durable at-rest storage path; content is stored and served through it without exposing raw bytes to the caller. Observable: an at-rest write/read acknowledgement in JSON.

**edit - durable edit transactions**
Intended behavior: the `runtime.edit` op (POST) stages, applies and records one edit over stored content as a single transaction, so a failure leaves the previous state. Observable: one transaction receipt instead of piecemeal writes; covered by `test-edit-transaction` and `test-durable-edit-transaction`.

**workspace/checkpoint - workspace checkpoint**
Intended behavior: the `runtime.workspace.checkpoint` op (POST) snapshots the workspace (files and index state) so a task can be rewound; it pairs with the `rewind` op. Observable: a checkpoint identity that a later rewind can restore.

**tool_output/page - paged tool output**
Intended behavior: the `runtime.tool_output.page` op (POST) returns one bounded page of a large tool output by page index instead of the whole payload. Observable: a page with its next offset; oversized outputs never have to enter the prompt whole.

**duplex - duplex interruption**
Intended behavior: the `runtime.duplex` op (POST) is the control that lets a running generation be interrupted from the other side of the stream (catalog #1207). Observable: the running completion is cancelled or redirected.

**replay - speculative replay**
Intended behavior: the `runtime.replay` op (POST) replays recorded draft/verify decisions through the replay provider. Observable: the recorded sequence is re-executed and its result returned.

**archive/maintenance - archive maintenance**
Intended behavior: the `runtime.archive.maintenance` op (POST) runs the archive housekeeping pass - mirror export, habit prefetch, quota work - that the server also schedules while idle. Observable: a maintenance receipt; `action="status"` inspects the epoch.

**rewind - rewind to a checkpoint**
Intended behavior: the `runtime.rewind` op (POST) rewinds a conversation to a checkpoint and restores the paired KV state. Observable: `rewind: ok=True restored=1 kv=<id>`; previously `queued=True` while the restore was pending. Live receipt: `kv=ckpt-c34af3dfa0dc2e7b` (GPU-104).

## SSD and checkpoints

**checkpoints - KV checkpoint registry**
Intended behavior: the `runtime.checkpoints` op (GET and POST) exposes the KV checkpoint registry: the GET lists registered checkpoints, the POST registers or creates one from the live slot. The registry is capped at 1,024 metadata entries; pinned entries are never evicted; entries are thinned to at least `--checkpoint-min-step` tokens apart (default 8192). Observable: a list of checkpoint ids with their metadata, and checkpoint creation on demand. Measured: a restore of 896 tokens came from SSD (`cache_source=ssd`) under a matching adapter identity (GPU-103).

**checkpoints/restore - restore a checkpoint**
Intended behavior: the `runtime.checkpoints.restore` op (POST) restores one registered checkpoint into a slot, including fork admission fields (`fork_branch`, `diff_against`, `parent_branch`, `settings`). Observable: the slot's context is replaced by the checkpoint state.

**checkpoints/delete - delete a checkpoint**
Intended behavior: the `runtime.checkpoints.delete` op (POST) deletes a checkpoint by id; it is refused while the checkpoint is pinned. Observable: `the KV checkpoint is pinned` on a pinned id (seen in the final sweep), otherwise the entry disappears.

**game-mode - durable game mode**
Intended behavior: the `runtime.game-mode` op (GET and POST) implements a durable game mode with `evaluate`, `snapshot_complete`, `unload`, `restore` and `status`: the model is really unloaded before the game and reloaded afterwards, with the snapshot persisted. Observable: status transitions across process restarts; covered by `test-runtime-safety-http` (`test_game_mode_durable_transitions`).

## KV cache and activations

**sssd - SSSD telemetry**
Intended behavior: the `runtime.sssd` op (GET) reports the suffix-automaton speculative decoder's state - `transactional_restores`, `sssd_requests`, acceptance streaks and the gate state. Observable: live counters for the SSSD path. Measured: SSSD is enabled in the shipped presets; 2.54x on agent replay, -4.3% on adversarial content, gate suspension on low acceptance.

**knapspec - KnapSpec telemetry**
Intended behavior: the `runtime.knapspec` op (GET) reports the decoupled sub-block skip state (attention/MLP skips) that the decode loop can consume. Observable: the measured skip mask and timings. Measured: skipping was far slower on the 9B (rejected for default-on).

**advisory - cascade advisory**
Intended behavior: the `runtime.advisory` op (GET) publishes the cascade-recommended KV tier, its observations and game-mode context. It is read-only and cannot change a preset. Observable: a recommended tier with its reasons.

**scheduler - preemptive scheduler control**
Intended behavior: the `runtime.scheduler` op (GET and POST) reads and controls the preemptive scheduler - priority, leases, preemption state - which checkpoints and resumes requests at ubatch boundaries. Observable: scheduler state and controllable priority; covered by `test-preemptive-scheduler` (283 checks).

**whiflash - KV cascade routing state**
Intended behavior: the `runtime.whiflash` op (GET) reports the KV cascade routing state (which tier a request was routed to). Observable: the per-request routing decision.

**steer - activation steering**
Intended behavior: the `runtime.steer` op (POST) stores an activation-steering vector and validates its geometry (layer range, vector width equal to the model embedding size); the residual-stream graph hook (`build_steering()` in `src/llama-graph.cpp`) is applied at the next generation boundary, from the first generated position on, so prompt rows are never steered. Observable: steered generation after the op, with the prompt KV state byte-identical (measured 104,036 bytes, zero difference).

## Speculative decoding

**spork - Spork planner state**
Intended behavior: the `runtime.spork` op (GET) reads the Spork planner state used for speculative tool planning. Observable: the planner's current state as JSON.

**spork/observe - observe into the planner**
Intended behavior: the `runtime.spork.observe` op (POST) feeds an observation into the Spork planner and dispatches the resulting plan. Observable: the dispatched probe (`probe_dispatched=1` in the recorded live run).

**speculative/plan - speculative plan**
Intended behavior: the `runtime.speculative.plan` op (POST) computes the speculative plan for a request (which draft path and settings apply) without running it. Observable: the plan JSON for the request.

**best-of-n - best-of-n generation**
Intended behavior: the `runtime.best-of-n` op (POST) generates n candidates for `prompt` (with `schema`, `n`, `max_tokens` and an optional exact JSON `expected` outcome) and keeps the best. Observable: the chosen candidate plus the per-candidate outcome.

## MoE

There is **no dedicated MoE runtime op**. The MoE surface is configured through CLI/server options and reported through `telemetry`/`status`: `--moe-cache-mib` and `--moe-cache-cpu-share` (the device cache for host-resident experts), `--fit-plan` / `--fit-apply` / `--fit-remeasure` (the fingerprinted placement planner) and `--moe-router-delta PATH` (env `LLAMA_MOE_ROUTER_DELTA`, an identity-bound router delta applied before gating; off by default, a zero delta is bit-identical). Measured: the cache is selected per model and never default-on (qwen4exp 24.33 -> 32.60 tok/s at 2048 MiB, bailingmoe3 only >= 4 GiB, mellum slower); the router delta is live-proven on Moon-Beam-2-8B-A1B; trained ReMoE deltas measured +0.01% / +5.0% PPL, so none ships.

## Computer use

**media-cache - multimodal media cache**
Intended behavior: the `runtime.media-cache` op (GET and POST) exposes the media-embedding cache used by the multimodal encoder path - `status` (GET) and `clear`, `clear-orphans`, `shrink-memory` (POST). Chunks are keyed by encoder id, content id, ordinal and shape, so a repeated screenshot, image or video skips the encoder. Observable: cache counters and management actions. Measured: repeat encode 282/276 ms vs 2,068 ms for the first encode.

The computer-use actions themselves (`capture_screen`, `glance`, `uia_find`, `hid_input`, `browser_cdp`, ...) are runtime **tools** on the tool surface, not runtime ops. The on-screen indicator (6-px border and orange "AI" agent cursor) is shown automatically while a real computer-use action runs; `LLAMA_COMPUTER_USE_OVERLAY=0` disables it, and `LLAMA_COMPUTER_USE_BORDER_RGB=auto` syncs the border colour with the RGB software.

## Logs and telemetry

**logs - runtime log ring**
Intended behavior: the `runtime.logs` op (GET and DELETE) serves the bounded in-process log ring (20,000 entries / 8 MiB / 8,192 chars per entry). The GET takes `feature`, `level` (trace..error, default debug), `after` and `limit` (1..2000); the DELETE clears it and returns 204. Observable: per-feature, per-level log entries in `{entries, next_seq, dropped}` form. Note: `ggml.h` has no TRACE level, so `trace` currently selects the same entries as `debug`.

**activity - client-agnostic activity counter**
Intended behavior: the `runtime.activity` op (GET) reports the process-wide activity latch and counters updated on any successful API request (`/v1/*`, `/tools/*`, `/props`, status `< 400`) from any client, excluding static UI assets, `/health`, and any request carrying `X-Argus-Hud: 1`. Observable: `{ok, active, requests_total, last_request_ms, started_ms, active_missions, dod_open}`.

**events - activity and status SSE stream**
Intended behavior: the `runtime.events` op (GET) opens a Server-Sent Events (`text/event-stream`) stream with an initial `event: snapshot`, coalesced `event: activity` updates (at most once per 250 ms during bursts, immediate on inactive-to-active transition), mission/DoD change events (`event: mission`, `event: dod`), and a `: heartbeat` comment every 15 s. Bounded to 8 concurrent subscribers (9th returns HTTP 503). Observable: live push notifications consumed by the native Argus HUD or any client.

**telemetry - runtime telemetry**
Intended behavior: the `runtime.telemetry` op (GET) reports memory, DXGI VRAM, DVFS phase, game mode, cascade routing statistics and guard decisions as JSON. Observable: live resource telemetry. Measured: on Qwen3.8-9B a peak working set of 8.93 GB and a 9.007 GB in-process DXGI VRAM peak.

**status - runtime status**
Intended behavior: the `runtime.status` op (GET) reports the effective tool policy (`extended_tools_enabled`, `allow_compile`, `allow_ipc`, `subagent_backend_available`), the preflight block, the RAM-guard decision ring and the scheduling-backoff state. Observable: one status object for operators and the UI.

**guard - RAM guard state**
Intended behavior: the `runtime.guard` op (GET) reports the guard status, its decision ring and the game-mode state. Observable: the guard's recent decisions. Measured: the auto prompt-cache budget shrank 448 -> 200.568 MiB under pressure and regrew afterwards.

**dashboard - glass-box dashboard**
Intended behavior: the `runtime.dashboard` op (GET) projects the UI panels (indexing, injection and taint, archive and ledger) from live runtime state. Observable: the dashboard JSON; covered by `test-runtime-dashboard`.

**config - runtime configuration**
Intended behavior: the `runtime.config` op (GET) returns the effective runtime configuration (for example `igpu_offload` and the embedding worker models). Observable: the current configuration as JSON.

**capabilities - tool capability list**
Intended behavior: the `runtime.capabilities` op (GET) lists every runtime tool with its capability class, whether a dispatcher is implemented and whether a dual-key confirmation is required. Observable: the capability manifest.

**ledger - agent ledger**
Intended behavior: the `runtime.ledger` op (GET) reads the hash-chained, redacting, persistent agent ledger (JSONL with replay support). Observable: the ledger records; persistence is covered by `test-agent-ledger-persistence`.

**receipts - response receipts**
Intended behavior: the `runtime.receipts` op (GET) lists the bounded ring of response receipts (one per completed request). Observable: the recent receipts.

**trajectories - recorded trajectories**
Intended behavior: the `runtime.trajectories` op (GET) returns the recorded agent trajectories (steps, tools, outcomes) kept for replay and the trajectory verifier. Observable: the stored trajectories.

**output-origin - copy-vs-generated tagging**
Intended behavior: the `runtime.output-origin` op (POST) inspects the sidecar that tags each output token as copied or generated (`action=status` or `action=list`). Observable: per-output origin tags; covered by `test-output-origin-tags`, `-scope` and `-worker`.

**flight-recorder - anomaly receipts**
Intended behavior: the `runtime.flight-recorder` op (POST) writes metadata-only anomaly receipts into the archive, excluding prompt text and tool arguments. Observable: anomaly receipts that never contain prompt content.

**otel - OpenTelemetry export configuration**
Intended behavior: the `runtime.otel` op (GET and POST) reads (`{enabled, endpoint}`) and sets the OpenTelemetry export configuration. Observable: the export settings; covered by `test-otel-export` (2,614 checks).

## Tools and skills

**tool - runtime tool dispatch**
Intended behavior: the `runtime.tool` op (POST) dispatches one runtime tool by name with its arguments - the generic entry behind the model-callable tools. Observable: the tool's result in the standard tool envelope.

**tool/program - multi-step tool program**
Intended behavior: the `runtime.tool.program` op (POST) runs several tool calls chained by the runtime as one bounded program. Observable: the per-step results and the final output.

**index/search - workspace index search**
Intended behavior: the `runtime.index.search` op (POST) searches the workspace index (lexical/embedding hybrid). Observable: ranked hits with source ids and ranges.

**index/embed - index embedding**
Intended behavior: the `runtime.index.embed` op (POST) embeds workspace content into the index with the CPU embedding worker. Observable: updated vectors for the indexed sources.

**index/check - index health**
Intended behavior: the `runtime.index.check` op (POST) checks index health and coverage. Observable: the health/coverage report.

**index/rerank - index rerank**
Intended behavior: the `runtime.index.rerank` op (POST) reranks a bounded candidate set with the CPU reranker model. Observable: reordered candidates with scores.

**index/manifest - index manifest**
Intended behavior: the `runtime.index.manifest` op (POST) returns the file manifest of the index (paths, versions, hashes). Observable: the manifest JSON.

**index/range - indexed source range**
Intended behavior: the `runtime.index.range` op (POST) returns a byte/token range of an indexed source, verifying every chunk digest before returning bytes. Observable: the exact requested range with integrity checked.

**index/prefix - index prefix update**
Intended behavior: the `runtime.index.prefix` op (POST) updates the index for a changed prefix. Observable: the incremental index update instead of a full rebuild.

**index/scan - workspace scan**
Intended behavior: the `runtime.index.scan` op (POST) scans the workspace and (re)builds the index, also at server init and on watcher events. Observable: the scanned file/chunk counts.

**index/hie - project-state block**
Intended behavior: the `runtime.index.hie` op (GET) serves the project-state block (Hierarchical Index Extension) from the workspace index. Observable: the project-state text block; live `RLM_LIVE_OK`/`llm_map` in the round receipt.

**index/coverage - index coverage**
Intended behavior: the `runtime.index.coverage` op (GET) reports the coverage of the last index read (sources and bytes examined). Observable: the coverage numbers.

**rlm/exec - RLM program**
Intended behavior: the `runtime.rlm.exec` op (POST) executes an RLM program (`llm_query`, `llm_map`) against the workspace. Observable: the program output; live `RLM_COV_OK` in the round receipt.

**mcp - MCP host**
Intended behavior: the `runtime.mcp` op (GET and POST) reports the MCP host state (`native_host`, `canonical_schemas`, `native_server`) and performs MCP actions such as `rpc`. Observable: MCP status plus action results; covered by `test-mcp-native-host`.

**cpu/models - CPU model workers**
Intended behavior: the `runtime.cpu.models` op reads (GET) and controls (POST) the CPU-only helper models that run beside the primary model - the embedding, reranking and small-reasoning workers. GET lists each worker (model, path, loaded state, context, device, whether the iGPU is used, last error) and the model files available under the models directory (`available_models`). POST takes `slot` (`embed`, `rank`, `reason`), `action` (`set`, `load`, `unload`) and, for `set`, `path`: it validates the file (a `.gguf` inside the models directory), swaps or frees that slot under its own mutex, and returns the fresh state; a bad slot, action or path is a 400. Every helper context selects the CPU backend with zero GPU layers, so the primary model keeps the GPU. In the chat UI, Settings -> CPU models shows the three cards with a model picker and the same actions. Covered by `test-cpu-embedding-retrieval` (71 checks).

**features - feature registry**
Intended behavior: the `runtime.features` op (GET and POST) lists registered features and their state (GET) or toggles/configures one (POST). Features are off unless enabled; the registry is always readable. Observable: the feature list and state changes.

**features/status - feature status**
Intended behavior: the `runtime.features.status` op (GET and POST) reads one feature's detailed status and writes its runtime status. Observable: the per-feature status object.

**features/trigger - feature trigger**
Intended behavior: the `runtime.features.trigger` op (GET and POST) fires a registered feature trigger on demand. Observable: the trigger receipt.

**prompt-compiler - prompt compiler**
Intended behavior: the `runtime.prompt-compiler` op (GET and POST) renders the prompt tail context and the standing-order sections (GET status, POST compile). Observable: the compiled prompt sections; covered by `test-prompt-compiler`.

**triggers - triggered agents**
Intended behavior: the `runtime.triggers` op (GET and POST) manages the trigger scheduler - schedules, file watches and external events that start agent missions - with a timer thread and per-mission durable records. Observable: scheduled missions firing; covered by `test-triggered-agents`.

**hooks - hook bus**
Intended behavior: the `runtime.hooks` op (POST) registers and fires runtime hooks. Observable: hook registrations and their invocations; covered by `test-hook-bus`.

**capability-pack - capability pack**
Intended behavior: the `runtime.capability-pack` op (POST) loads a capability pack (tools, skills and manifests) into the runtime. Observable: the newly available capabilities; covered by `test-capability-pack`.

**personas - persona adapters**
Intended behavior: the `runtime.personas` op (GET and POST) lists and switches persona adapters, including adapter-backed personas. Observable: the active persona and its adapter; covered by `test-persona-adapters` (72 checks).

**skills/route - skill router**
Intended behavior: the `runtime.skills.route` op (POST) routes a request to a skill from the catalog by embedding similarity, with each matched skill's rating exposed. Observable: the selected skill and score (measured paraphrase cosine 0.911 on the shipped catalog).

**skills/catalog - skill catalog**
Intended behavior: the `runtime.skills.catalog` op (GET and POST) reads or reloads/updates the skill catalog. Observable: the catalog entries; covered by `test-skills-runtime` (104 checks).

**skills/resource - skill resource read**
Intended behavior: the `runtime.skills.resource` op (POST) reads one declared skill resource, bounded by the skill manifest's `allowed_paths` (outside paths are denied). Observable: the resource text or a denial.

**skills/script - skill script execution**
Intended behavior: the `runtime.skills.script` op (POST) runs a registered skill's script through the script executor; it refuses when the manifest's `allow_script_exec` is false, before the executor. Observable: script output or a pre-execution refusal. Inside an LPAC, a positive PowerShell run is limited by the sandbox (ETW session creation is denied).

**skills/author - skill authoring**
Intended behavior: the `runtime.skills.author` op (POST) stages a new skill proposal (`content_sha256` listed), then requires explicit review and admission. Observable: a staged proposal and its review state; covered by `test-skill-authoring-*`.

**skills/macro - skill macros**
Intended behavior: the `runtime.skills.macro` op (POST) manages skill macros (candidate creation, listing, promotion) against the desired `profile_id`. Observable: macro candidates and their promotion; covered by `test-skill-macro-*`.

**skills/shootout - skill shootouts**
Intended behavior: the `runtime.skills.shootout` op (POST) runs or records skill shootouts with actions `status`, `record`, `ratings`, `model_rating`, `recommend` and `finish`; the measured ratings feed skill routing. Observable: ratings and recommendations; covered by `test-skill-rating-http`.

**tools/evolve - guarded tool evolution**
Intended behavior: the `runtime.tools.evolve` op (POST) drives the guarded self-evolving tool loop (discover, replay, review, promote). Observable: the evolution stages and the promoted tool; covered by `test-tool-evolution` (58 checks).

**board - model board**
Intended behavior: the `runtime.board` op (GET and POST) manages the model board of router mode: members are selected and run one at a time (load, generate, unload) with the main model restored before returning. Observable: the board run result and member list; a live 3-member board was exercised.

**argus - Argus missions**
Intended behavior: the `runtime.argus` op (GET and POST) drives the Argus mission runtime - mission lifecycle, role capability table, reviewer-only admission, governments and sweeps. Observable: mission records and outcomes; `test-argus-mission` 110 checks, `test-argus-government` 268.

**roundtable - Round Table mode**
Intended behavior: the `runtime.roundtable` op (POST) runs several roles over one request and reports the winner and pairwise agreement. Observable: a winner and an agreement score (live: two roles, agreement 0.0819, selected answer is the resident's).

**dream - maintenance dream pass**
Intended behavior: the `runtime.dream` op (POST) runs the maintenance pass: renders the prompt tail context, exports the mirror and consults the definition-of-done promotion state before promoting.

## Safety

**approvals - approval queue**
Intended behavior: the `runtime.approvals` op (GET and POST) lists actions waiting for confirmation and approves or denies them. Observable: the queue and its resolution; covered by `test-approval-queue`.

**taint - taint tracking**
Intended behavior: the `runtime.taint` op (GET and POST) marks untrusted content and tracks the sinks it reaches. Observable: taint labels on content and sink decisions; covered by `test-taint-tracking`.

**probes - hidden probes**
Intended behavior: the `runtime.probes` op (GET and POST) exposes the internal verification probes. Observable: the probe results; covered by `test-hidden-probes`.

**safety/confirm-key - two-key rule, key half**
Intended behavior: the `runtime.safety.confirm-key` op (POST) is the key half of the two-key rule for destructive actions: the grant is single-use and scoped to the action and target. Observable: a one-time authorization or a refusal; covered by `test-two-key-rule`.

**safety/confirm-owner - two-key rule, owner half**
Intended behavior: the `runtime.safety.confirm-owner` op (POST) is the owner half of the same gate. Observable: the second authorization needed before a destructive action proceeds.

**standing-orders - standing orders**
Intended behavior: the `runtime.standing-orders` op (GET and POST) manages durable policy rules that are checked on the tool path and on the final-response path. Observable: the installed orders and their effects on tool/response decisions; covered by `test-standing-orders`.

**springdrift - normative safety runtime**
Intended behavior: the `runtime.springdrift` op (GET and POST) evaluates the compiled-in normative axioms (with a SHA-256 root) deterministically over the request and keeps a bounded case memory; ambient facts are sampled at decision time. Observable: SAFE/VIOLATION decisions naming the axioms, with admitted cases; covered by `test-runtime-safety-http` (`test_springdrift_normative_cases`).

**definition-of-done - completion gate**
Intended behavior: the `runtime.definition-of-done` op (GET and POST) manages the definition-of-done state that the completion path consults: a task cannot finalize while its DoD is incomplete. Observable: the DoD state and the final-response guard; covered by `test-definition-of-done`.

## Training and self-improvement

**self-training - idle self-training**
Intended behavior: the `runtime.self-training` op (GET and POST) drives the idle training loop (collect, export, train handoff, serve, log) with a verification gate and idempotent ticks. Observable: the loop state and its log; covered by `test-runtime-safety-http`. The shipped trainer is a stub - no weights are produced in this path.

**pivot - PIVOT trajectory refinement**
Intended behavior: the `runtime.pivot` op (POST) refines an agent trajectory into an improved one (catalog #1189). Observable: the refined trajectory; covered by `test-pivot-refinement`.

## Client integrations

**msty-auto-load - Msty managed auto-load**
Intended behavior: `Setup-Msty.cmd` patches Msty to install managed local-model auto-load hooks and durable chat identity, so that selecting the registered local model starts it through the launcher, which owns the preset and the server lifecycle. Observable: the model starts when it is selected in Msty and the conversation identity survives restarts. Status: the hooks validate read-only (`Test-MstyHooks.cjs`, 346 checks); the live runtime swap was not driven headlessly.

**opencode-provider - opencode BeeLlama provider**
Intended behavior: `providers.beellama` in `opencode.json` declares an OpenAI-compatible provider (`@opencode/ai/providers/openai-compatible`) with `baseURL` set to the launcher URL and 36 preset aliases, each with 262,144 context, 32,768 output and tools enabled. Observable: the BeeLlama models are selectable in opencode and answer through the launcher.

**browser-extension - BeeLlama Runtime Connector**
Intended behavior: the Manifest V3 side-panel extension in `tools/browser-extension\` calls the server with the configured URL and bearer token, and the server CORS-allows extension origins. Observable: side-panel chat, translate selection, describe screenshot and a runtime card that reads `GET /v1/runtime` and runs `op=status`.

**generic-client - any OpenAI-compatible client**
Intended behavior: any client speaking Chat Completions against the launcher URL is served by the same runtime, which supplies SSD prefix save/restore, the archive, 85% compaction and transcript-derived rolling identity; the client supplies tools, persona and skills. Observable: identical native memory behavior without an adapter.

## Coverage

These entries are exactly the 84 ops of `runtime_op_routes()` (84 unique base paths, 109 method combinations, verified by extracting them from the source and checking each appears in this document). Ops whose behavior is not documented elsewhere in the tree are specified only at the level the code shows (registration, methods, handler area) - no capability is claimed beyond that.
