# Using SSD cache, memory archive and automatic compaction

The v0.2.5.2 Windows runtime automatically archives received conversation material,
retrieves relevant evidence and compacts the working context when needed.
Compatible SSD checkpoints can restore matching token prefixes after restart.
Keep the persistent data directory and send the conversation history on follow-up
requests. New or changed prompt tokens still require evaluation.

Start with the [Windows installation guide](install.md). Extract the complete
v0.2.5.2 ZIP, run Start-RDNA2.cmd, choose a preset and select the matching local
model files. Keep the launcher open. Use its printed API URL and model ID when
connecting a Chat Completions client.

## Everyday use

1. Extract the complete Windows package to a writable location, run `Start-RDNA2.cmd`, and select the model and its files. The portable launcher normally serves `http://127.0.0.1:8080`; use the address printed by your launcher. Protected Msty normally uses port `11454` instead. To use the UI from a phone or another device, start the launcher with `-Lan -ApiKey <key>` and open `http://<PC-IP>:<port>/` there (see the phone/PWA section of the integration guide).
2. Chat in the browser UI or connect a supported OpenAI-compatible Chat Completions client. Keep using the same conversation and persistent data directory. Clients should resend the transcript on follow-up requests.
3. Send document text, attach documents through a client that extracts their text, or let a real filesystem/execution tool read files into the conversation. Content must reach the runtime to be archived: a filename alone does not import the file, and a repository is not automatically indexed merely because it exists on disk.
4. Continue the task normally. Compatible cached prefixes are reused; the native archive captures originals, and automatic compaction bounds the working prompt at safe request/tool-result/document boundaries.
5. To recall something, be specific: “Find the earlier valve pressure limit, quote its temperature caveat exactly, and include the source ID.” The native retrieval pass selects relevant archived evidence for the request. If exact source inspection is needed, use the search/get APIs below.

There is no special "save memory" phrase. The archive retains original messages, tool calls/results and received document material; it is separate from a summary and from the KV cache. A model can still answer incorrectly, so use the original source when an exact number, path or caveat matters.

## Extended runtime tool surface and read-only telemetry

The runtime exposes an **opt-in** extended tool manifest and a read-only telemetry surface. Nothing here changes the default tool manifest, the pinned tool-schema hash, or the archive/cache behavior.

| Server flag | Effect |
| --- | --- |
| `--runtime-extended-tools` | Injects the extended runtime tool manifest into chat requests. Without it the manifest stays at the default set. `LLAMA_RUNTIME_EXTENDED_TOOLS=1` remains supported for existing launch scripts. |
| `--runtime-extended-tools-allow-compile` | Permits the `compile_and_load_extension` capability. It is **refused** without this flag. It compiles and loads a native DLL into the server process, so it also requires a C++ compiler on `PATH` and a dual-key confirmation. |
| `--runtime-extended-tools-allow-ipc` | Permits the `ipc_dispatch` capability over the runtime shared-memory bus. It is **refused** without this flag and requires a dual-key confirmation. |

The extended handlers are `mmap_file` (bounded read of a workspace file), `ipc_dispatch` (one checksum-verified shared-memory round trip), `record_audio` (bounded PCM capture, returned as a digest plus peak/RMS), `compile_and_load_extension` (compile, load and invoke a native extension, after a static AST pre-check) and `spawn_agent` (a bounded delegated turn in an isolated scope). `spawn_agent` **refuses** with `subagent_backend_unavailable` unless a model-backed sub-agent backend is registered; it never returns a fabricated answer. `ipc_dispatch` and `compile_and_load_extension` are destructive-class actions: the dual-key grant is required and is consumed on use.

The runtime surface is one path. `GET /v1/runtime` returns the index of every op as `{op, methods, args, summary}`, and an op is selected with `?op=<name>`:

- `GET /v1/runtime?op=status` — the effective runtime tool policy (`extended_tools_enabled`, `allow_compile`, `allow_ipc`, `subagent_backend_available`), the preflight telemetry block, the recent RAM-guard decision ring and the scheduling-backoff state.
- `GET /v1/runtime?op=telemetry` — memory, DXGI VRAM, DVFS phase, game-mode state, cascade routing statistics and the guard decisions.
- `GET /v1/runtime?op=guard` — the guard status, its decision ring and the game-mode state.

The same ops take arguments through `POST /v1/runtime` with `{"op":"<name>","params":{...}}` (flat fields are forwarded too); the index lists each op's methods, and `status`, `telemetry`, `guard` and `capabilities` are GET-only.

The preflight block states explicitly which privileged host operations are **not** performed: GPU clock writes and foreign-process suspension are reported as unavailable to an unelevated process, and memory-priority adjustment is limited to a non-crashing priority change that never demotes node/python/llama-server and never applies a job commit cap. Activation steering is a real residual-stream graph hook, not a preview: the hub validates the vector geometry and the hook is applied at the next generation boundary (see `server-runtime-hub.cpp` and `build_steering()` in `src/llama-graph.cpp`).

`GET /v1/runtime?op=capabilities` lists every runtime tool with its capability class, whether a dispatcher is implemented, and whether a dual-key confirmation is required.

## Activation steering (CAA-style)

The runtime can add a steering vector to the residual stream at a chosen layer **inside the forward pass**, the way Contrastive Activation Addition does. This is a real graph operation (`ggml_add` on the residual stream at the selected layer), not a preview.

| Property | Behavior |
| --- | --- |
| Where it applies | From the **first generated position** onwards. The prompt rows are never steered, so the reusable prefix and its KV entries stay **byte-identical** to an unsteered run. |
| Cache reuse | Preserved. The prompt KV state is byte-identical with steering installed (measured: 104,036 bytes, zero difference), and the snapshot identity carries the steering generation so a snapshot written under one steering configuration is never restored for another. With **no** steering the snapshot identity is byte-identical to the unsteered runtime, so an existing cache stays valid. |
| Model settings | Nothing is changed: context, KV precision, output length and every other model setting are untouched. |
| Default | **Off.** No steering vector is installed unless one is registered. |
| API | `POST /v1/runtime` with `{"op":"steer"}` and `model_tag`, `task_tag`, `layer_index`, `strength` and `vector` (length = the model embedding size). A wrong-sized vector or an out-of-range layer is refused and the previous state is kept. |

Supported model families: Llama, Qwen2, Qwen3, Qwen3.5 and GLM4. The vector is applied to the residual stream after the feed-forward block of the selected layer.

## Reasoning defaults and saved state

For a new chat, the runtime chooses the highest distinct reasoning effort supported by the selected model's chat template. A template with an on/off control uses thinking on. Models without a detected control use their own template behavior. The packaged Qwen4-35B-A3B catalog request specifies `reasoning_effort: "xhigh"` with thinking enabled. The exact GGUF's embedded template accepts `low`, `high`, and `xhigh` and defaults to `high` on its own.

The portable launcher's browser UI can omit reasoning settings and rely on native selection. A client can also send an explicit supported `reasoning_effort` when starting a chat. For Qwen4, use `off` or `none` to disable thinking. The output cap and reasoning budget remain separate controls.

Existing conversations retain their pinned reasoning options and archived records. Historical qualification receipts preserve the settings used for each run. A new effort can change the rendered prompt. SSD reuse requires a compatible token prefix.

## What happens automatically

| Feature | What you do | What the runtime does |
| --- | --- | --- |
| SSD cache | Continue the conversation with the same compatible setup. | Saves and restores setup, turn, interval and rolling-history checkpoints; evaluates new or changed tokens. The snapshot identity carries the model, the adapter set and scales, and the steering generation (the environment lock): a changed identity is a validated miss, never a wrong restore. Context checkpoints are spaced at least `--checkpoint-min-step` tokens apart (default 8192, 0 = no minimum). |
| Archive | Supply messages, extracted document text and tool results. | Durably captures originals and source identities before prompt projection/compaction. |
| Retrieval | Ask about earlier material using distinctive terms, IDs or the exact subject. | Searches the conversation archive and adds selected evidence to the working prompt. Manual source retrieval remains available. |
| Compaction | Keep working, including within a long tool-using turn. | Triggers at 85% of effective context or earlier for output allowance, retains the static setup, and processes bounded document/tool material at safe boundaries. |
| Restart continuity | Retain the persistent data directory and reopen the same chat/transcript. | Reopens the archive and restores compatible SSD state. Changed model/runtime/prefix identities can require a rebuild. |
| RAM budget (`-cram auto`) | Pass `-cram auto` (presets may already do it). | Measures the budget at launch and follows live free RAM: shrinks immediately under pressure (to `(free - reserve)/2`, demoting cached prompts through the SSD spill path), grows slowly in 64 MiB steps with headroom, and never goes below its floor (64 MiB observed). An explicit `-cram N` caps it; `-1` means no limit and `0` disables it. |
| KVarN precision tails | Configure a tail, e.g. `--kv-tail-tokens 512`. | Keeps the newest attention-visible entries exact in F16/BF16 while the rest of a quantized (standard or KVarN) cache stays compressed; source selection is per query and the body and tail share one FP32 softmax. Off by default (0). |
| Media cache | Attach the same screenshot, image or video again. | Skips the encoder for repeated media: chunks are keyed by encoder id, content id, ordinal and shape, and a changed image misses. When the prompt cache already serves the exact repeat no encoder runs at all (measured 282/276 ms vs 2068 ms for the first encode). |
| Radix prefix hint | Continue a chat whose prefix matches an earlier chat's. | A verified radix prefix match sets a cross-chat restore hint, which widens the set of durable chains that are tried. The snapshot metadata and the exact token prefix are still validated before any state is used, so a hint can only add a candidate, never accept one. |
| Computer-use indicator | Let the model use computer use, or watch the screen while it does. | While an action is active, a 6-px click-through blue border surrounds the screen and an orange "AI" agent cursor is drawn at every acted coordinate; the border hides after 5 s idle. The human cursor is saved before `SendInput` and restored afterwards. `LLAMA_COMPUTER_USE_OVERLAY=0` disables it; `LLAMA_COMPUTER_USE_BORDER_COLOR` fixes the border colour and `LLAMA_COMPUTER_USE_BORDER_RGB=auto` syncs it with the RGB software (OpenRGB on 127.0.0.1:6742, vendor registry fallback, blue default). |
| Reasoning defaults | Start a new chat. | Picks the highest distinct reasoning effort the model's chat template supports (thinking on for on/off templates) and pins it for that conversation; existing conversations keep their pinned options. A client can still send an explicit supported `reasoning_effort`. |
| CPU helper models | Nothing - they load on demand beside the main model. | Runs the embedding model (bge-small), the reranker (jina-reranker-tiny) and a small reasoning model (none shipped - pick one; 9,216-token context) as CPU-only sidecars while the main model stays on the GPU: they select the CPU backend, set `n_gpu_layers=0` and never use the iGPU. Paths default to the model directory; override each with `LLAMA_RUNTIME_EMBED_MODEL`, `LLAMA_RUNTIME_RERANK_MODEL` and `LLAMA_RUNTIME_SMALL_MODEL` (or `LLAMA_RUNTIME_MODELS_DIR`), list them in `<workspace>/cpu-models.json`, or pick a model in Settings -> CPU models, which sets and loads it in one step (or `POST /v1/runtime?op=cpu.models`). Status: `GET /v1/runtime?op=cpu.models`. Full guide: `docs/design/cpu-memory-workers.md`. |

Compaction is not an arbitrary mid-token edit: it is applied between generation requests and at supported tool/document processing boundaries. Unchanged causal prefixes remain reusable; a rewritten summary or newly retrieved excerpt still costs tokens to evaluate. Archived material outside the prompt does not occupy the model's context window.

### How to see what the runtime is doing

- `GET /v1/runtime` - the index of every runtime op with its methods, arguments and summary. Select one with the query form: `/v1/runtime?op=telemetry` (memory, DXGI VRAM, DVFS phase, game mode, cascade routing statistics and guard decisions), `op=status` (tool policy, preflight block, the RAM-guard decision ring and scheduling backoff) and `op=guard` (guard state and its decisions). Ops with arguments use `POST /v1/runtime` with `{"op":"<name>","params":{...}}`.
- `GET /v1/runtime?op=logs&feature=<f1,f2>&level=<trace..error>&after=<seq>&limit=<1..2000>` - feature-filtered runtime logs from the bounded in-process ring (`docs/rdna2/logs.md`); `DELETE /v1/runtime?op=logs` clears it. The Logs panel of the chat UI app (Settings -> Logs) shows the same records.
- `GET /props` - the server's model and runtime properties.
- Per-feature debug output through environment switches: `GGML_KVARN_DEBUG_ROUTES=1` (KVarN route selection), `LLAMA_MOE_CACHE_TRACE=<file>` (the selected experts of every MoE lookup, written as the binary `MCT1` trace), and `GGML_VK_PERF_LOGGER=1` (Vulkan per-op timings; `GGML_VK_PERF_LOGGER_FREQUENCY` sets the interval).

## Search and retrieve exact archived text

The runtime provides `POST /v1/memory/search` and `POST /v1/memory/get`. The following PowerShell example uses explicit IDs so manual retrieval targets exactly the same chat. Custom identity headers are not required for ordinary chatting; these IDs make this API example easy to reproduce.

Set the base URL to your running server. If you configured an API key, add its normal `Authorization: Bearer ...` header to these requests.

```powershell
$base = 'http://127.0.0.1:8080'
$model = (Invoke-RestMethod "$base/v1/models").data[0].id
$identity = @{
    provider_profile_id = 'archive-demo'
    conversation_id = 'valve-notes-1'
    branch_id = 'main'
}
$messages = @(
    @{ role = 'system'; content = 'Answer precisely and retain source caveats.' }
    @{ role = 'user'; content = 'Maintenance note: valve V482 has a 4.2 bar limit. Caveat: this limit applies only at 20 C with the supply isolated. Acknowledge the note.' }
)
$request = @{
    model = $model
    messages = $messages
    metadata = $identity
    temperature = 0.4
    max_tokens = 32768
}
$reply = Invoke-RestMethod -Method Post -Uri "$base/v1/chat/completions" `
    -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes(($request | ConvertTo-Json -Depth 20)))
$reply.choices[0].message.content
```

The real application normally supplies its own system prompt/persona/tools. This small demo is a usage example, not a benchmark profile or a replacement for saved presets.

Search that chat's archived originals:

```powershell
$search = @{
    profile_id = 'archive-demo'
    conversation_id = 'valve-notes-1'
    branch_id = 'main'
    query = 'V482 pressure limit caveat'
    limit = 4
}
$hits = Invoke-RestMethod -Method Post -Uri "$base/v1/memory/search" `
    -ContentType 'application/json' -Body ($search | ConvertTo-Json)
$hits.results | Select-Object source_id, role, kind, byte_offset, text
```

Search returns relevant excerpts with `source_id` values. Retrieve a bounded range of one exact original:

```powershell
if (@($hits.results).Count -eq 0) { throw 'No matching source in this chat.' }
$get = @{
    profile_id = 'archive-demo'
    conversation_id = 'valve-notes-1'
    branch_id = $hits.branch_id
    source_id = $hits.results[0].source_id
    text_only = $true
    text_offset = 0
    max_bytes = 12000
}
$source = Invoke-RestMethod -Method Post -Uri "$base/v1/memory/get" `
    -ContentType 'application/json' -Body ($get | ConvertTo-Json)
$source.text
```

If `has_more` is true, send another get request with `text_offset = $source.next_offset`. Offsets are UTF-8 byte offsets, not character counts; use the returned offset rather than calculating one. The text-range endpoint caps each response at 16,000 bytes. Omitting `text_only`, or setting it to false, returns the original JSON payload instead; use ranged text for large sources.

Your app or MCP adapter can expose these endpoints as model tools. The native automatic retrieval pass does not depend on a separate memory skill, and writing a tool name in a prompt does not install that tool. Manual API retrieval returns data to the caller; to make the model reason over it, pass the selected excerpt back as a tool result or message, with its source ID.

## Continue after compaction or restart

Keep the same `metadata` IDs for this explicit-ID demo. Append the actual assistant reply and the next user message to `$messages`, then send another Chat Completions request. Do not replace the original transcript with an invented assistant answer. For an app-managed chat, reopen the chat normally and let the client resend its history.

Compaction changes only the runtime's active projection; it does not delete archived originals. Asking for a source by ID or retrieving a text range remains possible after older turns have left the working prompt. Supplying a new conversation ID intentionally scopes a different chat.

Working-state notes in the prompt are bounded views, with durable source and revision references for exact retrieval. The runtime keeps the complete state in the archive and replaces its own previous note during compaction, so repeated tool continuations do not accumulate full state records in the context window.

## Stop a resumable response

For a response identified by `X-Conversation-Id`, closing the HTTP connection alone leaves generation resumable. To stop it explicitly, use the same conversation ID:

```powershell
$conversation = [uri]::EscapeDataString('valve-notes-1')
Invoke-WebRequest -Method Delete -Uri "$base/v1/stream?conv_id=$conversation"
```

The native endpoint returns HTTP 204 and cancels that stream. A historical isolated Stop/restart check retrieved the assistant's partial text from the archive. An ordinary non-resumable request without a conversation ID cancels on disconnect. Archive persistence and live stream resumption are separate: a process restart does not preserve the live HTTP stream.

## Storage, backup and diagnosis

The portable launcher normally stores data beside the extracted package in `user-data`; if that location is not writable, it chooses a writable per-user fallback. Its archive is the `memory-archive` subdirectory. `LLAMA_MEMORY_ARCHIVE_DIR` explicitly selects the native archive location for manual server launches; without it, `LLAMA_CACHE/memory-archive` or the platform cache location is used. The launcher's `last-launch-environment.json` records its selected archive path.

For a simple consistent backup, stop the runtime and copy the **whole archive directory**, including the SQLite files and content blobs. Keep that persistent directory when upgrading, and preserve existing chat IDs/history. Copying only a summary or a single database file is not a full archive backup.

The archive, media cache, KV snapshot store, storage calibration, embedding indexes, and workspace time-travel history all default to **`0` (unlimited / disabled)** in `v0.2.5.2+`. Optional positive caps can still be configured via `max_file_bytes`, `max_model_bytes`, `reserve_disk_bytes`, `media_max_bytes`, `LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES`, `LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES`, `LLAMA_MEDIA_CACHE_LIMIT_BYTES`, `LLAMA_STORAGE_DISK_FLOOR_BYTES`, `storage_cap_mb`, `max_turns`, and `max_shadow_bytes`. The portable launcher explicitly exports `0` for the archive, media, and storage-calibration environment variables on launch. Physical disk space and storage-format integrity checks still apply.

For a missing result, first confirm that the original content actually reached this server, that you are searching the same profile/conversation/branch, and that the persistent archive directory has not changed. Inspect `source_id`/`branch_id` in search responses, archive capture/retrieval errors in server logs, and the response's native `timings.cache_source` / `cache_n` fields when supplied. `live`, `checkpoint` and `ssd` describe different reuse paths; a cached follow-up's prefill rate is not a cold-prefill benchmark.

[Implementation and measured scope](memory-archive-adapter-status.md) · [SSD streaming](ssd-streaming.md) · [Client integration](app-integration.md) · [Current model reports](../benchmarks/rx6800xt/all-model-qualification-2026-12-10.md).


## Historical qualification appendix

These records describe earlier candidate and component checks. Their findings
apply to the recorded builds and workloads. They do not establish qualification
of every client, protocol or the final packaged binary. Historical references shown as literal paths were not published in this snapshot and are relative to this document.

### Phase 4 status (2026-12-13)

The internal candidate at that checkpoint has focused live evidence for appended-tool cache reuse, correct cache invalidation after tool reordering, TTPE, repeated compaction with a stable setup boundary, and exact archive recall after restart. Its B1 Q8/Q8 SSSD check also restored transactionally after restart. These are specific verified behaviors, not a claim that every client/protocol or all master-plan gates are complete. See the full report, metrics, logs, JSON and charts (`../benchmarks/rx6800xt/phase4-live-handoff-2026-12-13/README.md`) and the current phase status (`../RDNA2-Integration-Progress.md#current-status--latest-live-handoff-2026-12-13`). Older dated checkpoint text below remains historical; do not repeat a scenario whose current-candidate receipt is linked above.

#### Candidate status at that checkpoint

The then-unreleased Phase 4 candidate has passed isolated B1 Q8/Q8 checks with the full recorded persona, skills, and 134 tool definitions. The checks exercise repeated compaction, frozen-layer persistence, branch isolation, explicit Stop and archive retrieval after restart, and model-generated `archive_search` and `archive_get` calls. The latest strict recall run returned all five values and caveats verbatim and restored 32,497 tokens from SSD after restart. Its receipt records the selected original sources and excerpt hashes, and the model prompt contains those excerpts. Cache hits are subject to available system RAM and disk admission. Phase 4 and the real-preset system tests remain open. Functional evidence (`../benchmarks/rx6800xt/phase4-bounded-state-2026-12-12/README.md`)

The dated checkpoint descriptions below retain their original qualification scopes. Their pending-status statements are historical where superseded by this current status or a later linked report. In current source, streamed and buffered native archive-tool responses share per-choice continuation handling; the old choice-zero wrapper and fixed twelve-round limit are superseded. The first full rolling export is queued for model idle time after completion metadata is durable, with durability barriers before state-destructive work.

#### Earlier component checkpoints

The current unreleased Phase 4 candidate gives document-processing calls their own runtime-owned cache scope; clients need no worker-specific configuration. Matching setup can be shared, while each worker's rolling/interval state and each user chat remain isolated. Cache-readiness or inspection errors return explicit failures rather than silently switching cache roots or rebuilding a known reusable prefix. These paths have model-free component coverage; exact-build live-model qualification remains open. Current scope and evidence (`../benchmarks/rx6800xt/phase4-worker-cache-2026-12-12.md`).

The native-message follow-up (`../benchmarks/rx6800xt/phase4-native-wire-2026-12-12.md`) preserves internal tool arguments before client-protocol serialization and fixes buffered Chat SSE dropping additional choices. It is an unreleased, model-free component checkpoint; hidden-tool multi-choice continuation and true live streaming remain unfinished. No new model speed measurements were taken.

The latest source/component checkpoint (`../benchmarks/rx6800xt/phase4-protocol-stop-2026-12-12.md`) extends stopped-output journaling to internally collected completions and document-worker envelopes. Engine partial delivery preserves the client's requested JSON/stream mode, raw final content and token metadata. Document attempts must be durable before fallback; note write refusal prevents continuation. Public archive-skip/internal-worker headers cannot impersonate the native worker or disable an ordinary chat's archive/cache metadata. These changes are unreleased, with no model loads or installed-setting changes. Hidden archive-tool rounds still buffer client SSE; live streaming qualification remains open.

The unreleased CPU chain-storage comparison (`../benchmarks/rx6800xt/phase4-chain-performance-2026-12-12.md`) records the later synthetic read/write correction, with PNG/SVG and exact samples. Authenticated block caching avoids hashing the same immutable block for every small metadata read; cancellation and checksum validation remain active. Stopped multi-choice output is captured separately per response choice, with its own citations and exact captured tool fragments. Completion metrics form one request receipt. RAM-refusal receipts record the memory available when that exact request was denied, and retries reject changed metrics. These are source/component results; live protocol and inference gates remain unrun under the no-model instruction. Phase 4 is not closed.



#### Unreleased Phase 4 candidate: model retrieval and citation receipts

The current candidate injects `archive_search` and `archive_get` from the first request and executes them within the runtime. A separate client plugin or MCP handler is not required for those two tools. Keep the original transcript/identity as described above; retrieved source text carries its archive ID. The released v0.2.3 API examples above remain separate from this candidate's additional behavior.

When the visible answer includes an `evt-` or `aux-` source ID, the runtime checks that the source belongs to this chat/branch and its archived bytes match SHA-256. `X-Llama-Citation-Id` identifies the report; `X-Llama-Branch-Id` identifies the branch actually used. The answer text is not rewritten. Reports include `verified` or `unverified` per source, counts, and a hash for verified sources. This verifies source integrity, not the truth or reasoning of the answer.

For the explicit-ID example above, capture response headers when sending the request, then query the report:

```powershell
$reply = Invoke-RestMethod -Method Post -Uri "$base/v1/chat/completions" `
    -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes(($request | ConvertTo-Json -Depth 20))) `
    -ResponseHeadersVariable replyHeaders
$citationQuery = @{
    profile_id = 'archive-demo'
    conversation_id = 'valve-notes-1'
    branch_id = @($replyHeaders['X-Llama-Branch-Id'])[0]
    operation_id = @($replyHeaders['X-Llama-Citation-Id'])[0]
    choice_index = 0
}
$verification = Invoke-RestMethod -Method Post -Uri "$base/v1/memory/citations/status" `
    -ContentType 'application/json' -Body ($citationQuery | ConvertTo-Json)
$verification.receipt
```

A streaming response supplies the operation header before completion; the report is available after its output is archived. `found: false` means that this operation/choice has no persisted report yet or does not exist in the requested scope. Preserve the scope and operation ID when polling. Completed native Chat Completions SSE was verified live; other protocol and stopped-partial receipt paths are not yet live-qualified.

#### Inspect automatic compaction

For a buffered reply, use `X-Llama-Compaction-Id` and `X-Llama-Branch-Id` to look up its receipt. A tool-capable SSE response can announce a receipt after its headers have been sent. Read a raw SSE line beginning with `: llama-compaction ` and parse the JSON that follows. The notice gives the profile, conversation, branch and compaction ID, with zero-based choice and round numbers. Standard SSE decoders ignore comments and continue processing their usual response events.

Send the four ID fields to `POST /v1/memory/compaction/status`. Omit `compaction_id` to read the latest receipt for a known branch. A prepared receipt becomes completed, stopped or failed as the turn settles. Use the completed receipt for token counts, archived source IDs, the trigger and measured cache reuse.

The candidate also retains document-worker attempts, including rejected output, reasoning and errors, before using a fallback. A derived chunk note's `worker_attempt_source_id` points to that diagnostic event for exact retrieval. Rejected worker text is evidence of what the worker attempted, not validated document facts; inspect `outcome.accepted` and `outcome.error`.

See worker journal and citation measurements (`../benchmarks/rx6800xt/phase4-worker-journal-citations-2026-12-12.md`) for settings, binary hashes, cache reuse and current limits.

#### Additional unreleased runtime candidate behavior

The current unreleased candidate seals completion metadata before the final response, then schedules the first rolling native export during actual model idle time. A pending export must be flushed before state-destructive mutation, sleep, or managed-worker unload; a following request can wait at that durability barrier. Failed idle exports remain pending for bounded retry. This does not promise zero added latency or preservation of the newest snapshot after a forced process kill. Existing synchronous durability is retained where required by those barriers.

Exact working state v2 stores immutable, source-linked values in chunks and exposes only a bounded prompt preview. Native `archive_get` can retrieve exact paged entry values and head/page JSON. Publication verifies source provenance and any declared verbatim source slice; derived tool-activity records retain their source link. Indexed chunk reads verify requested-page integrity without rereading the complete original on every page. This adds auxiliary archive records without changing the archived message schema. Staged derivations that have not become the current head remain in append-only storage and count against quota if publication later fails. This is current-candidate behavior, not a deployment or full Phase 4 qualification claim.

Native snapshot chains bind frame metadata and block references in atomic nodes, including reuse after snapshot shrinkage. Windows component checks pass for extended paths, scoped sharing, cancellation, active-reader protection and reclamation. Archive drafts are available only for explicitly configured `ngram-cache`, with normal target verification and no default change. Advisory records use completed engine telemetry and cannot change presets; missing KV-byte, offload and volume measurements remain `not_recorded`. See the component report, exact hashes, PNG and SVG (`../benchmarks/rx6800xt/phase4-idle-storage-2026-12-12.md`). Cleanup is workspace-admitted and bounded; unknown/unindexed objects remain quota-accounted, and POSIX cleanup is disabled. The later B1 functional runs add native chain/checkpoint reuse evidence; they do not establish draft quality, idle-retry performance or the remaining Phase 4 gates.

#### Unreleased candidate: repeat native file reads

With the native `read_file` tool enabled (`--tools read_file`), `POST /tools` automatically checks for a previously archived result. Use the same profile, conversation and branch, and pass the project's working directory in `X-Tool-Cwd`:

```json
{"tool":"read_file","params":{"path":"notes.txt","start_line":1,"end_line":100}}
```

`X-Llama-Tool-Replay: hit` means the runtime returned the exact stored response after checking the file's current SHA-256. `miss` means it executed the native read and durably recorded the attempt. A changed file, different raw request bytes, response type, working directory or chat scope cannot reuse the old result. Failed reads are journaled but never become replay hits. Archive integrity and write failures fail closed.

This integration covers the reviewed local native `read_file` implementation inside its effective working directory. Commands, writes, remote/isolate tools and arbitrary client-executed MCP calls do not enter this replay path. The native route fixture verifies result reuse, changed-file invalidation, a new tool-handler instance, scope isolation and repeated failed reads without loading a model.

The candidate's bounded flight recorder also writes metadata-only anomaly receipts to the archive. It excludes prompt text and tool arguments. See recorder component evidence (`../benchmarks/rx6800xt/phase4-flight-recorder-2026-12-12.md`); these checks do not qualify the entire runtime lifecycle.

#### Unreleased candidate: native archive response orchestration

Tool-capable buffered requests now use the same independent-choice orchestration as streaming requests, collecting native results without SSE conversion. Progressing retrieval is no longer stopped merely for reaching twelve rounds; repeated unchanged result cycles are guarded. New child branches can read the trusted parent's durable snapshot and publish their own head. A known required compatible prefix that cannot be restored is an explicit error rather than a shorter silent rebuild.

Buffered native diagnostic fields carry `X-Llama-Native-Metadata-Scope: final_engine_turn_per_choice`: logprobs/timings describe each final native turn, while usage aggregates hidden rounds. Single-choice `tool_choice: none` retains the direct native response path. The current B1 functional follow-up verifies actual native dispatch of both archive tools, including durable argument/result receipts. The earlier component report (`../benchmarks/rx6800xt/phase4-unified-archive-2026-12-12.md`) retains its original binary identity and scope; it is not an all-client qualification.

#### Earlier streaming checkpoint

Send an ordinary streaming Chat Completions, Responses or Anthropic request with its normal message history. The native candidate handles its own `archive_search` and `archive_get` calls internally while streaming visible text and reasoning. Each response choice has an isolated archive branch. `X-Llama-Branch-Choices` returns a JSON array of `{index, branch_id}` mappings; `X-Llama-Branch-Id` names choice zero. If explicitly selecting a branch on a later request, use that choice's `X-Llama-Branch-Id` value along with the same conversation/profile scope. Headerless clients continue to send the selected raw transcript for anonymous lineage matching.

Hidden call results and the continuation projection must be durable before the runtime requests another model turn. Stop and failed continuations retain known output; archive admission/read failures are explicit errors. This path has passing model-free component checks and a successful native HIP build, but no live-model qualification of this exact bridge. At that checkpoint, non-streaming hidden tools remained on the earlier buffered path. See the candidate report and limits (`../benchmarks/rx6800xt/phase4-live-archive-stream-2026-12-12.md`).

