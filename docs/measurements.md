# Measurement methods and scope

## Primary reported metrics (owner policy, 2026-12-14)

**Decode tok/s and cold-prefill tok/s are the primary metrics** for every runtime measurement, and every result must state them separately with the exact model, preset, context and binary identity. A cache hit is not a decode speed, and a warm run is never reported as cold prefill. Secondary metrics (TTFT, draft acceptance, cache tokens) accompany them but never replace them.

## Host and software provenance

- GPU: AMD Radeon RX 6800 XT, gfx1030 / RDNA2, conventional 16 GB VRAM label.
- CPU: AMD Ryzen 7 7800X3D, eight physical cores / 16 logical processors; eight logical processors allowed for the measured application/runtime/tool processes.
- System RAM: conventional 16 GB label. Windows NT 10.0.26300.0, build 26300. GPU driver version was not recorded in this public artifact.
- Caller: Msty Studio 3.0.1 (product version 3.0.1.0; file version 3.0.1), private native client integration. Client code/bundles and private inputs are not distributed.
- Native base commit: `6e10ebe3a87e712911b7c9e0f9f36d7abd2a3552`, plus local patches represented by the publication's source receipt.
- Measured current HIP DLL SHA-256: `f0f99740f37fb732be6ff19ab7f030536adb30c6000240046eac51dd8fc5f717`.
- Measured current server implementation DLL SHA-256: `3d56e1e665c23ebab75d836dd6204ef06df3113d96a8ae9c6f533283ccb34ae2`.

These binary identities describe the measured setup. No claim is made that a release-CI-only commit, a clean upstream checkout, another driver or another host produces the same timing. Earlier tools-only data is a separate historical baseline; one initial-build request in its raw count table is explicitly historical, not a same-build speed comparison.

## Inputs and commands

Exact model filenames and weight/K/V quantization are listed in the [observations JSON](../benchmarks/rx6800xt/observations.json). The common native settings and per-model overrides are documented in [presets](presets.md); [build instructions](build-windows-hip.md) describe the native source configuration. Paths in those examples are portable placeholders, not the original machine's directories.

The accepted cache requests used an actual system message plus a fresh user message, 123 function definitions, `parallel_tool_calls:false`, `tool_choice:auto`, `cache_prompt:true`, maximum output 32,768 and the recorded sampler values. Image-capable cases attached an image; text models did not. Each model was unloaded before the fresh restore. The complete static setup was restored before the changed user request.

The private system message consisted of an enabled persona, enabled-skill discovery metadata/loading instructions and the normal configured tools. Persona text/identities/hashes, skill identities/bodies/hashes, raw requests, schema definitions, API credentials and original paths are intentionally absent from this export. Accordingly these are **honest observations, not a bit-for-bit reproducible public prompt benchmark**. The supplied independent [cache](../prompts/cache-probe-template.txt) and [workflow](../prompts/workflow-template.txt) templates preserve test intent with synthetic placeholders. They are not the private measured prefix and must not be used to claim matching throughput.

## Modes and validation

| Mode | Evidence |
|---|---|
| Fresh enabled-cache miss | Six requests with zero cached tokens. SSD capture remains enabled and incurs its own work. |
| Fresh SSD restore | Six accepted requests from fresh model state. Actual cache source was SSD and cached tokens equalled the complete current setup boundary. |
| Fresh SSD disabled | **Not measured for the current complete setup.** No disabled-control numbers are inferred from initial misses. |

Each accepted request checked the current fresh response nonce; vision cases also checked the current image code. Actual formatted templates contained the complete system prefix. Public per-request counts obey total prompt = cached + newly processed prompt, and generated = reasoning + visible output. Prefix/tool/private identities were checked locally but are not published.

Two supplemental restores omitted or confused the requested nonce despite structural SSD restore and current-image recognition. They remain separate records with `response_adherence_verified:false`; they are not erased, counted as accepted responses, or used to assert stale cached state. A provisional run before the internal tool schema matched native SDK serialization is excluded from current observations.

## Resource and timing interpretation

All displayed memory uses decimal GB. Dedicated VRAM is the sum of valid Windows GPU model-process dedicated-memory counters, sampled about once per second. It does not include unrelated desktop applications' allocations. CPU and system RAM are matched to the same accepted request window, excluding earlier loading/selection. CPU averages are time weighted and normalized across the host's 16 logical processors; sample coverage is included. System RAM conservatively sums owned resident memory and GPU allocations in system RAM, which can overlap physical accounting. Private committed memory is not presented as resident RAM.

Request wall time includes the actual cache/probe request. Prompt-processing and token-generation rates come from native timed counters and count only newly evaluated prompt/output work, not cached tokens as if they were recomputed. Initial captures, fresh restores and multi-turn tool workflows are separate stages. Sampling can miss short peaks; no power, total-GPU-utilization or fully-populated-context claim is made.

## Earlier tools-only accuracy baseline

The earlier baseline used 122 native schemas without the active persona/skills system prefix. Each of six accepted cases completed four real dependent calls—two filesystem reads, arithmetic execution and page retrieval—followed by a checked final answer: 24 actual calls and 30 assistant requests. Four models also returned checked image information. No extra calls or repetition cancellation were observed in these accepted cases. This is one accepted challenge per model, not a general accuracy percentage. **The full workload was not rerun under the corrected complete setup.**

[Sanitized task checks](../benchmarks/rx6800xt/task-accuracy.json) · [Tools-only workflow CSV](../benchmarks/rx6800xt/tools-baseline.csv) · [41 earlier request token rows](../benchmarks/rx6800xt/prompt-token-details.csv)

## Public evidence IDs

Every observation has a stable, model/phase-based friendly evidence ID. The maintainer retains the private artifact mapping outside the distributed tree. Public IDs preserve correspondence between tables without exposing host paths, private prompts or credentials.

## 2026-12-14 measurement receipt - Radix prefix index (1109) on the preset sweep

- **Model and preset:** `NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf` with its shipped preset (`packaging/windows/presets/models.json`): context 750000, K/V `q8_0`, Flash Attention on, 8 CPU threads, `np=1`, `kv-unified=false`, checkpoint settings as preset.
- **Prompt:** system message plus one user message containing a repeated 80-sentence paragraph and a counting question; 2846 prompt tokens.
- **Cold prefill:** 2846 tokens in 4286.08 ms = **664.01 tok/s** (no cached tokens). A second cold sample (different prompt) measured 1626 new tokens at **611.36 tok/s** after a 1073-token setup prefix was restored.
- **Decode:** 64 tokens in 842.86 ms = **74.75 tok/s**. Warm repeat: 64 tokens at **75.57 tok/s** with 2842/2846 prompt tokens cached; the second sample decoded at **76.05 tok/s**.
- **Binary identity (final build, this run):** `llama-server.exe` SHA-256 `BEC3B1F5BB28DCE82A26A554683AF58A2A2601B67D3984828CF0FEE97A395746`; `llama-server-impl.dll` `E6A3902FC886846C9AEA5ED624123122D57B62F353B5E522521F228ED9B1BAEB`; `ggml-hip.dll` `54AE54652FDC8C28053A65EE99B128BA7BB1829AD086CF2690CA071AF12866BD`.
- **Scope:** one model, one prompt, one host. Decode and prefill are reported separately and neither number is a cache-hit claim. The same sweep exercised streaming, tools replay (`miss` then `hit`, identical receipt and body), Round Table (3 roles, agreement 0.611), grounded memory extraction and the `/v1/runtime` op endpoint. Embeddings and reranking were not exercised because this preset does not enable them (documented 501).

## 2026-12-14 measurement receipt - final preset metrics with the SSD cache active

- **Model and preset:** `NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf` with its shipped preset (`packaging/windows/presets/models.json`): context 750000, K/V `q8_0`, Flash Attention on, 8 CPU threads, `np=1`, `kv-unified=false`, checkpoint settings as preset.
- **Command:** `llama-server` with the preset arguments plus `--host 127.0.0.1 --port 11644 --no-webui --tools read_file --timeout 120`; SSD cache forced on with `LLAMA_AUTO_SSD_CACHE_POLICY` pointing at a temp policy JSON (schema 4, `incremental_pre_prompt_v1`) and `LOCALAPPDATA` redirected to a temp directory. `LLAMA_RUNTIME_WORKSPACE` was deliberately not set: workspace indexing of this large dirty tree is what wedged earlier sweeps at request admission while the GPU sat idle.
- **Prompt and sampling:** system message plus one user message containing 40 repetitions of a sentence and a question; 1988 prompt tokens; temperature 0, `max_tokens` 64.
- **Cold prefill:** 1988 tokens in 1688.05 ms = **1177.69 tok/s** (0 cached tokens).
- **Decode:** 63 tokens in 749.76 ms = **82.69 tok/s**. Warm repeat: 63 tokens at **82.51 tok/s** with 1984/1988 prompt tokens cached (1.3 s wall).
- **Features exercised in the same run:** streaming SSE response; tools replay (`read_file` first `miss`, second `hit`, identical receipt and body); `/v1/runtime` `runtime.index.prefix` op (1061-token branch reported); SSD storage saves logged throughout the run.
- **Binary identity:** `llama-server.exe` SHA-256 `E0002077D00BACF7586FFF0E9C028BBB51084DD38E7585CBB846FF67F5661E39`; commit `ee7d75722`, branch `phase4/archive-compaction`; ROCm 10.2.0 gfx103x on RX 6800 XT.
- **Scope:** one model, one prompt, one host. Earlier samples on the same source tree ranged 611-1306 prefill and 74.75-81.74 decode tok/s. Prefill and decode are native per-token counters reported separately and neither number is a cache-hit claim. The SVG/PNG summary is in `evidence/final-runtime-report-2026-12-14/`.

## 2026-12-14 measurement receipt - media embedding cache (1116)

- **Model and preset:** `MiMo-V2.6-Distill-Qwen-9B-Q8_0.gguf` with its shipped encoder `mmproj-mimo-v2.6-distill-qwen-9b-q8_0.gguf` (`packaging/windows/presets/models.json`). The encoder reports vision and video input; it reports no audio input.
- **Command:** `llama-server` with the preset arguments plus `--host 127.0.0.1 --port 11645 --no-webui --timeout 120`; SSD policy active through a temp `LOCALAPPDATA` and `LLAMA_AUTO_SSD_CACHE_POLICY`; `LLAMA_RUNTIME_WORKSPACE` not set.
- **Media and sampling:** the 43.8 KB `ui/apps/chat/tests/stories/fixtures/assets/1.jpg` fixture sent as an OpenAI `image_url` data URL; `max_tokens` 8, temperature 0.
- **Cold encode:** 6.28 s request wall (996 prompt tokens).
- **Repeat, RAM tier:** 1.15 s, media-cache `hits=1` (in-memory tier).
- **Repeat, SSD tier:** 1.75 s after a full server restart, `hits=1`, `memory_hits=0` - served from the SSD entry, not RAM.
- **Cache footprint:** one image entry stored 3,342,336 payload bytes as 3,114,179 disk bytes.
- **Binary identity:** `llama-server.exe` SHA-256 `201019E4ABB252088F5ADA3DFB7C708D5C9B0043FC9D979D852293F002F2AD15`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one image, one host. Wall times include text prefill and 8 decoded tokens; the encoder is what the cache removes. Audio was not exercised because the installed encoder reports no audio input; the audio path shares the same per-chunk cache code. The SVG/PNG summary is in `evidence/media-embedding-cache-1116-2026-12-14/`.

## 2026-12-14 measurement receipt - uncertainty-triggered retrieval (1130)

- **Model:** `qwen2.5-0.5b-instruct-q4_k_m.gguf` on the CPU server (8 threads), context 4096, `--ctx-checkpoints 8 --checkpoint-min-step 256`, temperature 0.7.
- **Setup:** SSD policy active through a temp `LOCALAPPDATA`; no `LLAMA_RUNTIME_WORKSPACE`; `--timeout 120`. The `uncertainty_retrieval` feature was patched at runtime to `sensitive_threshold = 0.01` nats and `cooldown_tokens = 0` to force the path; the shipped defaults are 2.0 nats and 64.
- **Prompt:** 20 repetitions of a paragraph naming `notes.txt` and build id `7f3a9c21`, followed by "List two file names and write 314159265358 exactly."
- **Observed loop:** the classifier reported identifier spans; the gate returned `retrieve` at entropy 0.1035 nats; an `auto_trigger` event was recorded; at the next request preparation `archive_search` returned 4 sources and 3567 bytes of evidence were queued and injected into the volatile tail (`retrieval_completed`, `evidence_injected`); the following answer cited `notes.txt`. Retrievals used 2 of the 2-token budget, after which triggers reported `budget_exhausted`.
- **Binary identity:** CPU `llama-server.exe` SHA-256 `247A74D1C194104FE2F584EA42CDA3B45A09E9AC67EA9DEFC48E4117E73761E3`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one conversation, forced thresholds. This is continuation grounding, not mid-decode rollback: nothing the client saw was retracted. No prompt checkpoint was created by this configuration, so the live checkpoint-restore path was not exercised (the registry and endpoints are live-tested; the restore transaction is covered by unit and earlier prompt-reuse evidence). The SVG/PNG summary is in `evidence/uncertainty-retrieval-1130-2026-12-14/`.

## 2026-12-14 measurement receipt - uncertainty rollback and resample (1130)

- **Model:** `qwen2.5-0.5b-instruct-q4_k_m.gguf` on the CPU server (8 threads), context 4096, temperature 0.7, `n_predict` 64, `--timeout 120`. The `uncertainty_retrieval` feature was patched to `sensitive_threshold = 0.01`, `cooldown_tokens = 0`, `decode_checkpoint_interval = 8`, `rollback_window_tokens = 64` to force the path (shipped defaults 2.0 / 64 / 64 / 64).
- **Non-streaming:** rollback scheduled and resolved at target 3000 (1 token discarded); `archive_search` returned 4 sources; 512 evidence tokens were prefilled into the tail; the sampler was reset and generation continued.
- **Streaming:** two rollbacks (targets with 1 and 5 tokens discarded), each with 4 sources and 512 evidence tokens. Held text was discarded rather than retracted; the already-flushed prefix was unchanged, and the held output was flushed at response end.
- **Decode checkpoints:** position-only entries (pure-attention model), last two kept; rollback distance is bounded by the checkpoint interval plus the held window.
- **Binary identity:** CPU `llama-server.exe` SHA-256 `D5BD2451F4EB01BA2C9C2EF85529F9E7E2AB4A06E519C85660EA3A83196C0E85`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one host, forced thresholds. Manual checkpoint restore was still not live-exercised because this configuration created no prompt checkpoint; it remains covered by unit tests. The SVG/PNG summary is in `evidence/uncertainty-retrieval-1130-2026-12-14/`.

## 2026-12-14 measurement receipt - selectable checkpoint restore (1130)

- **Model and preset:** `NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf` with its shipped preset (text-only run, no mmproj) on the CPU server, context 8192, `--ctx-checkpoints 8`, `--checkpoint-min-step 64`, SSD policy in a temp `LOCALAPPDATA`, `--timeout 120`.
- **Prompt:** three-message chat (user, assistant, user), about 2000 tokens.
- **Observed:** 7 prompt checkpoints registered at positions 1024-2009. `runtime.checkpoints.get` listed them, pinning succeeded, and a restore of the **oldest** checkpoint (position 1024) was queued.
- **Next request:** the server logged `manual checkpoint restore: ckpt-… at n_tokens = 1024` and the restore status read `{"ok": true, "detail": "restored at prompt planning", "pending": 0}`.
- **Selectability:** no checkpoint was rejected for being too far back; the oldest one was restored. Restore-queue matching uses conversation identity only, because the archive assigns internal choice branches per request.
- **Binary identity:** CPU `llama-server.exe` SHA-256 `0E3A02E44C34926EB9F50424E7987BD135D0DACE7B773954D96E48657F8F6D48`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one host. Prompt checkpoints are created only when a rollback is not free (seq_rm type FULL/RS, SWA or MTP); a plain-attention model reporting PART creates none by design and rolls back by truncation instead.

## 2026-12-14 measurement receipt - streaming tool execution and declared tool ownership (1178)

- **Model:** `qwen2.5-0.5b-instruct-q4_k_m.gguf` on the CPU server (8 threads), context 4096, temperature 0, `n_predict` 64, `--tools read_file`, `--runtime-extended-tools` for the hub-owned run, `--timeout 120`; SSD policy active through a temp `LOCALAPPDATA`.
- **Feature:** `streaming_tool_execution` enabled at runtime through `runtime.features.post` (shipped default: off; config `read_only_only`, `max_early_dispatches` 4, `dedupe_arguments`).
- **`/tools` path (client round-trip):** forced `read_file` with identity headers; early execution read `{submitted: 1, executed: 1, indexed: 1}`. The target file was deleted, and `POST /tools` returned `x-llama-tool-early: hit` with its content; counters then read `{executed: 1, consumed: 1, indexed: 0}`. A second identical call had no early header and executed for real (`cannot stat` on the deleted path) - exactly once.
- **In-server path (runtime-owned):** `load_skill` is the first hub tool declared `execution_owner: runtime`. The archive dispatch selected it, the arguments-closed call executed early, and the slot-side consume took it: the client received the final answer (`The skill 'demo' was not found.`), not the tool call. Three consecutive runs each showed `executed +1, consumed +1, cancelled +0`. `hw_telemetry` stays client-owned: it is returned to the client and is never early-dispatched.
- **Ownership declaration:** every hub tool carries `execution_owner` (`runtime` | `client`) in the capability manifest, and the archive dispatch selection now uses `RuntimeHub::is_runtime_owned_tool()` instead of a hardcoded retrieval-tool list.
- **Binary identity:** CPU `llama-server.exe` SHA-256 `CC405FB40BA1668A567B3F979B602B5185BA2BC076AF3E296CB04DA7C6135A0E`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one host, read-only tools only (writes are excluded by construction). Client-roundtrip results are matched by conversation + tool + canonical arguments because archive branches are internal; an ambiguous match falls back to serial execution. Runtime-owned results are matched by full identity and cancelled at request end, never at a slot release. Unconsumed `/tools` entries are bounded by the 64-entry dispatcher index and its pruning. The SVG/PNG summary is in `evidence/streaming-tool-1178-2026-12-14/`.

## 2026-12-14 measurement receipt - embeddings as a prefill byproduct (1153)

- **Model:** `qwen2.5-0.5b-instruct-q4_k_m.gguf` on the CPU server (8 threads), context 4096, temperature 0, `--tools read_file`, `--timeout 120`; SSD policy active through a temp `LOCALAPPDATA`.
- **Feature:** `prefill_embedding_index` enabled at runtime through `runtime.features.post` (shipped default: off; `layer_fraction` 0.6, `pooling` mean, `dtype` f16, `storage_cap_mb` 512, `blend_alpha` 0.6, `backfill_mode` fts_only or fallback_cpu).
- **Capture:** the existing layer-input extraction path (`llama_set_embeddings_layer_inp` / `llama_get_embeddings_layer_inp`) copies the hidden state entering layer 14 of 24 during prompt decode. Origin ranges now carry an explicit per-message index, so each message and tool result is mean-pooled and L2-normalized into its own f16 vector; the last prompt token's row is kept as the query vector (context-conditioned, never cached across conversations). The embedding space is a SHA-256 over model identity, layer, pooling and normalization - a different space is a miss, never a wrong hit.
- **Live retrieval:** an in-server `archive_search` for "banana telescope" - zero words shared with the planted source "the secret color is violet" - returned the planted source with `rank_source: dense` in the result list. Blend: `score = 0.6 * cosine + 0.4 * normalized FTS rank`.
- **ANN:** stored vectors carry a 64-bit SimHash sketch; search probes the query bucket plus four one-bit neighbours and re-ranks candidates exactly, falling back to an exact bounded scan when the probe set is sparse.
- **Backfill:** records without a primary vector are ranked in the separately labeled `fallback-cpu-trigram-v1` space (4 stored vectors, 8 fallback hits in the run). They are appended after the primary ranking and never mixed into its cosine scores.
- **Quality (synthetic concept vectors, 6 facts / 6 paraphrase queries, ranking mechanics only):** FTS recall@4 **0/6**, hybrid recall@4 **6/6**, dense@1 **6/6**.
- **Unit:** `test-prefill-embedding` 76 checks (f16 roundtrip, cosine ranking, embedding-space isolation, dense-only hybrid hit, ANN bucket determinism, labeled fallback isolation, LRU byte cap, space-scoped clear).
- **Binary identity:** CPU `llama-server.exe` SHA-256 `509CC42E979461D180B4D681C244A8E2BEF68F0B1F0389180AF6566FBF53C4F1`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Cost:** zero new compute - no additional matmuls. There is one host copy of `n_embd` floats per captured prompt token, one pooled vector per record, and one asynchronous SSD write; this is bounded memory traffic, not free bytes.
- **Scope:** one model, one host. Message-to-source mapping assumes the template renders the request messages in array order (the archive's per-message source list); an unattributable span keeps index -1 and is skipped. The quality numbers measure the ranking mechanics with synthetic vectors, not model embedding quality. The SVG/PNG summary is in `evidence/prefill-embedding-1153-2026-12-14/`.

## 2026-12-14 measurement receipt - shared workspace wait scope and 9B recall run (1153 follow-up)

- **Fix:** `llama_storage::workspace_wait_scope` (`src/llama-storage-workspace.h`) installs a bounded admission deadline for the current thread. With a scope active, `workspace::try_acquire` waits on `budget_changed` in 20 ms steps until admitted or the deadline passes; with no scope it keeps failing immediately, so latency probes and unit tests keep their fast-fail contract. Request-scoped waits (30 s) now cover archive capture and working-state persistence in `server-context.cpp`.
- **Why:** SSD state saves stream multi-GB state through the one fixed 192 MiB workspace. The archive treated the first transient refusal as fatal, so the request failed with HTTP 500.
- **Diagnostics:** archive admission refusals now name the requester and the held budget via `workspace_denial`, e.g. `llama_storage.workspace_busy: memory archive compression scratch: 1081344 bytes requested, 184549376 of 201326592 held (peak 201326592)`.
- **Model:** `Qwen3.5-9B.Q8_0` + `Qwen3.5-9B.mmproj-Q8_0`, ROCm build (`build/phase7-rocm102`), ctx 262144, q8_0 KV, FlashAttention on, 99 GPU layers, `--spec-type sssd`, SSD cache enabled, port 11674. `prefill_embedding_index` enabled at runtime (layer_fraction 0.6, blend 0.6/0.4, backfill_mode fallback_cpu).
- **Effect:** all 12 hybrid requests completed with no workspace refusal; previous runs failed most requests with `workspace_busy`. Four FTS-baseline requests completed before the run was stopped. One request (fts[2]) was refused by the auto-SSD RAM reserve guard (2.1 GB snapshot restore, 623 MB available vs 637 MB required), not by the archive workspace.
- **Verified recall:** receipts exist only for requests whose model output parsed into an actual `archive_search` round. The harness enforced a parsed tool call for query 0 only, and the run was stopped early, so the sample is smaller than 12:

| mode | verified requests | recall@8 | recall@3 | ranks |
| --- | --- | --- | --- | --- |
| hybrid | 3 | 2/3 | 1/3 | [-,3,4] |
| FTS baseline | 4 | 0/4 | 0/4 | [-,-,-,-] |

- **Attribution caveat:** this run's feature status reported `attribution: no_attributed_tokens` and `backfill_fallbacks: 48`, so the stored vectors came from the labeled `fallback_cpu` backfill. The recall numbers therefore measure the hybrid index and blend path, not prefill per-message attribution. On a separate 9B-shaped prompt the per-message path stored 3 message vectors (`attributed=35`).
- **Unit:** `test-storage-stream` gained the scope test (immediate refusal without a scope, bounded wait with one, nested scope restores the enclosing deadline); 40 related CTest suites are green.
- **Binary identity:** CPU `llama-server.exe` SHA-256 `E5C95CB943B059D448DCB584A16F29B34D24D75164202492166E7AE8E63B8A38`; ROCm `llama-server.exe` SHA-256 `94A6571744E7E0552F348ED422018CCA231CDCB12042C6B283CBDAAA3FA4B53D`; commit `ee7d75722`, branch `phase4/archive-compaction`.
- **Scope:** one model, one host. The 12-query measurement is incomplete: the run was stopped early at the user's request, and only tool-call rounds that actually executed have receipts. No model-quality claim. The SVG/PNG summary is in `evidence/prefill-embedding-1153-2026-12-14/`.

## 2026-12-15 measurement receipt - RAMPART (1187) priority-aware tail selection

- **What was measured:** the selector contract, not model quality. `tests/rdna2/test-rampart.cpp` (346 checks) runs the real registry/priority/merge/compression/selection code with a deterministic 4-bytes-per-token stand-in tokenizer. **This is a simulated trace, not a live model run:** no preset model weights are runnable in this environment, so no preset workload was executed and no claim is made about a real conversation.
- **Acceptance:** a synthetic long working state (1 constraint + 40 key/value items) under a 60-token budget. Newest-first truncation (the pre-RAMPART tail policy) drops the constraint at the boundary; RAMPART keeps it (`constraint-keep(24)` plus one key/value, 47/60 tokens, 39 lower-priority blocks dropped with audit records). The property is asserted, not only printed.
- **Auto-compact coexistence:** with the base prompt already at the context limit (context 4096, output reserve 512) `tail_budget` is 0 and RAMPART adds no blocks; a 9000-byte document is still archived as the same 3 exact batches (9000 bytes reassembled byte-for-byte) with RAMPART enabled and disabled. RAMPART never edits the message list auto-compact batches.
- **Compression reference:** every compressed block keeps a bounded UTF-8 excerpt plus `exact text archived at source <source_id>`; the test checks the source id is present and the archived exact copy round-trips. Dropped blocks keep their audit record with the archive reference and stay in the persisted registry.
- **Trace:** `evidence/rampart-1187-2026-12-15/before-after-trace.txt` and its README (honest labeling of the simulation).
- **Builds:** CPU `build/storage-cpu-tests` builds fully; ROCm `build/phase7-rocm102 --target llama-server` builds. 21 related CTest suites pass, including `test-rampart`, `test-prompt-projection`, `test-working-state-v2`, `test-working-state-route`, `test-runtime-safety-http` and `test-runtime-dashboard`.
- **Scope:** one synthetic workload and one stand-in tokenizer. RAMPART guarantees priority-aware survival under a token budget, not semantic correctness; it does not decide whether a constraint is true, consistent or current. Real-model tail behavior is unmeasured here.

## 2026-12-15 measurement receipt - prompt prefix stability with the token cache (1164)

- **Scope:** tokenization/prompt-construction level; no model inference and no GPU.
- **Vocabularies:** `models/ggml-vocab-{llama-bpe,llama-spm,gpt-2,qwen2,bert-bge}.gguf` (vocab-only load).
- **Method:** the same rendered prompt parts are tokenized three ways: `common_tokenize_parts` (cache disabled) and `common_tokenize_parts_cached` cold and warm (the new default path through `server_tokenize_prompt_parts`).
- **Result:** identical token sequences in all three modes for every case: `test-c-prompt-token-cache checks=1830 vocabs=5` (each equivalence asserts cold and warm). Enabling the cache does not change the prefix tokens.
- **Limits:** vocab-only, CPU, text path only; the mtmd tokenization path is separate and unchanged.

## 2026-12-15 measurement receipt - uncertainty buffering vs opt-in retraction (1130 v2)

- **Model and server:** `ornith-1.0-9b-Q8_0.gguf` (qwen35 hybrid) on ROCm `build/phase7-rocm102`, context 4096, `-ngl 99`, one slot, SSD cache active through a temp `LOCALAPPDATA` policy. `llama-server.exe` SHA-256 `8AE2A702C2B02E0332C2215BDDD3C0120E609B58597055DEF9C619CB8E4DC2DE`; `llama-server-impl.dll` `F185253B4EB275C279739B40741593FE89666ED62EC116788CE29455F8C70AE3`; `ggml-hip.dll` `CC041918207294AC5225C58BF2A0A704816EF18CD5E7C92A65E82AA2FC10C699`.
- **Forced configuration:** `sensitive_threshold` 0.01 nats, `cooldown_tokens` 0, `budget_per_task` 4, `decode_checkpoint_interval` 8, `rollback_window_tokens` 32, `evidence_token_cap` 256; temperature 0.7, `max_tokens` 220, streaming. `logit_fingerprint_restore` was disabled for the run (its hybrid probe rollback blocks every request, see below).
- **Buffered (option A, `client_can_retract=false`):** two `rollback_scheduled` events (identifier, entropy 0.786 and 1.084 nats, targets 3714/3706) both with `visible_after=0` and `retraction=false`. The SSE transcript is continuous and contains no correction; the held text was discarded, nothing visible was retracted.
- **Retraction (`client_can_retract=true`):** two `rollback_scheduled` events (identifier 0.232 nats target 3796, numeric 1.061 nats target 3812) with `retraction=true` and `visible_after` 1 and 5. The SSE transcript keeps the delivered text and appends the regenerated continuation (`ZX-8842-QPThe user is asking...`), i.e. a visible correction. There is no literal marker string in the implementation.
- **Not achieved:** evidence injection and resample. The rollback resolution failed (`uncertainty rollback: sequence truncation failed; scheduling full reprocess`) and the request ended with `required SSD prefix restore failed: the committed state did not reach the required rollback boundary`. Two `auto_trigger` events with `reason=no_checkpoint` queued retrieval that never ran.
- **Environment findings:** with `logit_fingerprint_restore` enabled (default), every hybrid-model request fails with `Invalid input batch` - the probe row decoded at a checkpoint cannot be rolled back and the next batch starts on top of it. The default-on prefill embedding capture also asserts on embedding-only models (`layer input tensor is null`), so it must be disabled when bge-small serves embeddings.
- **Scope:** one model, one host, forced thresholds. Retraction visibility is measured; the restore/resample transaction is not. Evidence: `evidence/uncertainty-retrieval-1130-v2-2026-12-15/`.

## 2026-12-15 measurement receipt - labeled-set recall for prefill vectors (1153 v3)

- **Model:** `ornith-1.0-9b-Q8_0.gguf` on the same ROCm server (context 4096), `prefill_embedding_index` enabled (layer_fraction 0.6 -> layer 19/32, mean pooling, f16, blend 0.6, backfill `fts_only`).
- **Set:** 24 fact messages, each sent as its own archived message, plus 24 paraphrased queries (one per fact) that avoid the facts' distinctive nouns. Revision 2; revision 1 was saturated at 20/20 for every method.
- **Results (recall@k, n = 24):**

| method | @1 | @3 | @8 |
| --- | --- | --- | --- |
| FTS lexical (SQLite FTS5 unicode61, archive `quote_fts_query`, bm25) | 0.125 | 0.125 | 0.125 |
| bge-small-en-v1.5 dense (exact cosine) | 0.958 | 1.000 | 1.000 |
| prefill byproduct dense (stored per-message vectors, exact cosine) | 0.750 | 0.792 | 0.958 |

- **Attribution source:** per-message. 24/24 fact and 24/24 query messages have their own `source_embeddings` row in one space (`b6a68779...`). The runtime's status label for these one-message prompts is `no_attributed_tokens` because the only message is the current turn; the whole-history fallback then covers exactly that message.
- **Scope and limits:** the live `archive_search` hybrid path could not be exercised - any model tool call ends the request with HTTP 500 `[json.exception.type_error.302] type must be string, but is object` after the tool executed (reproduced with ornith and qwen2.5). The prefill ranking was recomputed offline from the stored mean-pooled vectors (the live search uses the last prompt token's hidden state). One model, one host, 24-item exact ranking. Evidence: `evidence/prefill-embedding-1153-v3-2026-12-15/`.

## 2026-12-15 - speculative A/B scan (1136/1138)

- `D:\models` contains no EAGLE-3 or DFlash draft GGUF (only the MTP drafts `mtp-Qwen4-35B-A3B-Q8_0.gguf_file` and `ornith-9b-mtp-kl-Q8_0.gguf`), so the active-vocabulary (1136) and WhiFlash-routing (1138) A/B cannot run. Both stay "consumer wired, A/B pending"; no default was flipped. Scan: `evidence/spec-ab-1136-1138-2026-12-15/draft-model-scan.txt`.


## 2026-12-15 measurement receipt - default-on feature hot-path audit (decode step, restore probe)

- **Host:** RX 6800 XT (gfx1030 / RDNA2), ROCm 10.2.0, Windows. Models: `ornith-1.0-9b-Q8_0.gguf` (qwen35 hybrid) and `Qwen3.5-9B.Q8_0.gguf`, Q8_0 K/V, Flash Attention on, 8 threads.
- **llama-bench command:** `llama-bench -m <model> -p 512 -n 128 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -t 8 -dev ROCm0 -r 3 -o json`. Three samples per invocation; the table uses the median of the samples. The `pp512` figures therefore carry llama-bench's default batch sizes (`-b 2048 -ub 512`) at depth 0, not a preset's `-ub 64`.
- **Scope finding:** llama-bench does not construct the server feature stack (`RuntimeHub` is linked only into `llama-server`), so the registry toggles cannot change its numbers. It is reported here as the model-path control, and the feature bisection is measured on `llama-server`.

| model | test | current defaults, before these fixes | after these fixes | change |
| --- | --- | --- | --- | --- |
| ornith-1.0-9b-Q8_0 | pp512 tok/s | 1888.21 | 1884.61 (repeat 1885.31 avg) | within run spread |
| ornith-1.0-9b-Q8_0 | tg128 tok/s | 51.46 | 51.54 | +0.2% |
| Qwen3.5-9B-Q8_0 | pp512 tok/s | 1885.60 | 1883.38 | -0.1% |
| Qwen3.5-9B-Q8_0 | tg128 tok/s | 51.67 | 51.51 | -0.3% |

- One after-fix ornith invocation started at 1840.81 tok/s prefill and repeated at 1884-1887; the low sample is preserved in the raw JSON and is not attributed to a source change (GPU clock ramp is unproven). Decode stayed within +-0.3% in every pair.
- **Feature bisection on llama-server** (context 4096, `b/ub` 512/64, one slot, Q8 KV, Flash Attention on, SSD cache active through a temp `LOCALAPPDATA`; fixed 260-token prompt with a random nonce prefix so every request is a cold prefill, `n_predict` 128, temperature 0; conditions alternated off/on/on/off/off/on to remove the GPU warm-up order bias):

| condition | cold prefill tok/s (median) | decode tok/s (median) |
| --- | --- | --- |
| every feature off | 1149.63 | 50.13 |
| every feature on (after fixes) | 1151.57 | 50.10 |

- **N and spread (verification, 2026-12-16):** the recorded alternation sequence was off/on/on/off/off/on, i.e. N=3 runs per arm, and the table holds the medians. The per-sample values are not preserved in the tree (no raw JSON was found under `evidence/`), so the spread cannot be stated. The medians differ by +0.17% prefill and -0.06% decode; against this host's ~1% run-to-run spread the honest reading is **within the ~1% spread**, not a claim that the spread is below 0.2%.

- A first group sweep (all-off, observation, RAMPART/prompt, agent, safety, all-on) is preserved in the raw JSON but was dominated by a monotonic warm-up ramp (the first group measured lowest), so it is not used for attribution.
- **Long-prompt check:** the 841-token prompt that failed on every attempt before the fix (HTTP 500 `Invalid input batch`, KV last position X = batch start Y = 773/837) now completes: cold prefill **1139.05 tok/s** median (1059.35 / 1144.33 / 1139.05), decode **50.01 tok/s** median (49.21 / 50.01 / 50.13).

### Root causes fixed

1. **Restore probe decoded a row it could not remove.** `logit_fingerprint_restore` (default on) decoded one probe token at every admitted checkpoint during prefill, then removed it with `llama_memory_seq_rm(seq, n_tokens, -1)`. On hybrid/recurrent memory that tail rollback is unavailable, so the probe row stayed in the KV cache and the next batch, which starts at the same position, was rejected. The probe now runs only when the memory reports the row can be removed exactly (`llama_memory_can_seq_rm`) and the removal is verified; a probe that cannot be removed is skipped before any decode. The reference fingerprint is also captured only for checkpoints that can actually be restored (pinned anchors, preemption checkpoints, required anchors), not for every ordinary interval checkpoint.
2. **Per-token observation ran unconditionally.** `RuntimeHub::on_decode_step` ran the trajectory buffer, uncertainty probe, top-H selector, decision memo, grammar fast-forward, Nexus planner, WhiFlash router and NanoSpec/KnapSpec budget for every sampled token regardless of feature state, and read `uncertainty_retrieval` config (a mutex plus JSON copy) per token. The hot path now reads cached atomics refreshed on init/every patch, and speculative-only sections are skipped unless the request can consume a draft (`speculation_active`). Measured by `test-runtime-extended-tools`: **8.018 us/token before; 0.618 us/token with defaults and 0.00945 us/token with every feature off after** (2,000 iterations, CPU Release).
3. **Response-receipt identity rebuilt the feature list per completion.** `features_.list().dump()` (24 features with configs, then SHA-256) is now cached until a feature is patched.
4. **Prefill embedding capture enabled host layer-input capture for prompts that cannot store it** (embedding-only models assert, and requests without an archive identity pay the tensor copy for nothing). It is now enabled only for a decoder prompt with an archive identity.

- **Binaries:** ROCm `llama-server.exe` SHA-256 `471770FDDD3ED5DFF2683E7E5587EFD88ED0FFA6CD7F87556005B6CB0595D16F`; `llama-server-impl.dll` `D7F75D1984C3A95C0D85EC9FD812F84C57E94877C9C66FFB2CED48E1BF130590`; `ggml-hip.dll` `87B493B81AAC0987A81014188D709A3B9B60CB11349167DFC5F9ACA22834D36E`; CPU `test-runtime-extended-tools.exe` `274EE2114EEB596B8B5D6BDC5CDBA9C1E16F3403E4AF4E3EC06CD6716303B126`.
- **Tests:** `test-runtime-extended-tools` (with the new idle/default decode-step cost check), `test-feature-registry` 54 checks, `test-checkpoint-registry` 4211 checks, `test-server-prompt-checkpoint`, `test-rampart` 346 checks, `test-prompt-compiler` 55 checks, `test-hidden-probes` 33 checks, `test-standing-orders` 97 checks, `test-response-receipts` 30 checks, `test-frozen-checkpoint-policy` 67 checks, `test-runtime-safety-http` all pass on the CPU build.
- **Honest limits:** one model pair, one host. The decode-step figures are a host-side component cost, not a GPU tok/s claim; on the GPU the decode difference is below the ~1% run-to-run spread (50.13 vs 50.10 tok/s). The feature-group bisection cannot resolve costs smaller than that spread. The probe cost that was removed scales with checkpoint count and context length, so the saving is larger at long context than the 4K receipt above. The concurrent Phase 8 edits in the tree are not part of this receipt.

## 2026-12-16 measurement receipt - RDNA2 speed pass and queued defects

- **Host and build:** RX 6800 XT (gfx1030, RDNA2, Wave32), Ryzen 7 7800X3D, 16 GB RAM, Windows. ROCm build `build/phase7-rocm102` (HIP graphs on, MMQ/MFMA on, KVarN on, FA on); CPU build `build/storage-cpu-tests`. `llama-server.exe` SHA-256 `ECCDBC104733F125E0F28E7D69A3550F8DEC84864F775E32B3AE289BFF4BDB41`; `llama-server-impl.dll` `22A1849E5C69097CDEF1C4E543408060449DA6893B3929B1609506BDFD4C856D`; `ggml-hip.dll` `16A430947E8463D16523CC7BE56E5BFE9735660E9D588D9A5A8D562E1EBC3238`.
- **Q8 pair benchmark command:** `llama-bench -m <model> -p 512 -n 128 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -t 8 -dev ROCm0 -r 3 -o json`. Three samples per cell; the table uses the invocation median. `pp512` here means llama-bench's default batch sizes (`-b 2048 -ub 512`) at depth 0.

| model | cell | before (start of pass) | after | change |
| --- | --- | --- | --- | --- |
| ornith-1.0-9b-Q8_0 | pp512 tok/s | 1786.35 | 1886.10 | +5.6% |
| ornith-1.0-9b-Q8_0 | tg128 tok/s | 50.88 | 51.67 | +1.6% |
| Qwen3.5-9B-Q8_0 | pp512 tok/s | 1741.60 | 1884.91 | +8.2% |
| Qwen3.5-9B-Q8_0 | tg128 tok/s | 50.18 | 51.66 | +2.9% |

- **Honest attribution limit:** the "before" binary was stale relative to the source tree (the tree already carried finished agents' uncommitted work), so the delta is the measured difference between the binary present at the start of this pass and the final binary. It is not attributed to this pass's levers: both new speed levers were rejected by measurement (below), and the rest were already adopted or unchanged. No measured cell regressed.

### Lever dispositions

| lever | measurement | disposition |
| --- | --- | --- |
| Jacobi quality gate then default-on | Matched prompts, temp 0.0, `return_tokens` exact-token comparison, ornith-1.0-9b, 8K context: 3/3 prompts diverged from baseline (first divergence at token 16, 36, 6). Decode 37.97 / 39.42 / 37.20 tok/s (Jacobi) vs 51.07 / 51.05 / 51.00 (baseline). | **rejected-by-measurement** - stays off; no 262K cache_n check was run because the gate failed |
| FP32 SGEMM prompt route (gfx103x) | Not adopted. A/B with `GGML_HIP_RDNA2_PROMPT_BLAS` on ornith Q8: pp512 775.48 (hipBLAS) vs 1883.48 (MMQ); pp2048 774.53 vs 1875.78; pp4096 768.32 vs 1843.20. F32 compute variant 820.88 at pp512. | **rejected-by-measurement** (2.3-2.4x slower); the env-gated route was reverted |
| Wave32 DPP attention end to end | Already adopted in this tree: all HIP warp reductions in `common.cuh` use `ggml_hip_dpp_update`, and the RDNA2 FA kernels use those reductions. | already adopted, no change |
| Persistent small-batch kernels for the verify window | Not present in this tree. | pending - not implemented in this pass |
| LDS-tiled MMQ prefill at batch >= 32 with batch-aware routing | Already the default: `mmq.cuh` stages weight tiles in shared memory through `mmq-load-tiles.cuh` for every dp4a arch, MMQ is selected on RDNA2 (with MMVQ for small batches), and the RDNA2 per-shape autotuner arbitrates the overlap. | already adopted, no change |
| rocBLAS FP16 solution tables behind `STRATA_HIP_PROMPT_F16` | The `STRATA_HIP_PROMPT_F16` gate does not exist in this tree. | pending - not implemented in this pass |
| LLVM memcpy unroll flag for gfx1030 | Already present in the pinned Clang 24 toolchain (factor-16 gfx1030 lowering recorded in the progress ledger for the tested 4,096-byte copy). | already present, no change |
| HIP Graphs matched prefill A/B | ornith Q8, graphs on / off / on: pp512 1885.52 / 1885.91 / 1886.25 tok/s; tg128 51.69 / 51.41 / 51.71 tok/s. Prefill is unchanged; decode slightly favours graphs. Graphs stay on. | no route change |
| RDNA2 per-shape autotuner (`GGML_CUDA_AUTOTUNE=1`) | ornith Q8 tg128 51.50 tok/s with a warmed tuning cache vs 51.67 static (sd 0.16). | **rejected-by-measurement** - stays opt-in |

### Queued defects

1. **test-runtime-safety-http NanoSpec assertion.** Root cause: the test never set `DecodeStepInput::speculation_active`, and the hub builds the active vocabulary only when the request can consume a draft, so the assertion saw an empty vocabulary. Fixed by driving the real state (`step.speculation_active = true`) instead of weakening the assertion. `test-runtime-safety-http` passes.
2. **`-cmoe` logit-fingerprint KV off-by-one.** Root cause: the restore probe trusted the nominal checkpoint boundary instead of the stored KV extent, and a failed probe decode returned before rolling the probe row back, leaving the KV one position ahead. The probe now requires the stored extent to be exactly `n_tokens - 1`, keeps the `llama_memory_can_seq_rm` requirement, always rolls back (even after a failed decode), verifies the extent afterwards, and only then accepts the fingerprint. New `server_restore_probe_extent_ok` cases are covered by `test-server-prompt-checkpoint`. `-cmoe` on/off identical-token check on Moon-Beam-2-8B-A1B (temp 0): 2/3 prompts token-identical, the third diverges at position 5 (a near-tie accumulation-order flip; no KV/state error was reported). A live probe restore on a `-cmoe` MoE run was not completed.
3. **`-lm dio` hangs with `-cmoe`.** Reproduced: Moon-Beam-2-8B-A1B with `-cmoe -lm dio` made no progress for 490 s after the tokenizer warning. Measured root cause (debug log): the 7.28 GiB host-expert buffer was allocated as pinned memory, after which the four 64 MiB async staging buffers could not be pinned; device copies then stalled. This is pinned-memory exhaustion, not the 192 MiB shared I/O workspace. Fix: a bounded pinned budget (2 GiB default, `GGML_CUDA_HOST_PINNED_MAX_MIB` override) with an explicit warning and pageable fallback, and the loader now disables async uploads when the staging buffers are not really pinned. Verified: the same command loads in 8 s and generates (`Paris. A.True B.F`).
4. **mellum prefill-capture assert.** Root cause: `llm_graph_result::set_outputs` asserted when an enabled layer had no `t_layer_inp` (mellum never builds one), and `llama_context::extract_layer_inputs` aborted for missing buffers or tensors. Both are now per-layer availability guards. Regression added to `test-qk-sinq-graph`: an enabled but unexposed layer stays uncaptured without aborting, and an exposed layer is still marked as an output.
5. **`--fit-apply` scope.** Root cause: the plan was applied after the model params were built and only `cparams.moe_cache_size` was set; the host-layer placement was only logged. `common_moe_fit_apply` now sets the cache size on both params, inserts the host-expert tensor overrides before the terminator (preserving existing overrides), re-points the model params, and honours the CPU-expert fallback. Covered by `test-moe-fit` (4 layers applied, existing override preserved, terminator kept, fallback and resident plans).

- **Tests:** `ctest -R "test-(runtime-safety-http|moe-fit|server-prompt-checkpoint|qk-sinq-graph)"`: 4/4 passed. CPU and ROCm builds green.
- **Honest limits:** one host, one model pair for the speed table; the Jacobi gate was run at 8K, not at the 262K depth where its upside was claimed, but a failed exact-token gate stops the promotion regardless of depth. The SGEMM ablation is the Q8 pair only. Persistent kernels and the rocBLAS FP16 solution tables were not implemented in this pass. The pinned-budget default (2 GiB) is a policy choice, not a tuned value.

## 2026-12-16 measurement receipt - Jacobi triage, SSSD short-depth confirmation, 500K profile finding

- **Host and builds:** RX 6800 XT (gfx1030, RDNA2), Ryzen 7 7800X3D, Windows. ROCm build `build/phase7-rocm102`; CPU build `build/storage-cpu-tests`. Models: `ornith-1.0-9b-Q8_0.gguf` (qwen35 hybrid, 32 layers, full-attention interval 4), `Qwen3.5-9B.Q8_0.gguf`, `empero-ai_Qwythos-9B-v2-Q8_0.gguf`, `qwen2.5-0.5b-instruct-q4_k_m.gguf`. All GPU runs use `-dev ROCm0` implicitly (one GPU model resident at a time).

### Jacobi triage (1128)

- **Setup:** `llama-server -m ornith-1.0-9b-Q8_0.gguf -c 8192 -ngl 99 -t 8 -ctk q8_0 -ctv q8_0 -fa on -np 1`, one request per process, temperature 0, top_k 1, seed 42, `cache_prompt=false`, 64 generated tokens, `--spec-type jacobi --spec-jacobi-n-max 6`. Three fixed prompts (repetitive pattern continuation, Fibonacci code, arithmetic word problem). Baseline runs are bit-identical run to run (two runs compared: 0/64 differing logit rows).
- **Reproduction:** the earlier gate's first divergences (tokens 16/36/6) reproduce in kind: prompt 0 diverged at token 16 on the first run of this pass, prompt 2 at token 2 in the final comparison. With the current tree, prompt 0 and prompt 1 match the baseline exactly for 64 tokens and prompt 2 splits.
- **Verify-batch dump at the divergence:** the target distribution was dumped for every sampled row (top-8 ids, raw logits, full-vocab softmax probabilities; `LLAMA_SPEC_TRACE`), together with the drafted tokens and the accept/reject decision. There were **no drafted tokens and no verify rows at all**: the server's speculative statistics report `#calls(b,g,a) = 1 22 0`, `#gen drafts = 0`, `#acc tokens = 0`. The reason is measured in the drafter: the NanoSpec active vocabulary is **1 token** with the gate's `top_k=1` sampler, and the active-vocab filter erases every proposal (`pool=73 mlen=4 active_vocab=1 before=4 after=0`). The accept/reject threshold logic therefore never executed.
- **Classification:** (1) verify-path bug - confirmed at the drafter level: the Jacobi lookahead decodes a scratch window on the live target context and its rollback on the hybrid/recurrent memory does not restore the state exactly. (2) numerical tie-flip - present only for the residual split: at prompt 2 the first divergent row has baseline top-2 `18197:19.104 / 17:19.062` and Jacobi `17:19.084 / 18197:19.063`, i.e. a 0.042-logit gap flipped by a ~0.02-logit numeric delta. (3) acceptance-criterion bug - not supported: no acceptance ran.
- **Rollback exactness (component test, `test-jacobi-lookahead`, same 1-row probe decode from the same saved state with and without a lookahead in between, ornith on ROCm0):**

  | KV / FA | differing logits | max abs diff |
  | --- | --- | --- |
  | f16 KV, FA off | 0 / 248320 | 0 |
  | q8_0 KV, FA off | 248320 / 248320 | 3.84 |
  | q8_0 KV, FA on | 248320 / 248320 | 3.84 |
  | f16 KV, FA on | 248320 / 248320 | 4.40 |

  Controls in the same run: the sequence position extent after the rollback is exactly the pre-lookahead extent (14 -> 14), and repeating the probe decode from the restored state differs in 0/248320 logits, so the decode is deterministic and the measured difference is state, not noise. The same check on a pure-attention model (`qwen2.5-0.5b`, q8_0 KV, FA on) gives 0 differing logits, so the lossy rollback is specific to the hybrid/recurrent memory path used with the server's KV configuration.
- **Fix applied (mitigation):** `common_speculative_impl_jacobi` now runs the lookahead only when `llama_memory_get_seq_rm_capability(...).arbitrary_ranges` is true, i.e. when the scratch KV can be removed exactly; on hybrid/recurrent memories it is skipped and the n-gram pool from the prompt history keeps working. Root cause of the inexact PARTIAL_ONLY restore remains open (it is in the sequence-state restore, not in the drafter).
  - **Correction (2026-12-16):** the root cause was found and fixed - it was the rollback helper's `seq_pos_max` early-out after the partial restore, not the restore itself. The `arbitrary_ranges` gate was removed. See the 2026-12-16 receipt above ([hybrid restore fidelity](#a-hybrid-restore-fidelity)) and [test-hybrid-restore-fidelity](../tests/rdna2/test-hybrid-restore-fidelity.cpp).
- **Post-fix exact-match gate:** 2/3 prompts exact for 64 tokens, 1/3 split on the near-tie above.
- **KLD vs baseline (full-vocabulary logit dumps, 128 generated tokens, same prompts):** prompt 0 mean KLD(base||jac) 4.15e-4 nats (max 2.14e-2), prompt 1 3.37e-4 (max 7.93e-3), prompt 2 3.91 nats (max 24.3) because the trajectory split at token 2 and each arm then conditions on its own prefix; argmax flips 0/128, 0/128, 31/128.
- **Recall check (320 generated tokens):** 3/3 facts recalled in both arms (secret code, arithmetic answer, prime list). At 160 tokens the arms read 2/3 vs 1/3 only because the Jacobi arm was cut mid-reasoning; the 320-token run resolves it.
- **Decode speed:** Jacobi 41.7-43.7 tok/s vs baseline 44.0-45.1 tok/s on the 64-token gate (slower; the lookahead overhead had no accepted drafts to pay it back). A separate run with the lookahead refused by the workspace budget (`state_seq_get_data: snapshot export metadata exceeds shared workspace`) matched the baseline exactly.
- **Disposition:** the exact-token gate is replaced by KLD + recall for this hybrid model ("rejected pending gate replacement"): KLD is negligible on matched trajectories and recall is equal, but Jacobi **stays off** - it is slower, drafts nothing at the shipped sampler settings, and its lookahead is now skipped on hybrid memories.
- **llama-bench `--spec-type`:** not exposed. `llama-bench --help` lists no speculative options, so no bench-side Jacobi or SSSD run is possible.

### SSSD short-depth confirmation (STEP 2)

- **llama-bench:** does not expose `--spec-type`, so `tg128 --spec-type sssd` cannot run. The no-spec bench baseline stands: ornith `tg128` 51.66-51.67 tok/s, Qwen3.5-9B 51.66 tok/s (`-p 512 -n 128 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -t 8 -dev ROCm0 -r 3`).
- **Shipped preset SSSD parameters:** every preset carries only `"spec-type": "sssd"`. `n_max` (12) and `min_match` (2) are the code defaults (`common/common.h`, `common_params_speculative_sssd`) and are not overridden by any preset. The measurement below uses exactly those values.
- **Server short-depth measurement (the number a real user sees):** the ornith preset exactly (`-c 262144 -b 512 -ub 64`, q8_0 KV, FA on, ngl 99, np 1, 8 threads, `ctx-checkpoints 32`, `checkpoint-min-step 8192`, `-lm dio`, `--no-kv-unified`, `--kv-tail-tokens 0`, temp 0.4, top_p 0.95, top_k 20, min_p 0, repeat penalty 1), 134-token prompt, 128 generated tokens:

  | prompt | spec-type none (tok/s) | spec-type sssd (tok/s) | change |
  | --- | --- | --- | --- |
  | repetitive pattern | 49.67 / 49.94 / 49.83 (median 49.83) | 58.24 / 58.28 / 57.99 (median 58.24) | +16.8% |
  | Fibonacci | 49.93 / 49.82 (median 49.87) | 53.46 / 54.50 (median 53.98) | +8.2% |

- **Decision (superseded later the same day):** this short-depth pair alone suggested keeping SSSD default-on, but the depth sweep and the agent replay measured below showed parity at long depth and a wall-cost regression on mixed agent traffic, so SSSD now ships **opt-in** (`spec-type: none` in all 44 preset entries and the launcher fallback). The short-depth gain is real for repetitive content; it is not a general default. No depth-conditional gating was introduced.
- **Bench-vs-server gap, documented explicitly:** bench `tg128` no-spec is 51.66-51.67 tok/s while the server with the real preset and no spec is 49.83 tok/s on prompt 0 (-3.6%). The gap is the server request path (sampler chain, HTTP/SSE, SSD-cache bookkeeping, 134-token prompt and 128 generated tokens vs the bench's synthetic 512/128 run) plus run-to-run spread. The server with SSSD (58.24) is therefore 12.7% above the bench no-spec number, and the two are not the same measurement.

### 500K profile - finding, no decomposition (STEP 3)

- **Configuration:** `empero-ai_Qwythos-9B-v2-Q8_0.gguf`, NGL 22, `-c 500000` (500224 allocated), q8_0/g8_0 KV, FA on, b/ub 512/64, `-lm dio`, `--no-kv-unified`, ~182K-token prompt.
- **Observed:** server up 8.6 min, **4311 s CPU time** (about 8.4 of the 8 allowed threads busy for the whole run), **3.42 GB working set**, and the request did not complete. The prefill progressed at ~196 tok/s (measured from the server's progress lines) and reached 62% of the prompt before the run was stopped; decode was never reached. Previous measurement of the same preset class: 14-15 tok/s decode at NGL 21-22.
- **What this says:** the CPU-offloaded layers saturate every allowed CPU thread while the GPU waits between micro-batches - the host-side Q8 weight compute of the 10 offloaded layers is the bottleneck, not the GPU attention reads. No percentage decomposition was recorded because the run was stopped by owner decision: this configuration is slow and unusable, and depth work on it is not desired right now.
- **Disposition:** no profiler breakdown; the configuration is recorded as CPU-offload-bound and not pursued. The 1232 / 1112+1111 vs 1237 choice is therefore decided by the AVX-512 CPU result below, not by a 500K decomposition.
- **Owner estimate (correction, 2026-12-16; ESTIMATE, not a measurement):** the 14.5 tok/s decode (about 3.5x slower than 51) is explained by offload bandwidth - roughly one third of the weights (~2.8 GB) on the CPU at ~50 GB/s costs ~56 ms/token against ~13 ms for the GPU part. The intended design puts the small 0.5B helper on the CPU, so any configuration that must put main-model layers on the CPU is incompatible with that design.

### Bandwidth verification (correction 1, verified 2026-12-16)

- **The 490 GB/s (96%) figure** was derived as 51.67 tok/s x the full file size 9.517 GB = 491.7 GB/s. The arithmetic is right but the bytes-per-token assumption is wrong: the token embedding table is not read per token.
- **Exact tensor bytes** (gguf-py on `ornith-1.0-9b-Q8_0.gguf`): total 9,516,533,760 B (9.517 GB); `token_embd.weight` 1,080,688,640 B (1.081 GB); `output.weight` + `cls.output.weight` 1,080,688,640 B (the lm head is a separate tensor and IS read per token).
- **Bytes actually read per token** = total - token embedding = 8,435,845,120 B (8.436 GB). Assumption: every non-embedding weight is read exactly once per token (dense model, ngl 99, short context so KV traffic is negligible).
- **Recomputed:** 51.67 tok/s x 8.436 GB = **435.9 GB/s = 85.1%** of the 512 GB/s nominal figure (a specification, not a measured ceiling).
- **The old 390 GB/s figure is unverified:** its derivation is not recorded anywhere in the tree, so it is labelled unverified and is not used as a bandwidth result. For reference, 390 GB/s would be 46.2 tok/s at 8.436 GB/token, or 7.55 GB/token at 51.67 tok/s; neither matches a recorded measurement.

### Prefill label verification (correction 2, verified 2026-12-16)

| figure | verified label |
| --- | --- |
| 1886.10 / 1884.91 / 1786.35 / 1741.60 / 1888.21 / 1884.61 / 1885.60 / 1885.52 / 1885.91 / 1886.25 tok/s | llama-bench pp512, Q8 KV, FA on, ngl 99, 8 threads, ROCm0, llama-bench defaults b=2048 ub=512, depth 0 |
| 1151.57 / 1149.63 tok/s | llama-server, fixed 260-token nonce-prefixed cold prompt, c 4096, b/ub 512/64, one slot, Q8 KV, FA on |
| 885.26 tok/s | llama-server preset run at 32,400 populated prompt tokens (decode 46.57 tok/s), `all-model-qualification-2026-12-10`, Ornith-1.5-9B-uncensored |

- Presets run with `-ub 64`, so no preset number may be quoted without it; the pp512 bench numbers above use ub 512 and are not preset numbers.

### AVX-512 VNNI test (1237, verified 2026-12-16)

- **What the build actually uses:** both build caches read `GGML_NATIVE=ON` with `GGML_AVX*/AVX512*` OFF. Under `GGML_NATIVE=ON` the per-feature cache values are ignored: ggml appends `-march=native` (verified in `compile_commands.json` for `ggml-cpu.c` in both build dirs), and the kernels select ISA by compiler macros, not by the `GGML_*` defines. Preprocessing the real compile command defines `__AVX2__`, `__AVX512F__`, `__AVX512VL__`, `__AVX512VNNI__`, `__AVX512BF16__` and more. The only consumer of the `GGML_AVX*` defines is `cpu-feats.cpp` (the reported feature string), so the build's AVX-512 feature *report* understates the compiled code. There is no missing AVX-512 support in the tree's CPU backend.
- **Q8_0 vec_dot** (`test-quantize-perf --op vec_dot_q --type q8_0 -3 -i 30`, cycles per 32 values at L1/L2/L3 sizes):

| build | flags | L1 | L2 | L3 |
| --- | --- | --- | --- | --- |
| native (in use) | `-march=native` (AVX-512 VNNI) | 3.28 | 3.57 | 3.63 |
| explicit AVX2 | `-mavx -mavx2 -mfma -mf16c -mbmi2` | 3.28 | 3.57 | 3.61 |
| scalar | no SIMD flags | 6.88 | 6.89 | 6.90 |

- **End-to-end decode on the offloaded-layer path** (CPU-only proxy: the offloaded layers run exactly these CPU kernels; `llama-bench -m ornith-1.0-9b-Q8_0 -p 0 -n 32 -t 8 -ngl 0 -ctk q8_0 -ctv q8_0 -fa on -r 3`): native **6.57 +/- 0.14 tok/s**; scalar **6.39 +/- 0.12 tok/s** (+2.8%, about 2 sigma). Decode is memory-bound, so the 2x vec_dot advantage does not carry through.
- **Thread pinning** (same command, native build, `-r 3`): default 6.57 +/- 0.14; `--cpu-mask 0x5555` 6.53 +/- 0.05; `--cpu-mask 0x00FF` 6.59 +/- 0.11. No effect beyond the spread. A first single-repetition run suggested +9% for 0x5555; with three repetitions it does not reproduce and is not used.
- **Large pages:** not tested. The tree has no large-page allocation path for the CPU backend (no `LARGE_PAGES`, `MAP_HUGETLB` or `SeLockMemoryPrivilege` reference in ggml or common; weights use mmap/malloc and `--mlock` only locks pages). Windows large pages would need a privilege and an allocation API the tree does not use.
- **Disposition:** keep the current build - a **no-change, CPU-only decision** (the A/B ran with ngl 0, on CPU kernels only). AVX-512 VNNI is already in use and adds nothing measurable over AVX2 for Q8_0 on this host; no flag change or new build is adopted, and the optional per-core pinning is within spread.

### Shipped Qwen4 preset vs the MoE cache baseline (correction 4, verified 2026-12-16)

- The 24.33 -> 32.60 tok/s MoE-cache table was measured with `-cmoe` (all experts on the host) and a 2048 MiB device cache. The shipped preset keeps all layers, experts included, on the GPU (`ngl 99`, c 500000 / 500224 allocated, Q8 KV, FA on, dio, lazy mode on, PLE shard), same weights file and same context allocation.
- Shipped preset, short depth (16-token prompt, 32 generated, temp 0.4, top_k 20): **decode 71.17 tok/s**. The M1 sweep's best cached value is 32.60 tok/s and its uncached host-expert baseline is 24.33 tok/s; the shipped configuration is 2.2x the best cache result.
- Same weights and context: yes by construction (same GGUF, same 500224-token allocation); the difference is expert placement (`-cmoe` vs `ngl 99`) and prompt length (2.5K in M1 vs 16 here). The adapter file is not part of the preset INI in either run.
- **Disposition:** the MoE cache is an option only where expert placement on the host is forced (VRAM too small for the model at the needed context); at this host's shipped presets it does not beat the preset.

### Post-change verification (2026-12-16)

- **Q8 pair after this pass's changes** (`llama-bench -m ornith-1.0-9b-Q8_0 -p 512 -n 128 -ctk q8_0 -ctv q8_0 -fa on -ngl 99 -t 8 -dev ROCm0 -r 3`, two invocations): pp512 1791.39 +/- 8.92 then 1732.27 +/- 131.66 tok/s; tg128 51.07 +/- 0.08 then 51.02 +/- 0.03 tok/s. Earlier recorded values on this host: pp512 1886.10, tg128 51.67. Decode is -1.2%; prefill is within the day's recorded spread (earlier receipts preserve 1786-1887 prefill samples from the same host). The GPU clock/thermal spread cannot be resolved from the bench, so no regression is attributed to this pass's changes (they touch an env-gated trace branch and the Jacobi drafter only) - but the decode delta is recorded rather than hidden.
- **Builds and tests:** CPU `build/storage-cpu-tests` and ROCm `build/phase7-rocm102` build cleanly after the changes; `ctest -R "test-jacobi-lookahead|test-sampling"` 2/2 passed. `test-jacobi-lookahead` now also asserts rollback exactness on pure-attention memory (0/248320 logits differ on stories15M) and reports the hybrid difference.

- **No commit or push was made.**

## 2026-12-16 measurement receipt - hybrid restore fidelity, SSSD qualification, portable CPU build

- **Host and builds:** RX 6800 XT (gfx1030, RDNA2), Ryzen 7 7800X3D, 16 GB RAM, Windows. CPU build `build/storage-cpu-tests` (native, `-march=native`); portable CPU build `build/release-portable` (`GGML_NATIVE=OFF GGML_CPU_ALL_VARIANTS=ON GGML_BACKEND_DL=ON`); ROCm build `build/phase7-rocm102` for GPU rows. One GPU model resident at a time.

### A. Hybrid restore fidelity

- **Repro (no Jacobi):** `tests/rdna2/test-hybrid-restore-fidelity.cpp` on `ornith-1.0-9b-Q8_0.gguf` (qwen35 hybrid). It saves a PARTIAL_ONLY checkpoint, decodes one row, restores, and compares the same one-row probe; then runs the real lookahead and compares the full sequence state byte for byte.
- **Before the fix (CPU, q8_0 KV, FA on):** after a 4-iteration lookahead the one-row probe differed in **248318/248320 logits (max |diff| 2.38073)** while `llama_memory_seq_pos_max` was exactly the boundary. The serialized full state was **557824 bytes larger** than the boundary state - exactly 4 x 139456 bytes, one scratch window per iteration. The PARTIAL_ONLY checkpoint bytes were **identical** before and after the lookahead and restoring them was exact; a manual replay of one scratch window + partial restore + suffix removal was byte-exact. That isolates the defect to the rollback's range removal, not to the checkpoint contents or q8_0 dequantization.
- **Root cause:** `jacobi_lookahead::rollback()` returned early when `llama_memory_seq_pos_max(mem, seq_id) < start_pos`. On hybrid memory that value is the **minimum over the sub-caches**. The PARTIAL_ONLY restore rewinds the recurrent cache to `start_pos - 1`, so the check concluded "nothing to remove" while the attention cache still held that iteration's scratch rows. `knapspec::rollback_state()` had the same code.
- **Fix:** always call `llama_memory_seq_rm(mem, seq_id, start_pos, -1)` (it succeeds as a no-op when no row is in range); a failed final rollback now disables the lookahead result instead of being ignored; the `arbitrary_ranges` gate in the Jacobi drafter was removed because it papered over this rollback defect.
- **After the fix (CPU, ornith, one-row probe / full state):**

| KV | FA | probe logits differing | full state equal |
| --- | --- | ---: | --- |
| f16 | off | 0/248320 | yes |
| q8_0 | off | 0/248320 | yes |
| f16 | on | 0/248320 | yes |
| q8_0 | on | 0/248320 | yes |

- **Consumers re-verified on CPU:** `test-save-load-state`, `test-recurrent-state-rollback`, `test-state-restore-fragmented`, `test-kv-cache`, `test-memory-restore-capability`, `test-server-prompt-checkpoint`, `test-checkpoint-registry`, `test-checkpoint-storage-resident`, `test-frozen-checkpoint-policy`, `test-auto-ssd-auxiliary`, `test-auto-ssd-stream`, `test-rolling-capture`, `test-preemptive-scheduler`, `test-precompaction`, `test-compaction-admission`, `test-kvarn-state-restore`, `test-speculative-storage-workspace`, `test-speculative-archive-provider` - all pass (`test-kv-cache-scales` is a pre-existing waived Python failure).

### C. Release build portability (runtime CPU dispatch)

- **Risk confirmed:** the current binaries are built with `GGML_NATIVE=ON` (`-march=native`). On this Zen 4 host the preprocessed command defines `__AVX512VNNI__`/`__AVX512VL__`/`__AVX512BF16__`, so a release binary would crash on a CPU without AVX-512.
- **Portable build:** `build/release-portable`, configured with `GGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON` (Clang 24, Ninja, Release). It emits `ggml-cpu.dll` plus 14 `ggml-cpu-<variant>.dll` files (x64, sse42, sandybridge, ivybridge, piledriver, haswell, skylakex, cannonlake, cascadelake, icelake, cooperlake, zen4, alderlake, sapphirerapids).
- **Runtime dispatch verified on this host:** the default run loads `ggml-cpu-zen4.dll`; hiding the AVX-512 variants loads `ggml-cpu-haswell.dll`; hiding everything except x64 loads `ggml-cpu-x64.dll`. All three ran without a crash.
- **Same binary, forced lower ISA (stories15M Q4_0, pp512, one sample each):**

| loaded CPU variant | pp512 tok/s | tg8 tok/s |
| --- | ---: | ---: |
| ggml-cpu-zen4 (AVX-512 VNNI/BF16) | 31338.18 | 4336.51 |
| ggml-cpu-haswell (AVX2) | 23763.11 | 4036.94 |
| ggml-cpu-x64 (baseline) | 3443.85 | - |

- **Q8_0 decode on the 9B model (first pair, superseded):** an early unpinned decode pair measured AVX-512 4.85 +/- 2.54 tok/s vs AVX2 6.44 +/- 0.14 tok/s. That figure is **superseded**: with pinning and five repetitions (9B Q8_0, ngl 0, `-t 8 -C 0x5555 --cpu-strict 1`) decode is **6.54 +/- 0.02** (zen4) vs **6.55 +/- 0.05** tok/s (haswell) - parity - while prefill is **61.88 +/- 3.66** vs **48.86 +/- 0.34** tok/s (**+26.6%** for AVX-512). Dispatch should follow measured per-(ISA x model class) speed; no per-class dispatcher ships in this release.
- **Build fix:** the multi-variant build failed to link because `common/moe-fit.cpp` called `ggml_cpu_has_*`, which do not exist when the CPU backend is a runtime-loaded DLL. The ISA string now queries the CPU backend's registered `ggml_backend_get_features` proc address. `test-moe-fit` still passes.
- **Single-artifact policy (owner decision, 2026-12-16):** the staged release carries only the portable dispatcher bundle. The separate AVX-512 (Zen 4 / `-march=native`) variant is redundant - the dispatcher already ships the Zen 4 kernels and loads `ggml-cpu-zen4.dll` on Zen 4 - and is excluded for packaging simplicity, not deferred with a lost gain. Documented in [release.md](release.md) and [build.md](build.md).
- **Limits:** the fixture model benches are single samples; the 9B Q8_0 pinned pair is five repetitions per arm; the packaging script stages the single `bin/` tree and there is no launcher-side CPU-variant selection because there is only one CPU artifact.

### B. SSSD qualification

- **Harness:** `tests/rdna2/test-sssd-qualification.cpp` (two contexts from one model: a no-spec arm that decodes one token at a time with full logits recorded, and an SSSD arm that drafts, verifies, accepts greedily through `common_sampler_sample_and_accept_n`, rolls back through a PARTIAL_ONLY checkpoint when the suffix cannot be removed exactly, replays the accepted prefix, and probes one row after the rollback). q8_0 KV + Flash Attention, 48 generated tokens, greedy sampler (top_k 1, temp 0). The two arms share the same model weights but have separate KV caches, so no state restore happens between arms.
- **Greedy equivalence (B2):** the SSSD arm produced the same 48 tokens as the no-spec arm in every run (ornith and Qwen3.5, CPU and ROCm, including the 96-token CPU run): **0/48 and 0/96 tokens differ**. No divergence occurred, so no top-2 logit margin had to be recorded.
- **Per-token KLD and top-1 agreement (B4) and with/without SSSD (B5):** KLD is computed against the no-spec arm's full-vocabulary row for every aligned generated token; the table reports the mean, the **max per-token KLD** and the **top-1 agreement**, not just the mean.

| model | prompt | backend | without SSSD tok/s | with SSSD tok/s | change | drafts/accepted | rollbacks | mean KLD (nats) | **max KLD** (nats) | top-1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ornith | repetitive | CPU | 6.53 | 27.01 | +313.6% | 45/45 | 0 | 0 | 0 | 48/48 |
| ornith | prose | CPU | 6.46 | 6.11 | -5.4% | 12/0 | 1 | 0 | 0 | 48/48 |
| Qwen3.5-9B | repetitive | CPU | 6.53 | 27.29 | +317.9% | 45/45 | 0 | 0 | 0 | 48/48 |
| Qwen3.5-9B | prose | CPU | 6.65 | 6.97 | +4.8% | 10/6 | 1 | 0 | 0 | 48/48 |
| ornith | repetitive | ROCm | 47.38 | 243.57 | +414.1% | 45/45 | 0 | 2.379e-04 | 3.716e-03 | 48/48 |
| ornith | prose | ROCm | 49.14 | 44.24 | -10.0% | 12/0 | 1 | 1.430e-05 | 6.866e-04 | 48/48 |
| Qwen3.5-9B | repetitive | ROCm | 47.12 | 223.97 | +375.3% | 45/45 | 0 | 3.341e-04 | 5.730e-03 | 48/48 |
| Qwen3.5-9B | prose | ROCm | 49.03 | 47.06 | -4.0% | 14/9 | 2 | 1.498e-04 | 6.218e-03 | 48/48 |

- These are component numbers (one 9B context per arm, no server), not the server's short-depth numbers (ornith preset: 49.83 -> 58.24 tok/s repetitive, 49.87 -> 53.98 Fibonacci). On CPU the delta is large when drafts are accepted because a verify batch replaces many single-token decodes; on ROCm the same effect shows as 4.8-5.1x on the repetitive prompt. On the prose prompt with no accepted drafts, SSSD costs 4-10% (drafting overhead), recorded rather than hidden.
- **B1 one-row probe after rejected drafts:** exact (0/248320 logits) on CPU. On ROCm the probe preserves the top-1 token but differs numerically (248318/248320, max |diff| 0.180 and 0.202 for Qwen3.5 prose). The restored KV was itself produced by multi-row verify batches, whose GEMM accumulation order differs from the no-spec single-row decodes, so this is a floating-point batch-shape difference, not a state error: greedy output is unchanged and the max KLD stays 6.2e-3.
- **B3 depth coverage:** at the 262,144 preset (ornith preset flags, 42,661-token prompt, 32 generated, one sample per arm) SSSD decoded 31.73 tok/s vs 44.50 for no-spec (-28.7%), with prefix reuse working in both arms (42,657/42,661 tokens reused on the repeat request); cold prefill was 987.26 vs 987.96 tok/s. The short-depth gain (58.24 vs 49.83 tok/s) does not carry to this depth - the suffix-array rebuild over the long corpus is the likely cost, recorded not attributed. After a server restart both arms were re-prefilled because the default manual-start SSD policy has no model entry and no snapshot was written; restart restore is not established in this harness, not disproved. The 500K preset started in 10.7 s and served a 5-token prompt at 16.887 tok/s decode (8 tokens); it was not run at depth (CPU-offload-bound, owner decision). Full receipt: the progress ledger entry of 2026-12-16.

### E. Follow-up gates and the 1112 first slice

- **NanoSpec gate:** the active-vocabulary build is now skipped when the sampler is greedy (`common_sampler_effective_top_k() == 1`, exposed through `DecodeStepInput::top_k`). Under the shipped greedy gate the active vocabulary was one token and the filter erased every Jacobi proposal (`pool=73 active_vocab=1 before=4 after=0`, measured in the Jacobi triage). `test-runtime-safety-http` and `test-sampling` pass.
- **MoE cache gate:** `common_moe_fit_apply` applies the device cache only when host expert placement is in effect for the run - the plan's host layers or a user `-cmoe`/`-ncmoe` override. The planner already reserves a cache only when experts spill; the apply path used to set the cache even for a fully resident plan. `test-moe-fit` updated: a resident plan applies 0; a forced host override keeps the planned cache.
- **1112 block-sparse attention:** the design is recorded in [design/block-sparse-attention-1112.md](design/block-sparse-attention-1112.md). The first implementation slice is `src/llama-block-sparse.{h,cpp}` - deterministic causal block selection with a local/current window, top-k with lower-id tie break, dedup and KV-row accounting - covered by `tests/rdna2/test-block-sparse.cpp`. It is not wired into the graph or a kernel and makes no speed claim.

## 2026-12-16 measurement receipt - SSSD 262K reconciliation, crossover sweep, incremental SAM, CPU ISA rerun, agent replay

- **Scope:** one pass over the candidate tree; no commit or push. Commands and raw JSON/JSONL are in `evidence/rdna2-sssd-reconcile-2026-12-16/`, `evidence/rdna2-sssd-sweep-2026-12-16/`, `evidence/rdna2-cpu-isa-rerun-2026-12-16/` and `evidence/rdna2-agent-replay-2026-12-16/`.
- **Binary:** ROCm `build/phase7-rocm102/bin/llama-server.exe` (the reconciliation and first sweep ran the pre-change binary; the post-fix sweep and agent replay ran the rebuilt binary with the incremental SAM and adaptive gate). Git HEAD `ee7d75722f00ef42fd400373b1d7aca941666e10` (dirty tree).

### A. 262K SSSD reconciliation (the two numbers)

The earlier +69.0% (53.48 -> 90.39 tok/s) came from the 2026-12-13 live handoff: B1-9B Q8_0, 262,144 configured context, but only ~3.6K populated tokens, and it compared a 24-token baseline decode against a 191-token decode of a repetitive repeat-block prompt (different prompts). Re-running the same configuration on the current binary:

| turn | no-spec tok/s | SSSD tok/s | change |
| --- | ---: | ---: | ---: |
| baseline prompt (24 generated) | 49.37 | 54.35 | +10.1% |
| repeat block, first turn (131) | 49.12 | 62.20 | +26.6% |
| repeat block, follow-up (133) | 49.31 | 73.97 | +50.0% |

The earlier +69% does not reproduce as +69%, but it is still a large gain at this depth: it does **not** give -28.7%. The -28.7% belongs to the 42,661-token populated prompt (depth sweep below). Both numbers are real and prompt/depth-dependent; no regression was introduced. The +69% figure was also an unmatched comparison (different prompt and generation length), so only the sweep's same-prompt pairs should be quoted.

### B. Populated-length sweep (fixed content, prefix reuse, 32 generated, greedy)

Same deterministic document truncated at 2K/8K/16K/32K/43K populated tokens, ornith preset flags at the 262,144 context, `cache_prompt=true`, one server per arm.

| populated tokens | no-spec tok/s | SSSD pre-fix tok/s | change | SSSD post-fix tok/s | change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| ~2,046 | 50.05 | 105.27 | +110.3% | 104.44 | +108.7% |
| ~8,188 | 48.84 | 82.73 | +69.4% | 98.17 | +101.0% |
| ~16,375 | 48.01 | 39.93 | **-16.8%** | 47.88 | -0.3% |
| ~32,749 | 45.73 | 79.48 | +73.8% | 90.59 | +98.1% |
| ~42,984 | 44.49 | 31.73 | **-28.7%** | 44.23 | -0.3% |

The SSSD arm was repeated pre-fix and reproduced exactly (104.69 / 82.98 / 39.79 / 79.83 / 31.64), so the pattern is deterministic, not noise. The 16K and 43K points produced no drafts at all (`draft_n` absent) in both pre- and post-fix runs; why the drafter finds no continuation at exactly those lengths is **not explained** and is recorded as an open question. Before the fix those points paid the suffix-array rebuild without any drafting benefit; after the fix they decode at the no-spec rate. Where drafting does engage, SSSD is faster at every length.

### C. Incremental suffix automaton and acceptance-adaptive defaulting

- Old index: suffix array re-sorted with a 32-token-capped comparator on every corpus change (O(n log n) per round). New index: suffix automaton extended by one token per committed token (O(1) amortized), rebuilt only when the 65,536-token window slides or at request start; matching is a single linear pass over the 24-token query and the continuation is read from the most recent occurrence among the deepest 8 suffix states.
- Adaptive gate: a rolling window of drafted/accepted tokens suspends drafting after >= 24 drafted tokens with < 10% acceptance, re-probes after 32 rounds and doubles the backoff to 512, resuming on any acceptance.
- Effect: the two loss points above recover to parity; short-depth gains are unchanged. On real ornith CPU the SSSD qualification test (48 greedy tokens) accepted 45/45 drafts, decoded 27.13 vs 6.51 tok/s, and had 0/48 token differences and zero KLD against the no-spec arm.

### D. CPU ISA rerun (AVX-512 vs AVX2), pinned threads, 5 repetitions

`llama-bench -m ornith-1.0-9b-Q8_0.gguf -ngl 0 -p 512 -n 64 -t 8 -C 0x5555 --cpu-strict 1 -r 5`, portable dispatcher forced to `ggml-cpu-zen4.dll` (AVX-512) vs `ggml-cpu-haswell.dll` (AVX2):

| arm | pp512 tok/s | tg64 tok/s |
| --- | ---: | ---: |
| AVX-512 (zen4) | 61.88 +/- 3.66 | 6.54 +/- 0.02 |
| AVX2 (haswell) | 48.86 +/- 0.34 | 6.55 +/- 0.05 |

With pinning and five repetitions the decode difference vanishes (well inside one sigma), while prefill favors AVX-512 by 26.6%. This supersedes the earlier noisy decode pair (4.85 +/- 2.54 vs 6.44 +/- 0.14) and the stories15M prefill pair (31,338 vs 23,763) is consistent with it. Consequence: dispatch should be by measured speed per (ISA x model class) - prefill-heavy work benefits, decode does not - rather than by ISA alone; no per-class dispatcher is shipped in this release. Decision: the AVX-512 native artifact is not part of the release (the portable dispatcher already contains the Zen 4 kernels); `docs/release.md` records it.

### E. Agent-workload replay (five turns: plan, tool JSON, tool result, diff, report)

Same model, seed 0 and greedy sampling, 32K context, one server per arm, total wall time:

| arm | turn wall times (s) | total (s) |
| --- | --- | ---: |
| no-spec | 9.321 / 10.559 / 12.381 / 16.064 / 23.528 | **71.853** |
| SSSD | 14.146 / 10.785 / 13.890 / 21.760 / 26.046 | **86.627** (+20.6%) |

Draft acceptance was 25-51% per turn. SSSD is slower on this mixed agent traffic despite the gate; repetitive output remains its best case. Do not default it on for agent workloads.

### F. seq_pos_max audit regression and n-gram rollback probe

- `llama_memory_seq_pos_max_any` (max over sub-caches) added; 33 guard/extent/next-position call sites switched; hybrid `seq_pos_max` stays the documented minimum. `test-hybrid-restore-fidelity` passes with the new extent, checkpoint-range and shared suffix-rollback cases (full state still byte-equal after a lookahead).
- n-gram rollback probe on the final ROCm binary (8K context, greedy, 96 generated, code-repetition prompt): no-spec vs `ngram-simple` **0/96 token differences**; 75 drafts, 72 accepted (3 rejected, rollback exercised); decode 107.29 vs 50.42 tok/s.

### G. Full CPU suite and default decision

- Full CPU suite: **325 tests - 290 passed, 32 failed, 3 skipped**; the 32 are the documented waived categories (4 static checks, fp8 conversion, KV-cache scales, SINQ config/e2e/python-storage, 24 SINQ optimizer), none in rollback/cache/restore/compaction.
- SSSD default: off. 44 preset entries (`models.json` 38, `six-models.json` 6) and the launcher fallback now select `spec-type: none`; `--spec-type sssd` remains the opt-in for repetitive work. Reason: agent replay 20.6% higher wall time, prose -10%, while repetitive output gains 98-115%.

## 2026-12-16 measurement receipt - final-binary SSSD confirmation and Phase 9 retry

- **Binary:** ROCm `llama-server.exe` SHA-256 `6C87A41F9BDDF87EACB27FABB72F5F02AE0C32AA34B91B433C591B6D32DE316F` for both sweep arms (the tree was rebuilt several times during the day; each evidence JSON records its own hash). CPU SSSD qualification: `build/storage-cpu-tests` binary from the current tree.
- **Crossover sweep rerun** (same recipe as the receipt above; populated target -> no-spec / SSSD tok/s / change / drafts-accepted):

| populated target | no-spec | SSSD | change | acceptance |
| ---: | ---: | ---: | ---: | ---: |
| ~2,046 | 49.323 | 106.116 | +115.1% | 23/23 |
| ~8,188 | 49.119 | 48.572 | -1.1% | no drafts |
| ~16,375 | 48.024 | 99.080 | +106.3% | 24/24 |
| ~32,749 | 45.099 | 90.924 | +101.6% | 23/23 |
| ~42,984 | 44.483 | 44.336 | -0.3% | no drafts |

- The no-draft depths **moved** between post-fix runs (16K and 43K in the earlier run; 8K and 43K here), so "the drafter finds no continuation at exactly those lengths" is state-dependent, not a fixed depth threshold. The cause is still **not explained**. When drafting engages SSSD is ~2x; when it does not, post-fix decode is at parity (it used to lose the rebuild cost).
- **Greedy equivalence on the hybrid model (`ornith-1.0-9b-Q8_0`) with q8_0 KV + FA, 48 tokens:** repetitive 45/45 drafts accepted, 0/48 tokens differ, mean/max KLD 0, top-1 48/48; prose 24 drafts / 0 accepted (2 rollbacks), 0/48 differ, KLD 0, top-1 48/48, rollback probes 0/248320 logits; agent-replay transcript prompt (896 tokens, batch 1024) 45/45 accepted, 0/48 differ, KLD 0, top-1 48/48, component 6.33 -> 21.35 tok/s.
- **Phase 9 retry on the settled tree** (server `1F40FD2A`, hybrid ornith q8_0 KV, 8K/4K contexts): #10 hybrid restart passes at 4K - restart restored **962 SSD tokens** and recalled the exact value and caveat (setup prefix S=899, `cache_n=962=S+63`). #3 five compactions passes with RAMPART disabled: five cycles with restarts before cycles 2 and 4 plus a post-run restart (tokens 6891->6172, 11755->5232, 11586->5240, 10526->5246, 10204->7722), exact value `948271` recalled 5/5 and after restart, caveat 2/5 (+0/1), 8 archive hits per cycle, frozen layers persisted every cycle; S=903 and `cache_n=966` after every compaction and restart (#2 - nearest boundary, not exactly S). #7 stop-midstream passes: the aborted partial assistant output is archived as `assistant_output` and searchable after restart. #6 mid-turn did not exercise a tool loop (the server returns the client-owned tool call). #9's synthetic guard/hysteresis component passes (`test-phase3-phase6-ext`); system-level RAM exhaustion is not run. **Open real defect:** the persisted working-tail note is 19,397 chars while the consumer at `server-context.cpp:1259` accepts at most 8,192, so the default stack (RAMPART on) fails the second request with `invalid durable working-tail attachment` at 8K and 16K; with RAMPART off the runs complete. `-lm dio` removes the earlier `workspace_busy` timeouts.

## 2026-12-16/17 - throughput, long-context and MTP pass (RX 6800 XT, gfx1030)

- **Rolling-capture stalls removed:** prefill chunks stalled exactly at auto-SSD rolling captures (8.6 s and 8.1 s at 7,168/7,680 tokens while D: was nearly full; ~0.85 s once the disk was consolidated). The capture stride now doubles after any capture over 250 ms and skips the final stride before the prompt end. 8K speed test: warm TTFT 27.6 -> 8.0 s, prefill 254 -> 869.5 tok/s (ub 64) and 1,174 tok/s at ub 512.
- **Decode bandwidth saturation:** kernel tg128 51.34 +/- 0.07 tok/s = **95.4%** of the 53.8 tok/s theoretical bound (9.51 GB model at 512 GB/s); server at 7K context 49.4 tok/s (92%). pp512 1,905.4 +/- 18.8 tok/s at depth 0, 1,744.4 +/- 63.3 at depth 4,096.
- **262K preset:** runs; second turn reused 8,187 of 9,610 tokens (cache_source=live), 468 tok/s on the 1,423-token delta at ub 64; with ub 512, cold 8,166 tokens at 652 tok/s (12.5 s) and 8,173-token reuse, decode 48.75, exact planted recall.
- **Per-preset ubatch sweep (36 presets at their own contexts):** 31 presets retuned - 29 to ub 512 (16 keep b 512, 13 to b 2048), 2 to ub 128; clean matched pairs show prefill gains up to +45% (B1 1,148 -> 1,664), decode unchanged (bandwidth wall). MiMo, omnicoder and OpenSCAD crash at 262K even at ub 64 (recorded as does-not-fit); Ornith-1.5 gained nothing; Qwen4-35B does not load.
- **Attention kernels:** prefill routing to the RDNA2 vector kernel was equivalence-clean but 10.7% slower at depth 4,096 (reverted); a KV_max mask-scan variant was equivalence-clean but unmeasurable under GPU contention (reverted unmeasured). Split-KV/flash-decoding and fused q8_0 K/V dots already exist in decode; long-context prefill still F16-converts the whole quantized K/V source per tile - the next gated target.
- **MTP:** the earlier `unspecified launch failure` did not reproduce in seven configurations. At 262K with ngl 99 the 9.5 GB target + 9.8 GB companion refuse cleanly (cudaMalloc OOM -> failed to load draft model); with automatic fit it runs (127 tok/s prefill, 14.2 decode); 8K acceptance 4/6. Adjacent defects recorded: with MTP active, context checkpoints are always rejected (snapshot export metadata exceeds shared workspace), and llama-bench at depth hits the same 192 MiB workspace limit then `unexpectedly reached end of buffer`.
- **Phase 9 #5:** paraphrase recall + large archive **passes at 16K** (serial, owner and date all recalled from the archive). #2: cache_n is a committed checkpoint boundary (966) vs setup prefix S=903; the 63-token delta is checkpoint metadata, not the first reply (8 tokens), and is not a restore defect.


## 2026-12-17 - prefill FA experiment, MTP checkpoint fix, VRAM preflight

- **Long-context prefill attention (q8_0 per-tile dequant) - measured, reverted:** `launch_fattn()` in `fattn-common.cuh` always set `need_f16_K/V` for the tile kernel, converting the entire quantized K/V source to F16 before every launch. Implemented a per-tile q8_0 -> half2 shared-memory load (bit-exact with `dequantize_block_q8_0_f16`), env-gated `GGML_RDNA2_FA_TILE_QUANT`. Equivalence: backend-ops 4969/4971 both arms (same 2 pre-existing q2_0s failures), q8_0-q8_0 subset 382/382, 48-token greedy probe byte-identical. Speed (N=3, ub 512, b 2048): pp512 d0 +0.7% (within spread), pp512 @ d4096 **-0.7%**, pp16384 **-1.2%**, decode unchanged. Reverted: at these depths the F16 K/V copy still fits the 128 MB L2, so narrower global reads do not pay while int8->half dequant adds ALU in the load loop. The 262K regime was not measured.
- **MTP checkpoint rejection + llama-bench depth state - fixed:** root cause was the shared-workspace OS-headroom guard vetoing an **80-byte** metadata reservation while free RAM was below its 512 MiB floor (persistent under MTP at 262K; `draft_bytes = 8` is a normal header, not the cause). Fix: sub-1 MiB reservations are admitted on the budget account alone (multi-MiB I/O staging/rings still fail closed), checkpoint export waits up to 5 s for transient holders and reports requested vs held bytes, and llama-bench caches depth state only when the export fully succeeded. Verified: 8K MTP checkpoints created and restored (`cached=4508, cache_source=checkpoint`), 262K MTP trace created checkpoints at 0.18 GB free RAM with no rejections, `llama-bench -d 4096` exits 0 (pp512 1874.65 +/- 1.27, tg128 54.18 +/- 0.06); storage/hybrid/checkpoint CPU suites pass.
- **VRAM preflight for llama-server:** before loading, estimates weights (offload-aware, incl. draft/mmproj) + KV (per offloaded block; q8_0/f16 block sizes, SWA/MLA/unified-KV aware) + compute + 384 MiB overhead against the backend's free VRAM, and refuses with a one-line breakdown only when the estimate exceeds free + 256 MiB. Default on; `--vram-preflight/--no-vram-preflight`, `LLAMA_ARG_VRAM_PREFLIGHT`, `GGML_RDNA2_VRAM_PREFLIGHT=0`. Verified: B1 262K ub512 starts (estimate 13.8 vs 15.8 GiB free; real 13.47), the 500K partial-offload preset starts, double-model/oversized-ubatch/MTP-262K configurations are refused in ~0.2 s, 6/6 unit tests pass.


## 2026-12-21 - SSSD policy superseded (owner decision)

The "SSSD ships opt-in" decisions recorded above are superseded: the owner has enabled
SSSD in the shipped presets (`"spec-type": "sssd"` in all 36 `models.json` entries). The
measured record is 2.54x on agent replay (107.12 vs 42.11 tok/s, acceptance 0.913) and -4.3%
on adversarial content (26.59 vs 27.78 tok/s, acceptance 0.097, within the sample spread),
with the acceptance-adaptive gate suspending low-acceptance traffic. Every older number
above is kept as history.
