# Runtime explained + Reddit post draft

**Status: PENDING FINAL EXTERNAL REVIEW - do not publish yet.**

This document holds the runtime write-up (intended for the repository README) and the
Reddit post draft, for the external reviewer to read together. Both are drafts; the
post goes out only after the owner's approval.

---

## Part 1 - Runtime write-up (README draft)

# RDNA2 16 GB Windows Runtime (BeeLlama.cpp)

A Windows-first llama.cpp runtime tuned for 16 GB RDNA2 cards (RX 6800 XT, gfx1030), with 29 presets at 262,144 tokens, four at 500,000 and three at 131,072, automatic SSD prefix caching, and a durable conversation memory archive. `llama-server` serves the usual OpenAI-compatible API (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, ...) and one runtime control surface, `/v1/runtime`, which exposes everything the runtime can do as named ops.

The portable package (`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4`) ships the launcher, the web chat UI, the Argus HUD overlay, presets and docs. Extract it anywhere writable and run `Start-RDNA2.cmd` (console) or the `RDNA2 Runtime` shortcut (GUI); the runtime prints its URL (default http://127.0.0.1:8080).

## Quick start

1. Extract the complete package to a writable folder.
2. Launch `Start-RDNA2.cmd` (or the `RDNA2 Runtime` shortcut) and pick a preset.
3. Chat in the browser UI, or point an OpenAI-compatible client at the printed URL with `/v1` appended.
4. Keep the same conversation and data directory: the SSD cache, the archive and compaction are keyed to it.

Phone / LAN: `-Lan -ApiKey <key>`, then open `http://<PC-IP>:<port>/` and type the key in Settings -> General -> API Key. The desktop itself needs no key.

Models are not bundled. Put GGUFs in `D:\models` (or set `LLAMA_RUNTIME_MODELS_DIR`). The portable catalog is `presets/models.json`, with its source copy at `packaging/windows/presets/models.json`.

## Two surfaces, one runtime path

- **The llama.cpp C API** (`include/llama.h`): models, contexts, KV caches, batching, state save/restore, samplers, adapters.
- **The runtime HTTP surface** (`/v1/runtime`): memory archive, SSD/checkpoints, KV and speculative controls, tools and skills, safety, training and telemetry.

Every runtime feature is one op on one path:

```
GET    /v1/runtime                                     # the op index
GET    /v1/runtime?op=<name>&<args>                    # read an op
POST   /v1/runtime  {"op":"<name>","params":{...}}     # run an op with arguments
DELETE /v1/runtime?op=logs                             # an op's DELETE method
```

84 unique ops (109 method combinations), all documented in `docs/rdna2/features-explained.md`. Unknown ops return 400 with the allowed list; unsupported methods 405.

## What the runtime does, by area

### Memory and archive

The memory archive (`memory-archive` subdirectory of the data dir) durably stores the conversation originals - messages, tool calls/results and received document text - as immutable sources with IDs (`evt-...`, `aux-...`) scoped to profile / conversation / branch. It backs compaction (when the working prompt approaches 85% of context or the reserved output budget requires it, older turns leave the prompt but stay archived), retrieval (the runtime searches the archive during a request and re-inserts selected evidence), citation verification (a quoted source ID is checked against this chat/branch and its bytes hashed), and branch isolation (every response choice gets its own branch). Default quota 20 GB with a 20 GB free-disk reserve (`LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES`, `LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES`).

Related ops: `experience` (conversation experience store), `vault` (at-rest storage and secret redaction), `edit` (durable edit transactions), `workspace.checkpoint`, `tool_output.page` (bounded pages of large tool outputs), `duplex` (interrupt a running generation), `replay`, `archive.maintenance`, `rewind` (restore a conversation checkpoint with its KV state).

How to use it: just chat - there is no "save memory" phrase. To recall, ask specifically ("find the earlier valve pressure limit, quote its caveat exactly, include the source ID"). The model also has `archive_search` / `archive_get` tools in archived chats. For exact manual retrieval use `POST /v1/memory/search` and `POST /v1/memory/get` with the chat's profile/conversation/branch IDs (examples in `docs/memory-quickstart.md`), plus `/v1/memory/citations/status` and `/v1/memory/compaction/status`.

### SSD cache and checkpoints

The automatic SSD cache saves and restores setup, turn, interval and rolling-history checkpoints keyed by an environment lock (model, adapters and scales, steering generation): a changed identity is a validated miss, never a wrong restore. The KV checkpoint registry (`checkpoints`, `checkpoints.restore`, `checkpoints.delete`) is capped at 1,024 metadata entries, pinned entries never evicted, thinned to `--checkpoint-min-step` tokens. `game-mode` really unloads the model before a game and reloads it after, across restarts.

### KV cache and attention controls

`sssd` (suffix-automaton speculative decoder telemetry), `knapspec`, `advisory` (cascade-recommended KV tier - read-only), `scheduler` (preemptive scheduling at ubatch boundaries), `whiflash` (KV cascade routing state), `steer` (activation steering: a residual-stream vector applied from the first generated position, prompt KV byte-identical). KVarN KV compression presets (`kvarn2`..`kvarn8`) and standard low-bit KV formats are configured per preset.

### Speculative decoding

`spork` / `spork.observe` (Spork planner), `speculative.plan` (which draft path a request would use, without running it), `best-of-n` (generate n candidates, keep the best). SSSD is enabled in the shipped presets; measured 2.54x on agent replay, -4.3% on adversarial content, with a gate that suspends on low acceptance. The paired historical Qwen3.8-9B Q8 test used Q8 KV, flash attention, 128 output tokens and A/B/B/A × 3 (107.12 vs 42.11 and 26.59 vs 27.78 tok/s respectively). Speculative gains are workload-dependent and are not promised.

### MoE

No dedicated op: configured through server options and reported through `telemetry` / `status`. `--moe-cache-mib` / `--moe-cache-cpu-share` (device cache for host-resident experts), `--fit-plan` / `--fit-apply` / `--fit-remeasure` (fingerprinted placement planner), `--moe-router-delta PATH` (identity-bound router delta, off by default; a zero delta is bit-identical).

### Computer use

The actions (`capture_screen`, `glance`, `uia_find`, `hid_input`, `browser_cdp`, ...) are runtime tools, not ops. While a real action runs, a click-through 6-px border and an orange "AI" agent cursor are drawn (`LLAMA_COMPUTER_USE_OVERLAY=0` disables it; `LLAMA_COMPUTER_USE_BORDER_RGB=auto` syncs the border with RGB software). `media-cache` exposes the multimodal embedding cache (`status`, `clear`, `clear-orphans`, `shrink-memory`) - repeated synthetic digit/disc PNGs with changed question text reused image embeddings (282/276 ms vs 2,068 ms in the historical test).

### Tools and skills

Tools are model-callable functions from several sources (llama-server built-ins, the browser, MCP, custom JSON) dispatched through one registry. Skills are folders with a `SKILL.md` (+ optional `manifest.json`, scripts) discovered from `<workspace>/.agents/skills`, exposed for progressive disclosure.

Ops: `tool`, `tool.program`, `index.search/embed/check/rerank/manifest/range/prefix/scan/hie/coverage` (workspace index), `rlm.exec`, `mcp` (native MCP host), `cpu.models` (the three CPU helper workers), `features`, `features.status`, `features.trigger`, `prompt-compiler`, `triggers`, `hooks`, `capability-pack`, `personas`, `skills.route` (embedding-similarity skill routing), `skills.catalog`, `skills.resource`, `skills.script`, `skills.author`, `skills.macro`, `skills.shootout`, `tools.evolve`.

### Agents: Argus, Round Table, Definition of Done

`argus` drives the mission runtime (lifecycle, role capability table, reviewer-only admission, governments, sweeps) with bounded sub-missions and a durable journal; `roundtable` runs several roles over one request and reports the winner plus pairwise agreement; `board` manages the router-mode model board (members load, generate, unload one at a time with the main model restored); `definition-of-done` is the completion gate the final-response path consults (per-criterion verdicts, owner override with an audit reason); `dream` runs the idle maintenance pass.

### Safety

`approvals` (confirmation queue), `taint` (untrusted content tracking), `probes`, `safety.confirm-key` + `safety.confirm-owner` (the two-key rule: single-use, scoped grants for destructive actions), `standing-orders` (durable policy checked on tool and final-response paths), `springdrift` (compiled-in normative axioms with a SHA-256 root, deterministic SAFE/VIOLATION decisions), `definition-of-done`.

### Training and self-improvement

`self-training` drives the idle loop (collect, export, train handoff, serve, log) behind a verification gate - Only verified trajectories with human and assistant turns enter the dataset. The CPU trainer can train and serialize a small runtime MLP head, which must load successfully before the loop marks it served. This is separate from base-LLM or LoRA fine-tuning. Loading a head alone does not establish a serving-quality gain. `pivot` refines an agent trajectory. `trajectories`, `output-origin` (copy-vs-generated tagging), `flight-recorder` (metadata-only anomaly receipts, never prompt text).

### Logs and telemetry

`logs` is a bounded in-process ring (20,000 entries / 8 MiB) with per-feature and per-level filtering and a DELETE to clear it. `activity` and `events` are the client-agnostic activity counter and SSE stream that drive the Argus HUD. `telemetry` (memory, VRAM, DVFS, routing, guard), `status`, `guard`, `dashboard`, `config`, `capabilities`, `ledger`, `receipts`, `otel`.

## The web UI

The bundled Llama Chat app (`ui/apps/chat`) is served by the runtime. Its left rail holds: **New**, **Search**, **Models** (models manager, when enabled), **MCP/Skills**, **Glass box** (runtime panels), **Library** (search the indexed workspace and memory), **Settings**, plus recent conversations.

**Library** searches the workspace document index and the runtime's memory-intelligence store (`index.search`), shows the memory path and vector count honestly (fast = a source excerpt, deliberate = CPU-helper synthesis), and offers a **Reason about this** action that forces the CPU reasoning helper to deliberate. Each source has **Copy ref**, which puts a short `@file#Lline` reference on the clipboard to paste into any client's prompt.

### Settings

General and Logs are visible immediately. General includes the API key and direct import/export controls. Enable advanced settings to reveal Writing, Messages, Models, Sampling & Penalties, Voice, Runtime, CPU models and Developer. CPU models shows the three helper cards and their load state. Agent and Tools depend on agent support. MCP/Skills opens its own dialog when MCP is enabled. Glass box is a separate route for cache, sessions and activity.

### Argus HUD

A native WPF always-on-top overlay (`RDNA2.Hud.ps1`, launched by the launchers, opt out with `-NoHud` or the GUI checkbox, or start it from the `Argus HUD` shortcut). Two floating bubbles: **A** for Argus missions, DoD and the Round Table board; **L** for the Library. It is client-agnostic: it subscribes to the runtime's SSE `events` stream (falling back to polling `activity`) and marks its own requests so it never triggers itself. It stays hidden until the first request from any client, never steals focus, and uses only existing runtime ops.

## CPU helper workers

Beside the GPU model the runtime can run three CPU-only workers (never the GPU or iGPU): embeddings (bge-small), reranking (jina-reranker-tiny) and small reasoning. Paths come from `LLAMA_RUNTIME_EMBED_MODEL` / `LLAMA_RUNTIME_RERANK_MODEL` / `LLAMA_RUNTIME_SMALL_MODEL`, from `<workspace>/cpu-models.json`, or from the Settings picker. The small-reasoning slot ships with **no default model** - the release does not assume a reasoning model on your disk; choose one, and it runs with a 9,216-token context and a 512-token output cap. `LLAMA_RUNTIME_CPU_THREADS` accepts 1-8 threads.

## Client integrations

- **OpenAI-compatible clients** use the launcher URL with /v1 appended. Port 8080 is the default; the launcher may select another free port.
- **OpenCode** can use a host-side OpenAI-compatible provider configuration. The package includes config/opencode-agents.json, which is not a provider configuration.
- **Msty** requires an existing supported installation and Python for the combined setup flow. Follow the Msty integration guide for runtime selection and setup.
- **Browser extension** source is in tools/browser-extension in the source tree; the portable package uses browser-extension/.
- **Editors** can use the launcher URL with /v1 appended and a model alias from /v1/models.

## Build

Standard llama.cpp CMake build; on this host the ROCm toolchain is `toolchain/rocm-10.2.0-gfx103x` and the build tree is `build/phase7-rocm102` (Ninja, clang from the toolchain, VS BuildTools for the Windows SDK). Do a full consistent rebuild after header changes before trusting test results - incremental builds can mix struct layouts. Run `ctest` for the suite.

## Limits

Qualification is per feature, not global: many features are qualified at component level, and live-model receipts for each are in `docs/releases/v0.2.4-windows-hip.md (source tree)`, `RDNA2-Integration-Progress.md` and `benchmarks/rx6800xt/ (source tree)`. Speculative gains, KV low-bit quality, MoE caching and long-CPU-helper interactions are workload-dependent. The archive is exact retrieval, not a guarantee that the model reasons correctly - use the original source for exact numbers, paths and caveats.

---

## Part 2 - Reddit post draft (r/LocalLLaMA)

**Title:** I built a 16 GB Windows runtime around an RX 6800 XT: 262K context, SSD prefix caching, and a memory archive that survives compaction

**Body:**

Hey r/LocalLLaMA,

Like a lot of you I have a 16 GB AMD card and a Windows box, and I got tired of the usual experience: fight the driver, pick a tiny context, lose the prompt cache on every restart, and watch the model forget the first half of a long session. So this runtime (a llama.cpp fork) is built around that exact hardware: RX 6800 XT, gfx1030, Q8 KV and ROCm on Windows. The 36 presets include 29 at 262,144 context, four at 500,000 and three at 131,072.

What it actually does, briefly:

- **One runtime surface.** Everything the server can do is an op on `/v1/runtime` (84 ops): archive, checkpoints, KV controls, tools, safety, telemetry. The API stays plain OpenAI-compatible for clients.
- **SSD prefix cache.** Setup, turn and rolling-history checkpoints are saved to disk and restored on the next launch, keyed by an environment lock (model, adapters, steering). A changed identity is a validated miss. Restore requires a matching causal prefix and persistent storage; unsupported task geometry or speculative state may prevent transactional admission.
- **Memory archive.** Every message, tool result and document is kept as an immutable source. Compaction compacts according to the context and output budget while the originals stay retrievable, and the model gets `archive_search` / `archive_get` tools. Quoted source IDs are verified by hash against the branch. This is the part that finally makes long sessions feel continuous instead of amnesiac.
- **CPU helpers.** Embedding, reranking and a small reasoning model run on the CPU beside the GPU model - search and memory queries don't steal VRAM.
- **A real tool surface.** MCP host, skills from `.agents/skills`, workspace index, persona adapters, and the usual safety rails (two-key confirmations for destructive actions, taint tracking, standing orders, an approval queue).
- **Agents on top.** Argus missions with sub-missions, a Round Table that runs several roles over one request, and a Definition-of-Done gate before a task can finalize.
- **A desktop HUD.** An always-on-top overlay with an Argus bubble and a Library bubble - search your indexed workspace and memory from any app, copy a short `@file#Lline` reference into whatever client you're using.

Numbers I can actually back (from the recorded runs, not vibes): in a historical B1-9B Q8 test at 262,144 configured context and 3,441 populated prompt tokens, with all three CPU helpers active concurrently, 512 tokens generated at 47.80 tok/s decode while embedding/reranking/small-reasoning requests overlapped the generation (469 / 469 / 480 ms). A historical synthetic digit/disc PNG test with changed question text reused image embeddings at 282/276 ms vs 2,068 ms. SSSD measured 2.54x on agent replay and -4.3% on adversarial content in paired Qwen3.8-9B Q8 tests with Q8 KV, flash attention and 128 output tokens (A/B/B/A × 3). It is enabled in all 36 presets with an acceptance gate. These historical measurements used binaries with hashes different from the latest package and are workload-dependent - speculative decoding gains especially are workload-dependent.

What it is not: no models are bundled (bring your own GGUFs), the gated CPU self-training loop produces a small runtime MLP head, not a fine-tuned base model; serving-quality gains have not been established, and many features are qualified at component level rather than "proven for every workload". The docs list the receipts per feature.

It's a free, open-source llama.cpp fork, built for 16 GB RDNA2 cards on Windows but it runs fine as a normal OpenAI-compatible server elsewhere. If you have a 6800 XT (or any 16 GB RDNA2 card), I'd love for you to try the package and tell me where it breaks - especially long-context sessions, compaction and the archive retrieval path. Happy to answer anything about the internals.

---

**Reviewer note:** both parts are drafts. The Reddit post must not be published until the owner approves it, and the README text should land in the repository only after this review.
