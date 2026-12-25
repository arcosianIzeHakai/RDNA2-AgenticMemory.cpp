> **Dated note (2026-12-21):** status lives in `INDIVIDUAL-CATALOG.md`; two gates carried by this spec have since been resolved - 1129 MTP acceptance was measured (62.7% aggregate, 0.535x speed, stays off) and 1216/1274 Phase 8 was approved (routing utilities landed, router delta wired). The owner's text below is verbatim.

# Complete Implementations — Intended Behavior Specification

**Purpose:** This document defines what each named implementation is supposed to **do** — its mechanism, its consumer, and its observable behavior. It replaces the status ledger. Status is tracked separately in `INDIVIDUAL-CATALOG.md`; here, every entry is a specification of intended behavior.

**Convention:** *Mechanism* = what must exist in the code. *Consumer* = what invokes it on the live path. *Behavior* = what a user/agent can observe. An item is satisfied only when all three exist and are measured or explicitly waived.

**Note:** 1109 (Radix prefix index) is **closed**. It remains listed with its intended behavior for reference; it is no longer an open implementation item.

---

## 1109–1158: Memory, Decoding, Probes, Replay

**1109 — Radix prefix index — CLOSED**
Intended behavior: Every committed snapshot is registered in a global radix tree keyed by prefix; any shared prefix across chats, branches, and setup snapshots is found in one lookup. The lifecycle covers insert, lookup, eviction, and branch registration. Consumer: snapshot save/restore and branch creation. Behavior: shared prefixes hit regardless of which conversation created them. *Closed.*

**1110 — Agent-controlled KV**
Intended behavior: The model can call tools to explicitly pin, evict, and rebuild segments of its own KV cache without altering the visible transcript. The runtime translates those calls into KV-store operations while preserving causal correctness. Consumer: a model-callable KV-management tool surface. Behavior: the agent controls its working memory directly.

**1111 — Paged KV across VRAM, RAM and SSD**
Intended behavior: KV blocks are paged across GPU VRAM, pinned host RAM, and SSD with asynchronous prefetch. Attention reads blocks by ID through the pager, so maximum context is decoupled from VRAM capacity while staying bit-exact with a non-paged reference. Consumer: the attention kernel's KV read path. Behavior: contexts larger than VRAM can be attended without full re-prefill.

**1112 — Block-sparse attention**
Intended behavior: A cheap indexer scores KV blocks per query; attention attends only to the top-k blocks. Reduces KV read volume at long context. Opt-in fast mode because numerics change. Consumer: the attention kernel dispatch. Behavior: faster long-context decode with a documented, measured accuracy trade-off.

**1113 — Emergency eviction**
Intended behavior: Attention-sink plus heavy-hitter eviction (StreamingLLM / H2O / SnapKV patterns) as a last resort before hard compaction. Preserves the first tokens and the highest-attention entries. Consumer: the compaction trigger path. Behavior: the runtime degrades gracefully instead of hard-failing at context limits.

**1114 — FP8 KV test**
Intended behavior: Evaluate `f8_e4m3` KV on RDNA2 (which has no FP8 hardware) against `q8_0` for accuracy and speed. Adopt only if measured better. Consumer: the KV type configuration path. Behavior: a recorded experimental disposition, not a silent default change.

**1115 — Cold-tier recompression**
Intended behavior: While idle, recompress old snapshots on SSD more tightly. Consumer: the idle store/write path. Behavior: lower SSD footprint for cold history, measured for benefit and safety.

**1116 — Vision and audio embedding cache**
Intended behavior: Encoder outputs keyed by content hash on SSD so the same image or audio clip is never re-encoded. Consumer: the vision/audio preprocessing path. Behavior: repeat media inputs are served from cache.

**1117 — PalQuant (per-block KV format)**
Intended behavior: For each (layer, head, chunk), select from a codebook of formats (0.25–16 bits) by measured reconstruction error, with no calibration data. Pick the cheapest format whose error is no worse than `q8_0` on that block. Consumer: the KV block header + attention kernel dispatch. Behavior: easy blocks shrink; precision on hard blocks is never lowered.

**1118 — BeaconKV (reasoning-aware KV eviction)**
Intended behavior: Reasoning models re-attend to a distant early plan. Keep a small set of beacon queries chosen by online farthest-point sampling plus a recent window; score cached entries against them. Applied to the thinking segment only; the full trace stays in the archive. Consumer: the reasoning-segment KV manager. Behavior: long reasoning traces retain their plans without full KV residency.

**1119 — Cross-Layer KV Sharing (xKV)**
Intended behavior: Share dominant singular vectors across layers; store only layer-specific coefficients; perform an SVD-like decomposition at cache construction. Consumer: KV cache construction and attention read. Behavior: lower KV footprint at long context.

**1120 — Hardware-Aware Low-Bit KV Decoding (BitDecoding)**
Intended behavior: Restructure low-bit KV layouts so dequantization runs on matrix cores rather than scalar units; target the tensor-core-equivalent path on the platform. Consumer: the KV decode kernel. Behavior: low-bit KV decode approaches FP16 FlashDecoding throughput.

**1121 — 3-D Stacked-Plane KV Quantization (PrismKV)**
Intended behavior: Group KV dimensions into triplets (z, x, y); coarsely quantize z to select a per-slice 2-D polar codebook for (x, y). Captures cross-dimensional correlations. Consumer: KV quantization/dequantization kernels. Behavior: better compression at a fixed bit budget.

**1122 — H1B-KV (Hybrid One-Bit Caches)**
Intended behavior: 1-bit binary sketches for keys (hardware-friendly bitwise attention) and 4-bit quantization for values; a lightweight fine-tune restores full-precision behavior. Consumer: KV storage and attention. Behavior: large compression ratio at preserved quality.

**1123 — Graph-Based Dynamic KV-Cache Compression**
Intended behavior: Model KV entries as nodes in a similarity graph; perform centroid-based merging guided by a tunable distance threshold. Consumer: the compaction boundary. Behavior: large memory reduction with bounded perplexity impact.

**1124 — ActiveKV (Host-Authoritative KV Tier)**
Intended behavior: The authoritative KV lives in pinned host RAM; the GPU holds only a bounded working set of slices for the current decode step, with exact + hybrid precision tiers. Consumer: the KV tier manager. Behavior: maximum context decoupled from VRAM.

**1128 — Lookahead (Jacobi) decoding**
Intended behavior: Fixed-point iteration over the model's own hidden states plus an n-gram lookahead branch from previous iterations, producing draft tokens that the target verifies. Both halves present and live. Consumer: the live decode/speculative path. Behavior: higher accepted tokens per verification pass with quality checks recorded.

**1129 — Native MTP/NextN** *(gated: requires a compatible head)*
Intended behavior: Use the model's NextN heads to draft multi-token predictions, verified in one target batch. Consumer: the speculative decode path. Behavior: modest measured speedup where a compatible head exists; deferral recorded otherwise.

**1130 — Uncertainty-triggered retrieval**
Intended behavior: Watch per-token entropy on numbers, paths, and identifiers. When it spikes, roll back to the last checkpoint, run `archive_search`, inject evidence in the volatile tail, and resample. Consumer: the decode loop + archive tools. Behavior: uncertain facts trigger grounded retrieval instead of hallucination.

**1131 — Sampler programs**
Intended behavior: Switch sampler profiles by phase — low temperature inside tool arguments, DRY after a repetition trigger, etc. Consumer: the sampler chain per request phase. Behavior: sampling policy changes with the phase of generation.

**1132 — Own thinking budget**
Intended behavior: Ramp a logit bias toward the end-of-thinking token as the reasoning budget nears its limit. Consumer: the sampler during reasoning. Behavior: thinking terminates at the budget rather than running to the context limit.

**1133 — Argument-domain constraints**
Intended behavior: Mask path arguments to a trie of the real filesystem and enum arguments to live state so invalid paths cannot be generated. Consumer: the sampler during tool-argument generation. Behavior: structurally invalid arguments are impossible.

**1134 — Persona by adapter**
Intended behavior: Hot-swap LoRA adapters or control vectors per request or skill; bind the adapter ID into the snapshot key. Consumer: the model-load/adapter path. Behavior: persona switching without long persona prompt text.

**1135 — Best-of-N with a verifier**
Intended behavior: Use spare batch capacity at shorter contexts to generate N candidates, with a verifier (e.g., a test run) as judge. Consumer: the decode/verification path. Behavior: measured quality gain where capacity allows.

**1136 — NanoSpec (small active vocabulary for drafting)**
Intended behavior: Per-step minimalist context-aware active vocabulary (|I_t| ≪ V) built from recent context and high-probability candidates, **actually consumed by the drafter** so drafting is a sparse op; verification still uses the full vocabulary. Consumer: the live drafter. Behavior: measurable drafting-cost reduction.

**1137 — Self-Speculative Decoding via Knapsack Optimization (KnapSpec)**
Intended behavior: Skip target layers to form the draft, with Attention/MLP decoupled, cost = measured per-context hardware latency, selection = 0/1 knapsack. Consumer: the decode path layer execution. Behavior: end-to-end measured; default-off where slower.

**1138 — Cross-Paradigm Drafting (WhiFlash)**
Intended behavior: Token-level dynamic controller routes between an autoregressive drafter (EAGLE-3) and a diffusion drafter (DFlash), per token. Consumer: the speculative decode controller. Behavior: measured speedup over each drafter alone.

**1139 — Anisotropic Speculation Trees (Goose)**
Intended behavior: A deep chain of high-acceptance context-matched tokens with wide branches of low-acceptance alternatives; a confidence signal modulates tree shape; attached to a live verification tree. Consumer: the draft/verification tree. Behavior: lossless speedup over balanced-tree baselines.

**1140 — Tiny Recursive Draft Models**
Intended behavior: Sub-7M-parameter weight-tied recursive networks generate draft tokens. Consumer: the draft path. Behavior: higher block accuracy and acceptance length than empty drafts.

**1141 — Entropy-Constrained Sampling (Top-H)**
Intended behavior: Solve `max M_k s.t. H(q^(k)) ≤ p·H_raw` on the full raw-logit softmax before truncation; closed-form at the bound. Consumer: the sampler, pre-truncation. Behavior: quality/coherence trade-off with a documented CPU cost disposition.

**1142 — Diversity-Promoting Sampling (PoolDPP)**
Intended behavior: Draw a candidate pool and run a Determinantal Point Process sampler on the induced kernel; repulsion between similar outputs. Consumer: the sampler. Behavior: extended quality-diversity frontier on open-ended generation.

**1143 — Latent Distilling Sampling (ESamp)**
Intended behavior: Stochastic sampling that operates in latent space and distills latent representations, boosting Pass@k and breaking diversity/coherence trade-off. Consumer: the sampler. Behavior: measured Pass@k improvement.

**1144 — SPORK (Self-Speculative Forking for Agentic Inference)**
Intended behavior: A probe predicts the upcoming tool call before emission; the call is dispatched early, overlapping tool execution with the remaining chain-of-thought; mismatch falls back to serial with no correctness change. Consumer: the decode loop + tool dispatch. Behavior: measured TTFT/tool-latency gain.

**1145 — OoO-Spec (Out-of-Order Semantic Speculation)**
Intended behavior: A small sidecar model predicts the function choice and all schema-defined argument slots in one parallel wave; hints feed the main decoder; the main model verifies. Consumer: the pre-decode planning hook. Behavior: offloads serial structured-call generation.

**1146 — SuffixDecoding (Suffix Trees for Repetitive Agent Workloads)**
Intended behavior: Maintain suffix trees over prompts and prior outputs; speculate longer sequences when acceptance likelihood is high. Consumer: the draft path. Behavior: measured speedup on repetitive agent workloads.

**1150 — Hidden-state probes**
Intended behavior: Linear probes on hidden states for hallucination, loop, tool-need, and prompt-injection detection; trained per model on the runtime's own journal. Consumer: the decode/request pipeline. Behavior: risk signals emitted out of band; high-risk turns retrieve, ask a tool, or abstain.

**1151 — Other probes on the same signal**
Intended behavior: Loop precursor, need-a-tool, and prompt-injection probes built on the same hidden-state signal. Consumer: the same probe hook. Behavior: earlier intervention on the same signals.

**1152 — Activation steering (opt-in)**
Intended behavior: Inject vectors into hidden states inside the forward pass at the chosen layer (`llama_build_add`); per-model, per-task vectors (e.g., `tool_calling`, `safe_mode`); toggled per request without reloading. Consumer: the forward-pass hook. Behavior: measured behavioral shift with KV/prefix invariance.

**1153 — Embeddings as a prefill byproduct**
Intended behavior: Pool a mid-layer hidden state at prefill time and index it for retrieval at zero extra compute. Consumer: the prefill path + archive index. Behavior: every prefilled record is automatically retrievable.

**1154 — Hash-chained trace ledger**
Intended behavior: Every model call, tool call, and environment snapshot is recorded with each frame linked to its parent by SHA-256. Frozen replay serves recorded frames with zero model calls. Consumer: the ledger + replay API. Behavior: deterministic replay of recorded runs; full KV/environment reconstruction only where implemented.

**1155 — Golden-trace regression gate**
Intended behavior: Replay dozens of real past sessions against each new build or preset and diff tool-call sequences, final answers, and token divergence. Consumer: the CI/qualification gate. Behavior: kernel/preset changes validated against real behavior, not just tok/s.

**1156 — Counterfactual forks**
Intended behavior: Fork from any step, change a prompt or setting, and re-run live from the saved KV checkpoint to diff against the original. Consumer: the branch/replay API. Behavior: “what if” execution without rerunning the whole session.

**1157 — Online setting experiments**
Intended behavior: Randomize sessions across variants within an allowed envelope (draft length, ubatch, retrieval depth), log outcomes, keep winners. Never touches context, KV precision, or output length. Consumer: the request scheduler. Behavior: measured adaptive tuning.

**1158 — Response receipts**
Intended behavior: A signed record attached to each response with binary hash, model hash, settings, prefix hash, and cache source. Consumer: the response path. Behavior: every response is evidence-traceable.

---

## 1159–1211: Projection, Compaction, Safety, Code Intelligence, Memory Architectures

**1159 — Environment lockfile**
Intended behavior: One hash over model, template, tool manifest, adapters, and runtime; doubles as the snapshot compatibility key. Consumer: load/snapshot paths. Behavior: mismatched environments cannot silently load incompatible snapshots.

**1160 — Context knapsack**
Intended behavior: Score archived items by value per token and fill the evidence zone under a hard budget instead of fixed top-k. Consumer: the prompt projection. Behavior: the evidence zone uses its token budget optimally.

**1161 — Zoomable memory tree**
Intended behavior: Keep the raw record, turn gist, segment summary, and working state as levels with `zoom_in(id)` / `zoom_out(id)` tools so the model navigates detail. Consumer: memory tools. Behavior: the model chooses its level of detail.

**1162 — Usage-weighted salience**
Intended behavior: Frequently retrieved facts are promoted toward the working state; unused ones fall out of the projection while staying archived. Consumer: the retrieval/projection path. Behavior: high-value memory rises automatically.

**1163 — Prompt compiler with a linter**
Intended behavior: Describe the prompt as zones with budgets, compile to a token-exact layout, and warn when volatile text enters the frozen prefix. Consumer: prompt construction. Behavior: prefix stability enforced at compile time.

**1164 — Incremental render and tokenize**
Intended behavior: Cache tokens per message with safe boundary merging so a 500K-token history is not re-tokenized on every request. Consumer: prompt construction. Behavior: measured tokenization cost reduction.

**1165 — Semantic response cache (narrow)**
Intended behavior: Embedding-similarity cache for pure-knowledge questions with expiry tags; excluded from agent work where staleness is wrong. Consumer: the request path. Behavior: measured hit latency reduction with no stale-answer risk.

**1166 — Standing-orders compiler**
Intended behavior: Extract explicit rules verbatim with source IDs (e.g., “do not push”, “no resume”) and compile them into checks that run before every tool call. Consumer: the tool dispatch gate. Behavior: prose rules become enforced gates.

**1167 — Executable truthiness**
Intended behavior: Parse, lint, or compile generated code before showing it, with a bounded repair loop. Consumer: the tool-call dispatch layer. Behavior: syntactically invalid output is caught before execution.

**1168 — Effort dial**
Intended behavior: One setting (fast / standard / deep) maps to thinking budget, draft width, retrieval depth, and verification; a low-confidence probe can escalate. Consumer: the request pipeline. Behavior: one control governs all effort dimensions.

**1169 — Async approval queue**
Intended behavior: Non-dependent work continues while an approval waits, with a Windows toast notification. Consumer: the tool approval path. Behavior: approvals do not stall unrelated work.

**1170 — Capability packs**
Intended behavior: Skills, tools, grammars, and adapters bundled under signed, versioned manifests with rollback. Consumer: the capability loader. Behavior: capability changes are versioned and reversible.

**1171 — Workspace time travel**
Intended behavior: Shadow git or filesystem checkpoint at each tool boundary, paired with the KV checkpoint, so rewinding restores both conversation and files. Consumer: branch/replay API. Behavior: time travel restores workspace state, not just transcript.

**1172 — Two-phase edits**
Intended behavior: Plan → preview diff → commit, with an automatic undo point. Consumer: the edit tool path. Behavior: edits are reviewable and reversible.

**1173 — Capability broker**
Intended behavior: Every tool call passes policy checks (path allow-list, destructive-action class, rate limit) and is journaled; new code execution is sandboxed. Consumer: tool dispatch. Behavior: enforced policy at the tool boundary.

**1174 — Taint tracking**
Intended behavior: Mark tool output from web or untrusted files as untrusted; sensitive tool calls proposed afterward require confirmation. Consumer: tool dispatch + policy. Behavior: prompt-injection blast radius is bounded.

**1175 — Secret vault**
Intended behavior: Detect keys and tokens before they enter the archive or prompt; store them behind handles; optionally encrypt the archive at rest. Consumer: archive write and prompt construction. Behavior: secrets do not leak into transcripts or caches.

**1176 — Native MCP host and server**
Intended behavior: Manage MCP server lifecycles, health, timeouts, and canonical schemas; expose the runtime's own archive and status as a standards-compliant MCP server. Consumer: the runtime hub. Behavior: bidirectional MCP interop.

**1177 — Hook bus**
Intended behavior: User-scriptable events for pre-tool, post-tool, pre-compaction, on-loop, and on-snapshot. Consumer: the runtime event system. Behavior: users extend runtime behavior without patching it.

**1178 — Streaming tool execution**
Intended behavior: Start executing a read-only tool the moment its argument JSON closes, before the turn ends, with identity, cancellation, exactly-once execution, and duplicate suppression. Consumer: the tool dispatch path. Behavior: lower tool latency with no duplicate side effects.

**1179 — Tool-output shaper**
Intended behavior: Give the model a bounded view plus an archive handle, and let it page the rest in by range. Consumer: tool result projection. Behavior: large outputs are usable without blowing context.

**1180 — Windows UI Automation**
Intended behavior: Convert the UIA accessibility tree into compact text for computer use, with screenshots as fallback. Consumer: the computer-use tool surface. Behavior: GUI control through structured accessibility.

**1181 — Edge over CDP**
Intended behavior: Drive the installed Edge through its remote-debugging port; convert DOM to token-efficient markdown. Consumer: the browser tool surface. Behavior: web interaction without bundling a browser.

**1182 — Code intelligence**
Intended behavior: Tree-sitter repo map, symbol and dependency index, and an LSP bridge that feeds compiler diagnostics back after edits. Consumer: the workspace index and tool surface. Behavior: structural code queries at millisecond scale.

**1183 — Persistent Identity Architecture (PIA) & Default Mode Analog (DMA)**
Intended behavior: A five-layer memory architecture (episodic anchors, semantic fact store, identity profile, coherence engine, provider abstraction) maintains a coherent agent identity across sessions and provider changes; DMA adds a scheduled dual-pulse rhythm of directed and undirected work. Consumer: identity/memory systems. Behavior: continuity of identity and autonomous offline productivity.

**1184 — Event-Driven Salience Memory (Trauma Stream)**
Intended behavior: High-salience events (errors, critical decisions) are stored as discrete records and automatically injected into later prompt construction without explicit retrieval. Consumer: prompt projection. Behavior: critical failures and constraints are never forgotten.

**1185 — Episodic-to-Parametric Memory Consolidation (UniMem)**
Intended behavior: Novel or sparse tasks stay in an episodic buffer; recurring, reliable patterns are consolidated into parametric memory (e.g., a LoRA adapter). Consumer: the training/consolidation loop. Behavior: frequently used knowledge moves from slow retrieval into fast weights.

**1186 — D-Mem (Dual-Process Memory with Quality Gating)**
Intended behavior: A lightweight vector path for routine queries; a high-fidelity deliberation fallback; a multi-dimensional quality gate chooses between them. Consumer: the retrieval path. Behavior: fast for easy queries, thorough for high-stakes ones.

**1187 — RAMPART (Registry-Based Memory with Priority-Aware Transformation)**
Intended behavior: A prioritized, block-structured registry of active tasks, plans, and constraints, ordered by priority-aware transformation rules. Consumer: prompt projection. Behavior: critical context is never lost to truncation.

**1188 — Springdrift (Auditable Persistent Runtime with Normative Safety)**
Intended behavior: Case-based memory plus a runtime-immutable normative layer evaluated by deterministic axioms (no LLM calls) and ambient self-perception telemetry. Consumer: tool dispatch and state transitions. Behavior: auditable safety without model judgment.

**1189 — PIVOT (Trajectory Refinement as Optimization)**
Intended behavior: Treat trajectories as optimizable objects: generate candidate plans, execute to compute structured losses, evolve improved trajectories, verify against constraints, accept monotonically. Consumer: the agent planning/repair loop. Behavior: principled self-correction.

**1190 — Argus (Persistent Self-Evolving Agentic Runtime)**
Intended behavior: Distinct roles (Manager, Planner, Engineer, Reviewer) executing bounded missions over durable project state; memories, skills, and procedures are admitted only after role-owned review and verification. Consumer: the agent orchestration layer. Behavior: self-evolution through state and policy, not weight change.

**1191 — TokenSpeed (C++ Control Plane with Finite-State Machine)**
Intended behavior: Manage request lifecycles and cache ownership as a finite-state machine, with the type system enforcing safe resource reuse. Consumer: the server control plane. Behavior: race-free resource transitions.

**1192 — TT-Distill (O(1) Latent Algebraic Swapping)**
Intended behavior: Pre-allocated ring buffer in unified memory with no compute-graph recreation, giving near-instant context switching. Consumer: context/cache switching. Behavior: context switches without graph rebuilds or reallocation.

**1204 — VRAM weight scrubber**
Intended behavior: Periodically scrub resident weights and idle snapshots for bit-rot and verify checksums. Consumer: the idle maintenance loop. Behavior: silent corruption is detected.

**1205 — Shadow-reference canary**
Intended behavior: A reference implementation compared against the optimized path at runtime to detect divergence. Consumer: the verification path. Behavior: numerical drift is caught before it affects answers.

**1206 — Zero-copy forks**
Intended behavior: ReFS block cloning for branch stores on supported volumes. Consumer: the branch store. Behavior: branches cost near-zero disk.

**1207 — Duplex interruption**
Intended behavior: Live barge-in stop, merge, and resume with partial archive. Consumer: the request lifecycle. Behavior: interrupting generation never loses state.

**1208 — Remote helper node**
Intended behavior: Offload supported work to a remote machine. Consumer: the work dispatcher. Behavior: measured offload benefit.

**1209 — ETA and progress events**
Intended behavior: Calibrated request/queue ETA events emitted to clients. Consumer: the status/event stream. Behavior: clients show honest progress.

**1210 — OpenTelemetry export**
Intended behavior: Standard OTel span export compatible with standard consumers. Consumer: the telemetry pipeline. Behavior: runtime observability integrates with standard tooling.

**1211 — Embedded embeddings and reranker**
Intended behavior: A trained CPU embedding and rerank model connected to archive/workspace retrieval and skill/tool routing; the trigram baseline kept as an explicitly named lexical baseline. Consumer: retrieval and routing. Behavior: semantic/paraphrase retrieval measured against lexical-only.

---

## 1212–1274: Packaging, Orchestration, KV/Device Catalog, Skills, Flywheel

**1212 — Human-readable mirror**
Intended behavior: A full automatic lifecycle that exports human-readable mirror files with integrity verification. Consumer: the archive export path. Behavior: the archive is inspectable outside the binary.

**1213 — Round Table mode**
Intended behavior: Actually run a model list and score generated answers: planner/verifier/synthesizer nodes execute real models and compare outputs. Consumer: the round-table endpoint. Behavior: multi-model comparison produces real scored answers.

**1214 — Workload-calibrated quantization**
Intended behavior: Choose per-layer or per-block quantization based on measured workload sensitivity. Consumer: quantization configuration. Behavior: measured quality/performance improvement.

**1215 — Idle self-training**
Intended behavior: A continuous verified train → export → serve → log loop using the runtime's own verified trajectories. Consumer: the training flywheel. Behavior: the runtime improves its successor from real usage.

**1216 — MoE ideas from BigMoeOnEdge and upstream** *(gated: Phase 8)*
Intended behavior: Expert placement, cache, and streaming mechanisms for MoE models. Consumer: the MoE loader/planner. Behavior: measured MoE speedups where prerequisites are met.

**1217 — iGPU helper** *(deferred by owner decision)*
Intended behavior: Helper inference on the iGPU. Not implemented: owner selected CPU helpers. Do not use the iGPU.

**1218 — Preemptive scheduler**
Intended behavior: Ubatch preemption with checkpoint resumption; inference leases that allow interrupting and resuming work. Consumer: the scheduler. Behavior: priority work preempts lower-priority work cleanly.

**1219 — Verify by logit fingerprint**
Intended behavior: Compare a restore logit fingerprint against a reference to detect corruption. Consumer: the restore probe. Behavior: corrupted restores are rejected.

**1220 — Per-shape kernel autotuner**
Intended behavior: Choose the kernel variant per shape based on measured timings. Consumer: the kernel dispatch. Behavior: measured per-shape performance.

**1221 — Game mode**
Intended behavior: Durable unload and warm-restore transitions when other applications need resources. Consumer: the resource governor. Behavior: the desktop stays responsive, then work resumes quickly.

**1222 — Hardware telemetry**
Intended behavior: Complete clock, power, thermal, and NVMe feedback. Consumer: the telemetry/status endpoint. Behavior: accurate hardware state visible for decisions.

**1223 — Broad API surface**
Intended behavior: Chat, Responses, and Anthropic routes plus memory/tool/protocol paths and dedicated embed/rerank services. Consumer: the server routing layer. Behavior: broad client compatibility.

**1224 — Feature modules over the stable C ABI**
Intended behavior: Versioned stable-C-ABI feature-module isolation on top of native extension loading. Consumer: the module loader. Behavior: third-party modules load without ABI breakage.

**1225 — Glass-box UI**
Intended behavior: Interactive indexing, injection, archive, and configuration panels in the dashboard. Consumer: the web UI. Behavior: users can inspect and control runtime state.

**1226 — Subagent as an extra slot on the same model**
Intended behavior: An isolated inference slot on the same loaded model provides the subagent backend (not a callback returning excerpts); preserves single GPU inference ownership and checkpoint isolation. Consumer: `set_rlm_subcall_handler` / `spawn_agent`. Behavior: delegated calls run real inference.

**1227 — Tree verification with shared KV reads**
Intended behavior: Verify a draft tree using shared KV reads across branches in one pass. Consumer: the speculative verification path. Behavior: branch verification without duplicating KV reads.

**1228 — Bit-plane Q8 for self-drafting**
Intended behavior: Use the high-bit plane of Q8 weights for drafting and full weights for verification. Consumer: the draft path. Behavior: cheaper drafting with exact verification.

**1229 — Layer-skip self-draft**
Intended behavior: Skip layers to draft, then verify with the full target. Consumer: the speculative decode path. Behavior: measured speedup where it wins; default-off where slower.

**1230 — Quantized self-draft**
Intended behavior: Draft with quantized weights, verify with full weights. Consumer: the draft path. Behavior: measured drafting cost reduction.

**1231 — Activation sparsity (opt-in)**
Intended behavior: Skip activations below a threshold during compute. Consumer: the compute kernels. Behavior: measured compute reduction with recorded accuracy impact.

**1232 — Two-stream CPU/GPU pipelining**
Intended behavior: Overlap CPU and GPU compute streams for supported operations. Consumer: the execution engine. Behavior: measured overlap benefit.

**1233 — Weights on the GPU, KV elsewhere**
Intended behavior: Put all weights on GPU and page KV to host, targeting the 500K slowdown where block-sparse reads allow. Consumer: the placement policy. Behavior: measured trade-off for the user's decision.

**1234 — Infinity Cache**
Intended behavior: Tune for RDNA2's 128 MB Infinity Cache. Consumer: kernel layout/dispatch. Behavior: measured RDNA2-specific gain.

**1235 — Async copy engines**
Intended behavior: Use async DMA copy engines for model-layer and compute overlap. Consumer: the transfer path. Behavior: measured transfer/compute overlap.

**1236 — Whole-token GPU loop**
Intended behavior: Keep the entire token loop on GPU. Consumer: the decode loop. Behavior: reduced host roundtrips.

**1237 — CPU side**
Intended behavior: A matched Zen 4 / affinity / large-page performance program. Consumer: the CPU thread/affinity configuration. Behavior: measured CPU-side performance.

**1238 — Clock profile**
Intended behavior: Supported driver control of GPU clocks with measurement. Consumer: the DVFS path. Behavior: measured clock/power benefit.

**1239 — Per-shape autotune**
Intended behavior: Per-shape kernel autotuning (see 1220). Consumer: the kernel dispatch. Behavior: measured per-shape performance.

**1240 — AXIOM (Hyperdimensional Computing for Zero-Retrieval KV Injection)**
Intended behavior: Project knowledge directly into the KV cache via hyperdimensional computing (“latent priming”), removing the retrieval step. Consumer: the knowledge-injection path. Behavior: small models operate with injected knowledge without a RAG pipeline.

**1241 — HVKV (Hypervector KV Cache Retrieval)**
Intended behavior: Represent KV entries as high-dimensional hypervectors and retrieve only the most relevant entries at each decode step. Consumer: the KV read path. Behavior: memory pressure becomes a retrieval problem.

**1242 — Reservoir Computing as a Language Model**
Intended behavior: A large fixed recurrent reservoir projects inputs to a high-dimensional state; only a lightweight readout is trained. Consumer: the model runtime. Behavior: dramatically reduced training/energy for certain tasks.

**1243 — Single-Kernel Fusion for the Entire Decode Loop**
Intended behavior: Fuse the entire autoregressive decoding loop (all tokens × all layers × all ops) into a single kernel dispatch, eliminating per-kernel launch overhead. Consumer: the decode path. Behavior: measured launch-overhead reduction.

**1244 — Mirage Persistent Kernel**
Intended behavior: Transform model inference into a single high-performance mega-kernel with an SM-level graph representation capturing data dependencies. Consumer: the execution engine. Behavior: cross-operator pipelining inside one kernel.

**1245 — Beyond (Anisotropic/Non-Uniform Quantization with Implicit Regularization)**
Intended behavior: Learnable non-uniform quantization acting as an implicit regularizer; 4-bit code with ~5.0 effective bits/scalar. Consumer: quantization configuration. Behavior: compression with perplexity below the full-precision baseline.

**1246 — Neurosymbolic Hybrid Architecture for Consumer Hardware**
Intended behavior: Physically isolate non-deterministic semantic parsing (LLM) from deterministic logical operations (symbolic engine) via intent routing + symbolic execution. Consumer: the tool/reasoning pipeline. Behavior: high-concurrency logical inference beyond pure neural.

**1247 — Video via the GPU's decode engine**
Intended behavior: Use the GPU's hardware video decode engine for video ingestion. Consumer: the media ingest path. Behavior: efficient video frame extraction.

**1251 — Native progressive disclosure**
Intended behavior: A skill registry with `load_skill` plus actual skill bodies, resource/script tools, and lifecycle. Consumer: the skill system. Behavior: the model discovers and loads real skills, not just schemas.

**1252 — Skill router**
Intended behavior: A routing helper backed by a real embedding model against the actual catalog. Consumer: request routing. Behavior: relevant skills selected from the real catalog.

**1253 — Skill self-authoring with approval**
Intended behavior: Reviewed skill authoring where new skills require approval before use. Consumer: the skill system. Behavior: the agent can propose new skills under review.

**1254 — Per-skill capability manifest**
Intended behavior: Enforce per-skill manifests for all script and resource execution. Consumer: the execution gate. Behavior: a skill can only use what its manifest allows.

**1255 — Tool-chain macros**
Intended behavior: Named, reusable sequences of tool calls with parameters. Consumer: the tool dispatch. Behavior: common chains run as one macro.

**1256 — Subagent roles**
Intended behavior: Role schemas backed by a real model backend (see 1226). Consumer: the subagent pool. Behavior: roles execute real inference.

**1257 — Definition-of-done gate**
Intended behavior: A real task verdict that blocks finalization and training promotion until the task is verified complete. Consumer: the completion path. Behavior: incomplete work cannot be finalized or promoted.

**1258 — Per-model tool-format adapter**
Intended behavior: Complete model-family coverage plus repair behavior for tool-call normalization. Consumer: the tool-call parser. Behavior: each supported model family's tool format parses correctly.

**1259 — Skill ratings from shootouts**
Intended behavior: Score skills via measured shootouts. Consumer: the skill system. Behavior: skills are ranked by measured performance.

**1260 — Experience replay**
Intended behavior: Source-ranked example selection across tasks, wired into runtime context. Consumer: the retrieval path. Behavior: relevant past experience is offered to the model.

**1261 — Triggered agents**
Intended behavior: Scheduled and webhook-driven model missions. Consumer: the scheduler/webhook handler. Behavior: the agent runs on events, not only on user turns.

**1262 — Trained KV caches ("Cartridges")**
Intended behavior: Pre-trained KV states loaded as reusable context. Consumer: the KV loader. Behavior: a trained cartridge substitutes for prompt prefix text.

**1263 — Compressed setup prefix**
Intended behavior: Compress the setup prefix while preserving its checkpoint reuse. Consumer: the prompt projection. Behavior: smaller setup footprint without breaking reuse.

**1264 — Document-to-adapter hypernetworks**
Intended behavior: Generate a LoRA adapter from a document. Consumer: the adaptation pipeline. Behavior: a document becomes a small weight delta rather than prompt text.

**1265 — Retrieval heads**
Intended behavior: Dedicated attention heads trained to retrieve from context. Consumer: the model runtime. Behavior: improved retrieval accuracy.

**1266 — Self-quiz recall monitor**
Intended behavior: Periodically quiz the agent on its own stored facts and measure recall. Consumer: the idle/monitor path. Behavior: recall degradation is detected early.

**1267 — Cache chaos tests**
Intended behavior: Inject faults (corruption, truncation, mismatch) into the cache path and verify detection/recovery. Consumer: the test/verification suite. Behavior: cache failures are caught, not silently tolerated.

**1268 - Two-key rule for destructive actions**
Intended behavior: A scoped single-use gate plus an independently model-derived second proposal, distinguished from a grant. Consumer: the destructive-action policy. Behavior: destructive actions require two independent confirmations. Honest limit: one human grant plus a model proposal is accepted and reported as `model_second_key` (the model counts as the second key), and the substring/command heuristic is advisory rather than a security boundary; the OS sandbox (restricted token, job object, low integrity where applicable) is the actual enforcement boundary.

**1269 — Injection susceptibility profiling**
Intended behavior: Profile how susceptible the model is to prompt injection. Consumer: the safety test suite. Behavior: measured risk profile per model.

**1270 — Copy-versus-generated tagging**
Intended behavior: Tag every response span as copied from a source or model-generated. Consumer: the response path. Behavior: provenance is visible per span.

**1271 — Prompt evolution on golden traces**
Intended behavior: Evolve prompts against golden traces with measured outcome improvement. Consumer: the offline optimization loop. Behavior: prompt changes are evidence-driven.

**1272 — Habit prefetch**
Intended behavior: Prefetch resources the agent habitually uses next. Consumer: the prefetch path. Behavior: latency hidden by anticipation.

**1273 — Guarded self-evolving tools**
Intended behavior: A composite discovery → replay → review → promotion loop for self-authored tools, on top of extension loading. Consumer: the extension/evolution system. Behavior: the agent improves its own tools under review.

**1274 — ReMoE (router fine-tuning for expert reuse)** *(gated: Phase 8)*
Intended behavior: Fine-tune the MoE router to bias toward recently selected experts, creating temporally stable routing that matches cache locality. Consumer: the MoE router. Behavior: fewer expert evictions and measured decode speedup.

---

**Gates carried into this specification:** 1129 (MTP head), 1216/1274 (Phase 8 MoE), 1217 (iGPU — do not use). All other entries are open intended-behavior items, each satisfied only when mechanism, consumer, and observable behavior are present and measured or explicitly waived.