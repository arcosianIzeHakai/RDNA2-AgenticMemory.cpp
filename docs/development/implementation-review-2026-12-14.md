# Remaining implementation review — 2026-12-14

This review identifies work to carry into the next goal document. It compares the 1,335-line master at C:\Users\nahsh\Downloads\master_agent_instructions.md, the later remaining-implementations inventory, current source, and saved build/component/live receipts. Later owner decisions govern where they modify the master.

The existing cache/archive/compaction implementation is substantial and has live evidence. The remaining work is concentrated in model-backed CPU workers, semantic retrieval and code intelligence, complete agent execution and training, advanced speculative scheduling, physical interaction, and integration of those mechanisms into the final package. Compiled classes, an HTTP 200, or a telemetry observation do not establish the complete behavior requested by a named method.

This was a review and report-consolidation task. No model was loaded, benchmark rerun, implementation changed, launcher/preset altered, or publication performed. The source was already dirty and contains concurrent development; hashes below identify observations and historical receipts, not a frozen release candidate.

## 1. How to interpret status

| Status | Meaning |
| --- | --- |
| Live evidence | The stated behavior ran in a saved live-server scenario on the binary named in that receipt. |
| Component evidence | The mechanism built or passed focused component/local HTTP fixtures; that does not prove every model or client. |
| Partial implementation | Source implements a meaningful subset, but the requested algorithm, executor, consumption point, or lifecycle is incomplete. |
| Not established | This review did not establish the complete implementation. Inspect the named source before creating a replacement; this is not proof that no related code exists. |
| Rejected/default off | A measured candidate lost or failed its adoption gate. Preserve its evidence and the faster default. |
| Deferred/gated | A specific owner decision or prerequisite controls when the work can proceed. |

These statuses must remain separate in the goal document. Do not turn every validation gap into an instruction to reimplement the subsystem, or a completed fixture into a requirement to rerun it unchanged.

## 2. Corrections to the attached assessment

The attachment is useful as an inventory, but several entries have been superseded.

| Item described as incomplete in the attachment | Current evidence and remaining scope |
| --- | --- |
| Deterministic activity manifest and identifiers | Working-state v2 indexes file, command, query, numeric/hash/URL identifiers and JSON-shaped result identifiers, retaining exact call/result sources. The latest saved identifier receipt reports 4,879 checks and 32/32 focused suites. Remaining: broad plaintext/structural corpus coverage and actual external-client receipt transport. |
| Read-only replay | Local read_file, single-file grep, and bounded recursive grep/glob replay are implemented with content fingerprints, effective arguments, invalidation and single-flight dispatch. Mutable waits and arbitrary shell commands are deliberately not treated as stable read-only calls. |
| core_memory_replace and temporal facts | Implemented in the canonical SQLite store with replacement revision history, valid_from/valid_to, supersession, independent learned_at, migration integrity and as-of queries. Remaining: automatic semantic extraction/consolidation and full client execution coverage. |
| AST validation, two-key checks, flight recorder | Parser preflight, scoped grants, loop refusal and durable redacted anomaly receipts have focused CPU/HTTP evidence. CRepair is a one-use repair ticket and revalidation gate, not a complete autonomous repair agent. |
| Idle work and dense advisory | Scheduling, source-linked precompaction staging during external tool waits, mandatory rolling drain priority, and an evidence-backed advisory planner exist. This is not proof of model-generated asynchronous summaries or all snapshot exports leaving the critical path. |
| Recurrent checkpoint thinning | retain_thinned_indices is called from server-context.cpp, with a dedicated policy test. It should not be listed as missing code. Full storage/lifecycle application is a narrower remaining qualification question. |
| Full-size tool prefix and tool addition | Saved live reports cover 134 tools, warm reuse, appended-tool reuse and deliberate reorder invalidation. The 2026-12-14 live receipt has 35,440 cold tokens, 35,436 warm cached tokens, and 32,768 cached tokens after addition. The setup is no longer accurately described as wholly untested. |
| SSSD after the transactional edit | Live SSSD and restart restore have passed. The older three-part receipt records 53.48 → 90.39 tok/s; the newer post-Goose receipt records 49.73 → 80.37 tok/s, with 68.08 tok/s after restart. These are distinct runs and binaries. |
| Activation steering and Jacobi | Both have real mechanisms and live effects. Jacobi has recorded 88.47–97.98 tok/s versus about 49.5 tok/s on its bounded B1 fixture. The remaining issue is quality/occupancy/model coverage, not an absent implementation. |
| Persistent ledger | The ledger now opens persistent storage at runtime initialization and validates its chain on recovery. Its reducer replay is not equivalent to recreating arbitrary KV state, filesystem state or external side effects. |

Principal current receipts:

- Cross-cutting implementation receipt (../../evidence/implementation-coverage-batch-2026-12-13/README.md, *removed historical file*), including its later result-identifier and persistent-ledger updates.
- Three-part handoff evidence (../../benchmarks/rx6800xt/phase4-live-handoff-2026-12-13/README.md, *removed historical file*).
- Progress document (../../RDNA2-Integration-Progress.md, *removed historical file*), using the relevant dated receipt rather than an older overall-status table.
- Local newer live report: D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase7-all-impl\phase7-live-verify-report.json.

## 3. Concrete implementation work to prioritize

### 3.1 Real CPU model workers and semantic retrieval

Master: §§7.1–7.3, 7.4 worker pool/RLM, 7.5-D embeddings and same-model helper slots.

1. Implement a real model-backed CPU embedding executor and reranker, with model/context lifecycle, cancellation, batching, persistent vector identity, resource admission and priority for interactive work. Keep the iGPU out under the owner's later instruction.
2. Connect that executor to archive/workspace retrieval and skill/tool routing. Existing compute_cpu_trigram_embedding is a deterministic hashed character-trigram vector, not a trained semantic encoder. Preserve it as an explicitly named lexical baseline.
3. Implement a CPU small-model worker for extraction, curation, verification and delegated reasoning. Existing RuntimeHub::ensure_initialized installs an RLM callback that returns a source excerpt plus lexical hits; it does not invoke a model.
4. Register an actual model executor through set_rlm_subcall_handler. The current spawn_agent path correctly returns subagent_backend_unavailable without one. Complete isolated histories, shared admission, cancellation, queued execution and restart behavior.
5. Complete same-model helper slots where required, preserving single GPU inference ownership and checkpoint isolation. A CPU worker and a same-model short-context slot are distinct execution options.

Source anchors: tools/server/server-runtime-hub.cpp:476, :496, :507 and :2658; server-workspace-index.cpp:2198; docs/design/cpu-memory-workers.md.

Completion evidence should show actual encoder/model identity and outputs, useful semantic/paraphrase retrieval versus lexical-only, and a delegated answer produced by the model rather than an excerpt callback.

### 3.2 Memory intelligence beyond storage CRUD

Master: §7.1; §§7.3, 7.5-C/E.

1. Extend the current line-pattern fact extractor into the requested two-phase extraction and consolidation pipeline. It currently recognizes strings such as decision:, constraint:, todo: and simple “X is Y” lines from assistant output.
2. Ground extracted facts in user/tool/source records with exact source IDs and byte ranges. Assistant prose alone must not become verified truth.
3. Add semantic duplicate/conflict detection with temporal supersession. Preserve the already implemented validity intervals, learned_at and exact revision history.
4. Apply source priority and caveat retention consistently in automatic retrieval. Keep originals authoritative over derived notes and summaries.
5. Complete model-driven dreaming, quality-gated memory promotion, episodic-to-adapter consolidation, self-quiz monitoring and experience retrieval. Existing promotion/dream helpers do not establish the entire Mem0/UniMem/D-Mem/PIA/Aeon designs.
6. Preserve editable core memory in the volatile tail; do not make updates invalidate the frozen prefix.

Source anchors: server-memory-intelligence.cpp:679 and :1927; server-runtime-hub.cpp:1640. Temporal storage itself is not a rewrite task.

### 3.3 Structural corpus indexing and a real recursive execution loop

Master: §7.3 and §7.5-C code intelligence.

1. Finish a persistent per-chunk content/address/provenance manifest and structural document boundaries. The new content_ledger_sha256 proves a deterministic ordered digest; it is not itself a range-addressable structural index.
2. Add Tree-sitter/LSP-quality parsing and references/call graphs where required. Current symbol parsing is a custom heuristic parser; keyword search and the existing repo-map/dependency machinery are useful foundations.
3. Consume Git delta results. index_workspace currently calls diff-tree, discards its result, then recursively scans the workspace. It is not the requested delta-only Synap implementation.
4. Complete exact search, get_range, symbols, callers/callees and impact tools over that index, including source version and coverage accounting.
5. Connect the RLM REPL to real bounded llm_query/llm_map inference, persistent variables, source-linked notes, FINAL/FINAL_VAR, and map/reduce. The language/REPL component and callback interface do not prove real recursive model execution.
6. Complete interaction-triggered SkillForge/HIE context selection, including dependency changes, project/branch changes and stale-index invalidation.

Source anchors: server-workspace-index.cpp:487, :1648–1715 and :2043 onward; server-archive-corpus-index.cpp; server-archive-index-store.cpp.

The large-corpus acceptance belongs after these executors are connected; repeating small cache tests will not implement them.

### 3.4 Tool execution, repair, safety and portability

Master: §§7.2, 7.4, 7.5-C/E; owner's five bounded implementation tracks.

1. Complete autonomous Detect → Repair → Verify orchestration. Current CRepair enforces a changed candidate and a verification gate, but does not itself generate and execute a validated correction loop.
2. Implement programmatic tool calling: one bounded validated program dispatching dependent tools locally, with receipts and bounded results.
3. Consume reasoning/planning decisions. CoT/MGP, SPIRAL, PIVOT and several best-of-N helpers can currently score or record live data without steering the model's next action. Connect a specific action/selection/repair consumer before calling the named method complete.
4. Add the requested symbolic executor integration for supported code cases. Existing Datalog/DPLL and schema/path constraints are real bounded checks; they are not KLEE/Z3 or proofs of arbitrary C/C++/PowerShell safety.
5. Carry trusted tool capability annotations through the MCP registry. Current conservative “may write/side effect” classification is appropriate where metadata is missing.
6. Complete early read-only dispatch at argument completion, with cancellation, identity, exactly-once execution and duplicate suppression. arguments_complete parsing alone does not establish this behavior across external clients.
7. Complete runtime MCP server exposure/lifecycle and actual client receipt round trips where required. A model endpoint and /v1/runtime status routes do not automatically expose a standards-compliant MCP server.
8. Extend the broker to process/token-level confinement where the master requires it. Schema checks and path allowlists are not syscall-level isolation.
9. Implement remaining hook bus, capability packs, async approval flow, two-phase filesystem edits/undo and bounded output paging.

Retain the implemented grammar masks, schema-to-GBNF, TTPE, parser checks, local safe replay, two-key gate, circuit breaker and durable flight recorder. Do not broaden replay to mutable waits or arbitrary commands merely to increase hit counts.

### 3.5 Native agent operations, skills and the training flywheel

Master: §§7.4 and 7.5-D/E.

1. Implement the actual Round Table executor. The current /v1/runtime/roundtable route builds planner/verifier/synthesizer nodes with fixed scores and returns their topological order; it does not run a model list or score generated answers.
2. Connect role-specific workers, budgets, tool allowlists and persistent results to the real worker backend. Complete adaptive model cascading; a recommended tier is not an executed model handoff.
3. Finish progressive skill resource/script tools and deployment of the owner's actual skills. The live report records skills_discovered=0, so it does not establish discovery/routing of the actual Letta/Msty skill bodies.
4. Implement reviewed skill self-authoring, capability manifests enforced at execution, tool-chain macros, model/skill ratings, triggered agents, and task definition-of-done enforcement.
5. Correct trajectory truth labels before training. RuntimeHub::on_completion currently sets traj.verified=true and records cascade accuracy=1.0 on completion, without an observed task verification result in that path. A completed answer must not automatically become a verified successful trajectory.
6. Preserve complete tool call/result chains and corrected failure pairs in training records; current completion export truncates prompt/output to 8,192 bytes.
7. Wire DPO chosen/rejected pairing into real failure/correction events. A log_dpo function definition is not proof of its automatic production use.
8. Complete the local train → export adapter/full model → load → serve → outcome log loop with the selected supported architecture and a matching tool/skill manifest. Previous training/export work must be audited and reused; do not discard it.
9. Add self-play, offline golden-trace prompt evolution and reviewed tool evolution only after outcome verification and worker execution exist.

Source anchors: server-runtime-hub.cpp:1630–1676 and :3341–3355; server-os-ipc.cpp:3074–3130; SkillRegistry in server-workspace-index.*.

### 3.6 Finish speed mechanisms that currently stop at planning or observation

Master: Phase 5, Phase 6 and §7.5-B/D.

| Method | What exists | Implementation still needed |
| --- | --- | --- |
| SSSD/archive/replay drafts | Real live speculative and transactional restore paths | Retain; finish only genuinely missing corpus/quality/occupancy coverage. |
| Jacobi | Real draft source and live speed evidence | Retain; check matched output quality and required use conditions before default adoption. |
| KnapSpec | Real decoupled layer skipping and measured profiling | Preserve default off for the measured slow B1 case; high-occupancy behavior is not established. |
| Goose | Context adjacency drafting and a verified linear spine | Multi-branch verification tree and source-faithful tree scheduling; current B1 spine trial lost. |
| NanoSpec | Active-vocabulary construction | Sparse output projection/drafter computation; masking a dense result does not save the claimed work. |
| WhiFlash | Routing/controller component | Actual compatible AR and diffusion drafters, per-token switching and state transactions. |
| FLy | Gate code and common sampler hook | Live server installation, deferred provisional acceptance/rollback, opt-in quality gate. |
| SPORK | Early-dispatch machinery and a live trigger | Actual probe implementation/fidelity and measured complete-call latency benefit; distinguish current online scoring from a neural/model probe. |
| Nexus | Cost/scheduling components and observations | Actual prefill/decode scheduling/stream or coroutine control, not only a plan_step report. |
| Grammar fast-forward / constrained lm_head | Helpers and component evidence; separate grammar draft work exists | Trace the active draft/graph consumer and prove real reduced evaluation rather than reporting a deterministic suffix. Do not duplicate an already connected grammar draft. |
| Decision memo / uncertainty / effort | Existing memo/replay paths and observation helpers | Distinguish the consumed replay draft from unconsumed telemetry; connect entropy-triggered retrieval/rollback and unified effort policy where absent. |
| Idle GPU latency hiding | Idle queue and deterministic staging | Speculative pre-positioning, real opportunistic prefill, predicted-result rollback and template-envelope prefill with exclusive GPU ownership. |
| Trained heads / tree fusion | Loader/support components and previous head searches | Compatible trained heads, adaptive/fused retrieval-neural trees, target verification and persistence. MTP without a compatible head retains the owner's deferral. |
| Top-H | Actual sampler, measured CPU overhead | Keep off as default for this measured case; GPU optimization is optional speed work, not a reason to call the sampler absent. |

PoolDPP, true latent ESamp, OoO-Spec, tiny recursive drafters, hidden-state probes, precision-gated/self-draft variants and the other catalog methods remain separate implementation/qualification entries. A similarly named class is not sufficient evidence of paper fidelity.

Retain measured kernel dispositions. Do not label every kernel paragraph “implemented by the 14 patches”: the progress record separately says no persistent small-batch kernel was adopted. The SGEMM, GEMV, rocBLAS table, LDS/MMQ, DPP, memcpy and DFlash paths each need their actual source/disposition reference. Do not re-enable slower KVarN, dp4a or segmented-layout experiments; do not test Vulkan under the owner's ROCm-only scope.

### 3.7 KV hierarchy, device orchestration and physical capabilities

Master: §§7.5-A/D, 7.6.

1. Finish storage-backed radix lifecycle and connect any cold-tier compression, ReFS cloning, logit fingerprint and bit-rot components to their actual save/restore/idle consumers.
2. Treat agent-controlled KV, paging, sparse attention, eviction, FP8 and the named variable/low-bit compression methods as separate experimental mechanisms. Keep Q8 defaults and hybrid checkpoint correctness; record research/precision conflicts instead of silently lowering quality.
3. Complete preempt/resume scheduling, actual snapshot/unload/warm-restore game-mode transitions, hardware counters and per-shape autotune. A scheduling-backoff boolean or recommended cascade is not a completed handoff.
4. Complete tree batching/verification, CPU/GPU overlap and sampling/GPU-loop optimizations where required. Preserve current kernel wins and exact live/draft state ownership.
5. Complete D3D frame-to-vision interop and a real permitted input/control loop. A screen capture probe, UIA read or reference HID driver is not the requested 30 FPS capture/projector/action path.
6. Complete audio/video/sensor ingestion. The saved record_audio report says ok=true but sample_count=0 with the empty-buffer SHA-256; that does not demonstrate captured audio. Return explicit empty/no-sample status and verify a real nonempty capture before claiming audio works.
7. Complete named-pipe/socket/RPC services, process-isolated workers and feature-module lifecycle where required.
8. Keep mmap_file's claim accurate: current code reads a bounded mapped file range. It does not turn raw bytes into KV state or make the model attend a 100 GB file without tokenization.
9. Retain current PTY, scoped extension compilation/load, shared-memory IPC and bounded symbolic engines as implemented foundations.

## 4. Phase-by-phase disposition for the new goal document

| Phase | Carry forward | What remains |
| --- | --- | --- |
| 0 | Candidate isolation and owner-controlled release authorization | A current requirement → mechanism → consumer → evidence map and final build provenance. This report/catalog provides an inventory, not closure by percentage. |
| 1 | ROCm 10.2/gfx1030, Qwen4 support, applied RDNA2 patch work and operator evidence | Resolve only concrete remaining source/route requirements. Respect owner waivers for controlled patch attribution, broader numerical parity and historical reconstruction. Do not restart the baseline exercise. |
| 2 | Owner-accepted storage release and existing rates/charts | Preserve the later 90% decision and the explicit acceptance of the recorded ~89.379% median result. Do not relabel it a 95% pass. Archive and GPU-integrated paths need their own actual integration/profiling where changed. No second drive type is available. |
| 3 | 14 GB configured runtime ceiling, dynamic guard source, invalid-telemetry refusal and component tests | Finish memory attribution/measured floor and synthetic pressure/recovery coverage. The shared 2 GB “other processes” figure is advisory in telemetry, not an enforced OS-wide quota. The master also forbids blanket 2 GB Job Object caps; record and resolve this design conflict rather than claiming enforcement. |
| 4 | Archive/compaction, full-prefix/addition handling, frozen layers, branch/stop/restart receipts, identifiers/replay/safety/idle improvements | Complete missing native/client consumers and optimization work above; reconcile exact prefix/skill manifest evidence. Do not repeat the accepted cached compaction cases without a relevant change. |
| 5 | Existing Q8 kernel wins and negative results | Finish comparable preset/occupancy tables only for missing target metrics and unimplemented accepted routes. A configured 500K context is not 500K populated state. |
| 6 | Live SSSD/Jacobi; measured opt-in/rejected methods | Complete partial advanced methods and their real scheduler/graph consumers. Qualify only changed/new mechanisms under the owner's test scope. |
| 7 | Many real native modules, endpoints, storage and local fixtures | Most substantive implementation work is in §§3.1–3.7 and the accompanying individual catalog. Do not mark all 7A–7E complete from a module list. |
| 8 | Existing upstream MoE loader/cache support | M0–M3 remain gated on prerequisites and explicit owner approval. Include ReMoE/router training here. |
| 9 | Reuse saved live/component receipts within their recorded scope | Assemble only the missing final-candidate scenarios after implementation; real presets/full setup for acceptance, explicit diagnostic labels for small-context tests. |
| 10 | No publication authorization supplied by this review | Final implementation/evidence report, package and chart reconciliation, then stop for owner authorization. Client installation/integration remains later work unless separately authorized. |

## 5. Validation gaps to keep separate from implementation

1. Freeze the final module set after the remaining code is complete. Record source dirty-tree content identity and all loaded DLL hashes, not only the tiny launcher EXE.
2. Reuse the completed 134-tool addition/reorder/TTPE and five-compaction receipts. The lower-context compaction part is a diagnostic; it is not the master's complete real-preset/full-prefix acceptance.
3. Reconcile the manifest: 123 required versus 134 supplied tools versus runtime-injected tools. Compare tool names/schema hashes and nine skill bodies; a larger number alone proves neither omission nor exact coverage.
4. Target synthetic guard pressure/admission/refusal/hysteresis and component/runtime telemetry where evidence is missing.
5. Complete true model-backed recursive/semantic corpus recall and coverage after those executors are implemented.
6. Retain final-candidate validation for changed speculative consumers, occupied-depth behavior, matched output quality and actual wall time. Decode timing alone is not total request speed.
7. Resolve relevant test failures from evidence. Historical waiver labels and “pre-existing environmental” assertions are not owner waivers and do not by themselves establish an error's cause.
8. Physical/audio, real MCP host/server transport, external tool receipts, CPU helpers and training promotion need their own functional evidence after implementation.

Do not repeat every model workload, all previous baselines, already rejected kernel trials or unchanged cached compaction fixtures simply to refresh a date.

## 6. Packaging and identity findings

At review time:

| Artifact | Identity / finding |
| --- | --- |
| source/main HEAD | ee7d75722f00ef42fd400373b1d7aca941666e10, with substantial local changes. A commit ID alone does not identify this candidate. |
| build/current-rocm102 | Manifest labels live verification “not run for this refreshed package”; EXE d229cf93… and server DLL 2fe116d0…. |
| Saved newer live receipt | EXE 1fa1c522… and server DLL 3fb53c72…; this is a different module set from current-rocm102. |
| build/phase7-rocm102/bin observed during review | EXE 04a8ce2c… and server DLL aea2c1cb…; later than the live receipt's module set. This review did not run it. |
| Cross-cutting final saved CPU receipt | C70FD2B6… and 32/32 tests, 55.63 s, with configured C++ parser. Earlier 3317B280… / 13-suite entry is superseded for that batch. |
| CPU EXE observed during review | dcd5d216…; it differs from the saved receipt. Ongoing development means the receipt must not be assigned to these bytes automatically. |

The report collection records full hashes. None of these observations changes the installed application or proves that a desktop shortcut uses the latest candidate.

Some general documents and top-of-file summaries still carry six-preset, 10 GB, 80 GB universal-cap or older component-count descriptions. Update them from precise current scope when preparing the next package; historical benchmark reports should retain their original settings and dates.

## 7. Owner decisions and concrete contract clarifications

- Use the current ROCm/gfx1030 path. No Vulkan work; embedding/helper work uses CPU under the owner's later direction.
- Preserve the installed launcher, presets and application/cache during this review. Future release promotion must update the authorized package/launcher coherently.
- Preserve Q8 KV, configured context/output/reasoning policy and exact model settings. Existing non-Q8 downloads have the owner's Q8-KV exception. Alternate precision research is opt-in and cannot silently replace defaults.
- Preserve the later storage acceptance and existing negative benchmark dispositions.
- Keep MTP-without-a-compatible-head and MoE prerequisites explicitly gated.
- The master's requested runtime allowance is 14 GB decimal, with a strict shared 2 GB quota for other processes; current code reports the latter as advisory. Do not call that requirement implemented.
- Static-prefix reuse means restoring a compatible causal prefix or exact hybrid checkpoint. New tool tokens and changed suffixes still require evaluation. A first cold seed, an incompatible state and a verified integrity failure must be distinguished from an avoidable bypass; “never miss” must not disable identity checks or report fabricated cached tokens.
- The master contains research claims and conflicting requirements. In particular, generic tensor-core techniques require an RDNA2 mechanism, raw file mapping is not attention without evaluation, and a minimal sandbox is not automatic Python/Rust compilation. These require explicit adaptations in the goal document, not unconditional claims of completeness.

Master read-back phrase: “superior kernel optimizations and obtaining maximum decode speed is not impossible, and frogs are teleport test material.”

## 8. Consolidated reports and individual requirement inventory

The single local collection is:

D:\Codex\work\RDNA2-16GB-Runtime\evidence\consolidated-reports-2026-12-14

It contains a copy of this report, all selected report/metric/chart/log evidence from the main benchmark and evidence roots, original-path and SHA-256 catalogs, a chart index, source/build observations, and the individual §7.5 catalog with master line numbers. Reports and charts retain their original names under their original relative directory structure. Raw active databases, KV/cache payloads, model weights, private request bodies, dependencies and binaries are not copied as reports. Originals remain available for their existing references.

The individual catalog uses conservative status language. Rows marked “not established” identify required follow-up; they are not a license to duplicate an existing mechanism without inspecting its consumer. Component/helper rows explicitly require integration into the requested behavior before completion can be claimed.
