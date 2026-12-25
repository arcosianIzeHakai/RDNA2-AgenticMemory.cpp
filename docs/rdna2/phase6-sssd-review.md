# SSSD review for native speculative decoding

**Review date:** 2026-12-13  
**Upstream pin:** huawei-csl/sssd_speculator commit cafa17938c1970c280d4dac57e527c02601c067b (2026-06-29). This note is source inspection only: no clone, build, model run, or performance test.

## Findings

SSSD’s pipeline is host retrieval followed by target-model verification: search a large suffix-array datastore and prompt/self-output caches; merge continuations into a shared-prefix tree; run the target once with the tree mask; add accepted output to prompt cache and optionally to the live datastore. Its C++ core is not a drop-in native runtime API: sssd_speculator.cpp exposes Reader and Writer through pybind11, and Reader::GetCandidates returns flattened token ids, depths, and a boolean mask. The SGLang-oriented variant additionally emits breadth-first first-child/next-sibling arrays. The upstream README’s latency figures are upstream claims and are not evidence of expected speedup here.

### Datastore construction, retrieval, and cost

Writer buffers token IDs up to max_chunk_size (default 512 Mi tokens), writes each chunk’s token data plus a suffix array, and resumes/appends an existing index. Each chunk is its own searchable subindex. Writer appends entries into a flat token buffer; it does not add entry separators. Set an explicit stop/EOS token policy and include that boundary in corpus construction, otherwise suffix continuations can cross adjacent source entries. Reader loads token and suffix arrays into int32 vectors, binary-searches for a matching prefix interval per subindex, samples a bounded number of hits (max_search_entries, default 100), inserts continuations into a trie, then ranks/limits candidates into a final tree. The query controls decoding length and branch length; defaults include branch length 8 and output capacity hint 256. Prompt/self-output caches complement the fixed datastore. Live corpus updates are optional and run in background.

The default chunk is expensive on a 16-GB-class host. Arithmetic from the source format: at 512 Mi tokens, a Q16-token file is about 3 GiB (2-byte tokens + 4-byte suffix positions), while Q32 is about 4 GiB. Loaded resident arrays are both int32, about 4 GiB per full chunk in either case. During load, the source also holds byte buffers before copying into those arrays, so a full-chunk transient can be roughly 7 GiB (Q16) or 8 GiB (Q32), before allocator/runtime overhead. These are format-derived estimates, not measured RSS. Enabling live updates reserves max_chunk_size elements in both int32 arrays for subindexes; the source itself warns this wastes RAM for undersized indexes. Start with a much smaller, immutable, locally generated index and measure RSS/load/query cost before considering live indexing.

### Native verification fit

The runtime has common_speculative_draft_params::result as a llama_tokens sequence and the ngram-cache drafter extends it token-by-token. The archive integration feeds verified archive text/source sequences into this cache. That is a linear draft contract; the inspected interface does not accept an arbitrary candidate tree and mask. SSSD’s core benefit—sharing common prefixes among branches and verifying a tree in one target pass—therefore requires new verifier/graph input and branch-aware acceptance/sampler handling. Flattening SSSD output to one path could be an exploratory adapter, but it is not full SSSD tree verification and would discard the branching benefit. Keep target verification mandatory.

### Safety, persistence, and licensing

Treat .idx as untrusted unless hardened. The reader allocates vectors from file-provided 32-bit lengths and reads/copies them before robust stream/size checks; the visible validation checks token-count vs suffix-count, but does not establish a versioned format, checksum, suffix-position bounds/order, or token-ID bounds. A malformed/truncated file can cause excessive allocation, invalid reads, or invalid suffix offsets. A native integration should use trusted generated files only initially, then add checked sizes, read completion, offset/token validation, format version, and integrity metadata before accepting user-supplied indexes.

Persistence is also not a transactional model suitable to copy blindly: live index construction runs on a background thread; save_datastore launches a detached thread using the Reader instance, drops overlapping saves, and opens the target with truncation before writing. The destructor joins the live-update thread but does not join detached saves, so Reader lifetime must outlast any save operation. Writer destruction finalizes but swallows exceptions. An adaptation needs explicit lifetime/join/error reporting and atomic temp-file replacement (or an immutable offline index); avoid live updates in the first integration.

Upstream top-level source is BSD 3-Clause Clear, with attribution/redistribution and no-endorsement conditions; its text explicitly grants no patent rights. The separate evaluation subtree has other licenses, so do not copy evaluation code. Upstream CMake currently requires a supported Python 3.9–3.12 and pybind11, fetches libsais from unpinned master, and fetches spdlog 1.11.0. A native reuse would need a pinned/approved dependency path or a narrow port; it should not inherit an unpinned network fetch.

## Local disk suffix-index and corpus adapter status

The disk-backed suffix automaton and full-corpus adapter now exist as native components. The adapter pages the complete branch `source_scan` at its opening cutoff, streams eligible sources through archive integrity and JSON validation, and writes token data to a private SQLite-backed builder. Source boundaries are preserved; each builder record binds source ID and payload SHA-256. Its metadata catalog covers every scanned row, including excluded derived rows. Before returning a candidate generation it restarts and rechecks the pinned scan and catalog. The store now publishes the manifest atomically, and the native request hook attaches a request-scoped provider in the explicit archive-suffix mode. The current build/CPU checks pass; model qualification and default adoption remain unproven.

The corpus policy includes original system/developer/user/assistant/tool/function messages, assistant outputs, runtime model outputs and raw source-document/code-file kinds. Runtime/memory roles and compaction summaries are excluded. Failed, partial, stopped and unknown-status originals remain draft evidence and are counted as untrusted; before using a match, a consumer must re-resolve its source ID and payload hash in the current branch, inspect role/kind/status, and perform normal target verification. Aggregate counts and the catalog digest are not per-hit trust labels. No draft may directly execute a tool.

Text is tokenized in independently bounded 4096-byte extractor chunks. This keeps staging bounded but can change BPE merges across chunk boundaries; the scope fingerprint binds the tokenization version and chunk size together with model, tokenizer, prefix and vocabulary identities. Resident budgets cover bounded pages/chunks and builder workspace; there is no arbitrary total archive/source/token/disk cap beyond storage-format and file-offset representational limits. Construction remains private SQLite scratch followed by serialization to a caller-owned trusted Merkle stream. The caller must abandon failed streams and handle atomic publication/revalidation. Windows path pins are available in the shared storage path; non-Windows descriptor pinning remains unfinished.

This is not full SSSD: the components do not use a suffix-array datastore with prompt/self-output trees or tree verification. SSSD remains a research direction. See the disk suffix-index measurements and implementation status (../../benchmarks/rx6800xt/phase6-disk-suffix-index-2026-12-13.md, *removed historical file*); those measurements do not imply adoption or model-level speedup. Disk-reader LRU misses are verified SSD page reads, not model KV/prompt cache misses. The component does not alter target KV identity or claim cache reuse.

## Contrast with the existing KMP/ngram route

The opt-in `archive-suffix` drafter still builds a SAM over a bounded per-request source pool; the full-corpus adapter is a separate private-generation component and is not wired into that mode. The archive-source paging foundation and bounded JSON extractor are inputs to the adapter, but neither source scanning nor index construction changes current decode behavior. The CPU differential and timing report (../../benchmarks/rx6800xt/phase6-suffix-automaton-2026-12-13.md, *removed historical file*) measures the bounded component only.

## Native linear-draft SSSD implementation (2026-12-16)

The runtime's `sssd` speculative type is a single-path, linear-draft adapter, not the tree-verifying upstream design: it proposes one continuation and the normal target verifier and sampler accept or reject it. It is CPU-only and uses no VRAM.

- **Index:** a suffix automaton over a capped corpus window (65,536 tokens) made of the prompt tail (32,768 tokens seeded at request start) plus committed output. Appending a token is O(1) amortized, matching is O(query length) and continuation lookup is O(1) per candidate. The window is rebuilt only when it slides past the cap or at request start, not on every corpus change. This replaced a suffix array that was re-sorted on every corpus change; at 42K populated tokens that rebuild cost about 9 ms per generated token and made SSSD 28.7% slower than no speculation.
- **Acceptance-adaptive defaulting:** the drafter keeps a rolling window of drafted and accepted tokens. When at least 24 tokens have been drafted and fewer than 10% were accepted, drafting is suspended; it re-probes after 32 rounds and doubles the backoff (up to 512) on each failed probe, resuming on any acceptance. The horizon also halves while the acceptance EMA is below 0.2. The break-even proxy is acceptance-based because the speculator cannot see target verify time.
- **Measured limits (2026-12-16):** the depth loss is gone on fixed content (final-binary sweep: 42,984 populated tokens 44.34 tok/s with SSSD vs 44.48 without; 16,375: 99.08 vs 48.02; 2K/32K: +115%/+102%). At some depths the drafter finds no continuation at all and decode is at parity; the affected depths move between runs (16K/43K in one run, 8K/43K in another) and the cause is not explained. It remains slower on prose (-7% in the final component run) and on a five-turn agent replay (86.627 s vs 71.853 s wall, i.e. +20.6% wall cost), where accepted rates of 25-51% do not repay verification and rollback. SSSD therefore stays opt-in; do not enable it for mixed agent traffic on the strength of repetitive-work gains.

## Feasible next steps

The source-paging and bounded retrieval foundation (../../benchmarks/rx6800xt/phase6-archive-stream-2026-12-13.md, *removed historical file*) provides the authenticated scan and streaming-text path used by the adapter. Provider lifecycle, atomic publication and the native hook have component/build evidence; model-speed qualification remains incomplete.

1. Keep this as a research proposal until product/data provenance and the tree-verifier integration point are chosen; do not change current defaults or launcher settings.
2. The current disk-index suite passes 9,227 checks, the store 114, structured projection 59 and request lifecycle 36. Fifteen CPU suites and the isolated ROCm compile/CLI pass with reference binaries unchanged. Private scratch disposal and workspace deferral/retry have component checks; generation/orphan lifecycle and native model/cache/performance qualification remain. Current integration evidence (../../benchmarks/rx6800xt/phase6-native-index-integration-2026-12-13.md, *removed historical file*).
3. First wire retrieval to produce a bounded candidate tree plus parent/depth/mask metadata without changing sampling. In parallel, map the verifier graph inputs and acceptance semantics needed for branch-aware target verification. If the current runtime cannot verify that structure, stop at the offline retrieval prototype or evaluate only a clearly labeled single-path adapter.
4. Only after provider lifecycle and correctness pass, compare retrieval CPU/RSS and target accepted-token behavior against the current KMP/ngram route and ordinary decoding on exact preset workloads. Do not infer performance from the paper, README, disk-page cache metrics, or component-only timings.

## Evidence links

- [Pinned upstream README and API](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/README.md)
- [Pinned writer implementation](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/sssd_speculator/src/writer.cpp)
- [Pinned reader implementation](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/sssd_speculator/src/reader.cpp)
- [Pinned pybind API](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/sssd_speculator/src/sssd_speculator.cpp)
- [Pinned build and dependency configuration](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/sssd_speculator/CMakeLists.txt)
- [Pinned license](https://github.com/huawei-csl/sssd_speculator/blob/cafa17938c1970c280d4dac57e527c02601c067b/LICENSE.txt)

Local implementation points:
- [archive draft matching](../../tools/server/server-archive-drafts.cpp#L114)
- [native request scheduling and provider handoff](../../tools/server/server-context.cpp)
- [persistent index request facade](../../tools/server/server-archive-index-request.cpp)
- [linear ngram-cache draft contract](../../common/speculative.h#L70)
- [ngram-cache iterative draft](../../common/speculative.cpp#L3172)

## Superseding note - 2026-12-21 (SSSD policy)

The "SSSD therefore stays opt-in" limit above is superseded by an owner decision:
**SSSD is enabled in the shipped presets** (`"spec-type": "sssd"` in all 36 `models.json`
entries). Current measured record: **2.54x** on agent replay (107.12 vs 42.11 tok/s,
acceptance 0.913) and **-4.3%** on adversarial low-acceptance content (26.59 vs 27.78 tok/s,
acceptance 0.097, within the sample spread), with the acceptance-adaptive gate suspending
low-acceptance traffic (n_suspend=1 in the adversarial arm, 0 in the agent arm). The opt-in
rationale in the sections above is kept as history.
