#pragma once

#include "server-memory-archive.h"
#include "server-disk-suffix-index.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace server_archive_corpus_index {

// Stable identities supplied by the caller. These are fingerprints, not
// secrets; the resulting scope hash is a binding value, not authorization.
struct draft_scope {
    std::string model_fingerprint;
    std::string tokenizer_fingerprint;
    std::string prefix_fingerprint;
};

// Tokenize exactly one extractor chunk. The adapter must use the selected
// model tokenizer with add_special=false and parse_special=false, and must
// refuse before allocating or returning more than max_tokens. Tokenization is
// per independently bounded text chunk, so BPE merges across chunk boundaries
// are intentionally unavailable to this archive-drafting index.
using bounded_tokenizer = std::function<bool(
        std::string_view text, size_t max_tokens, llama_tokens & tokens, std::string & error)>;

// Version for the selected semantic projection plus independent bounded-chunk
// tokenizer contract. Included in corpus scope hashes and persisted manifests.
std::string_view tokenization_version() noexcept;

struct limits {
    size_t page_entries = 256;             // 1..4096
    size_t max_text_chunk_bytes = 4096;    // extractor output is bounded at 4096 bytes
    size_t max_tokens_per_chunk = 4096;    // tokenizer must enforce before allocation
    // Local scan/token/parser/builder admission; authenticated archive I/O
    // separately reserves from the same global shared workspace.
    uint64_t resident_budget_bytes = 0;
    uint64_t disk_budget_bytes = UINT64_MAX; // explicit caller budget; no archive-size default cap
    bool discard_scratch_after_build = false;
    // Optional preflight binding from a queued request. Unlike the snapshot
    // identity, this excludes ordinary append cutoffs and changes on branch
    // source visibility rewrites.
    std::string expected_source_revision_identity;
};

struct policy_counts {
    uint64_t scanned_sources = 0;
    uint64_t indexed_sources = 0;
    uint64_t excluded_derived_sources = 0;
    uint64_t indexed_tokens = 0;
    uint64_t indexed_partial_or_failed_sources = 0;
    uint64_t indexed_successful_tool_sources = 0;
};

struct result {
    bool ok = false;
    std::string error;
    std::filesystem::path scratch_path;
    bool scratch_discarded = false;
    std::string scratch_cleanup_error;
    // Actual move-only scan capability for the atomic database publication
    // gate. Present only after a complete build and same-cutoff catalog check.
    std::unique_ptr<server_memory_archive::source_scan> publication_scan;
    server_disk_suffix_index::descriptor descriptor;
    std::string catalog_sha256;
    // Deterministic ledger over accepted original sources and their ordered,
    // independently bounded semantic text/token chunks. This is an integrity
    // summary, not a searchable chunk-address table.
    std::string content_ledger_sha256;
    std::string snapshot_identity;
    std::string scope_sha256;
    policy_counts counts;
    uint64_t scan_and_tokenize_us = 0;
    uint64_t finish_us = 0;
    uint64_t scratch_file_bytes = 0;
    uint64_t sqlite_cache_peak_bytes = 0;
};

// Recompute the deterministic corpus scope for opening an existing immutable
// generation. This binds the pinned archive snapshot to the same model,
// tokenizer, prefix, vocabulary and tokenization boundaries used at build time.
std::string make_scope_sha256(const draft_scope & scope, const std::string & snapshot_identity,
        uint32_t n_vocab, size_t max_text_chunk_bytes = 4096);

// Build a complete private suffix-index generation from every metadata row in
// the branch's pinned archive scan. The sink receives only the authenticated
// serialized index; this function never publishes a manifest or live index.
// `new_owned_scratch_dir` must be a new directory path reserved for this build.
// The path and its private builder files are returned to the caller for its
// existing cleanup/evidence policy; this API never recursively deletes paths.
// Caller owns final trusted-stream publication and must atomically revalidate
// scan/catalog identity before publishing its manifest. On failure, caller
// must abandon the private write sink and must not publish it. Before using
// any returned match, consumers must re-resolve its source_id and payload hash
// in the current branch, inspect role/kind/status, and verify that exact
// source. Aggregate counts/catalog hashes are not per-hit trust labels and do
// not authorize tool execution or acceptance without normal target checking.
result build(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const draft_scope & scope,
        uint32_t n_vocab,
        const std::filesystem::path & new_owned_scratch_dir,
        llama_storage::write_sink & private_write_sink,
        const bounded_tokenizer & tokenize,
        const server_memory_archive::archive_cancel_fn & cancelled,
        const limits & bounds);

struct lexical_hit {
    std::string source_id;
    std::string role;
    double      score = 0.0;
    std::string snippet;
};

std::vector<lexical_hit> search_archive_trigram_bm25(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const std::string & query,
        size_t limit = 10);

} // namespace server_archive_corpus_index
