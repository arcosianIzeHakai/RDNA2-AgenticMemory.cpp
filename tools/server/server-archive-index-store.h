#pragma once

#include "server-archive-corpus-index.h"

#include <memory>
#include <cstdint>
#include <string>

namespace server_archive_index_store {

struct published_generation {
    std::string generation_id;
    std::string file_id;
    std::filesystem::path immutable_file;
    std::string owner_key_sha256;
    std::string catalog_sha256;
    std::string content_ledger_sha256;
    std::string snapshot_identity;
    server_archive_corpus_index::draft_scope scope;
    uint32_t n_vocab = 0;
    server_disk_suffix_index::descriptor index_descriptor;
    llama_storage::stream_result file_descriptor;
    server_archive_corpus_index::policy_counts counts;
};

struct publish_result {
    bool published = false;
    std::string error;
    std::filesystem::path scratch_path;
    // If database publication fails, this names the finished unreferenced
    // immutable file for later owner-controlled cleanup/receipt handling.
    std::filesystem::path unreferenced_file;
    uint64_t retired_generations = 0;
    std::string retirement_warning;
    published_generation generation;
};

struct retirement_result {
    uint64_t removed = 0;
    uint64_t skipped = 0;
    std::string error;
};

class opened_generation {
public:
    opened_generation();
    ~opened_generation();
    opened_generation(opened_generation &&) noexcept;
    opened_generation & operator=(opened_generation &&) noexcept;
    opened_generation(const opened_generation &) = delete;
    opened_generation & operator=(const opened_generation &) = delete;

    const published_generation & metadata() const noexcept;
    explicit operator bool() const noexcept;

private:
    struct impl;
    explicit opened_generation(std::unique_ptr<impl> state);
    std::unique_ptr<impl> pimpl;
    friend std::unique_ptr<opened_generation> open_active(
            server_memory_archive::archive &, const server_memory_archive::identity &,
            const std::string &, const server_archive_corpus_index::draft_scope &, uint32_t,
            uint64_t, std::string &);
    friend bool draft_from_verified_archive(
            server_memory_archive::archive &, const server_memory_archive::identity &,
            const std::string &, const opened_generation &, const llama_tokens &, size_t,
            const server_memory_archive::archive_cancel_fn &, struct verified_proposal &, std::string &, size_t);
};

enum class query_outcome : uint8_t { no_match = 0, match = 1, temporarily_unavailable = 2, error = 3 };

// Numeric-only observations from one store call. All *_us fields are
// microseconds. `store_call_us` ends before the target model verifies/accepts
// the draft; it is not provider or decode latency. Times and stream metrics
// are captured before transient teardown.
struct query_telemetry {
    query_outcome outcome = query_outcome::no_match;
    uint64_t store_call_us = 0;
    uint64_t index_open_us = 0;
    uint64_t dsi_draft_us = 0;
    uint64_t source_lookup_us = 0;
    uint64_t source_verify_us = 0;
    uint64_t dsi_reader_read_calls = 0;
    uint64_t dsi_cache_hits = 0;
    uint64_t dsi_cache_misses = 0;
    uint64_t dsi_page_cache_bytes = 0;
    uint64_t dsi_resident_budget_bytes = 0;
    uint64_t stream_read_at_calls = 0;
    uint64_t stream_read_bytes = 0;
    uint64_t stream_io_requests = 0;
    uint64_t stream_read_io_us = 0;
    uint64_t stream_verify_us = 0;
};

struct verified_proposal {
    bool found = false;
    // True only when shared archive/index workspace admission is temporarily
    // unavailable. Callers may retry; integrity and metadata failures remain errors.
    bool temporarily_unavailable = false;
    bool untrusted_source_status = true;
    query_telemetry telemetry;
    server_disk_suffix_index::match draft;
    server_memory_archive::source_metadata current_source;
};

// Derive the stable per-branch/config owner key. It intentionally excludes
// archive cutoff so explicit later generations replace the same active owner.
std::string owner_key_sha256(const server_memory_archive::identity & id,
        const std::string & branch_id, const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab);

// Build a private full-corpus generation, finish and publish its immutable
// Merkle stream, then publish the bounded database manifest last through the
// actual source_scan capability returned by the corpus builder. Admission is a snapshot, not a concurrent-build reservation.
// No native
// provider/default/launcher integration occurs here.
publish_result build_and_publish(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab,
        const server_archive_corpus_index::bounded_tokenizer & tokenize,
        const server_memory_archive::archive_cancel_fn & cancelled,
        const server_archive_corpus_index::limits & limits);

// Retire only database-proven inactive/unleased generations. On Windows the
// file is removed through a handle after volume/file-ID verification; other
// platforms fail closed until an equivalent race-free unlink is available.
retirement_result retire_unreferenced_generations(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const server_memory_archive::archive_cancel_fn & cancelled = {});

// Open only the branch-local active manifest for this exact config owner.
// The DB returns its bounded payload; the wrapper checks every field and
// opens the derived immutable filename with that payload's expected Merkle root.
// The returned handle retains immutable file/directory pins and metadata only;
// each query opens a transient index/reader and releases its workspace before
// source verification or returning to the caller.
std::unique_ptr<opened_generation> open_active(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab,
        uint64_t resident_budget_bytes,
        std::string & error);

// Produce a candidate only after finding current-branch metadata and streaming
// the exact source through archive integrity/JSON verification without keeping
// text. This is source verification only: normal target verification remains
// mandatory, and no tool is executed here. Hits below minimum_match return a genuine
// empty result before any source lookup/blob verification.
bool draft_from_verified_archive(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const opened_generation & generation,
        const llama_tokens & prompt,
        size_t max_tokens,
        const server_memory_archive::archive_cancel_fn & cancelled,
        verified_proposal & out,
        std::string & error,
        size_t minimum_match = 1);

} // namespace server_archive_index_store
