#pragma once

#include "server-archive-index-provider.h"
#include "server-archive-index-worker.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

// Request-facing orchestration for the opt-in archive suffix mode. The
// context owner decides when to construct/use it and must stop/join it before
// releasing the archive, vocabulary or tokenizer state borrowed by callbacks.
class server_archive_index_request {
public:
    enum class state { idle, queued, running, ready, failed, cancelled };
    struct receipt {
        state status = state::idle;
        std::string owner_key, snapshot_key, generation_id, error;
        bool reused_generation = false;
        bool stopped = false;
    };

    server_archive_index_request();
    ~server_archive_index_request();
    server_archive_index_request(const server_archive_index_request &) = delete;
    server_archive_index_request & operator=(const server_archive_index_request &) = delete;

    // Reads only the branch's immutable snapshot identity before enqueueing.
    // The job captures IDs/scope/tokenizer/bounds, never transcript or history vectors.
    // A newer append queues a new snapshot but does not cancel the active build.
    server_archive_index_worker::admission enqueue_build(
            server_memory_archive::archive & archive,
            const server_memory_archive::identity & id,
            const server_archive_corpus_index::draft_scope & scope,
            uint32_t n_vocab,
            server_archive_corpus_index::bounded_tokenizer tokenize,
            server_archive_corpus_index::limits bounds);

    // Open the current active generation on demand and transfer it into the
    // request-scoped provider. This facade retains no persistent reader ring.
    std::shared_ptr<const common_archive_suffix_provider> acquire_provider(
            server_memory_archive::archive & archive,
            const server_memory_archive::identity & id,
            const server_archive_corpus_index::draft_scope & scope,
            uint32_t n_vocab,
            uint64_t resident_budget_bytes,
            size_t minimum_match,
            server_memory_archive::archive_cancel_fn cancelled,
            std::string & error) const;

    receipt snapshot() const;
    server_archive_index_worker::statistics worker_statistics() const;
    // Stop and join the current worker; a later request may lazily start a new one.
    void stop() noexcept;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
