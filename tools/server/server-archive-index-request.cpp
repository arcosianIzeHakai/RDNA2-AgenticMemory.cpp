#include "server-archive-index-request.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace {

bool manifest_absent(const std::string & error) {
    return error == "source index manifest does not exist" ||
            error == "source index manifest does not exist for this branch and owner" ||
            error == "source index manifest was invalidated by branch-source revocation";
}

bool source_snapshot_revoked(const std::string & error) {
    return error.find("source revision changed") != std::string::npos ||
            error.find("invalidated by branch-source revocation") != std::string::npos ||
            error.find("source scan changed") != std::string::npos ||
            error.find("pinned snapshot changed") != std::string::npos ||
            error.find("metadata catalog changed") != std::string::npos;
}

std::string receipt_error(std::string error) {
    constexpr size_t maximum = 4096;
    if (error.size() > maximum) error.resize(maximum);
    return error;
}

} // namespace

struct server_archive_index_request::impl {
    struct shared_state {
        mutable std::mutex mutex;
        std::shared_ptr<receipt> last;
    };

    mutable std::mutex api_mutex;
    std::unique_ptr<server_archive_index_worker> worker;
    std::shared_ptr<shared_state> state = std::make_shared<shared_state>();
    server_archive_index_worker::statistics last_worker_stats;

};

server_archive_index_request::server_archive_index_request() : pimpl(std::make_unique<impl>()) {}

server_archive_index_request::~server_archive_index_request() { stop(); }

server_archive_index_worker::admission server_archive_index_request::enqueue_build(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab,
        server_archive_corpus_index::bounded_tokenizer tokenize,
        server_archive_corpus_index::limits bounds) {
    if (!pimpl) return server_archive_index_worker::admission::rejected;
    std::lock_guard<std::mutex> api_lock(pimpl->api_mutex);
    try {
        if (!id || id.branch_id.empty() || !tokenize || !n_vocab || !bounds.resident_budget_bytes) {
            throw std::invalid_argument("archive index request configuration is invalid");
        }
        std::string scan_error;
        auto scan = archive.open_source_scan(id, id.branch_id, scan_error);
        if (!scan) throw std::runtime_error("archive source snapshot unavailable: " + scan_error);
        const std::string snapshot_key = scan->snapshot_identity();
        auto queued_scan = std::shared_ptr<server_memory_archive::source_scan>(std::move(scan));
        if (snapshot_key.size() != 64) throw std::runtime_error("archive source snapshot identity is malformed");
        const std::string owner_key = server_archive_index_store::owner_key_sha256(
                id, id.branch_id, scope, n_vocab);
        auto job_receipt = std::make_shared<receipt>();
        job_receipt->status = state::queued;
        job_receipt->owner_key = owner_key;
        job_receipt->snapshot_key = snapshot_key;
        // Clean the transient SQL/token staging after a completed opt-in build.
        bounds.discard_scratch_after_build = true;
        if (!pimpl->worker) {
            pimpl->last_worker_stats = {};
            pimpl->worker = std::make_unique<server_archive_index_worker>();
        }
        auto shared = pimpl->state;
        auto * archive_ptr = &archive; // borrowed; stop() joins before caller releases it
        auto work = [shared, job_receipt, archive_ptr, id, scope, n_vocab, tokenize = std::move(tokenize),
                bounds, queued_scan](const server_archive_index_worker::cancellation & cancelled) mutable {
            auto update = [&](state status, std::string generation, std::string error, bool reused,
                    std::string snapshot = {}) {
                std::lock_guard<std::mutex> lock(shared->mutex);
                auto & current = *job_receipt;
                current.status = status;
                current.generation_id = std::move(generation);
                current.error = receipt_error(std::move(error));
                current.reused_generation = reused;
                if (!snapshot.empty()) current.snapshot_key = std::move(snapshot);
            };
            try {
            update(state::running, {}, {}, false);
            if (cancelled()) {
                update(state::cancelled, {}, {}, false);
                return server_archive_index_worker::outcome::cancelled;
            }
            const std::string queued_revision = queued_scan->source_revision_identity();
            std::string current_scan_error;
            auto current_scan = archive_ptr->open_source_scan(id, id.branch_id, current_scan_error);
            if (!current_scan) {
                update(state::failed, {}, "archive source snapshot unavailable: " + current_scan_error, false);
                throw std::runtime_error("archive source snapshot unavailable: " + current_scan_error);
            }
            const std::string current_snapshot_key = current_scan->snapshot_identity();
            const std::string current_revision = current_scan->source_revision_identity();
            current_scan.reset();
            if (queued_revision.empty() || current_revision != queued_revision) {
                update(state::cancelled, {}, "archive branch source revision changed after enqueue", false,
                        current_snapshot_key);
                return server_archive_index_worker::outcome::cancelled;
            }
            bounds.expected_source_revision_identity = queued_revision;

            // Validate and briefly open the current generation. The opened
            // reader goes out of scope before any corpus build begins.
            std::string active_error;
            {
                auto active = server_archive_index_store::open_active(*archive_ptr, id, id.branch_id,
                        scope, n_vocab, bounds.resident_budget_bytes, active_error);
                if (active && active->metadata().snapshot_identity == current_snapshot_key) {
                    update(state::ready, active->metadata().generation_id, {}, true, current_snapshot_key);
                    return server_archive_index_worker::outcome::completed;
                }
            }
            if (cancelled()) {
                update(state::cancelled, {}, {}, false);
                return server_archive_index_worker::outcome::cancelled;
            }
            server_memory_archive::archive_cancel_fn is_cancelled = cancelled;
            const auto built = server_archive_index_store::build_and_publish(*archive_ptr, id, id.branch_id,
                    scope, n_vocab, tokenize, is_cancelled, bounds);
            if (built.published) {
                update(state::ready, built.generation.generation_id, {}, false,
                        built.generation.snapshot_identity);
                return server_archive_index_worker::outcome::completed;
            }
            if (cancelled()) {
                update(state::cancelled, {}, built.error, false);
                return server_archive_index_worker::outcome::cancelled;
            }
            if (source_snapshot_revoked(built.error)) {
                update(state::cancelled, {}, built.error, false);
                return server_archive_index_worker::outcome::cancelled;
            }
            update(state::failed, {}, built.error.empty() ? "archive index build failed" : built.error, false);
            throw std::runtime_error(built.error.empty() ? "archive index build failed" : built.error);
            } catch (const std::exception & e) {
                update(state::failed, {}, e.what(), false);
                throw;
            } catch (...) {
                update(state::failed, {}, "archive index request worker failed", false);
                throw;
            }
        };
        const auto result = pimpl->worker->enqueue(owner_key, snapshot_key, std::move(work));
        if (result == server_archive_index_worker::admission::queued) {
            // The callback may already have advanced this private record. A
            // duplicate never replaces the receipt for the existing job.
            std::lock_guard<std::mutex> state_lock(pimpl->state->mutex);
            pimpl->state->last = job_receipt;
        } else if (result == server_archive_index_worker::admission::rejected) {
            job_receipt->status = state::failed;
            job_receipt->error = "archive index worker rejected the build";
            std::lock_guard<std::mutex> state_lock(pimpl->state->mutex);
            pimpl->state->last = job_receipt;
        }
        return result;
    } catch (const std::exception & e) {
        auto failed = std::make_shared<receipt>();
        failed->status = state::failed;
        failed->error = receipt_error(e.what());
        std::lock_guard<std::mutex> state_lock(pimpl->state->mutex);
        pimpl->state->last = std::move(failed);
        return server_archive_index_worker::admission::rejected;
    } catch (...) {
        auto failed = std::make_shared<receipt>();
        failed->status = state::failed;
        failed->error = "archive index request failed";
        std::lock_guard<std::mutex> state_lock(pimpl->state->mutex);
        pimpl->state->last = std::move(failed);
        return server_archive_index_worker::admission::rejected;
    }
}

std::shared_ptr<const common_archive_suffix_provider> server_archive_index_request::acquire_provider(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab,
        uint64_t resident_budget_bytes,
        size_t minimum_match,
        server_memory_archive::archive_cancel_fn cancelled,
        std::string & error) const {
    error.clear();
    try {
        if (!id || id.branch_id.empty() || !n_vocab || !resident_budget_bytes || !minimum_match) {
            throw std::invalid_argument("archive provider request configuration is invalid");
        }
        const std::string owner = server_archive_index_store::owner_key_sha256(
                id, id.branch_id, scope, n_vocab);
        std::string payload, generation_id, lookup_error;
        if (!archive.get_source_index_manifest(id, id.branch_id, owner, payload, generation_id, lookup_error)) {
            if (manifest_absent(lookup_error)) return {}; // normal no-index inference path
            error = lookup_error;
            return {};
        }
        auto generation = server_archive_index_store::open_active(archive, id, id.branch_id,
                scope, n_vocab, resident_budget_bytes, error);
        if (!generation) {
            if (manifest_absent(error)) error.clear(); // normal inference when no current generation is available
            return {};
        }
        return server_archive_index_provider::make_provider(archive, id, id.branch_id,
                std::move(generation), error, std::move(cancelled), minimum_match);
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    } catch (...) {
        error = "could not open archive suffix provider";
        return {};
    }
}

server_archive_index_request::receipt server_archive_index_request::snapshot() const {
    if (!pimpl) return {};
    std::lock_guard<std::mutex> lock(pimpl->state->mutex);
    return pimpl->state->last ? *pimpl->state->last : receipt{};
}

server_archive_index_worker::statistics server_archive_index_request::worker_statistics() const {
    if (!pimpl) return {};
    std::lock_guard<std::mutex> lock(pimpl->api_mutex);
    if (pimpl->worker) return pimpl->worker->snapshot();
    return pimpl->last_worker_stats;
}

void server_archive_index_request::stop() noexcept {
    if (!pimpl) return;
    std::lock_guard<std::mutex> api_lock(pimpl->api_mutex);
    if (pimpl->worker) {
        pimpl->worker->stop();
        pimpl->last_worker_stats = pimpl->worker->snapshot();
        pimpl->worker.reset();
    } else {
        pimpl->last_worker_stats.stopped = true;
    }
    std::lock_guard<std::mutex> state_lock(pimpl->state->mutex);
    auto & current = pimpl->state->last;
    if (current) {
        if (current->status == state::queued || current->status == state::running) current->status = state::cancelled;
        current->stopped = true;
    }
}
