#include "server-archive-index-provider.h"

#include "hash/hash.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

namespace server_archive_index_provider {
namespace {

bool hex64(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

// Opt-in numeric diagnostics only. No query, prompt, source identifier or
// source text is logged. Disabled providers retain the existing hot path.
struct query_trace {
    const server_archive_index_store::query_telemetry & value;
    bool enabled;
    ~query_trace() {
        if (!enabled) return;
        const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        LOG_INF("archive suffix query: store_outcome=%u store_us=%llu open_us=%llu dsi_us=%llu source_lookup_us=%llu source_verify_us=%llu "
                "dsi_reads=%llu page_hits=%llu page_misses=%llu page_bytes=%llu resident_budget_bytes=%llu "
                "stream_read_calls=%llu stream_read_bytes=%llu io_requests=%llu read_io_us=%llu verify_us=%llu\n",
                static_cast<unsigned>(value.outcome), u(value.store_call_us), u(value.index_open_us),
                u(value.dsi_draft_us), u(value.source_lookup_us), u(value.source_verify_us),
                u(value.dsi_reader_read_calls), u(value.dsi_cache_hits), u(value.dsi_cache_misses),
                u(value.dsi_page_cache_bytes), u(value.dsi_resident_budget_bytes), u(value.stream_read_at_calls),
                u(value.stream_read_bytes), u(value.stream_io_requests), u(value.stream_read_io_us), u(value.stream_verify_us));
    }
};

void append_u64(std::string & out, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) out.push_back(char(value >> (8 * i)));
}

void append_field(std::string & out, const std::string & value) {
    append_u64(out, value.size());
    out.append(value);
}

std::string provider_scope_key(const std::string & owner, const std::string & generation,
        const std::string & index_scope, size_t minimum_match) {
    std::string canonical;
    append_field(canonical, "archive-suffix-provider-v1");
    append_field(canonical, owner);
    append_field(canonical, generation);
    append_field(canonical, index_scope);
    append_u64(canonical, minimum_match);
    return hash_sha256_hex(canonical.data(), canonical.size());
}

class archive_provider final : public common_archive_suffix_provider {
public:
    archive_provider(server_memory_archive::archive & archive,
            server_memory_archive::identity id, std::string branch,
            std::unique_ptr<server_archive_index_store::opened_generation> generation,
            uint32_t n_vocab, std::string key, server_memory_archive::archive_cancel_fn cancelled,
            size_t minimum_match)
        : archive_(&archive), id_(std::move(id)), branch_(std::move(branch)),
          generation_(std::move(generation)), n_vocab_(n_vocab), scope_key_(std::move(key)),
          cancelled_(std::move(cancelled)), minimum_match_(minimum_match) {
        const char * trace = std::getenv("LLAMA_ARCHIVE_SUFFIX_QUERY_TRACE");
        trace_query_ = trace && trace[0] == '1' && trace[1] == '\0';
    }

    const std::string & scope_key() const noexcept override { return scope_key_; }

    bool draft(const llama_tokens & query, size_t max_tokens, llama_tokens & tokens,
            size_t & matched_tokens, std::string & error) const override {
        const auto status = draft_status(query, max_tokens, tokens, matched_tokens, error);
        if (status == common_archive_suffix_draft_status::temporarily_unavailable)
            error = "archive suffix workspace is temporarily unavailable";
        return status == common_archive_suffix_draft_status::match;
    }

    common_archive_suffix_draft_status draft_status(const llama_tokens & query, size_t max_tokens, llama_tokens & tokens,
            size_t & matched_tokens, std::string & error) const override {
        using status = common_archive_suffix_draft_status;
        tokens.clear();
        matched_tokens = 0;
        error.clear();
        try {
            if (!archive_ || !generation_ || !*generation_ || !max_tokens ||
                    max_tokens > size_t(std::numeric_limits<int32_t>::max())) {
                throw std::invalid_argument("archive suffix provider is unavailable or request is invalid");
            }
            server_archive_index_store::verified_proposal proposal;
            const query_trace trace{proposal.telemetry, trace_query_};
            if (!server_archive_index_store::draft_from_verified_archive(*archive_, id_, branch_,
                    *generation_, query, max_tokens, cancelled_, proposal, error, minimum_match_)) {
                if (error.empty()) error = "archive suffix verification failed without an error";
                if (proposal.temporarily_unavailable) { error.clear(); return status::temporarily_unavailable; }
                return status::error;
            }
            if (proposal.temporarily_unavailable) { error.clear(); return status::temporarily_unavailable; }
            if (!error.empty()) return status::error;
            if (!proposal.found) return status::no_match;
            if (proposal.draft.matched_tokens == 0 || proposal.draft.matched_tokens > query.size() ||
                    proposal.draft.continuation.empty() || proposal.draft.continuation.size() > max_tokens ||
                    std::any_of(proposal.draft.continuation.begin(), proposal.draft.continuation.end(),
                        [&](llama_token token) { return token < 0 || uint32_t(token) >= n_vocab_; })) {
                error = "verified archive suffix proposal is malformed";
                return status::error;
            }
            matched_tokens = size_t(proposal.draft.matched_tokens);
            tokens = std::move(proposal.draft.continuation);
            return status::match;
        } catch (const std::exception & e) {
            tokens.clear();
            matched_tokens = 0;
            error = e.what();
            if (error.empty()) error = "archive suffix provider failed";
            return status::error;
        } catch (...) {
            tokens.clear();
            matched_tokens = 0;
            error = "archive suffix provider failed";
            return status::error;
        }
    }

private:
    server_memory_archive::archive * archive_ = nullptr;
    server_memory_archive::identity id_;
    std::string branch_;
    std::unique_ptr<server_archive_index_store::opened_generation> generation_;
    uint32_t n_vocab_ = 0;
    std::string scope_key_;
    server_memory_archive::archive_cancel_fn cancelled_;
    size_t minimum_match_ = 1;
    bool trace_query_ = false;
};

} // namespace

std::shared_ptr<const common_archive_suffix_provider> make_provider(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        std::unique_ptr<server_archive_index_store::opened_generation> generation,
        std::string & error,
        server_memory_archive::archive_cancel_fn cancelled,
        size_t minimum_match) {
    error.clear();
    try {
        if (!id || branch_id.empty() || !generation || !*generation || minimum_match == 0) {
            throw std::invalid_argument("archive suffix provider identity or generation is unavailable");
        }
        const auto & meta = generation->metadata();
        if (!hex64(meta.owner_key_sha256) || !hex64(meta.generation_id) || !hex64(meta.catalog_sha256) ||
                !hex64(meta.snapshot_identity) || !meta.n_vocab ||
                meta.n_vocab > uint32_t(std::numeric_limits<int32_t>::max()) ||
                meta.index_descriptor.n_vocab != meta.n_vocab || !hex64(meta.index_descriptor.scope_sha256)) {
            throw std::invalid_argument("archive suffix provider generation metadata is malformed");
        }
        const std::string expected_owner = server_archive_index_store::owner_key_sha256(
                id, branch_id, meta.scope, meta.n_vocab);
        if (meta.owner_key_sha256 != expected_owner) {
            throw std::runtime_error("archive suffix provider owner identity mismatch");
        }
        const std::string expected_index_scope = server_archive_corpus_index::make_scope_sha256(
                meta.scope, meta.snapshot_identity, meta.n_vocab);
        if (meta.index_descriptor.scope_sha256 != expected_index_scope) {
            throw std::runtime_error("archive suffix provider index scope mismatch");
        }
        const std::string key = provider_scope_key(meta.owner_key_sha256, meta.generation_id,
                meta.index_descriptor.scope_sha256, minimum_match);
        const uint32_t n_vocab = meta.n_vocab;
        return std::make_shared<archive_provider>(archive, id, branch_id, std::move(generation),
                n_vocab, key, std::move(cancelled), minimum_match);
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    } catch (...) {
        error = "could not construct archive suffix provider";
        return {};
    }
}

} // namespace server_archive_index_provider
