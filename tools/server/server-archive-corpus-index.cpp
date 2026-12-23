#include "server-archive-corpus-index.h"

#include "server-archive-text-stream.h"
#include "llama-storage-workspace.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace server_archive_corpus_index {
namespace {

constexpr const char * CORPUS_FORMAT = "archive-corpus-suffix-v1";
constexpr const char * POLICY_VERSION = "original-source-policy-v1";
constexpr const char * CONTENT_LEDGER_VERSION = "archive-semantic-chunk-ledger-v1";
constexpr std::string_view TOKENIZATION_VERSION =
        "semantic-content-tool-calls-numeric-bool-v2/independent-utf8-chunks-add-special-false-parse-special-false-v1";
constexpr size_t SOURCE_METADATA_CHARGE = 1024;

class sha256_builder {
public:
    sha256_builder() { sha256_init(&state_); }
    void bytes(const void * data, size_t size) {
        if (size) sha256_update(&state_, static_cast<const unsigned char *>(data), size);
    }
    void field(std::string_view value) {
        integer(static_cast<uint64_t>(value.size()));
        bytes(value.data(), value.size());
    }
    void integer(uint64_t value) {
        std::array<unsigned char, 8> encoded{};
        for (unsigned i = 0; i < encoded.size(); ++i) encoded[i] = static_cast<unsigned char>(value >> (i * 8));
        bytes(encoded.data(), encoded.size());
    }
    std::string finish() {
        std::array<unsigned char, 32> digest{};
        sha256_final(&state_, digest.data());
        static constexpr char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < digest.size(); ++i) {
            out[2 * i] = hex[digest[i] >> 4];
            out[2 * i + 1] = hex[digest[i] & 15];
        }
        return out;
    }
private:
    sha256_t state_{};
};

bool is_hex_sha256(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool checked_add(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool checked_mul(uint64_t a, uint64_t b, uint64_t & out) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool cancelled_now(const server_memory_archive::archive_cancel_fn & cancelled) {
    return cancelled && cancelled();
}

void add_metadata(sha256_builder & digest, const server_memory_archive::source_metadata & row) {
    digest.field(row.source_id);
    digest.field(row.role);
    digest.field(row.kind);
    digest.field(row.status);
    digest.field(row.payload_sha256);
    digest.integer(row.raw_bytes);
}

std::string catalog_digest(sha256_builder & digest, uint64_t source_count) {
    digest.integer(source_count);
    return digest.finish();
}

enum class source_policy { include, exclude_derived, invalid };

source_policy classify(const server_memory_archive::source_metadata & row) {
    if (row.role == "runtime" || row.role == "memory" || row.kind == "compaction_summary")
        return source_policy::exclude_derived;

    if (row.kind == "source_document" || row.kind == "document_source" || row.kind == "code_file")
        return source_policy::include;

    const bool known_role = row.role == "system" || row.role == "developer" || row.role == "dev" ||
            row.role == "user" || row.role == "assistant" || row.role == "tool" || row.role == "function";
    if (!known_role) return source_policy::invalid;
    if (row.kind == "message") return source_policy::include;
    if ((row.kind == "assistant_output" || row.kind == "runtime_model_output_v1") && row.role == "assistant")
        return source_policy::include;
    return source_policy::invalid;
}

bool is_untrusted_status(const std::string & status) {
    return status != "success" && status != "completed";
}

uint64_t elapsed_us(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    const auto count = std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
    return count < 0 ? 0 : static_cast<uint64_t>(count);
}

std::filesystem::path validate_new_scratch(const std::filesystem::path & input) {
    if (input.empty()) throw std::invalid_argument("archive corpus scratch directory is required");
    const auto scratch = std::filesystem::absolute(input).lexically_normal();
    if (std::filesystem::exists(scratch))
        throw std::invalid_argument("archive corpus scratch directory must be new and caller-owned");
    if (!std::filesystem::is_directory(scratch.parent_path()))
        throw std::invalid_argument("archive corpus scratch parent directory must already exist");
    return scratch;
}

} // namespace

std::string_view tokenization_version() noexcept {
    return TOKENIZATION_VERSION;
}

std::string make_scope_sha256(const draft_scope & scope, const std::string & snapshot_identity,
        uint32_t n_vocab, size_t max_text_chunk_bytes) {
    if (!is_hex_sha256(scope.model_fingerprint) || !is_hex_sha256(scope.tokenizer_fingerprint) ||
            !is_hex_sha256(scope.prefix_fingerprint) || !is_hex_sha256(snapshot_identity))
        throw std::invalid_argument("archive corpus scope fingerprints or snapshot identity are invalid");
    if (n_vocab == 0 || n_vocab > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
            max_text_chunk_bytes != 4096)
        throw std::invalid_argument("archive corpus scope vocabulary or text chunk boundary is invalid");
    sha256_builder digest;
    digest.field(CORPUS_FORMAT);
    digest.field(POLICY_VERSION);
    digest.field(tokenization_version());
    digest.field(snapshot_identity);
    digest.field(scope.model_fingerprint);
    digest.field(scope.tokenizer_fingerprint);
    digest.field(scope.prefix_fingerprint);
    digest.integer(n_vocab);
    digest.integer(max_text_chunk_bytes);
    return digest.finish();
}

result build(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const draft_scope & scope,
        uint32_t n_vocab,
        const std::filesystem::path & new_owned_scratch_dir,
        llama_storage::write_sink & private_write_sink,
        const bounded_tokenizer & tokenize,
        const server_memory_archive::archive_cancel_fn & cancelled,
        const limits & bounds) {
    result out;
    std::filesystem::path scratch;
    std::unique_ptr<server_disk_suffix_index::builder> builder;
    bool scratch_cleanup_attempted = false;
    const auto close_builder = [&]() {
        if (bounds.discard_scratch_after_build && builder && !scratch_cleanup_attempted) {
            scratch_cleanup_attempted = true;
            std::string cleanup_error;
            out.scratch_discarded = builder->close_and_discard_scratch(cleanup_error);
            out.scratch_cleanup_error = std::move(cleanup_error);
            if (!out.scratch_discarded && out.scratch_cleanup_error.empty())
                out.scratch_cleanup_error = "suffix-index builder could not discard its owned scratch directory";
        }
        builder.reset();
    };
    try {
        if (id.profile_id.empty() || id.conversation_id.empty() || branch_id.empty())
            throw std::invalid_argument("archive corpus profile, conversation and branch are required");
        if (!is_hex_sha256(scope.model_fingerprint) || !is_hex_sha256(scope.tokenizer_fingerprint) ||
                !is_hex_sha256(scope.prefix_fingerprint))
            throw std::invalid_argument("archive corpus model, tokenizer and prefix fingerprints must be lowercase SHA-256");
        if (n_vocab == 0 || n_vocab > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
            throw std::invalid_argument("archive corpus vocabulary size is invalid");
        if (!tokenize) throw std::invalid_argument("archive corpus bounded tokenizer is required");
        if (bounds.page_entries == 0 || bounds.page_entries > 4096 ||
                bounds.max_text_chunk_bytes != 4096 ||
                bounds.max_tokens_per_chunk == 0 || bounds.resident_budget_bytes < 64 * 1024)
            throw std::invalid_argument("archive corpus page, fixed extractor chunk, token chunk or resident limits are invalid");
        if (bounds.disk_budget_bytes < 4096)
            throw std::invalid_argument("archive corpus explicit disk budget is too small");
        if (!bounds.expected_source_revision_identity.empty() &&
                !is_hex_sha256(bounds.expected_source_revision_identity))
            throw std::invalid_argument("archive corpus expected source revision identity must be lowercase SHA-256");

        scratch = validate_new_scratch(new_owned_scratch_dir);
        out.scratch_path = scratch;
        std::string scan_error;
        server_memory_archive::identity scan_id = id;
        scan_id.branch_id = branch_id;
        auto scan = archive.open_source_scan(scan_id, branch_id, scan_error);
        if (!scan) throw std::runtime_error("could not open pinned archive source scan: " + scan_error);
        if (!bounds.expected_source_revision_identity.empty() &&
                scan->source_revision_identity() != bounds.expected_source_revision_identity)
            throw std::runtime_error("archive source revision changed before corpus build began");
        out.snapshot_identity = scan->snapshot_identity();
        if (out.snapshot_identity.empty()) throw std::runtime_error("archive source scan returned no snapshot identity");

        out.scope_sha256 = make_scope_sha256(scope, out.snapshot_identity, n_vocab, bounds.max_text_chunk_bytes);

        uint64_t page_charge = 0, token_charge = 0, helper_charge = 0, parser_charge = 0;
        size_t parser_bound = 0;
        const server_archive_text_stream::limits parser_limits{4096, 4096};
        if (!server_archive_text_stream::extractor::resident_bytes_bound(parser_limits, parser_bound) ||
                !checked_add(static_cast<uint64_t>(parser_bound), 8192, parser_charge))
            throw std::invalid_argument("archive corpus parser workspace bound overflow");
        if (!checked_mul(bounds.page_entries, SOURCE_METADATA_CHARGE, page_charge) ||
                !checked_mul(bounds.max_tokens_per_chunk, sizeof(llama_token), token_charge) ||
                !checked_add(page_charge, token_charge, helper_charge) ||
                !checked_add(helper_charge, bounds.max_text_chunk_bytes + 8192, helper_charge) ||
                helper_charge >= bounds.resident_budget_bytes || parser_charge >= bounds.resident_budget_bytes - helper_charge ||
                bounds.resident_budget_bytes - helper_charge - parser_charge < 64 * 1024)
            throw std::invalid_argument("archive corpus resident budget cannot cover scan, token, parser and builder workspaces");
        auto helper_workspace = llama_storage::shared_workspace().try_acquire(helper_charge);
        if (!helper_workspace)
            throw llama_storage::workspace_busy_error("archive corpus scan/token staging workspace admission failed");

        std::vector<llama_token> token_buffer;
        token_buffer.reserve(bounds.max_tokens_per_chunk);
        // The archive visitor acquires/releases the separately admitted parser
        // workspace during each source; leave that headroom outside the held
        // page/token ticket and the builder's resident reservation.
        const uint64_t builder_budget = bounds.resident_budget_bytes - helper_charge - parser_charge;
        builder = std::make_unique<server_disk_suffix_index::builder>(scratch, out.scope_sha256, n_vocab,
                builder_budget, bounds.disk_budget_bytes);
        builder->set_cancel([&] { return cancelled_now(cancelled); });

        sha256_builder catalog;
        catalog.field("archive-source-catalog-v1");
        sha256_builder content_ledger;
        content_ledger.field(CONTENT_LEDGER_VERSION);
        uint64_t catalog_count = 0;
        const auto scan_start = std::chrono::steady_clock::now();
        bool done = false;
        while (!done) {
            if (cancelled_now(cancelled)) throw std::runtime_error("archive corpus build cancelled");
            std::vector<server_memory_archive::source_metadata> page;
            if (!scan->next(bounds.page_entries, page, done, scan_error))
                throw std::runtime_error("archive source scan failed: " + scan_error);
            for (const auto & row : page) {
                if (cancelled_now(cancelled)) throw std::runtime_error("archive corpus build cancelled");
                add_metadata(catalog, row);
                if (catalog_count == std::numeric_limits<uint64_t>::max())
                    throw std::overflow_error("archive corpus source count overflow");
                ++catalog_count;
                ++out.counts.scanned_sources;
                const source_policy policy = classify(row);
                if (policy == source_policy::exclude_derived) {
                    ++out.counts.excluded_derived_sources;
                    continue;
                }
                if (policy == source_policy::invalid)
                    throw std::runtime_error("archive corpus encountered an unknown original source role/kind: " + row.role + "/" + row.kind);

                builder->begin_source(row.source_id, row.payload_sha256);
                sha256_builder source_ledger;
                source_ledger.field("archive-indexed-source-v1");
                source_ledger.field(row.source_id);
                source_ledger.field(row.payload_sha256);
                bool source_aborted = false;
                uint64_t source_all_tokens = 0;
                uint64_t source_semantic_tokens = 0;
                uint64_t chunk_ordinal = 0;
                const auto ledger_chunk = [&](std::string_view text, uint8_t channel) {
                    if (chunk_ordinal == std::numeric_limits<uint64_t>::max())
                        throw std::overflow_error("archive content ledger chunk ordinal overflow");
                    sha256_builder chunk;
                    chunk.field("archive-semantic-chunk-v1");
                    chunk.field(row.source_id);
                    chunk.field(row.payload_sha256);
                    chunk.integer(channel);
                    chunk.integer(chunk_ordinal++);
                    chunk.field(text);
                    chunk.integer(token_buffer.size());
                    for (llama_token token : token_buffer) chunk.integer(static_cast<uint32_t>(token));
                    source_ledger.field(chunk.finish());
                };
                server_memory_archive::source_text_sink sink;
                sink.stage = [&](std::string_view text, bool in_root_content) {
                    if (cancelled_now(cancelled)) throw std::runtime_error("archive corpus build cancelled");
                    if (text.size() > bounds.max_text_chunk_bytes)
                        throw std::runtime_error("archive extractor exceeded the admitted text chunk bound");
                    token_buffer.clear();
                    std::string token_error;
                    if (!tokenize(text, bounds.max_tokens_per_chunk, token_buffer, token_error))
                        throw std::runtime_error("archive corpus bounded tokenizer failed: " + token_error);
                    if (token_buffer.size() > bounds.max_tokens_per_chunk)
                        throw std::runtime_error("archive corpus tokenizer exceeded its token chunk bound");
                    for (llama_token token : token_buffer) {
                        if (token < 0 || static_cast<uint64_t>(token) >= n_vocab)
                            throw std::runtime_error("archive corpus tokenizer emitted an out-of-vocabulary token");
                    }
                    builder->append_tokens(token_buffer, in_root_content ? 3 : 1);
                    ledger_chunk(text, in_root_content ? 3 : 1);
                    if (source_all_tokens > std::numeric_limits<uint64_t>::max() - token_buffer.size())
                        throw std::overflow_error("archive corpus per-source token count overflow");
                    source_all_tokens += token_buffer.size();
                    return true;
                };
                sink.semantic_stage = [&](std::string_view text, bool) {
                    if (cancelled_now(cancelled)) throw std::runtime_error("archive corpus build cancelled");
                    if (text.size() > bounds.max_text_chunk_bytes)
                        throw std::runtime_error("archive semantic extractor exceeded the admitted text chunk bound");
                    token_buffer.clear();
                    std::string token_error;
                    if (!tokenize(text, bounds.max_tokens_per_chunk, token_buffer, token_error))
                        throw std::runtime_error("archive semantic bounded tokenizer failed: " + token_error);
                    if (token_buffer.size() > bounds.max_tokens_per_chunk)
                        throw std::runtime_error("archive semantic tokenizer exceeded its token chunk bound");
                    for (llama_token token : token_buffer) {
                        if (token < 0 || static_cast<uint64_t>(token) >= n_vocab)
                            throw std::runtime_error("archive semantic tokenizer emitted an out-of-vocabulary token");
                    }
                    builder->append_tokens(token_buffer, 4);
                    ledger_chunk(text, 4);
                    if (source_semantic_tokens > std::numeric_limits<uint64_t>::max() - token_buffer.size())
                        throw std::overflow_error("archive per-source semantic token count overflow");
                    source_semantic_tokens += token_buffer.size();
                    return true;
                };
                sink.commit_with_semantics = [&](const server_memory_archive::source_metadata & verified,
                        bool has_root_content, bool has_root_tool_calls) {
                    if (verified.source_id != row.source_id || verified.payload_sha256 != row.payload_sha256 ||
                            verified.role != row.role || verified.kind != row.kind || verified.status != row.status ||
                            verified.raw_bytes != row.raw_bytes)
                        return false;
                    if (cancelled_now(cancelled)) return false;
                    const bool has_semantic_envelope = has_root_content || has_root_tool_calls;
                    builder->end_source(has_semantic_envelope ? 4 : 1);
                    const uint64_t selected_tokens = has_semantic_envelope
                            ? source_semantic_tokens : source_all_tokens;
                    source_ledger.integer(chunk_ordinal);
                    source_ledger.integer(selected_tokens);
                    content_ledger.field(row.source_id);
                    content_ledger.field(source_ledger.finish());
                    if (out.counts.indexed_tokens > std::numeric_limits<uint64_t>::max() - selected_tokens)
                        throw std::overflow_error("archive corpus indexed token count overflow");
                    out.counts.indexed_tokens += selected_tokens;
                    ++out.counts.indexed_sources;
                    if (is_untrusted_status(row.status)) ++out.counts.indexed_partial_or_failed_sources;
                    if ((row.role == "tool" || row.role == "function") && row.kind == "message" && row.status == "success")
                        ++out.counts.indexed_successful_tool_sources;
                    return true;
                };
                sink.abort = [&] { source_aborted = true; };
                std::string visit_error;
                if (!archive.visit_source_text_staged(*scan, row, sink, cancelled, visit_error) || source_aborted)
                    throw std::runtime_error("archive source text verification failed: " + visit_error);
            }
        }
        out.catalog_sha256 = catalog_digest(catalog, catalog_count);
        content_ledger.integer(out.counts.indexed_sources);
        out.content_ledger_sha256 = content_ledger.finish();
        out.scan_and_tokenize_us = elapsed_us(scan_start, std::chrono::steady_clock::now());
        if (out.counts.scanned_sources != out.counts.indexed_sources + out.counts.excluded_derived_sources)
            throw std::runtime_error("archive corpus source policy accounting is inconsistent");
        // `next` checks revocation on every page, including the final page.
        // Repeat the completed check before serialization; a second full
        // metadata pass follows builder.finish below.
        std::vector<server_memory_archive::source_metadata> terminal_page;
        bool terminal_done = false;
        if (!scan->next(bounds.page_entries, terminal_page, terminal_done, scan_error) ||
                !terminal_done || !terminal_page.empty() || scan->snapshot_identity() != out.snapshot_identity)
            throw std::runtime_error("archive source scan changed before private generation completion: " + scan_error);

        const auto finish_start = std::chrono::steady_clock::now();
        out.descriptor = builder->finish(private_write_sink);
        out.finish_us = elapsed_us(finish_start, std::chrono::steady_clock::now());
        out.scratch_file_bytes = builder->scratch_file_bytes();
        out.sqlite_cache_peak_bytes = builder->sqlite_cache_used_bytes();
        if (out.descriptor.scope_sha256 != out.scope_sha256 ||
                out.descriptor.source_count != out.counts.indexed_sources ||
                out.descriptor.token_count != out.counts.indexed_tokens)
            throw std::runtime_error("archive suffix-index descriptor disagrees with committed source/token counts");

        // Re-scan the same opening cutoff after builder.finish. Later appends
        // remain outside this build, while revocation invalidates the copied
        // cursor and metadata edits are caught by the catalog comparison.
        auto current = scan->restart_snapshot(scan_error);
        if (!current || current->snapshot_identity() != out.snapshot_identity)
            throw std::runtime_error("archive pinned snapshot changed during private generation build: " + scan_error);
        sha256_builder final_catalog;
        final_catalog.field("archive-source-catalog-v1");
        uint64_t final_count = 0;
        bool current_done = false;
        while (!current_done) {
            if (cancelled_now(cancelled)) throw std::runtime_error("archive corpus build cancelled during final validation");
            std::vector<server_memory_archive::source_metadata> page;
            if (!current->next(bounds.page_entries, page, current_done, scan_error))
                throw std::runtime_error("archive final source scan failed: " + scan_error);
            for (const auto & row : page) {
                add_metadata(final_catalog, row);
                if (final_count == std::numeric_limits<uint64_t>::max())
                    throw std::overflow_error("archive final source count overflow");
                ++final_count;
            }
        }
        const std::string final_catalog_hash = catalog_digest(final_catalog, final_count);
        if (final_count != catalog_count || final_catalog_hash != out.catalog_sha256)
            throw std::runtime_error("archive source metadata catalog changed during private generation build");
        std::vector<server_memory_archive::source_metadata> current_terminal;
        bool current_terminal_done = false;
        if (!current->next(bounds.page_entries, current_terminal, current_terminal_done, scan_error) ||
                !current_terminal_done || !current_terminal.empty() || current->snapshot_identity() != out.snapshot_identity)
            throw std::runtime_error("archive source scan changed after private generation finish: " + scan_error);

        if (bounds.discard_scratch_after_build) {
            close_builder();
            if (!out.scratch_discarded) {
                out.error = "archive corpus scratch cleanup failed: " + out.scratch_cleanup_error;
                out.ok = false;
                out.descriptor = {};
                return out;
            }
        } else {
            builder.reset();
        }
        out.publication_scan = std::move(scan);
        out.ok = true;
        return out;
    } catch (const llama_storage::workspace_busy_error & e) {
        const std::string original_error = e.what();
        close_builder();
        if (!out.scratch_cleanup_error.empty())
            throw llama_storage::workspace_busy_error(original_error + "; scratch cleanup failed: " + out.scratch_cleanup_error);
        throw;
    } catch (const std::exception & e) {
        const std::string original_error = e.what();
        close_builder();
        out.error = original_error;
        if (!out.scratch_cleanup_error.empty()) out.error += "; scratch cleanup failed: " + out.scratch_cleanup_error;
        out.ok = false;
        out.descriptor = {};
        return out;
    } catch (...) {
        close_builder();
        out.error = "archive corpus index build failed with an unknown error";
        if (!out.scratch_cleanup_error.empty()) out.error += "; scratch cleanup failed: " + out.scratch_cleanup_error;
        out.ok = false;
        out.descriptor = {};
        return out;
    }
}

std::vector<lexical_hit> search_archive_trigram_bm25(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const std::string & query,
        size_t limit) {
    std::vector<lexical_hit> results;
    if (!id || branch_id.empty() || query.empty() || limit == 0) return results;

    auto lower_ascii = [](const std::string & s) {
        std::string out(s.size(), '\0');
        for (size_t i = 0; i < s.size(); ++i) {
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
        }
        return out;
    };
    const std::string q_low = lower_ascii(query);
    std::unordered_set<std::string> q_tris;
    for (size_t i = 0; i + 3 <= q_low.size() && q_tris.size() < 32; ++i) {
        q_tris.insert(q_low.substr(i, 3));
    }
    std::vector<std::string> q_terms;
    {
        std::string tok;
        for (char c : q_low) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') tok.push_back(c);
            else if (!tok.empty()) { q_terms.push_back(std::move(tok)); tok.clear(); }
        }
        if (!tok.empty()) q_terms.push_back(std::move(tok));
    }

    const size_t scan_limit = std::min<size_t>(std::max<size_t>(limit * 8, 32), 256);
    std::vector<server_memory_archive::search_hit> candidates;
    std::string err;
    for (const auto & term : (q_terms.empty() ? std::vector<std::string>{q_low} : q_terms)) {
        const auto part = archive.search(id, branch_id, term, {}, scan_limit, err);
        candidates.insert(candidates.end(), part.begin(), part.end());
    }

    std::unordered_set<std::string> seen_ids;
    std::vector<lexical_hit> scored;
    for (const auto & cand : candidates) {
        if (!seen_ids.insert(cand.source_id).second) continue;
        server_memory_archive::text_range range;
        std::string text;
        if (archive.get_text_range(id, branch_id, cand.source_id, 0, 16384, range, err)) {
            text = range.text;
        } else {
            text = cand.text;
        }
        const std::string low = lower_ascii(text);
        double score = 0.0;
        if (!q_tris.empty()) {
            size_t tri_hits = 0;
            for (const auto & tri : q_tris) {
                if (low.find(tri) != std::string::npos) ++tri_hits;
            }
            score += double(tri_hits) / double(q_tris.size());
        }
        for (const auto & term : q_terms) {
            size_t tf = 0, pos = 0;
            while ((pos = low.find(term, pos)) != std::string::npos) {
                ++tf;
                pos += term.size();
            }
            if (tf > 0) {
                const double k1 = 1.5;
                score += (double(tf) * (k1 + 1.0)) / (double(tf) + k1);
            }
        }
        if (low.find(q_low) != std::string::npos) score += 2.0;
        if (score <= 0.0) continue;
        lexical_hit hit;
        hit.source_id = cand.source_id;
        hit.role      = cand.role;
        hit.score     = score;
        hit.snippet   = cand.text.empty() ? text.substr(0, std::min<size_t>(text.size(), 512)) : cand.text;
        scored.push_back(std::move(hit));
    }
    std::sort(scored.begin(), scored.end(), [](const lexical_hit & a, const lexical_hit & b) {
        if (a.score != b.score) return a.score > b.score;
        return a.source_id < b.source_id;
    });
    if (scored.size() > limit) scored.resize(limit);
    return scored;
}

} // namespace server_archive_corpus_index
