#include "server-archive-drafts.h"

#include "hash/hash.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace server_archive_drafts {
namespace {

constexpr const char * cache_kind = "archive_tool_token_draft_v1";
constexpr size_t max_identity_bytes = 256;
constexpr size_t hard_max_sources = 16;
constexpr size_t hard_max_source_text_bytes = 64 * 1024;
constexpr size_t hard_max_tokens_per_source = 8192;
constexpr size_t hard_max_total_tokens = 8192;
constexpr size_t hard_max_cache_bytes = 2 * 1024 * 1024;
constexpr size_t hard_max_prompt_suffix_tokens = 8192;
constexpr size_t hard_max_draft_tokens = 256;

bool is_hex_digest(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

std::string string_field(const server_memory_archive::json & value, const char * field) {
    return value.is_object() && value.contains(field) && value.at(field).is_string()
            ? value.at(field).get<std::string>() : std::string();
}

bool valid_scope(const server_memory_archive::identity & id, const std::string & branch_id,
        const scope & cache_scope) {
    return static_cast<bool>(id) && !branch_id.empty() && branch_id.size() <= 512 &&
            !cache_scope.model_identity.empty() && cache_scope.model_identity.size() <= max_identity_bytes &&
            !cache_scope.tokenizer_identity.empty() && cache_scope.tokenizer_identity.size() <= max_identity_bytes &&
            is_hex_digest(cache_scope.frozen_prefix_sha256);
}

std::string source_cache_key(const server_memory_archive::identity & id, const std::string & branch_id,
        const scope & cache_scope, const std::string & source_id) {
    const std::string canonical = server_memory_archive::json{
            {"profile_id", id.profile_id}, {"conversation_id", id.conversation_id},
            {"branch_id", branch_id}, {"model_identity", cache_scope.model_identity},
            {"tokenizer_identity", cache_scope.tokenizer_identity},
            {"frozen_prefix_sha256", cache_scope.frozen_prefix_sha256}, {"source_id", source_id}}.dump();
    return hash_sha256_hex(canonical.data(), canonical.size());
}

bool message_has_explicit_error(const server_memory_archive::json & message) {
    for (const char * key : {"isError", "is_error"}) {
        if (message.contains(key) && message.at(key).is_boolean() && message.at(key).get<bool>()) {
            return true;
        }
    }
    return message.contains("error") && !message.at("error").is_null() && message.at("error") != false;
}

bool parse_cached_tokens(const server_memory_archive::json & payload, const std::string & source_id,
        const server_memory_archive::identity & id, const std::string & branch_id, const scope & cache_scope,
        const limits & bounds, std::vector<llama_token> & tokens) {
    using server_memory_archive::json;
    if (!payload.is_object() || !payload.contains("source_text_bytes") ||
            !payload.at("source_text_bytes").is_number_integer()) return false;
    int64_t source_text_bytes = -1;
    try { source_text_bytes = payload.at("source_text_bytes").get<int64_t>(); }
    catch (...) { return false; }
    if (!payload.is_object() || string_field(payload, "schema") != cache_kind ||
            string_field(payload, "source_id") != source_id ||
            string_field(payload, "profile_id") != id.profile_id ||
            string_field(payload, "conversation_id") != id.conversation_id ||
            string_field(payload, "branch_id") != branch_id ||
            string_field(payload, "model_identity") != cache_scope.model_identity ||
            string_field(payload, "tokenizer_identity") != cache_scope.tokenizer_identity ||
            string_field(payload, "frozen_prefix_sha256") != cache_scope.frozen_prefix_sha256 ||
            source_text_bytes < 0 || static_cast<uint64_t>(source_text_bytes) > bounds.max_source_text_bytes ||
            !payload.contains("tokens") || !payload.at("tokens").is_array() ||
            payload.at("tokens").size() > bounds.max_tokens_per_source) {
        return false;
    }
    std::vector<llama_token> parsed;
    parsed.reserve(payload.at("tokens").size());
    for (const auto & value : payload.at("tokens")) {
        if (!value.is_number_integer()) return false;
        const int64_t token = value.get<int64_t>();
        if (token < 0 || token > std::numeric_limits<llama_token>::max()) return false;
        parsed.push_back(static_cast<llama_token>(token));
    }
    tokens = std::move(parsed);
    return true;
}

server_memory_archive::json cache_payload(const server_memory_archive::identity & id,
        const std::string & branch_id, const scope & cache_scope,
        const std::string & source_id, size_t source_text_bytes,
        const std::vector<llama_token> & tokens) {
    using server_memory_archive::json;
    json token_array = json::array();
    for (const llama_token token : tokens) token_array.push_back(static_cast<int32_t>(token));
    return {{"schema", cache_kind}, {"profile_id", id.profile_id},
            {"conversation_id", id.conversation_id}, {"branch_id", branch_id}, {"source_id", source_id},
            {"model_identity", cache_scope.model_identity}, {"tokenizer_identity", cache_scope.tokenizer_identity},
            {"frozen_prefix_sha256", cache_scope.frozen_prefix_sha256},
            {"source_text_bytes", source_text_bytes}, {"tokens", std::move(token_array)}};
}

// KMP over reversed source tokens. A pattern prefix is a suffix of the prompt;
// the source position must have at least one following token to draft.
std::pair<size_t, size_t> longest_suffix_match(
        const std::vector<llama_token> & prompt_tail,
        const std::vector<llama_token> & source) {
    if (prompt_tail.empty() || source.size() < 2) return {0, 0};
    std::vector<llama_token> pattern(prompt_tail.rbegin(), prompt_tail.rend());
    std::vector<size_t> prefix(pattern.size(), 0);
    for (size_t i = 1, j = 0; i < pattern.size(); ++i) {
        while (j > 0 && pattern[i] != pattern[j]) j = prefix[j - 1];
        if (pattern[i] == pattern[j]) ++j;
        prefix[i] = j;
    }

    size_t matched = 0;
    size_t best_len = 0;
    size_t best_source_offset = 0;
    for (size_t reverse_i = 0; reverse_i < source.size(); ++reverse_i) {
        const llama_token token = source[source.size() - 1 - reverse_i];
        while (matched > 0 && token != pattern[matched]) matched = prefix[matched - 1];
        if (token == pattern[matched]) ++matched;
        // A longest match ending at the last source token cannot draft, but
        // its proper pattern-prefix suffix can still have a continuation.
        // For source [A,A] and prompt [A,A], retain the eligible one-token
        // match rather than losing it behind the ineligible full match.
        const size_t eligible = matched == reverse_i + 1 && matched > 0 ? prefix[matched - 1] : matched;
        const size_t start_in_reverse = reverse_i + 1 - eligible;
        if (eligible > best_len && start_in_reverse > 0) {
            best_len = eligible;
            best_source_offset = source.size() - start_in_reverse;
        }
        if (matched == pattern.size()) matched = prefix[matched - 1];
    }
    return {best_len, best_source_offset};
}

} // namespace

std::string common_ngram_scope_key(const server_memory_archive::identity & id,
        const std::string & branch_id, const scope & cache_scope) {
    if (!valid_scope(id, branch_id, cache_scope)) return {};
    const std::string canonical = server_memory_archive::json{
            {"profile_id", id.profile_id}, {"conversation_id", id.conversation_id},
            {"branch_id", branch_id}, {"model_identity", cache_scope.model_identity},
            {"tokenizer_identity", cache_scope.tokenizer_identity},
            {"frozen_prefix_sha256", cache_scope.frozen_prefix_sha256}}.dump();
    return hash_sha256_hex(canonical.data(), canonical.size());
}

result lookup(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const scope & cache_scope,
        const std::vector<std::string> & visible_source_ids,
        const std::vector<llama_token> & prompt_tokens,
        const tokenize_text_fn & tokenize_text,
        const limits & bounds) {
    using server_memory_archive::json;
    result out;
    if (!valid_scope(id, branch_id, cache_scope) || !tokenize_text ||
            bounds.max_sources == 0 || bounds.max_sources > hard_max_sources ||
            bounds.max_source_text_bytes == 0 || bounds.max_source_text_bytes > hard_max_source_text_bytes ||
            bounds.max_tokens_per_source == 0 || bounds.max_tokens_per_source > hard_max_tokens_per_source ||
            bounds.max_total_tokens == 0 || bounds.max_total_tokens > hard_max_total_tokens ||
            bounds.max_cache_bytes == 0 || bounds.max_cache_bytes > hard_max_cache_bytes ||
            bounds.max_prompt_suffix_tokens == 0 || bounds.max_prompt_suffix_tokens > hard_max_prompt_suffix_tokens ||
            bounds.max_draft_tokens == 0 || bounds.max_draft_tokens > hard_max_draft_tokens ||
            bounds.min_suffix_match_tokens == 0 || bounds.min_suffix_match_tokens > hard_max_prompt_suffix_tokens) {
        out.status = "invalid_scope_or_limits";
        return out;
    }
    if (visible_source_ids.empty()) {
        out.status = "no_visible_sources";
        return out;
    }

    const size_t source_count = std::min(visible_source_ids.size(), bounds.max_sources);
    std::vector<std::string> source_ids;
    source_ids.reserve(source_count);
    std::set<std::string> seen;
    for (size_t i = 0; i < source_count; ++i) {
        const auto & source_id = visible_source_ids[i];
        if (source_id.size() == 68 && seen.insert(source_id).second) source_ids.push_back(source_id);
    }
    if (source_ids.empty()) {
        out.status = "no_exact_source_ids";
        return out;
    }

    std::vector<llama_token> prompt_tail(
            prompt_tokens.end() - std::min(prompt_tokens.size(), bounds.max_prompt_suffix_tokens), prompt_tokens.end());
    size_t total_tokens = 0;
    size_t total_cache_bytes = 0;
    size_t best_len = 0;
    size_t best_offset = 0;
    std::vector<llama_token> best_sequence;

    for (const auto & source_id : source_ids) {
        json original;
        std::string error;
        const size_t max_raw_source_bytes = std::min<size_t>(
                bounds.max_source_text_bytes + std::min<size_t>(8192,
                        std::numeric_limits<size_t>::max() - bounds.max_source_text_bytes),
                256u * 1024u * 1024u);
        if (!archive.get_json_bounded(id, branch_id, source_id, max_raw_source_bytes, original, error) ||
                !original.is_object()) continue;
        const auto role = string_field(original, "role");
        if ((role != "tool" && role != "function") || message_has_explicit_error(original) ||
                !original.contains("content")) continue;
        const std::string text = server_memory_archive::extract_text(
                original.at("content"), bounds.max_source_text_bytes + 1);
        if (text.empty() || text.size() > bounds.max_source_text_bytes) continue;
        ++out.verified_sources;

        const std::string dedupe_key = source_cache_key(id, branch_id, cache_scope, source_id);
        json payload;
        std::string cache_source_id;
        std::vector<llama_token> source_tokens;
        bool cache_hit = archive.get_auxiliary_event_bounded(id, branch_id, cache_kind, dedupe_key,
                bounds.max_cache_bytes, payload, cache_source_id, error);
        size_t cache_bytes = 0;
        if (cache_hit) {
            if (!parse_cached_tokens(payload, source_id, id, branch_id, cache_scope, bounds, source_tokens)) {
                continue; // An integrity-checked but semantically mismatched cache record fails closed.
            }
            cache_bytes = payload.dump().size();
            ++out.cache_hits;
        } else {
            bool tokenized = false;
            try {
                tokenized = tokenize_text(text, source_tokens, error);
            } catch (...) {
                tokenized = false;
            }
            if (!tokenized || source_tokens.empty() ||
                    source_tokens.size() > bounds.max_tokens_per_source ||
                    source_tokens.size() > bounds.max_total_tokens - std::min(total_tokens, bounds.max_total_tokens)) {
                continue;
            }
            if (std::any_of(source_tokens.begin(), source_tokens.end(), [](llama_token token) {
                    return token < 0;
                })) continue;
            payload = cache_payload(id, branch_id, cache_scope, source_id, text.size(), source_tokens);
            cache_bytes = payload.dump().size();
            if (cache_bytes > bounds.max_cache_bytes || total_cache_bytes > bounds.max_cache_bytes - cache_bytes) continue;
            std::string stored_source_id, store_error;
            if (!archive.append_auxiliary_event(id, branch_id, "runtime", cache_kind, "verified",
                    dedupe_key, payload, stored_source_id, store_error)) continue;
            out.tokenized_bytes += text.size();
        }
        if (cache_bytes > bounds.max_cache_bytes || total_cache_bytes > bounds.max_cache_bytes - cache_bytes ||
                source_tokens.size() > bounds.max_total_tokens - std::min(total_tokens, bounds.max_total_tokens)) {
            continue;
        }
        total_cache_bytes += cache_bytes;
        total_tokens += source_tokens.size();
        out.verified_source_ids.push_back(source_id);
        out.verified_source_sequences.push_back(source_tokens);

        const auto match = longest_suffix_match(prompt_tail, source_tokens);
        if (match.first < bounds.min_suffix_match_tokens || match.first <= best_len ||
                match.second >= source_tokens.size()) continue;
        best_len = match.first;
        best_offset = match.second;
        best_sequence = source_tokens;
        out.source_id = source_id;
    }

    if (best_len == 0 || best_offset >= best_sequence.size()) {
        out.status = out.verified_source_sequences.empty() ? "no_usable_verified_tool_outputs" :
                "draft_pool_ready_no_suffix_match";
        return out;
    }
    const size_t draft_count = std::min(bounds.max_draft_tokens, best_sequence.size() - best_offset);
    out.candidate_tokens.assign(best_sequence.begin() + best_offset, best_sequence.begin() + best_offset + draft_count);
    out.matched_suffix_tokens = best_len;

    const size_t context_count = std::min<size_t>(4, best_len);
    out.ngram_seed_tokens.reserve(context_count + out.candidate_tokens.size());
    out.ngram_seed_tokens.insert(out.ngram_seed_tokens.end(), prompt_tail.end() - context_count, prompt_tail.end());
    out.ngram_seed_tokens.insert(out.ngram_seed_tokens.end(), out.candidate_tokens.begin(), out.candidate_tokens.end());
    out.status = "draft_candidate_ready";
    return out;
}

} // namespace server_archive_drafts
