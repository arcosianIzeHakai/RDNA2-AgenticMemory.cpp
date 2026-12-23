#pragma once

#include "server-memory-archive.h"

#include "llama.h"

#include <functional>
#include <string>
#include <vector>

namespace server_archive_drafts {

// A cache is meaningful only for this exact archive scope and tokenizer setup.
// The caller supplies hashes/identities already computed by the serving path.
struct scope {
    std::string model_identity;
    std::string tokenizer_identity;
    std::string frozen_prefix_sha256;
};

struct limits {
    size_t max_sources = 16;
    size_t max_source_text_bytes = 64 * 1024;
    size_t max_tokens_per_source = 8192;
    size_t max_total_tokens = 8192;
    size_t max_cache_bytes = 2 * 1024 * 1024;
    size_t max_prompt_suffix_tokens = 8192;
    size_t max_draft_tokens = 256;
    size_t min_suffix_match_tokens = 3;
};

// Tokenize ordinary text only: implementations must use parse_special=false so
// tool output cannot inject control tokens into a draft source.
using tokenize_text_fn = std::function<bool(
        const std::string & text,
        std::vector<llama_token> & tokens,
        std::string & error)>;

struct result {
    // Individually verified tool-output sequences. Each record is a separate
    // sequence; consumers must not concatenate them before n-gram extraction.
    std::vector<std::vector<llama_token>> verified_source_sequences;
    std::vector<std::string> verified_source_ids;
    std::vector<llama_token> candidate_tokens;
    // N-gram cache seed: matched prompt suffix plus the candidate continuation.
    // Pass only into an explicitly configured common ngram-cache source.
    std::vector<llama_token> ngram_seed_tokens;
    std::string source_id;
    size_t matched_suffix_tokens = 0;
    size_t verified_sources = 0;
    size_t cache_hits = 0;
    size_t tokenized_bytes = 0;
    std::string status;
};

// Collects only archive-verified tool/function output messages, storing bounded
// token caches as archive auxiliary events. It returns a suffix match as draft
// candidates only; callers must leave target-model verification enabled.
result lookup(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const scope & cache_scope,
        const std::vector<std::string> & visible_source_ids,
        const std::vector<llama_token> & prompt_tokens,
        const tokenize_text_fn & tokenize_text,
        const limits & bounds = {});

// Stable opaque key for the common speculative ngram-cache API. Includes the
// complete scope, including profile and branch, but reveals no prompt text.
std::string common_ngram_scope_key(
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const scope & cache_scope);

} // namespace server_archive_drafts
