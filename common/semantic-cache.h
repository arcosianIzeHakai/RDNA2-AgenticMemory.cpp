#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Narrow semantic response cache.
//
// It only answers pure-knowledge questions whose answer does not depend on
// tools, files, the current date or the conversation state. Agent work is
// deliberately never cached: a stale tool result or file listing is a
// correctness bug, not a lost cache hit.
//
// The module owns no model and no tokenizer. The caller supplies the prompt
// embedding (the `embed` seam), so it can be backed by any embedding source
// and is trivially testable with hand-written vectors.
struct common_semantic_cache_request {
    // Set by the caller's classifier: the question asks for stable knowledge
    // and the answer does not depend on this conversation or environment.
    bool pure_knowledge = false;
    // Any of these makes the request agentic or stateful.
    bool agent_work = false;
    bool has_tools = false;
    bool has_side_effects = false;
    bool requires_freshness = false;
    // A cached greedy answer cannot stand in for a sampled one.
    bool deterministic = true;
    std::string prompt;
    // Tags that invalidate this answer when the environment changes (model
    // identity, knowledge date, ...). Stored with the entry.
    std::vector<std::string> expiry_tags;
};

struct common_semantic_cache_policy {
    float min_similarity = 0.95f;
    size_t max_entries = 1024;
    size_t max_response_bytes = 256 * 1024;
    std::chrono::seconds default_ttl{3600};
    // Embeddings with a smaller L2 norm (or non-finite values) are rejected.
    float min_norm = 1e-6f;
};

struct common_semantic_cache_entry {
    std::string prompt;
    std::vector<float> embedding;
    std::string response;
    std::vector<std::string> expiry_tags;
    std::chrono::system_clock::time_point stored_at;
    std::chrono::system_clock::time_point expires_at;
    uint64_t last_use = 0;
    uint64_t hits = 0;
};

struct common_semantic_cache_hit {
    std::string response;
    std::string prompt;
    float similarity = 0.0f;
    std::vector<std::string> expiry_tags;
};

struct common_semantic_cache_stats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t stores = 0;
    uint64_t rejected_stores = 0;
    uint64_t evictions = 0;
    uint64_t expired = 0;
    uint64_t tag_invalidations = 0;
};

class common_semantic_cache {
  public:
    explicit common_semantic_cache(common_semantic_cache_policy policy = {});

    // Policy gate: true only for deterministic, tool-free, side-effect-free
    // pure-knowledge requests with a non-empty prompt.
    bool should_cache(const common_semantic_cache_request & request) const;

    // Nearest non-expired entry at or above the similarity threshold. `now`
    // is injected so expiry is testable.
    std::optional<common_semantic_cache_hit> lookup(
        const std::vector<float> & embedding,
        std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

    // Stores a response. Rejected when the request does not pass
    // should_cache(), the embedding is invalid, a tag is already retired or
    // the response is too large. A zero TTL uses the policy default.
    bool store(const common_semantic_cache_request & request,
               const std::vector<float> & embedding,
               const std::string & response,
               std::chrono::seconds ttl = std::chrono::seconds(0),
               std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

    // Retires every entry carrying the tag. The tag stays retired, so a late
    // store carrying it is rejected instead of resurrecting stale data.
    void retire_tag(const std::string & tag);
    bool tag_retired(const std::string & tag) const;

    void clear();
    size_t size() const;
    const common_semantic_cache_stats & stats() const;

    // -1 for invalid input (dimension mismatch, zero norm, non-finite).
    static float cosine_similarity(const std::vector<float> & a, const std::vector<float> & b);

  private:
    common_semantic_cache_policy policy;
    std::vector<common_semantic_cache_entry> entries;
    std::vector<std::string> retired_tags;
    common_semantic_cache_stats counters;
    uint64_t clock = 0;

    bool embedding_ok(const std::vector<float> & embedding) const;
    bool entry_expired(const common_semantic_cache_entry & entry,
                       std::chrono::system_clock::time_point now) const;
    void purge(std::chrono::system_clock::time_point now);
};
