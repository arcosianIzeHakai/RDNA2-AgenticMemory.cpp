#include "semantic-cache.h"

#include <algorithm>
#include <cmath>
#include <limits>

common_semantic_cache::common_semantic_cache(common_semantic_cache_policy policy) : policy(policy) {
    if (this->policy.min_similarity < 0.0f || this->policy.min_similarity > 1.0f) {
        this->policy.min_similarity = 0.95f;
    }
    if (this->policy.max_entries == 0) {
        this->policy.max_entries = 1;
    }
}

bool common_semantic_cache::should_cache(const common_semantic_cache_request & request) const {
    // Deliberately narrow: anything agentic, stateful, tool-driven or
    // freshness-sensitive must reach the model every time.
    return request.pure_knowledge && !request.agent_work && !request.has_tools &&
            !request.has_side_effects && !request.requires_freshness && request.deterministic &&
            !request.prompt.empty();
}

float common_semantic_cache::cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return -1.0f;
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return -1.0f;
        }
        dot += double(a[i]) * double(b[i]);
        norm_a += double(a[i]) * double(a[i]);
        norm_b += double(b[i]) * double(b[i]);
    }
    if (norm_a <= 0.0 || norm_b <= 0.0) {
        return -1.0f;
    }
    const double result = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    return static_cast<float>(std::max(-1.0, std::min(1.0, result)));
}

bool common_semantic_cache::embedding_ok(const std::vector<float> & embedding) const {
    if (embedding.empty()) {
        return false;
    }
    double norm = 0.0;
    for (const float value : embedding) {
        if (!std::isfinite(value)) {
            return false;
        }
        norm += double(value) * double(value);
    }
    return std::sqrt(norm) >= double(policy.min_norm);
}

bool common_semantic_cache::tag_retired(const std::string & tag) const {
    return std::find(retired_tags.begin(), retired_tags.end(), tag) != retired_tags.end();
}

bool common_semantic_cache::entry_expired(const common_semantic_cache_entry & entry,
                                         std::chrono::system_clock::time_point now) const {
    if (now >= entry.expires_at) {
        return true;
    }
    for (const auto & tag : entry.expiry_tags) {
        if (tag_retired(tag)) {
            return true;
        }
    }
    return false;
}

void common_semantic_cache::purge(std::chrono::system_clock::time_point now) {
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const common_semantic_cache_entry & entry) {
        if (now >= entry.expires_at) {
            ++counters.expired;
            return true;
        }
        // Tags are normally retired eagerly; this keeps the invariant if an
        // entry was inserted through a future path.
        for (const auto & tag : entry.expiry_tags) {
            if (tag_retired(tag)) {
                return true;
            }
        }
        return false;
    }), entries.end());
}

std::optional<common_semantic_cache_hit> common_semantic_cache::lookup(
        const std::vector<float> & embedding,
        std::chrono::system_clock::time_point now) {
    ++counters.lookups;
    purge(now);
    if (!embedding_ok(embedding)) {
        ++counters.misses;
        return std::nullopt;
    }

    common_semantic_cache_entry * best = nullptr;
    float best_similarity = -1.0f;
    for (auto & entry : entries) {
        if (entry_expired(entry, now)) {
            continue;
        }
        const float similarity = cosine_similarity(embedding, entry.embedding);
        if (similarity < policy.min_similarity) {
            continue;
        }
        if (best == nullptr || similarity > best_similarity ||
                (similarity == best_similarity && entry.last_use > best->last_use)) {
            best = &entry;
            best_similarity = similarity;
        }
    }

    if (best == nullptr) {
        ++counters.misses;
        return std::nullopt;
    }

    best->last_use = ++clock;
    ++best->hits;
    ++counters.hits;
    return common_semantic_cache_hit{best->response, best->prompt, best_similarity, best->expiry_tags};
}

bool common_semantic_cache::store(const common_semantic_cache_request & request,
                                  const std::vector<float> & embedding,
                                  const std::string & response,
                                  std::chrono::seconds ttl,
                                  std::chrono::system_clock::time_point now) {
    if (!should_cache(request) || !embedding_ok(embedding) ||
            response.size() > policy.max_response_bytes) {
        ++counters.rejected_stores;
        return false;
    }
    for (const auto & tag : request.expiry_tags) {
        if (tag_retired(tag)) {
            ++counters.rejected_stores;
            return false;
        }
    }
    const std::chrono::seconds effective_ttl = ttl.count() > 0 ? ttl : policy.default_ttl;
    if (effective_ttl.count() <= 0) {
        ++counters.rejected_stores;
        return false;
    }

    purge(now);

    // Replace an identical prompt/scope instead of accumulating duplicates.
    const auto same = std::find_if(entries.begin(), entries.end(),
        [&](const common_semantic_cache_entry & entry) {
            return entry.prompt == request.prompt && entry.expiry_tags == request.expiry_tags;
        });
    if (same != entries.end()) {
        entries.erase(same);
    }

    while (entries.size() >= policy.max_entries) {
        const auto oldest = std::min_element(entries.begin(), entries.end(),
            [](const common_semantic_cache_entry & a, const common_semantic_cache_entry & b) {
                return a.last_use < b.last_use;
            });
        if (oldest == entries.end()) {
            break;
        }
        entries.erase(oldest);
        ++counters.evictions;
    }

    common_semantic_cache_entry entry;
    entry.prompt      = request.prompt;
    entry.embedding   = embedding;
    entry.response    = response;
    entry.expiry_tags = request.expiry_tags;
    entry.stored_at   = now;
    entry.expires_at  = now + effective_ttl;
    entry.last_use    = ++clock;
    entries.push_back(std::move(entry));
    ++counters.stores;
    return true;
}

void common_semantic_cache::retire_tag(const std::string & tag) {
    if (tag.empty() || tag_retired(tag)) {
        return;
    }
    retired_tags.push_back(tag);
    const size_t before = entries.size();
    entries.erase(std::remove_if(entries.begin(), entries.end(),
        [&](const common_semantic_cache_entry & entry) {
            return std::find(entry.expiry_tags.begin(), entry.expiry_tags.end(), tag) != entry.expiry_tags.end();
        }), entries.end());
    counters.tag_invalidations += before - entries.size();
}

void common_semantic_cache::clear() {
    entries.clear();
    retired_tags.clear();
}

size_t common_semantic_cache::size() const {
    return entries.size();
}

const common_semantic_cache_stats & common_semantic_cache::stats() const {
    return counters;
}
