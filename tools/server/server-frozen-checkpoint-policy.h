#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace server_frozen_checkpoint_policy {

// Frozen layers are merged before this cap is exceeded, leaving room for an
// exact semantic checkpoint at every retained layer boundary.
constexpr size_t MAX_FROZEN_LAYERS = 16;
// Cache-required tasks need a bounded semantic-anchor set even when the
// optional ordinary checkpoint count is zero.
constexpr size_t MIN_MANDATORY_CHECKPOINT_BUDGET = 32;

inline size_t effective_limit(int configured, bool cache_required) {
    const size_t requested = configured > 0 ? static_cast<size_t>(configured) : 0;
    return cache_required ? std::max(requested, MIN_MANDATORY_CHECKPOINT_BUDGET) : requested;
}

inline bool must_merge_before_append(size_t frozen_layer_count) {
    return frozen_layer_count >= MAX_FROZEN_LAYERS;
}

inline bool should_merge_layers(size_t prior_layer_count, size_t existing_layer_tokens,
        size_t new_layer_tokens, size_t context_tokens, bool force_full_merge) {
    if (prior_layer_count == 0) return false;
    return force_full_merge || existing_layer_tokens + new_layer_tokens >= context_tokens * 25 / 100 ||
            must_merge_before_append(prior_layer_count);
}

// Preserve archived order while rebuilding a merged layer. Callers verify
// these IDs from the selected archive branch before reading them.
inline std::vector<std::string> ordered_unique_sources(const std::vector<std::string> & prior,
        const std::vector<std::string> & newly_compacted) {
    std::vector<std::string> result;
    std::set<std::string> seen;
    for (const auto * input : {&prior, &newly_compacted}) {
        for (const auto & source : *input) {
            if (!source.empty() && seen.insert(source).second) result.push_back(source);
        }
    }
    return result;
}

// Select an existing aligned native seam after the complete frozen prefix.
// Never round a seam backward or synthesize a renderer position.
inline bool find_aligned_native_boundary(const std::vector<size_t> & native_spans,
        size_t minimum_tokens, size_t alignment, size_t prompt_tokens, size_t & boundary) {
    boundary = 0;
    if (alignment == 0 || minimum_tokens == 0 || minimum_tokens > prompt_tokens ||
            !std::is_sorted(native_spans.begin(), native_spans.end())) return false;
    for (const size_t position : native_spans) {
        if (position < minimum_tokens || position == 0) continue;
        if (position >= prompt_tokens) return false;
        if (position % alignment == 0) { boundary = position; return true; }
    }
    return false;
}

// Select pinned semantic anchors and then the newest ordinary checkpoints.
// Output remains in original order. If the required anchors cannot fit, fail
// closed so the caller can merge frozen layers before admitting another one.
inline bool retain_indices(size_t total, const std::vector<size_t> & pinned_anchor_indices,
        size_t limit, std::vector<size_t> & retained) {
    retained.clear();
    if (pinned_anchor_indices.size() > limit) return false;

    std::vector<bool> pinned(total, false);
    for (const size_t index : pinned_anchor_indices) {
        if (index >= total || pinned[index]) return false;
        pinned[index] = true;
    }

    const size_t ordinary_slots = limit - pinned_anchor_indices.size();
    size_t ordinary_selected = 0;
    std::vector<bool> keep(total, false);
    for (const size_t index : pinned_anchor_indices) keep[index] = true;
    for (size_t index = total; index > 0 && ordinary_selected < ordinary_slots; --index) {
        const size_t candidate = index - 1;
        if (pinned[candidate]) continue;
        keep[candidate] = true;
        ++ordinary_selected;
    }
    for (size_t index = 0; index < total; ++index) {
        if (keep[index]) retained.push_back(index);
    }
    return true;
}

// PR #34101-style recurrent/hybrid checkpoint thinning: keeps all pinned semantic
// anchors and the newest `recent_keep` ordinary checkpoints, while thinning
// older ordinary checkpoints by `min_stride_tokens` before enforcing `limit`.
inline bool retain_thinned_indices(
        const std::vector<size_t> & checkpoint_tokens,
        const std::vector<size_t> & pinned_anchor_indices,
        size_t recent_keep,
        size_t min_stride_tokens,
        size_t limit,
        std::vector<size_t> & retained) {
    const size_t total = checkpoint_tokens.size();
    retained.clear();
    if (pinned_anchor_indices.size() > limit) return false;

    std::vector<bool> pinned(total, false);
    for (const size_t index : pinned_anchor_indices) {
        if (index >= total || pinned[index]) return false;
        pinned[index] = true;
    }

    std::vector<size_t> ordinary_candidates;
    ordinary_candidates.reserve(total);
    for (size_t i = 0; i < total; ++i) {
        if (!pinned[i]) ordinary_candidates.push_back(i);
    }

    const size_t ordinary_slots = limit - pinned_anchor_indices.size();
    std::vector<bool> keep(total, false);
    for (const size_t index : pinned_anchor_indices) keep[index] = true;

    const size_t protected_tail_start =
            ordinary_candidates.size() > recent_keep ? ordinary_candidates.size() - recent_keep : 0;
    size_t selected = 0;
    for (size_t k = ordinary_candidates.size(); k > protected_tail_start && selected < ordinary_slots; --k) {
        keep[ordinary_candidates[k - 1]] = true;
        ++selected;
    }

    if (selected < ordinary_slots && protected_tail_start > 0) {
        size_t last_kept_tokens = SIZE_MAX;
        for (size_t k = protected_tail_start; k < ordinary_candidates.size(); ++k) {
            last_kept_tokens = std::min(last_kept_tokens, checkpoint_tokens[ordinary_candidates[k]]);
        }
        for (size_t k = protected_tail_start; k > 0 && selected < ordinary_slots; --k) {
            const size_t idx = ordinary_candidates[k - 1];
            const size_t tok = checkpoint_tokens[idx];
            if (min_stride_tokens == 0 || last_kept_tokens == SIZE_MAX ||
                    (last_kept_tokens >= tok && last_kept_tokens - tok >= min_stride_tokens)) {
                keep[idx] = true;
                last_kept_tokens = tok;
                ++selected;
            }
        }
    }

    for (size_t index = 0; index < total; ++index) {
        if (keep[index]) retained.push_back(index);
    }
    return true;
}

} // namespace server_frozen_checkpoint_policy
