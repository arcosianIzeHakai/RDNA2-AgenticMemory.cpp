#include "goose-adjacency.h"

#include <algorithm>

namespace goose {

adjacency_table::adjacency_table(size_t max_entries, size_t order)
    : max_entries_(std::max<size_t>(16, max_entries))
    , order_(std::clamp<size_t>(order, 1, 16)) {}

void adjacency_table::observe(const std::vector<int32_t> & tokens) {
    if (tokens.size() <= order_) {
        return;
    }
    for (size_t i = order_; i < tokens.size(); ++i) {
        std::vector<int32_t> key(tokens.begin() + (std::ptrdiff_t) (i - order_),
                                 tokens.begin() + (std::ptrdiff_t) i);
        auto it = table_.find(key);
        if (it == table_.end()) {
            // Bounded: the oldest context is evicted first.
            if (table_.size() >= max_entries_) {
                if (!insertion_order_.empty()) {
                    table_.erase(insertion_order_.front());
                    insertion_order_.erase(insertion_order_.begin());
                }
            }
            insertion_order_.push_back(key);
            it = table_.emplace(std::move(key), std::map<int32_t, uint32_t>{}).first;
        }
        ++it->second[tokens[i]];
    }
}

void adjacency_table::clear() noexcept {
    table_.clear();
    insertion_order_.clear();
}

std::vector<int32_t> adjacency_table::follow(const std::vector<int32_t> & suffix, size_t max_draft) const {
    // Greedy chain: keep following the most frequent continuation. This is the
    // spine of the tree.
    std::vector<int32_t> chain;
    std::vector<int32_t> current = suffix;
    while (chain.size() < max_draft) {
        if (current.size() > order_) {
            current.erase(current.begin(), current.end() - (std::ptrdiff_t) order_);
        }
        const auto it = table_.find(current);
        if (it == table_.end() || it->second.empty()) {
            break;
        }
        int32_t best_token = it->second.begin()->first;
        uint32_t best_count = 0;
        for (const auto & kv : it->second) {
            if (kv.second > best_count) {
                best_count = kv.second;
                best_token = kv.first;
            }
        }
        chain.push_back(best_token);
        current.push_back(best_token);
    }
    return chain;
}

std::vector<candidate> adjacency_table::propose(
        const std::vector<int32_t> & context,
        size_t max_candidates,
        size_t max_draft) const {
    std::vector<candidate> out;
    if (context.size() < order_ || max_candidates == 0 || max_draft == 0) {
        return out;
    }
    const std::vector<int32_t> key(context.end() - (std::ptrdiff_t) order_, context.end());
    const auto it = table_.find(key);
    if (it == table_.end() || it->second.empty()) {
        return out;
    }
    uint64_t total = 0;
    for (const auto & kv : it->second) {
        total += kv.second;
    }
    if (total == 0) {
        return out;
    }

    std::vector<std::pair<int32_t, uint32_t>> ranked(it->second.begin(), it->second.end());
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });

    for (const auto & entry : ranked) {
        if (out.size() >= max_candidates) {
            break;
        }
        candidate cand;
        cand.expected_accept_rate = double(entry.second) / double(total);
        cand.tokens.push_back(entry.first);
        cand.token_probs.push_back(cand.expected_accept_rate);
        std::vector<int32_t> suffix = key;
        suffix.push_back(entry.first);
        const auto chain = follow(suffix, max_draft > 0 ? max_draft - 1 : 0);
        for (const int32_t token : chain) {
            cand.tokens.push_back(token);
            // Downstream steps are less certain: decay by the observed ratio.
            cand.token_probs.push_back(cand.token_probs.back() * 0.9);
        }
        out.push_back(std::move(cand));
    }
    return out;
}

std::vector<int32_t> adjacency_table::spine(const std::vector<int32_t> & context, size_t max_draft) const {
    if (context.size() < order_) {
        return {};
    }
    const std::vector<int32_t> key(context.end() - (std::ptrdiff_t) order_, context.end());
    return follow(key, max_draft);
}

} // namespace goose
