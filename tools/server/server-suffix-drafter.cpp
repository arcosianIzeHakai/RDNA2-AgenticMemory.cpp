#include "server-suffix-drafter.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace server_suffix_drafter {

suffix_drafter::suffix_drafter(config cfg) : cfg_(cfg) {
    if (cfg_.min_occurrences == 0 || cfg_.max_context == 0 || cfg_.max_index_tokens == 0 ||
            cfg_.acceptance_window == 0 || cfg_.max_draft > 256) {
        throw std::invalid_argument("invalid suffix drafter configuration");
    }
}

void suffix_drafter::begin_turn(const tokens & prompt_delta) {
    ++turns_;
    in_turn_ = true;
    // Per-turn reset: a past turn's rejection streak cannot dead-stop this
    // one. Cumulative totals and the per-match table stay for the receipts.
    window_.clear();
    append(prompt_delta);
}

void suffix_drafter::end_turn(const tokens & output) {
    append(output);
    in_turn_ = false;
}

void suffix_drafter::record_acceptance(size_t matched, size_t accepted, size_t drafted) {
    if (accepted > drafted || drafted > 256) {
        throw std::invalid_argument("invalid acceptance feedback");
    }
    if (drafted == 0) return;
    for (size_t i = 0; i < accepted; ++i) window_.push_back(true);
    for (size_t i = accepted; i < drafted; ++i) window_.push_back(false);
    while (window_.size() > cfg_.acceptance_window) window_.pop_front();
    total_accepted_ += accepted;
    total_rejected_ += drafted - accepted;
    // Bounded per-match-length table: keep the first 64 distinct lengths.
    auto it = by_match_.find(matched);
    if (it == by_match_.end() && by_match_.size() >= 64) return;
    auto & entry = by_match_[matched];
    entry.first += accepted;
    entry.second += drafted - accepted;
}

size_t suffix_drafter::adaptive_draft_limit() const {
    if (!cfg_.adaptive || window_.empty()) return cfg_.max_draft;
    size_t accepted = 0;
    for (const bool outcome : window_) accepted += outcome ? 1 : 0;
    const double ratio = double(accepted) / double(window_.size());
    // A zero limit would draft nothing and therefore never receive the accepted
    // feedback that raises it again - a dead-stop. Keep one token in flight
    // whenever drafting is possible at all, so acceptance can recover.
    const size_t floor = cfg_.max_draft == 0 ? 0 : 1;
    const size_t low = std::clamp(cfg_.min_adaptive_draft, floor, cfg_.max_draft);
    const double span = double(cfg_.max_draft - low);
    const size_t limit = low + size_t(std::llround(span * ratio));
    return std::clamp(limit, low, cfg_.max_draft);
}

acceptance_stats suffix_drafter::acceptance() const {
    acceptance_stats out;
    out.accepted = total_accepted_;
    out.rejected = total_rejected_;
    for (const bool outcome : window_) {
        if (outcome) {
            ++out.window_accepted;
        } else {
            ++out.window_rejected;
        }
    }
    out.window_ratio = window_.empty()
            ? 1.0
            : double(out.window_accepted) / double(window_.size());
    out.matched_contexts = by_match_.size();
    out.adaptive_draft = adaptive_draft_limit();
    return out;
}

int suffix_drafter::compare_full(size_t a, size_t b) const {
    if (a == b) return 0;
    const size_t n = text_.size();
    size_t i = 0;
    while (a + i < n && b + i < n && text_[a + i] == text_[b + i]) ++i;
    const bool a_end = a + i >= n;
    const bool b_end = b + i >= n;
    if (a_end || b_end) return a_end ? (b_end ? 0 : -1) : 1;
    return text_[a + i] < text_[b + i] ? -1 : 1;
}

int suffix_drafter::compare_prefix(size_t suffix, const token * prefix, size_t length) const {
    const size_t n = text_.size();
    for (size_t i = 0; i < length; ++i) {
        if (suffix + i >= n) return -1; // the suffix ended first
        if (text_[suffix + i] != prefix[i]) return text_[suffix + i] < prefix[i] ? -1 : 1;
    }
    return 0;
}

void suffix_drafter::rebuild() const {
    const size_t n = text_.size();
    sa_.resize(n);
    for (size_t i = 0; i < n; ++i) sa_[i] = uint32_t(i);
    // Prefix doubling: O(n log n) comparisons over rank pairs.
    std::vector<int> rank(n), next(n);
    for (size_t i = 0; i < n; ++i) rank[i] = text_[i];
    auto key = [&](size_t i, size_t k, int & first, int & second) {
        first = rank[i];
        second = i + k < n ? rank[i + k] : -1; // the end marker sorts first
    };
    for (size_t k = 1; k < n; k <<= 1) {
        std::sort(sa_.begin(), sa_.end(), [&](uint32_t a, uint32_t b) {
            int a1, a2, b1, b2;
            key(a, k, a1, a2);
            key(b, k, b1, b2);
            if (a1 != b1) return a1 < b1;
            if (a2 != b2) return a2 < b2;
            return a < b;
        });
        next[sa_[0]] = 0;
        for (size_t i = 1; i < n; ++i) {
            int a1, a2, b1, b2;
            key(sa_[i - 1], k, a1, a2);
            key(sa_[i], k, b1, b2);
            next[sa_[i]] = next[sa_[i - 1]] + ((a1 != b1 || a2 != b2) ? 1 : 0);
        }
        rank = next;
        if (n > 0 && rank[sa_[n - 1]] == int(n - 1)) break;
    }
    sa_valid_ = true;
    lcp_dirty_ = true;
}

void suffix_drafter::ensure_index() const {
    if (!sa_valid_) rebuild();
}

void suffix_drafter::assign(const tokens & sequence) {
    if (sequence.size() > cfg_.max_index_tokens) {
        text_.assign(sequence.end() - std::ptrdiff_t(cfg_.max_index_tokens), sequence.end());
    } else {
        text_ = sequence;
    }
    rebuild();
}

void suffix_drafter::append(const tokens & new_tokens) {
    if (new_tokens.empty()) return;
    if (text_.size() + new_tokens.size() > cfg_.max_index_tokens) {
        tokens combined = text_;
        combined.insert(combined.end(), new_tokens.begin(), new_tokens.end());
        assign(combined);
        return;
    }
    text_.insert(text_.end(), new_tokens.begin(), new_tokens.end());
    sa_valid_ = false;
    lcp_dirty_ = true;
}

void suffix_drafter::rebuild_lcp() const {
    if (!lcp_dirty_) return;
    const size_t n = text_.size();
    lcp_.assign(n > 0 ? n - 1 : 0, 0);
    std::vector<uint32_t> rank(n);
    for (size_t i = 0; i < n; ++i) rank[sa_[i]] = uint32_t(i);
    size_t h = 0;
    for (size_t i = 0; i < n; ++i) {
        if (rank[i] == 0) {
            h = 0;
            continue;
        }
        const size_t j = sa_[rank[i] - 1];
        while (i + h < n && j + h < n && h < cfg_.max_context && text_[i + h] == text_[j + h]) ++h;
        lcp_[rank[i] - 1] = uint32_t(h);
        if (h) --h;
    }
    lcp_dirty_ = false;
}

proposal suffix_drafter::propose(const tokens & context) const {
    ensure_index();
    rebuild_lcp();
    proposal out;
    const size_t draft_limit = adaptive_draft_limit();
    out.draft_limit = draft_limit;
    if (text_.empty() || context.empty() || draft_limit == 0) return out;
    const size_t qlen = std::min(context.size(), cfg_.max_context);
    const token * q = context.data() + (context.size() - qlen);

    // LCP-accelerated binary search: the best LCP on the search path is the
    // longest prefix of q that occurs in the text.
    size_t lo = 0;
    size_t hi = sa_.size();
    size_t lo_lcp = 0;
    size_t hi_lcp = 0;
    size_t best = 0;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const size_t suffix = sa_[mid];
        const size_t n = text_.size();
        size_t l = std::min({lo_lcp, hi_lcp, qlen});
        while (l < qlen && suffix + l < n && text_[suffix + l] == q[l]) ++l;
        best = std::max(best, l);
        bool less = false;
        if (l < qlen) {
            less = suffix + l >= n || text_[suffix + l] < q[l];
        }
        if (less) {
            lo = mid + 1;
            lo_lcp = l;
        } else {
            hi = mid;
            hi_lcp = l;
        }
    }
    if (best == 0 || best < cfg_.min_match) {
        out.from_root = best == 0;
        out.matched = best;
        return out;
    }

    // [first, last) are the suffixes that start with q[0..best).
    auto bound = [&](bool upper) {
        size_t low = 0;
        size_t high = sa_.size();
        while (low < high) {
            const size_t mid = low + (high - low) / 2;
            const int c = compare_prefix(sa_[mid], q, best);
            if (c < 0 || (upper && c == 0)) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    };
    size_t first = bound(false);
    size_t last = bound(true);
    if (first >= last) {
        out.from_root = true;
        return out;
    }
    out.matched = best;
    out.occurrences = last - first;

    // Greedy extension: at each depth the best-ranked next token that keeps
    // at least min_occurrences occurrences.
    size_t depth = best;
    while (out.continuation.size() < draft_limit) {
        std::map<token, size_t> counts;
        for (size_t i = first; i < last; ++i) {
            const size_t position = size_t(sa_[i]) + depth;
            if (position < text_.size()) ++counts[text_[position]];
        }
        token chosen = 0;
        size_t chosen_count = 0;
        bool have = false;
        for (const auto & entry : counts) {
            if (entry.second < cfg_.min_occurrences) continue;
            if (!have || entry.second > chosen_count ||
                    (entry.second == chosen_count && entry.first < chosen)) {
                chosen = entry.first;
                chosen_count = entry.second;
                have = true;
            }
        }
        if (!have) break;
        // The narrowed interval: suffixes whose next token is `chosen`.
        size_t sub_first = 0;
        size_t sub_last = 0;
        bool sub = false;
        for (size_t i = first; i < last; ++i) {
            const size_t position = size_t(sa_[i]) + depth;
            if (position < text_.size() && text_[position] == chosen) {
                if (!sub) {
                    sub_first = i;
                    sub = true;
                }
                sub_last = i + 1;
            }
        }
        if (!sub) break;
        out.continuation.push_back(chosen);
        first = sub_first;
        last = sub_last;
        ++depth;
    }
    return out;
}

bool suffix_drafter::verify_index() const {
    ensure_index();
    if (sa_.size() != text_.size()) return false;
    std::vector<bool> seen(text_.size(), false);
    for (size_t i = 0; i < sa_.size(); ++i) {
        if (sa_[i] >= text_.size() || seen[sa_[i]]) return false;
        seen[sa_[i]] = true;
        if (i > 0 && compare_full(sa_[i - 1], sa_[i]) >= 0) return false;
    }
    return true;
}

} // namespace server_suffix_drafter
