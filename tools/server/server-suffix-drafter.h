#pragma once
// 1146 SuffixDecoding - a suffix-array (with LCP) index over a token stream and
// a speculative proposal function.
//
// The sequence is indexed as a suffix array: appending tokens is O(1) and marks
// the index dirty, the array is rebuilt lazily (prefix doubling, O(n log n))
// before a query, matching a context finds its longest suffix present in the
// index, and the continuations are the tokens that follow that suffix, ranked
// by occurrence count. Proposals are bounded by a maximum draft length and a
// minimum occurrence count; a context with no match proposes nothing. Nothing
// here touches a model, sampler or GPU: the caller still verifies every draft.
//
// Persistence: the index spans prompt and output boundaries and turns
// (begin_turn/end_turn only append), bounded by max_index_tokens.
// Acceptance-adaptive speculation: recorded draft outcomes scale the effective
// draft limit between min_adaptive_draft and max_draft.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <utility>
#include <vector>

namespace server_suffix_drafter {

using token = int32_t;
using tokens = std::vector<token>;

struct config {
    // Longest proposed continuation.
    size_t max_draft = 16;
    // A continuation token must follow the matched suffix at least this often.
    size_t min_occurrences = 2;
    // Shortest suffix match worth proposing from.
    size_t min_match = 2;
    // Longest context suffix compared against the index.
    size_t max_context = 4096;
    // Bound on the indexed history; older tokens are dropped on overflow.
    size_t max_index_tokens = 16384;
    // Acceptance-adaptive draft length and its rolling window of draft tokens.
    bool   adaptive = true;
    size_t acceptance_window = 64;
    // Floor of the adaptive draft length. A zero value is clamped to one:
    // a zero limit drafts nothing and so can never receive the accepted
    // feedback that would raise it again (a dead-stop). The rolling window
    // also resets at every turn boundary.
    size_t min_adaptive_draft = 1;
};

struct proposal {
    tokens continuation;   // empty when nothing is proposed
    size_t matched = 0;    // length of the matched suffix of the context
    size_t occurrences = 0; // occurrences of the matched suffix
    // True when no suffix matched at all (the context is novel); the caller
    // falls back to its other drafters.
    bool from_root = false;
    // The effective draft limit the proposal was bounded by.
    size_t draft_limit = 0;
};

struct acceptance_stats {
    size_t accepted = 0;        // total accepted draft tokens
    size_t rejected = 0;        // total rejected draft tokens
    size_t window_accepted = 0; // in the rolling window
    size_t window_rejected = 0;
    double window_ratio = 1.0;  // 1.0 with no feedback
    size_t matched_contexts = 0; // distinct match lengths tracked
    size_t adaptive_draft = 0;
};

class suffix_drafter {
public:
    explicit suffix_drafter(config cfg = {});

    const config & shape() const { return cfg_; }

    // Replace the indexed sequence (bounded to max_index_tokens from the end).
    void assign(const tokens & sequence);

    // Incremental update: appends are O(1) amortized (the index is rebuilt
    // lazily before the next query); a full rebuild happens only when
    // max_index_tokens is exceeded.
    void append(const tokens & new_tokens);

    // Turn boundaries. The index persists across turns: prior prompts and
    // prior model outputs stay indexed, and both calls only append (bounded),
    // so no rebuild is required per turn.
    void begin_turn(const tokens & prompt_delta = {});
    void end_turn(const tokens & output = {});
    size_t turn_count() const { return turns_; }
    bool in_turn() const { return in_turn_; }

    // Acceptance feedback for one verified draft: `accepted` of `drafted`
    // tokens were kept, keyed by the matched context length. It feeds the
    // rolling window that scales the draft limit. Refuses accepted > drafted.
    void record_acceptance(size_t matched, size_t accepted, size_t drafted);

    // min_adaptive_draft at zero recent acceptance, max_draft at full
    // acceptance; deterministic for a feedback sequence.
    size_t adaptive_draft_limit() const;
    acceptance_stats acceptance() const;

    // Longest suffix of `context` present in the index (at most max_context
    // tokens of it), then greedily the best-ranked continuation tokens, each
    // with at least min_occurrences occurrences, up to the adaptive limit.
    proposal propose(const tokens & context) const;

    size_t token_count() const { return text_.size(); }
    size_t index_size() const { return sa_.size(); }

    // True when the stored suffix array is a permutation of the sequence and
    // lexicographically ordered (a debugging/receipt invariant; rebuilds a
    // dirty index first).
    bool verify_index() const;

private:
    int compare_full(size_t a, size_t b) const;
    int compare_prefix(size_t suffix, const token * prefix, size_t length) const;
    void ensure_index() const;
    void rebuild() const;
    void rebuild_lcp() const;

    config cfg_;
    tokens text_;
    mutable std::vector<uint32_t> sa_;
    // lcp_[i] = LCP of suffixes sa_[i] and sa_[i + 1]; rebuilt lazily.
    mutable std::vector<uint32_t> lcp_;
    mutable bool sa_valid_ = false;
    mutable bool lcp_dirty_ = true;

    // Turn state (the text itself is the persistent index).
    size_t turns_ = 0;
    bool   in_turn_ = false;

    // Acceptance feedback: a rolling window of per-token outcomes and
    // per-matched-length accepted/rejected counters (bounded).
    std::deque<bool> window_;
    std::map<size_t, std::pair<size_t, size_t>> by_match_; // matched -> {accepted, rejected}
    size_t total_accepted_ = 0;
    size_t total_rejected_ = 0;
};

} // namespace server_suffix_drafter
