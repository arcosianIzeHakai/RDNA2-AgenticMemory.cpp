#pragma once

// Goose context-matched drafting (arXiv 2604.02047).
//
// This is the drafting primitive, so it lives in common/ where both the
// speculative pipeline and the server can use the same implementation.
//
// The table records, for every `order`-token context, the tokens that followed
// it in the text seen so far. The most frequent continuation forms the spine (a
// deep, high-confidence chain); the alternatives are the branches that an
// anisotropic tree planner widens only when their confidence is high.
//
// The accept estimate of a candidate is its measured frequency ratio from the
// same history, not a guess.

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace goose {

struct candidate {
    std::vector<int32_t> tokens;
    std::vector<double>  token_probs;
    double               expected_accept_rate = 0.0;
};

class adjacency_table {
public:
    explicit adjacency_table(size_t max_entries = 8192, size_t order = 4);

    // Records every context -> next-token transition of the sequence.
    void observe(const std::vector<int32_t> & tokens);

    void clear() noexcept;

    // Context-matched candidates for the suffix of `context`, most frequent
    // first. Each candidate is a proposed continuation chain carrying the
    // measured first-token frequency as its expected accept rate.
    std::vector<candidate> propose(
            const std::vector<int32_t> & context,
            size_t max_candidates = 4,
            size_t max_draft = 8) const;

    // The single most likely continuation chain (the spine) for `context`.
    std::vector<int32_t> spine(const std::vector<int32_t> & context, size_t max_draft = 8) const;

    size_t size() const noexcept { return table_.size(); }
    size_t order() const noexcept { return order_; }

private:
    std::vector<int32_t> follow(const std::vector<int32_t> & suffix, size_t max_draft) const;

    size_t max_entries_;
    size_t order_;
    // context key -> (next token -> count)
    std::map<std::vector<int32_t>, std::map<int32_t, uint32_t>> table_;
    std::vector<std::vector<int32_t>> insertion_order_;
};

} // namespace goose
