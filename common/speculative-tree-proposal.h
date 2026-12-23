#pragma once

#include "speculative-tree.h"

#include <algorithm>
#include <array>
#include <cstdint>

// Optional proposal work only: no sampler, provider state, cache or probabilities.
// The caller supplies the already evaluated, conversation-scoped live prompt.
struct common_draft_tree_suffix_limits {
    size_t history_tokens = 4096;
    size_t match_tokens = 32;
    size_t min_match = 4;
    size_t token_comparisons = 65536;
};

inline bool common_draft_tree_from_live_suffix(
        const std::vector<llama_token> & primary,
        const std::vector<llama_token> & prompt, llama_token pending,
        int32_t n_vocab, size_t max_nodes, size_t max_leaves,
        std::vector<common_draft_tree_node> & nodes, std::string & error,
        const common_draft_tree_suffix_limits & limits = {}) {
    nodes.clear();
    error.clear();
    // Hard ceilings also apply to caller-supplied limits. Never trim primary.
    max_nodes = std::min<size_t>(max_nodes, 256);
    max_leaves = std::min<size_t>(max_leaves, 32);
    if (primary.empty() || primary.size() > max_nodes || !max_leaves ||
            n_vocab <= 0 || pending < 0 || pending >= n_vocab ||
            !limits.min_match || limits.min_match > limits.match_tokens ||
            limits.match_tokens > 32 || limits.history_tokens > 4096 ||
            limits.token_comparisons > 65536) {
        error = "invalid live suffix proposal dimensions";
        return false;
    }
    for (auto token : primary) if (token < 0 || token >= n_vocab) {
        error = "invalid primary proposal token";
        return false;
    }
    nodes.reserve(max_nodes);
    for (size_t i = 0; i < primary.size(); ++i) nodes.push_back({primary[i], int(i) - 1});
    if (max_leaves == 1 || nodes.size() == max_nodes ||
            prompt.size() < limits.min_match || !limits.history_tokens || !limits.token_comparisons) return true;

    struct occurrence { size_t start, count, matched; };
    std::array<occurrence, 32> choices{};
    size_t choice_count = 0, comparisons = 0;
    const size_t begin = prompt.size() - std::min(prompt.size(), limits.history_tokens);
    const size_t query_limit = std::min(limits.match_tokens,
            prompt.size() < limits.match_tokens ? prompt.size() + 1 : limits.match_tokens);
    const auto query = [&](size_t back) { return back == 0 ? pending : prompt[prompt.size() - back]; };
    const auto better = [](const occurrence & a, const occurrence & b) {
        return a.matched != b.matched ? a.matched > b.matched : a.start > b.start;
    };
    // Each occurrence ends before its continuation, entirely inside prompt.
    // A bounded backward scan avoids allocating/copying/reindexing the corpus.
    for (size_t start = prompt.size(); start-- > begin && comparisons < limits.token_comparisons;) {
        size_t matched = 0;
        while (matched < query_limit && start - begin > matched &&
                comparisons < limits.token_comparisons) {
            ++comparisons;
            if (prompt[start - matched - 1] != query(matched)) break;
            ++matched;
        }
        if (matched < limits.min_match) continue;
        const size_t count = std::min(primary.size(), prompt.size() - start);
        bool valid = true, identical = true, exhausted = false;
        for (size_t i = 0; i < count; ++i) {
            if (comparisons == limits.token_comparisons) { exhausted = true; break; }
            ++comparisons;
            const auto token = prompt[start + i];
            if (token < 0 || token >= n_vocab) { valid = false; break; }
            if (token != primary[i]) identical = false;
        }
        if (exhausted) break;
        if (!valid || identical) continue;
        const occurrence candidate{start, count, matched};
        size_t duplicate = choice_count;
        for (size_t i = 0; i < choice_count; ++i) {
            const auto & previous = choices[i];
            if (previous.count != count) continue;
            bool equal = true;
            for (size_t j = 0; j < count; ++j) {
                if (comparisons == limits.token_comparisons) { exhausted = true; break; }
                ++comparisons;
                if (prompt[start + j] != prompt[previous.start + j]) { equal = false; break; }
            }
            if (exhausted) break;
            if (equal) {
                duplicate = i;
                break;
            }
        }
        if (exhausted) break;
        if (duplicate < choice_count) {
            if (better(candidate, choices[duplicate])) choices[duplicate] = candidate;
        } else if (choice_count < choices.size()) {
            choices[choice_count++] = candidate;
        } else if (better(candidate, choices[choice_count - 1])) {
            choices[choice_count - 1] = candidate;
        }
        std::sort(choices.begin(), choices.begin() + choice_count, better);
    }
    size_t leaves = 1;
    for (size_t i = 0; i < choice_count && nodes.size() < max_nodes; ++i) {
        const auto & choice = choices[i];
        int parent = -1;
        size_t depth = 0;
        for (; depth < choice.count; ++depth) {
            int child = -1;
            for (size_t n = 0; n < nodes.size(); ++n)
                if (nodes[n].parent == parent && nodes[n].token == prompt[choice.start + depth]) {
                    child = int(n); break;
                }
            if (child < 0) break;
            parent = child;
        }
        if (depth == choice.count) continue;
        const bool branching = parent < 0 || std::any_of(nodes.begin(), nodes.end(),
                [&](const common_draft_tree_node & n) { return n.parent == parent; });
        if (branching && leaves == max_leaves) continue;
        if (branching) ++leaves;
        for (; depth < choice.count && nodes.size() < max_nodes; ++depth) {
            nodes.push_back({prompt[choice.start + depth], parent});
            parent = int(nodes.size()) - 1;
        }
    }
    return true;
}
