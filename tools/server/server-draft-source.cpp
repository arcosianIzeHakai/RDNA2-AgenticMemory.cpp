#include "server-draft-source.h"

#include <algorithm>
#include <stdexcept>

namespace server_draft_source {

kind parse_kind(const std::string & name) {
    if (name.empty() || name == "none") return kind::none;
    if (name == "ngram") return kind::ngram;
    if (name == "suffix") return kind::suffix;
    throw std::invalid_argument("unknown draft source: " + name);
}

const char * kind_name(kind value) {
    switch (value) {
        case kind::none:   return "none";
        case kind::ngram:  return "ngram";
        case kind::suffix: return "suffix";
    }
    return "none";
}

kind select(const std::string & flag_value) {
    if (flag_value.empty()) return kind::none;
    return parse_kind(flag_value);
}

mode select_mode(kind selected, bool primary_configured) {
    if (selected != kind::suffix) return mode::off;
    return primary_configured ? mode::chained : mode::standalone;
}

const char * mode_name(mode value) {
    switch (value) {
        case mode::off:        return "off";
        case mode::standalone: return "standalone";
        case mode::chained:    return "chained";
    }
    return "off";
}

suffix_source::suffix_source(server_suffix_drafter::config cfg)
    : drafter_(cfg) {}

void suffix_source::begin_turn(const tokens & prompt_delta) {
    drafter_.begin_turn(prompt_delta);
}

void suffix_source::end_turn(const tokens & output) {
    drafter_.end_turn(output);
}

tokens suffix_source::propose(const tokens & context, size_t max_tokens) const {
    if (max_tokens == 0) return {};
    const auto p = drafter_.propose(context);
    tokens out(p.continuation.begin(),
            p.continuation.begin() + std::ptrdiff_t(std::min(max_tokens, p.continuation.size())));
    return out;
}

void suffix_source::record_acceptance(size_t accepted, size_t drafted) {
    // Keyed by the proposed match length is the drafter's job; the seam only
    // knows the verified outcome of the last draft.
    drafter_.record_acceptance(drafted, accepted, drafted);
}

size_t suffix_source::adaptive_limit() const {
    return drafter_.adaptive_draft_limit();
}

size_t suffix_source::turn_count() const {
    return drafter_.turn_count();
}

bool build_chained_tree(const tokens & primary, const tokens & suffix, size_t max_nodes,
        size_t max_leaves, draft_tree & out, std::string * error) {
    out = {};
    if (error) error->clear();
    if (primary.empty() || max_nodes == 0) {
        if (error) *error = "a chained tree needs a primary proposal and node space";
        return false;
    }
    if (primary.size() > max_nodes) {
        if (error) *error = "the primary proposal exceeds the node bound";
        return false;
    }
    for (const int token : primary) out.token.push_back(token), out.parent.push_back(int(out.token.size()) - 2);
    if (suffix.empty() || max_leaves < 2 || out.token.size() >= max_nodes) return true;
    // Share the deepest common prefix, then branch.
    size_t shared = 0;
    while (shared < primary.size() && shared < suffix.size() && primary[shared] == suffix[shared]) ++shared;
    out.suffix_offset = shared;
    int parent = shared == 0 ? -1 : int(shared) - 1;
    for (size_t i = shared; i < suffix.size() && out.token.size() < max_nodes; ++i) {
        out.suffix_nodes.push_back(out.token.size());
        out.token.push_back(suffix[i]);
        out.parent.push_back(parent);
        parent = int(out.token.size()) - 1;
    }
    return true;
}

size_t suffix_accepted(size_t accepted_total, size_t suffix_offset, size_t suffix_len) {
    if (suffix_len == 0 || accepted_total <= suffix_offset) return 0;
    return std::min(suffix_len, accepted_total - suffix_offset);
}

size_t tree_suffix_accepted(const tokens & accepted_path, size_t accepted,
        const tokens & suffix, size_t suffix_offset) {
    if (suffix.empty() || accepted <= suffix_offset) return 0;
    size_t kept = 0;
    while (kept < suffix.size() && suffix_offset + kept < accepted &&
            accepted_path[suffix_offset + kept] == suffix[kept]) {
        ++kept;
    }
    return kept;
}

} // namespace server_draft_source
