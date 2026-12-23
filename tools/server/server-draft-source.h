#pragma once
// 1146 SuffixDecoding - the speculative-engine seam for the suffix-array
// drafter.
//
// The drafter itself (tools/server/server-suffix-drafter.{h,cpp}) is pure and
// knows nothing about slots or verification. This seam is what the engine
// consumes: a selectable draft source (default off), the turn boundaries that
// keep the index spanning prompts and outputs, the draft token list a verifier
// would check, and the acceptance feedback the verifier reports back.

#include "server-suffix-drafter.h"

#include <cstddef>
#include <string>
#include <vector>

namespace server_draft_source {

using tokens = std::vector<int32_t>;

enum class kind {
    none = 0,
    ngram,
    suffix,
};

// Parses a spec-type-style name. Unknown names are refused.
kind parse_kind(const std::string & name);
const char * kind_name(kind value);

// Selection for the server: an explicit flag wins, an empty one keeps the
// default (off), so nothing changes unless the operator asks for it.
kind select(const std::string & flag_value);

// How the suffix source participates in one request. With no primary spec-type
// it is the standalone drafter; with one (--spec-type ... or ngram) it chains
// and fills the remaining draft slots instead of replacing it.
enum class mode {
    off = 0,
    standalone,
    chained,
};
mode select_mode(kind selected, bool primary_configured);
const char * mode_name(mode value);

// The engine-facing wrapper around the suffix drafter.
class suffix_source {
public:
    explicit suffix_source(server_suffix_drafter::config cfg = {});

    // Turn boundaries: the index spans prompt and output, so prior turns stay
    // draftable and nothing is rebuilt per turn.
    void begin_turn(const tokens & prompt_delta);
    void end_turn(const tokens & output);

    // The draft token list for one verification step (empty when the context
    // is novel or the adaptive length is zero). Bounded by max_tokens and the
    // drafter's own adaptive limit.
    tokens propose(const tokens & context, size_t max_tokens) const;

    // The verifier's actual acceptance for the last proposal: accepted of the
    // drafted tokens. It scales the adaptive draft length.
    void record_acceptance(size_t accepted, size_t drafted);

    size_t adaptive_limit() const;
    size_t turn_count() const;
    const server_suffix_drafter::suffix_drafter & drafter() const { return drafter_; }

private:
    server_suffix_drafter::suffix_drafter drafter_;
};

// A chained draft as a tree: the primary proposal is the first chain from the
// root; the suffix proposal branches from the deepest node it shares with the
// primary. `suffix_nodes` are the nodes only the suffix branch contributed and
// `suffix_offset` is the depth at which that branch starts.
struct draft_tree {
    std::vector<int>    token;
    std::vector<int>    parent;       // index of the parent node, -1 = child of the root
    std::vector<size_t> suffix_nodes;
    size_t              suffix_offset = 0;
};

// Builds the tree with at most max_nodes nodes and max_leaves leaves (the
// primary chain is one leaf; the suffix branch is added only when a second leaf
// fits). An empty suffix keeps the flat primary chain.
bool build_chained_tree(const tokens & primary, const tokens & suffix, size_t max_nodes,
        size_t max_leaves, draft_tree & out, std::string * error = nullptr);

// Acceptance accounting for the chained suffix branch: the verifier accepts a
// prefix of the flat draft, so the suffix source is credited only for the part
// of that prefix past its offset.
size_t suffix_accepted(size_t accepted_total, size_t suffix_offset, size_t suffix_len);

// The same attribution for the merged tree: the verifier returns the accepted
// path, so the suffix branch is credited only for the leading tokens of that
// path that actually followed its branch (a path takes one branch past the
// divergence).
size_t tree_suffix_accepted(const tokens & accepted_path, size_t accepted,
        const tokens & suffix, size_t suffix_offset);

} // namespace server_draft_source
