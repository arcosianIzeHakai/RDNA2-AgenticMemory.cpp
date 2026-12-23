#pragma once

#include "llama.h"
#include "sampling.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct common_sampler;
using common_draft_tree_accept_callback = std::function<bool(
        common_sampler * staged, const common_sampler_accept_info & info)>;

// Node indices refer to this vector. A parent of -1 denotes the pending
// committed token, whose output row predicts the first draft token.
struct common_draft_tree_node {
    llama_token token;
    int parent;
};

struct common_draft_tree_batch {
    // One scratch sequence per leaf, in leaf_nodes order.
    std::vector<int> leaf_nodes;
    // Output row for each node, and the pending token's output row.
    std::vector<int> rows;
    int root_row = -1;
};

struct common_draft_tree_result {
    std::vector<llama_token> tokens; // accepted draft prefix followed by target token
    int last_node = -1;
    size_t n_accepted = 0;
};

// Caller must supply the actual context creation kv_unified setting.
// Call before any cache copies or batch construction.
bool common_draft_tree_supported(const llama_context * ctx, bool kv_unified);
// Same architecture gate, callable before context/scratch allocation.
bool common_draft_tree_model_supported(const llama_model * model);

// Validate topology and enumerate leaves. Parents must precede children and
// siblings must have distinct tokens. An empty tree has no leaves.
bool common_draft_tree_leaves(
        const std::vector<common_draft_tree_node> & nodes,
        std::vector<int> & leaves, std::string & error);

// Build a batch containing the pending token and each distinct draft node
// once. Each entry belongs to all descendant leaf sequences. The caller
// owns batch, clears it before use, and must first copy the committed prefix
// into each distinct, empty scratch sequence in leaf order. Only full-attention
// unified KV contexts are supported. scratch IDs must be available in ctx.
// No decoding or cache mutation is performed here.
bool common_draft_tree_batch_add(
        llama_batch_ext * batch, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        common_draft_tree_batch & layout, std::string & error);

// After successful decode, sample the target exactly as for ordinary
// sample/accept verification. Only the chosen path advances the sampler.
// The caller commits the selected scratch sequence through pos+n_accepted+1
// (exclusive) and removes all scratch sequences. The final sampled token is
// pending, not in the cache. Validate layout before calling. No rejection or
// loose acceptance is performed. An optional callback receives this staged
// sampler after each accept; false leaves that token pending and stops before
// counting a matching child. It may change only staged sampler/caller state,
// never live slot counters or external services. Discard caller staging state
// if execute fails, and publish it only after successful owner execution.
bool common_draft_tree_verify(
        common_sampler * sampler, llama_context * ctx,
        const std::vector<common_draft_tree_node> & nodes,
        const common_draft_tree_batch & layout,
        common_draft_tree_result & result, std::string & error,
        const common_draft_tree_accept_callback & on_accept = {});

struct llama_token_data;

// Convert an existing provider's linear proposal into a tree. Optional
// alternatives are taken only at prefixes of that proposal; they are never
// accepted without target sampling. max_leaves includes the primary path.
bool common_draft_tree_from_proposal(
        const std::vector<llama_token> & draft,
        const std::vector<std::vector<llama_token_data>> & candidates,
        int32_t n_vocab, size_t max_leaves,
        std::vector<common_draft_tree_node> & nodes, std::string & error);

// Exclusive context operation. The committed sequence must end at pos-1 and
// scratch IDs must be unused and reserved by the caller. Caller must provide
// the actual kv_unified setting. On failure/cancellation the committed KV and
// live sampler remain unchanged; re-decode pending through the ordinary path
// before reading logits. The legacy form applies no callbacks or rejection
// sampling. Use only with ordinary target-sampling verification enabled.
// Caller owns slot bookkeeping, stop handling, and provider accept notification.
bool common_draft_tree_execute(
        llama_context * ctx, bool kv_unified, bool backend_sampling_disabled, common_sampler * sampler,
        llama_seq_id committed, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        const std::function<bool()> & cancelled,
        common_draft_tree_result & result, std::string & error);

// Production ownership form: commit the cloned sampler with a noexcept owner
// swap, after selected KV publication. Caller must exclusively own sampler and
// context; raw sampler aliases must not survive a successful call. The raw form
// above is legacy-compatible and uses common_sampler_copy at commit, which does
// not offer the ownership form's allocation-free sampler publication guarantee.
bool common_draft_tree_execute(
        llama_context * ctx, bool kv_unified, bool backend_sampling_disabled, common_sampler_ptr & sampler,
        llama_seq_id committed, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        const std::function<bool()> & cancelled,
        common_draft_tree_result & result, std::string & error,
        const common_draft_tree_accept_callback & on_accept = {});
struct common_draft_tree_reservation_plan {
    llama_context_params params{};
    uint32_t public_sequences = 0;
    uint32_t scratch_sequences = 0;
};

// Call before context creation. Only n_seq_max changes. Keep the original
// public sequence count for slot scheduling and all public capacity checks.
bool common_draft_tree_plan(const llama_context_params & original, uint32_t scratch_sequences,
        common_draft_tree_reservation_plan & plan, std::string & error);

// One pool per context. The pool reserves IDs only. The caller must serialize
// all access to the llama context and complete execution/cleanup before lease
// destruction. The context must outlive all leases.
class common_draft_tree_reservations {
    struct state;
    std::shared_ptr<state> state_;
public:
    class lease {
        friend class common_draft_tree_reservations;
        std::shared_ptr<state> state_;
        std::vector<llama_seq_id> ids_;
        void release();
    public:
        lease() = default;
        ~lease();
        lease(const lease &) = delete;
        lease & operator=(const lease &) = delete;
        const std::vector<llama_seq_id> & ids() const { return ids_; }
        explicit operator bool() const { return bool(state_); }
    };

    common_draft_tree_reservations(llama_context * ctx, const common_draft_tree_reservation_plan & plan);
    bool valid() const;
    bool try_acquire(size_t count, lease & out);
};
