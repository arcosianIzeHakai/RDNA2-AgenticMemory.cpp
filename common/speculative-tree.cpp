#include "speculative-tree.h"
#include "../src/llama-ext.h"
#include "../src/llama-cparams.h"
#include "sampling.h"
#include "speculative-tree-sampler.h"
#include <cstring>
#include <cmath>
#include <memory>
#include <mutex>
#include <limits>
#include <set>
#include <utility>

bool common_draft_tree_supported(const llama_context * ctx, bool kv_unified) {
    if (!ctx || !kv_unified || !llama_get_memory(ctx)) return false;
    return common_draft_tree_model_supported(llama_get_model(ctx)) && llama_n_seq_max(ctx) > 1;
}

bool common_draft_tree_model_supported(const llama_model * model) {
    // Restrict to architectures whose attention supports multi-sequence tokens.
    // Other architectures can have additional per-sequence state (e.g. PLE).
    char arch[64] = {};
    if (!model || llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) < 0 ||
            (std::strcmp(arch, "llama") != 0 && std::strcmp(arch, "qwen2") != 0)) return false;
    return !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model);
}

bool common_draft_tree_leaves(const std::vector<common_draft_tree_node> & nodes,
        std::vector<int> & leaves, std::string & error) {
    leaves.clear();
    error.clear();
    if (nodes.size() > 256) { error = "draft tree exceeds node limit"; return false; }
    std::vector<bool> has_child(nodes.size(), false);
    std::set<std::pair<int, llama_token>> edges;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto & n = nodes[i];
        if (n.parent < -1 || n.parent >= int(i) || n.token == LLAMA_TOKEN_NULL ||
                !edges.emplace(n.parent, n.token).second) {
            error = "invalid node, parent order or duplicate sibling"; return false;
        }
        if (n.parent >= 0) has_child[n.parent] = true;
    }
    for (size_t i = 0; i < nodes.size(); ++i) if (!has_child[i]) leaves.push_back(int(i));
    return true;
}

bool common_draft_tree_batch_add(llama_batch_ext * batch, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        common_draft_tree_batch & layout, std::string & error) {
    layout = {};
    std::vector<int> leaves;
    if (!common_draft_tree_leaves(nodes, leaves, error)) return false;
    if (!batch || pending == LLAMA_TOKEN_NULL || pos < 0 || leaves.empty() ||
            scratch.size() != leaves.size()) {
        error = "invalid batch, pending token, position or scratch count"; return false;
    }
    std::set<llama_seq_id> ids(scratch.begin(), scratch.end());
    if (ids.size() != scratch.size() || *ids.begin() < 0) {
        error = "scratch sequences must be distinct and nonnegative"; return false;
    }
    std::vector<int> depth(nodes.size());
    std::vector<std::vector<llama_seq_id>> members(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        depth[i] = nodes[i].parent < 0 ? 1 : depth[nodes[i].parent] + 1;
        if (int64_t(pos) + depth[i] > std::numeric_limits<llama_pos>::max()) {
            error = "draft position overflow"; return false;
        }
    }
    for (size_t l = 0; l < leaves.size(); ++l)
        for (int n = leaves[l]; n >= 0; n = nodes[n].parent) members[n].push_back(scratch[l]);
    auto add = [&](llama_token token, llama_pos at, const std::vector<llama_seq_id> & seqs) {
        int row = llama_batch_ext_add_token(batch, seqs[0], token);
        if (row < 0) return -1;
        for (size_t j = 1; j < seqs.size(); ++j)
            if (!llama_batch_ext_add_seq(batch, row, seqs[j])) return -1;
        if (!llama_batch_ext_set_pos(batch, row, &at) ||
                !llama_batch_ext_set_output_logits(batch, row, true)) return -1;
        return row;
    };
    int root = add(pending, pos, scratch);
    std::vector<int> rows;
    if (root >= 0) {
        for (size_t i = 0; i < nodes.size(); ++i) {
            int row = add(nodes[i].token, pos + depth[i], members[i]);
            if (row < 0) break;
            rows.push_back(row);
        }
    }
    if (root < 0 || rows.size() != nodes.size()) {
        error = "batch capacity or sequence membership rejected"; return false;
    }
    layout.leaf_nodes = std::move(leaves);
    layout.rows = std::move(rows);
    layout.root_row = root;
    return true;
}

bool common_draft_tree_verify(common_sampler * sampler, llama_context * ctx,
        const std::vector<common_draft_tree_node> & nodes,
        const common_draft_tree_batch & layout,
        common_draft_tree_result & result, std::string & error,
        const common_draft_tree_accept_callback & on_accept) {
    result = {};
    std::vector<int> leaves;
    if (!common_draft_tree_leaves(nodes, leaves, error)) return false;
    if (!sampler || !ctx || layout.root_row < 0 || layout.rows.size() != nodes.size() ||
            layout.leaf_nodes != leaves) {
        error = "invalid verifier layout"; return false;
    }
    const auto * model = llama_get_model(ctx);
    if (!model || llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
        error = "recurrent and hybrid models are unsupported"; return false;
    }
    std::set<int> rows{layout.root_row};
    for (int row : layout.rows) {
        if (row < 0 || !rows.insert(row).second) { error = "invalid output row"; return false; }
    }
    // Caller guarantees these rows belong to the immediately preceding decode.
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    int parent = -1;
    int row = layout.root_row;
    while (true) {
        llama_token token = common_sampler_sample(sampler, ctx, row);
        bool keep_going = true;
        if (on_accept) {
            keep_going = on_accept(sampler, common_sampler_accept_with_info(sampler, token, true));
        } else {
            common_sampler_accept(sampler, token, true);
        }
        result.tokens.push_back(token);
        if (!keep_going) break;
        if (llama_vocab_is_eog(vocab, token)) break;
        int child = -1;
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].parent == parent && nodes[i].token == token) { child = int(i); break; }
        if (child < 0) break;
        result.last_node = child;
        ++result.n_accepted;
        parent = child;
        row = layout.rows[child];
    }
    return true;
}

bool common_draft_tree_from_proposal(
        const std::vector<llama_token> & draft,
        const std::vector<std::vector<llama_token_data>> & candidates,
        int32_t n_vocab, size_t max_leaves,
        std::vector<common_draft_tree_node> & nodes, std::string & error) {
    nodes.clear();
    error.clear();
    if (draft.empty() || draft.size() > 256 || n_vocab <= 0 || max_leaves == 0 ||
            (!candidates.empty() && candidates.size() != draft.size())) {
        error = "invalid proposal dimensions";
        return false;
    }
    for (auto token : draft) {
        if (token < 0 || token >= n_vocab) {
            error = "invalid proposal token";
            return false;
        }
    }
    // Keep the full primary path first, so truncation never removes it.
    for (size_t i = 0; i < draft.size(); ++i) nodes.push_back({draft[i], int(i) - 1});
    size_t leaves = 1;
    for (size_t i = 0; i < candidates.size() && leaves < max_leaves && nodes.size() < 256; ++i) {
        llama_token best = LLAMA_TOKEN_NULL;
        float probability = 0;
        for (const auto & candidate : candidates[i]) {
            if (candidate.id >= 0 && candidate.id < n_vocab && candidate.id != draft[i] &&
                    std::isfinite(candidate.p) && candidate.p > probability) {
                best = candidate.id;
                probability = candidate.p;
            }
        }
        if (best != LLAMA_TOKEN_NULL) {
            nodes.push_back({best, int(i) - 1});
            ++leaves;
        }
    }
    return true;
}

static bool common_draft_tree_execute_impl(
        llama_context * ctx, bool kv_unified, bool backend_sampling_disabled, common_sampler * sampler,
        common_sampler_ptr * owner,
        llama_seq_id committed, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        const std::function<bool()> & cancelled,
        common_draft_tree_result & result, std::string & error,
        const common_draft_tree_accept_callback & on_accept) {
    result = {};
    error.clear();
    std::vector<int> leaves;
    if (!backend_sampling_disabled || !common_draft_tree_supported(ctx, kv_unified) || !sampler || !common_draft_tree_leaves(nodes, leaves, error)) {
        if (error.empty()) error = "unsupported context or sampler";
        return false;
    }
    if (nodes.empty() || leaves.size() != scratch.size() || pos < 0 || pending < 0 ||
            nodes.size() + 1 > llama_n_batch(ctx) || nodes.size() + 1 > llama_n_ubatch(ctx) ||
            committed < 0 || uint32_t(committed) >= llama_n_seq_max(ctx)) {
        error = "invalid tree capacity or committed sequence";
        return false;
    }
    auto mem = llama_get_memory(ctx);
    if (llama_memory_seq_pos_max_any(mem, committed) != pos - 1) {
        error = "committed sequence does not end immediately before pending token";
        return false;
    }
    std::set<llama_seq_id> unique;
    for (auto id : scratch) {
        if (id < 0 || uint32_t(id) >= llama_n_seq_max(ctx) || id == committed ||
                !unique.insert(id).second || llama_memory_seq_pos_max_any(mem, id) >= 0) {
            error = "scratch sequence is invalid or occupied";
            return false;
        }
    }
    const auto stopped = [&] { return cancelled && cancelled(); };
    if (stopped()) { error = "cancelled"; return false; }

    // From this point on, every scratch ID is known to be empty and owned.
    struct scratch_guard {
        llama_memory_t mem;
        const std::vector<llama_seq_id> & ids;
        ~scratch_guard() { for (auto id : ids) llama_memory_seq_rm(mem, id, -1, -1); }
    } cleanup{mem, scratch};
    for (auto id : scratch) {
        llama_memory_seq_cp(mem, committed, id, 0, pos);
        if (llama_memory_seq_pos_max_any(mem, id) != pos - 1) {
            error = "failed to copy committed prefix";
            return false;
        }
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch) { error = "batch allocation failed"; return false; }
    common_draft_tree_batch layout;
    if (!common_draft_tree_batch_add(batch.get(), pending, pos, nodes, scratch, layout, error)) return false;
    if (stopped()) { error = "cancelled"; return false; }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        error = "tree decode failed";
        return false;
    }
    if (stopped()) { error = "cancelled"; return false; }
    common_draft_tree_sampler_transaction staged(sampler);
    common_draft_tree_result tentative;
    if (!staged || !common_draft_tree_verify(staged.get(), ctx, nodes, layout, tentative, error, on_accept)) {
        if (error.empty()) error = "sampler clone failed";
        return false;
    }
    if (stopped()) { error = "cancelled"; return false; }
    // Any leaf below last_node contains the accepted prefix. If no draft
    // token matched, every leaf contains the pending token.
    size_t leaf_index = 0;
    if (tentative.last_node >= 0) {
        for (; leaf_index < leaves.size(); ++leaf_index) {
            int n = leaves[leaf_index];
            while (n >= 0 && n != tentative.last_node) n = nodes[n].parent;
            if (n == tentative.last_node) break;
        }
        if (leaf_index == leaves.size()) { error = "selected path has no leaf"; return false; }
    }
    const int64_t end = int64_t(pos) + 1 + tentative.n_accepted;
    if (end > std::numeric_limits<llama_pos>::max()) { error = "commit position overflow"; return false; }
    if (owner && !staged.can_commit(*owner)) { error = "sampler owner changed"; return false; }
    struct publication_guard {
        llama_memory_t mem;
        llama_seq_id sequence;
        llama_pos start;
        bool complete = false;
        ~publication_guard() { if (!complete) llama_memory_seq_rm(mem, sequence, start, -1); }
    } publication{mem, committed, pos};
    llama_memory_seq_cp(mem, scratch[leaf_index], committed, pos, llama_pos(end));
    if (llama_memory_seq_pos_max_any(mem, committed) != end - 1) {
        error = "selected cache range was not committed";
        return false;
    }
    if (owner) {
        // Exclusive ownership was checked before the cache commit. No user
        // callback or fallible allocation occurs between that check and swap.
        (void) staged.commit(*owner);
    } else {
        common_sampler_copy(staged.get(), sampler);
    }
    result = std::move(tentative);
    publication.complete = true;
    return true;
}

bool common_draft_tree_execute(
        llama_context * ctx, bool kv_unified, bool backend_sampling_disabled, common_sampler * sampler,
        llama_seq_id committed, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        const std::function<bool()> & cancelled,
        common_draft_tree_result & result, std::string & error) {
    return common_draft_tree_execute_impl(ctx, kv_unified, backend_sampling_disabled, sampler, nullptr,
            committed, pending, pos, nodes, scratch, cancelled, result, error, {});
}

bool common_draft_tree_execute(
        llama_context * ctx, bool kv_unified, bool backend_sampling_disabled, common_sampler_ptr & sampler,
        llama_seq_id committed, llama_token pending, llama_pos pos,
        const std::vector<common_draft_tree_node> & nodes,
        const std::vector<llama_seq_id> & scratch,
        const std::function<bool()> & cancelled,
        common_draft_tree_result & result, std::string & error,
        const common_draft_tree_accept_callback & on_accept) {
    try {
        return common_draft_tree_execute_impl(ctx, kv_unified, backend_sampling_disabled, sampler.get(), &sampler,
                committed, pending, pos, nodes, scratch, cancelled, result, error, on_accept);
    } catch (const std::exception & failure) {
        result = {};
        error = failure.what();
        return false;
    } catch (...) {
        result = {};
        error = "tree verification failed";
        return false;
    }
}
bool common_draft_tree_plan(const llama_context_params & original, uint32_t scratch_sequences,
        common_draft_tree_reservation_plan & plan, std::string & error) {
    plan = {};
    error.clear();
    const uint32_t public_sequences = std::max(1u, original.n_seq_max);
    if (!original.kv_unified || original.ctx_other || original.n_samplers || !scratch_sequences ||
            public_sequences > LLAMA_MAX_SEQ || scratch_sequences > LLAMA_MAX_SEQ - public_sequences) {
        error = "tree reservation requires unified independent KV, no backend samplers, and available sequence IDs";
        return false;
    }
    plan.params = original;
    plan.params.n_seq_max = public_sequences + scratch_sequences;
    plan.public_sequences = public_sequences;
    plan.scratch_sequences = scratch_sequences;
    return true;
}

struct common_draft_tree_reservations::state {
    std::mutex mutex;
    uint32_t first = 0;
    std::vector<bool> busy;
};

common_draft_tree_reservations::common_draft_tree_reservations(
        llama_context * ctx, const common_draft_tree_reservation_plan & plan) {
    if (!ctx || !plan.public_sequences || !plan.scratch_sequences ||
            uint64_t(plan.public_sequences) + plan.scratch_sequences > LLAMA_MAX_SEQ ||
            llama_n_seq_max(ctx) != plan.public_sequences + plan.scratch_sequences ||
            llama_n_ctx_seq(ctx) != llama_n_ctx(ctx) ||
            !common_draft_tree_supported(ctx, plan.params.kv_unified)) return;
    state_ = std::make_shared<state>();
    state_->first = plan.public_sequences;
    state_->busy.resize(plan.scratch_sequences, false);
}

bool common_draft_tree_reservations::valid() const { return bool(state_); }

void common_draft_tree_reservations::lease::release() {
    if (!state_) return;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        for (auto id : ids_) state_->busy[size_t(id) - state_->first] = false;
    }
    ids_.clear();
    state_.reset();
}

common_draft_tree_reservations::lease::~lease() { release(); }

bool common_draft_tree_reservations::try_acquire(size_t count, lease & out) {
    if (!state_ || out || !count || count > state_->busy.size()) return false;
    std::lock_guard<std::mutex> lock(state_->mutex);
    std::vector<llama_seq_id> ids;
    ids.reserve(count);
    for (size_t i = 0; i < state_->busy.size() && ids.size() < count; ++i) {
        if (!state_->busy[i]) ids.push_back(llama_seq_id(state_->first + i));
    }
    if (ids.size() != count) return false;
    for (auto id : ids) state_->busy[size_t(id) - state_->first] = true;
    out.ids_ = std::move(ids);
    out.state_ = state_;
    return true;
}
