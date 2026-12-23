#ifdef NDEBUG
#undef NDEBUG
#endif
#include "speculative-tree.h"
#include "speculative-tree-sampler.h"
#include "llama-ext.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <cstdlib>

#undef assert
#define assert(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #condition); \
    std::abort(); \
} } while (false)

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

static context_ptr context(llama_model * model, uint32_t sequences) {
    auto p = llama_context_default_params();
    p.n_ctx = 128; p.n_batch = 32; p.n_ubatch = 32; p.n_seq_max = sequences;
    p.n_threads = 2; p.n_threads_batch = 2; p.kv_unified = true;
    p.offload_kqv = false; p.op_offload = false;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    return context_ptr(llama_init_from_model(model, p), llama_free);
}

static void decode(llama_context * ctx, llama_token token, llama_pos pos) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);
    const int row = llama_batch_ext_add_token(batch.get(), 0, token);
    assert(row == 0 && llama_batch_ext_set_pos(batch.get(), row, &pos));
    assert(llama_batch_ext_set_output_logits(batch.get(), row, true));
    assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
}

static common_params_sampling settings(bool eog = false) {
    common_params_sampling p;
    p.seed = 1227; p.backend_sampling = false;
    p.temp = eog ? 0.0f : 0.8f;
    p.top_k = 32; p.top_p = 0.9f; p.min_p = 0.0f;
    p.penalty_last_n = 32; p.penalty_repeat = 1.15f;
    p.penalty_freq = 0.1f; p.penalty_present = 0.1f;
    p.logit_bias = {{0, eog ? 10000.0f : -INFINITY}};
    return p;
}

static common_sampler_ptr sampler(llama_model * model, common_params_sampling p) {
    return common_sampler_ptr(common_sampler_init(model, p));
}

struct fixture {
    context_ptr reference;
    context_ptr tree;
    common_sampler_ptr live;
    common_sampler_ptr expected;
    llama_tokens tokens;
    std::vector<common_draft_tree_node> nodes;
    fixture(llama_model * model) : reference(context(model, 1)), tree(context(model, 3)),
        live(sampler(model, settings())), expected(common_sampler_clone(live.get())) {
        assert(reference && tree && live && expected);
        for (int i = 0; i < 3; ++i) {
            decode(reference.get(), 10+i, i); decode(tree.get(), 10+i, i);
            common_sampler_accept(live.get(), 10+i, false);
            common_sampler_accept(expected.get(), 10+i, false);
        }
        for (int i = 0; i < 3; ++i) {
            decode(reference.get(), i ? tokens.back() : 13, 3+i);
            auto sampled = common_sampler_sample_and_accept_n(expected.get(), reference.get(),
                    std::vector<int>{0}, llama_tokens{});
            assert(sampled.size() == 1);
            tokens.push_back(sampled.front());
        }
        // First choose the sibling branch, then its second draft token.
        const llama_token alternative = tokens[0] == 1 ? 2 : 1;
        nodes = {{alternative, -1}, {tokens[0], -1}, {tokens[1], 1}};
    }
};

static void cleanup_ok(llama_context * ctx, llama_pos end) {
    auto memory = llama_get_memory(ctx);
    assert(llama_memory_seq_pos_max_any(memory, 0) == end);
    assert(llama_memory_seq_pos_max_any(memory, 1) < 0);
    assert(llama_memory_seq_pos_max_any(memory, 2) < 0);
}

static void selected_branch(llama_model * model) {
    fixture f(model);
    auto * original = f.live.get();
    common_draft_tree_result result; std::string error;
    assert(common_draft_tree_execute(f.tree.get(), true, true, f.live, 0, 13, 3,
            f.nodes, {1,2}, {}, result, error));
    assert(f.live.get() != original);
    assert(result.tokens == f.tokens && result.n_accepted == 2 && result.last_node == 2);
    assert(common_sampler_last(f.live.get()) == f.tokens.back());
    cleanup_ok(f.tree.get(), 5);
    // The selected sampler must have the same stochastic RNG/penalty state
    // as ordinary sequential sampling, including its next pending token.
    decode(f.reference.get(), f.tokens.back(), 6);
    decode(f.tree.get(), f.tokens.back(), 6);
    assert(common_sampler_sample(f.expected.get(), f.reference.get(), 0) ==
            common_sampler_sample(f.live.get(), f.tree.get(), 0));
}

static void cancelled_after_sampling(llama_model * model) {
    fixture f(model);
    auto * original = f.live.get();
    common_sampler_ptr untouched(common_sampler_clone(f.live.get()));
    common_draft_tree_result result; std::string error; size_t checks = 0;
    assert(!common_draft_tree_execute(f.tree.get(), true, true, f.live, 0, 13, 3,
            f.nodes, {1,2}, [&] {return ++checks == 4;}, result, error));
    assert(checks == 4 && f.live.get() == original && result.tokens.empty());
    assert(common_sampler_last(f.live.get()) == 12);
    cleanup_ok(f.tree.get(), 2);
    assert(common_sampler_sample(f.live.get(), f.tree.get(), 0) ==
            common_sampler_sample(untouched.get(), f.tree.get(), 0));
}

static void staged_callback(llama_model * model, bool throws) {
    fixture f(model);
    auto * original = f.live.get();
    size_t accepted = 0;
    common_draft_tree_result result; std::string error;
    const auto callback = [&](common_sampler * staged, const common_sampler_accept_info & info) {
        assert(staged != original && info.is_generated);
        assert(info.token == f.tokens.at(accepted));
        ++accepted;
        if (throws) throw std::runtime_error("staged callback test");
        return accepted < 2;
    };
    const bool ok = common_draft_tree_execute(f.tree.get(), true, true, f.live, 0, 13, 3,
            f.nodes, {1,2}, {}, result, error, callback);
    if (throws) {
        assert(!ok && accepted == 1 && f.live.get() == original);
        assert(result.tokens.empty() && common_sampler_last(f.live.get()) == 12);
        cleanup_ok(f.tree.get(), 2);
    } else {
        assert(ok && accepted == 2 && f.live.get() != original);
        assert(result.n_accepted == 1 && result.last_node == 1);
        assert((result.tokens == llama_tokens{f.tokens[0], f.tokens[1]}));
        assert(common_sampler_last(f.live.get()) == f.tokens[1]);
        cleanup_ok(f.tree.get(), 4); // second sampled token is still pending
    }
}

static void candidate_storage(llama_model * model) {
    auto ctx = context(model, 1);
    auto live = sampler(model, settings());
    decode(ctx.get(), 10, 0);
    (void) common_sampler_sample(live.get(), ctx.get(), 0);
    auto * source = common_sampler_get_candidates(live.get(), false);
    assert(source->size > 2);
    // Samplers can move the candidate view inside its backing allocation.
    ++source->data; --source->size;
    source->selected = -1;
    auto clone = common_sampler_ptr(common_sampler_clone(live.get()));
    auto * copied = common_sampler_get_candidates(clone.get(), false);
    assert(copied->data != source->data && copied->size == source->size);
    const auto first = copied->data[0];
    assert(first.id == source->data[0].id && first.logit == source->data[0].logit);
    source->data[0].logit = 12345.0f;
    assert(copied->data[0].logit == first.logit);
    live.reset();
    assert(copied->data[0].id == first.id && copied->data[0].logit == first.logit);
}

static void grammar_and_budget(llama_model * model) {
    auto p = settings();
    p.logit_bias.clear();
    p.grammar = common_grammar(COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, "root ::= <[10]> <[11]> <[14]> <[15]>");
    p.reasoning_budget_tokens = 2; p.reasoning_budget_start = {10};
    p.reasoning_budget_end = {llama_tokens{11}}; p.reasoning_budget_tracking = true;
    auto live = sampler(model, p);
    common_draft_tree_sampler_transaction abandoned(live.get());
    const auto before = common_sampler_accept_with_info(abandoned.get(), 10, true);
    assert(before.reasoning_state_after != before.reasoning_state_before);
    common_sampler_accept(abandoned.get(), 11, true);
    common_sampler_accept(abandoned.get(), 14, true);
    llama_tokens forced;
    assert(common_sampler_grammar_forced_prefix(live.get(), 1, forced).n_tokens == 1);
    assert(forced.front() == 10); // discarded clone did not advance live grammar
    common_draft_tree_sampler_transaction committed(live.get());
    const auto committed_start = common_sampler_accept_with_info(committed.get(), 10, true);
    assert(committed_start.reasoning_state_before == before.reasoning_state_before);
    assert(committed_start.reasoning_state_after == before.reasoning_state_after);
    common_sampler_accept(committed.get(), 11, true);
    common_sampler_accept(committed.get(), 14, true);
    assert(committed.commit(live) && !committed.commit(live));
    assert(common_sampler_grammar_forced_prefix(live.get(), 1, forced).n_tokens == 1);
    assert(forced.front() == 15);
}

static void eog_pending(llama_model * model) {
    auto ctx = context(model, 3);
    auto live = sampler(model, settings(true));
    for (int i = 0; i < 3; ++i) decode(ctx.get(), 10+i, i);
    common_draft_tree_result result; std::string error;
    assert(common_draft_tree_execute(ctx.get(), true, true, live, 0, 13, 3,
            {{0,-1}, {1,-1}}, {1,2}, {}, result, error));
    assert((result.tokens == llama_tokens{0}) && result.n_accepted == 0 && result.last_node == -1);
    assert(common_sampler_last(live.get()) == 0);
    cleanup_ok(ctx.get(), 3);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    llama_backend_init();
    auto params = llama_model_default_params(); params.n_gpu_layers = 0;
    llama_model_kv_override overrides[2]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "tokenizer.ggml.eos_token_id");
    overrides[0].val_i64 = 0; params.kv_overrides = overrides;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
    assert(model && common_draft_tree_model_supported(model.get()));
    const auto run = [&](const char * name, void (*test)(llama_model *)) {
        std::fprintf(stderr, "checking %s\n", name);
        test(model.get());
        std::fprintf(stderr, "passed %s\n", name);
    };
    run("selected stochastic branch", selected_branch);
    run("cancellation after sampling", cancelled_after_sampling);
    run("callback stops with pending token", [](llama_model * m) {staged_callback(m, false);});
    run("callback exception rollback", [](llama_model * m) {staged_callback(m, true);});
    run("independent offset candidate storage", candidate_storage);
    run("grammar and reasoning state", grammar_and_budget);
    run("EOG remains pending", eog_pending);
    std::puts("tree real sampler transaction PASS");
}
