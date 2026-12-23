#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct tok { llama_token id; };
static std::string marker(const tok & t) { return "<[" + std::to_string(t.id) + "]>"; }
static std::vector<tok> find_tokens(const llama_vocab * vocab, size_t count) {
    std::vector<tok> result;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab) && result.size() < count; ++id) {
        if (llama_vocab_is_eog(vocab, id)) continue;
        char piece[64];
        if (llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true) <= 0) continue;
        result.push_back({id});
    }
    assert(result.size() == count);
    return result;
}
static common_params_sampling params(std::string g, common_grammar_type type = COMMON_GRAMMAR_TYPE_USER) {
    common_params_sampling p;
    p.grammar = common_grammar(type, std::move(g));
    p.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    return p;
}
static common_sampler_ptr init(const llama_model * model, common_params_sampling p) {
    return common_sampler_ptr(common_sampler_init(model, p));
}
static void test_no_grammar(const llama_model * model) {
    common_params_sampling p;
    auto s = init(model, std::move(p));
    llama_tokens out{7};
    const auto r = common_sampler_grammar_forced_prefix(s.get(), 4, out);
    assert(out.empty() && r.n_tokens == 0 && r.stop == COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR);
    out = {9};
    const auto zero = common_sampler_grammar_forced_prefix(s.get(), 0, out);
    assert(out.empty() && zero.stop == COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR);
    const auto null_sampler = common_sampler_grammar_forced_prefix(nullptr, 4, out);
    assert(out.empty() && null_sampler.stop == COMMON_SAMPLER_FORCED_PREFIX_NO_GRAMMAR);
}

static void test_forced_limit(const llama_model * model, const std::vector<tok> & t) {
    auto s = init(model, params("root ::= " + marker(t[0]) + marker(t[1]) + marker(t[2])));
    auto copy = common_sampler_ptr(common_sampler_clone(s.get()));
    llama_tokens a, b;
    const auto ra = common_sampler_grammar_forced_prefix(s.get(), 2, a);
    const auto rb = common_sampler_grammar_forced_prefix(copy.get(), 2, b);
    assert(ra.stop == COMMON_SAMPLER_FORCED_PREFIX_LIMIT && ra.n_tokens == 2);
    assert(ra.stop == rb.stop && a == b && (a == llama_tokens{t[0].id, t[1].id}));

    // Applying identical synthetic logits to the active and cloned chains
    // yields the same token, proving the probe did not advance the sampler RNG.
    std::vector<llama_token_data> ca = {{t[0].id, 0.0f, 0.0f}, {t[1].id, 0.5f, 0.0f}, {t[2].id, -0.5f, 0.0f}};
    std::vector<llama_token_data> cb = ca;
    llama_token_data_array pa = {ca.data(), ca.size(), -1, false};
    llama_token_data_array pb = {cb.data(), cb.size(), -1, false};
    llama_sampler_apply(common_sampler_get(s.get()), &pa);
    llama_sampler_apply(common_sampler_get(copy.get()), &pb);
    assert(pa.selected >= 0 && pb.selected >= 0);
    assert(pa.data[pa.selected].id == pb.data[pb.selected].id);

    llama_tokens zero_out{9};
    const auto zero = common_sampler_grammar_forced_prefix(s.get(), 0, zero_out);
    assert(zero_out.empty() && zero.stop == COMMON_SAMPLER_FORCED_PREFIX_LIMIT);
    zero_out = {9};
    const auto huge = common_sampler_grammar_forced_prefix(s.get(), SIZE_MAX, zero_out);
    assert(zero_out.empty() && huge.stop == COMMON_SAMPLER_FORCED_PREFIX_INVALID_LIMIT);
    common_sampler_accept(s.get(), t[0].id, true);
    common_sampler_accept(copy.get(), t[0].id, true);
    a.clear(); b.clear();
    const auto r2a = common_sampler_grammar_forced_prefix(s.get(), 2, a);
    const auto r2b = common_sampler_grammar_forced_prefix(copy.get(), 2, b);
    assert(r2a.stop == r2b.stop && r2a.n_tokens == r2b.n_tokens && a == b);
    assert(!a.empty() && a.front() == t[1].id);
}

static void test_ambiguous(const llama_model * model, const std::vector<tok> & t) {
    auto s = init(model, params("root ::= " + marker(t[0]) + " | " + marker(t[1])));
    llama_tokens out;
    const auto r = common_sampler_grammar_forced_prefix(s.get(), 4, out);
    assert(out.empty() && r.n_tokens == 0 && r.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON);
}

static void test_lazy(const llama_model * model, const std::vector<tok> & t) {
    auto p = params("root ::= " + marker(t[0]) + marker(t[1]));
    p.grammar_lazy = true;
    p.grammar_triggers = {{COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN, "", t[0].id}};
    auto s = init(model, std::move(p));
    llama_tokens out;
    const auto before = common_sampler_grammar_forced_prefix(s.get(), 2, out);
    assert(out.empty() && before.n_tokens == 0 && before.stop == COMMON_SAMPLER_FORCED_PREFIX_GRAMMAR_INACTIVE);
    common_sampler_accept(s.get(), t[0].id, true);
    const auto after = common_sampler_grammar_forced_prefix(s.get(), 2, out);
    assert(after.n_tokens >= 1 && !out.empty() && out.front() == t[1].id);
}

static void test_reasoning_gate(const llama_model * model, const std::vector<tok> & t) {
    auto p = params("root ::= " + marker(t[0]) + marker(t[1]) + marker(t[2]), COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT);
    p.reasoning_budget_start = {t[0].id};
    p.reasoning_budget_end = {llama_tokens{t[1].id}};
    p.reasoning_budget_tracking = true;
    auto s = init(model, std::move(p));
    common_sampler_accept(s.get(), t[0].id, true);
    llama_tokens out;
    const auto during = common_sampler_grammar_forced_prefix(s.get(), 2, out);
    assert(out.empty() && during.n_tokens == 0 && during.stop == COMMON_SAMPLER_FORCED_PREFIX_GRAMMAR_INACTIVE);
    common_sampler_accept(s.get(), t[1].id, true);
    const auto after = common_sampler_grammar_forced_prefix(s.get(), 2, out);
    assert(after.n_tokens >= 1 && !out.empty() && out.front() == t[2].id);
}

static void test_eog(const llama_model * model, const tok & t) {
    auto s = init(model, params("root ::= " + marker(t)));
    const llama_vocab * vocab = llama_model_get_vocab(model);
    size_t n_eog = 0;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) n_eog += llama_vocab_is_eog(vocab, id);
    assert(n_eog > 0);
    llama_tokens out;
    const auto r = common_sampler_grammar_forced_prefix(s.get(), 4, out);
    assert(!out.empty() && out.front() == t.id);
    if (n_eog == 1) {
        assert(r.stop == COMMON_SAMPLER_FORCED_PREFIX_EOG && out.size() == 2);
        assert(llama_vocab_is_eog(vocab, out.back()));
    } else {
        // Several legal EOG tokens are not a singleton; do not choose arbitrarily.
        assert(r.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON && out.size() == 1);
    }
}

int main(int argc, char ** argv) {
    assert(argc == 2 && "usage: test-grammar-forced-prefix <vocab-only-gguf>");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    // The generated TEST vocabulary intentionally has no EOG metadata. Supply
    // synthetic, in-memory IDs for these checks; never edit its GGUF on disk.
    llama_model_kv_override overrides[3]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "tokenizer.ggml.eos_token_id");
    overrides[0].val_i64 = 0;
    mp.kv_overrides = overrides;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    assert(model != nullptr);
    const auto t = find_tokens(llama_model_get_vocab(model), 3);
    test_no_grammar(model);
    test_forced_limit(model, t);
    test_ambiguous(model, t);
    test_lazy(model, t);
    test_reasoning_gate(model, t);
    test_eog(model, t[0]);
    llama_model_free(model);
    // Multiple legal EOG IDs must stop the probe as ambiguous rather than
    // choosing an arbitrary ending token.
    overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[1].key, "tokenizer.ggml.eot_token_id");
    overrides[1].val_i64 = 1;
    model = llama_model_load_from_file(argv[1], mp);
    assert(model != nullptr);
    test_eog(model, find_tokens(llama_model_get_vocab(model), 1).front());
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "grammar forced prefix tests passed\n");
}
