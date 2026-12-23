#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"
#include "server-slot-sched.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct token_piece { llama_token id; std::string piece; };

static std::string marker(const token_piece & token) {
    return "<[" + std::to_string(token.id) + "]>";
}

static std::vector<token_piece> find_tokens(const llama_vocab * vocab, size_t count) {
    std::vector<token_piece> result;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab) && result.size() < count; ++id) {
        if (llama_vocab_is_eog(vocab, id)) continue;
        char piece[256];
        const int32_t size = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (size > 0 && size <= int32_t(sizeof(piece))) result.push_back({id, std::string(piece, size_t(size))});
    }
    assert(result.size() == count);
    return result;
}

static common_params_speculative spec_params(int32_t n_max = 8) {
    common_params_speculative p;
    p.types = {COMMON_SPECULATIVE_TYPE_GRAMMAR_FORCED};
    p.grammar_forced.n_max = n_max;
    return p;
}

static common_sampler_ptr sampler_for(const llama_model * model, const std::string & grammar) {
    common_params_sampling p;
    p.grammar = {COMMON_GRAMMAR_TYPE_USER, grammar};
    p.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    return common_sampler_ptr(common_sampler_init(model, p));
}

static llama_tokens draft(common_speculative * spec, common_sampler * sampler, int32_t cap,
        const llama_tokens & prompt = {}) {
    llama_tokens output;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true; dp.n_max = cap; dp.pos0 = 0; dp.id_last = prompt.empty() ? 0 : prompt.back();
    dp.prompt = &prompt; dp.result = &output; dp.sampler = sampler;
    common_speculative_draft(spec);
    assert(common_speculative_get_draft_params(spec, 0).sampler == nullptr);
    return output;
}

static void test_server_limit_guard() {
    assert(server_grammar_forced_draft_limit(8, 8, 16, 2) == 7);
    assert(server_grammar_forced_draft_limit(1, 8, 16, 2) == 1);
    assert(server_grammar_forced_draft_limit(8, 1, 16, 2) == 1);
    assert(server_grammar_forced_draft_limit(8, 8, 1, 2) == 0);
    assert(server_grammar_forced_draft_limit(0, 8, 16, 2) == 0);
    assert(server_grammar_forced_draft_limit(-1, 8, 16, 2) == 0);
    assert(server_grammar_forced_draft_limit(8, 0, 16, 2) == 0);
    assert(server_grammar_forced_draft_limit(8, 8, 16, 0) == 0);
    assert(server_grammar_forced_draft_limit(INT_MAX, INT_MAX, INT_MAX, 1) == INT_MAX - 1);
}

static void test_mode(const llama_model * model, const std::vector<token_piece> & t) {
    auto sampler = sampler_for(model, "root ::= " + marker(t[0]) + marker(t[1]) + marker(t[2]));
    auto control = common_sampler_ptr(common_sampler_clone(sampler.get()));
    auto p = spec_params();
    common_speculative_ptr spec(common_speculative_init(p, 1));
    assert(spec);

    const llama_tokens prompt = {t[0].id, t[1].id};
    common_speculative_get_draft_params(spec.get(), 0).sampler = sampler.get();
    common_speculative_begin(spec.get(), 0, prompt);
    assert(common_speculative_get_draft_params(spec.get(), 0).sampler == nullptr);
    common_batch empty;
    assert(common_speculative_process(spec.get(), empty));

    for (const int32_t cap : {0, 1, 8, -1}) {
        llama_tokens expected;
        if (cap > 0) common_sampler_grammar_forced_prefix(sampler.get(), size_t(cap), expected);
        assert(draft(spec.get(), sampler.get(), cap, prompt) == expected);
        assert(expected.size() <= size_t(std::max(0, cap)));
    }

    // Probing and target-accept notification do not advance the live sampler.
    // A draft must exist first: accept() refuses tokens that were not drafted.
    auto replacement = sampler_for(model, "root ::= " + marker(t[2]) + marker(t[1]));
    const auto probe_draft = draft(spec.get(), replacement.get(), 1, prompt);
    assert(probe_draft == llama_tokens{t[2].id});

    common_speculative_accept(spec.get(), 0, 1);
    llama_tokens after, after_control;
    common_sampler_grammar_forced_prefix(sampler.get(), 8, after);
    common_sampler_grammar_forced_prefix(control.get(), 8, after_control);
    assert(after == after_control);
    assert(draft(spec.get(), nullptr, 8, prompt).empty());

    std::vector<uint8_t> state;
    assert(!common_speculative_get_state(spec.get(), 0, state) && state.empty());
    assert(common_speculative_validate_state(spec.get(), 0, state));
    common_speculative_get_draft_params(spec.get(), 0).sampler = replacement.get();
    assert(common_speculative_set_state(spec.get(), 0, state));
    assert(common_speculative_get_draft_params(spec.get(), 0).sampler == nullptr);
    const std::vector<uint8_t> malformed = {0};
    assert(!common_speculative_validate_state(spec.get(), 0, malformed));
    assert(!common_speculative_set_state(spec.get(), 0, malformed));
    size_t workspace_bytes = 0;
    assert(common_speculative_state_prepare_workspace_query(spec.get(), 0, nullptr, 0, workspace_bytes));
    assert(workspace_bytes > 0);
    assert(!common_speculative_state_prepare_workspace_query(
            spec.get(), 0, malformed.data(), malformed.size(), workspace_bytes));
    assert(workspace_bytes == 0);

    common_speculative_state_workspace workspace;
    assert(common_speculative_state_workspace_query(spec.get(), 0, workspace));
    assert(workspace.serialized_bytes == 0 && workspace.export_output_bytes == 0 &&
            workspace.export_scratch_bytes == 0 && workspace.ngram_rebuild_bytes > 0);
    common_speculative_ptr fresh(common_speculative_ngram_rebuild_init(spec.get()));
    assert(fresh && common_speculative_n_max(fresh.get()) == 8);
    assert(common_speculative_get_draft_params(fresh.get(), 0).sampler == nullptr);
    assert(draft(fresh.get(), nullptr, 8, prompt).empty());
    assert(draft(fresh.get(), replacement.get(), 8, prompt) ==
            llama_tokens({t[2].id, t[1].id, llama_vocab_eos(llama_model_get_vocab(model))}));

    using plan_ptr = std::unique_ptr<common_speculative_state_restore_plan,
            decltype(&common_speculative_state_restore_plan_free)>;
    common_speculative_get_draft_params(spec.get(), 0).sampler = replacement.get();
    plan_ptr reset(common_speculative_prepare_state(spec.get(), 0, nullptr, 0),
            common_speculative_state_restore_plan_free);
    assert(reset);
    common_speculative_state_restore_plan_commit(reset.get());
    assert(common_speculative_get_draft_params(spec.get(), 0).sampler == nullptr);
}

static void test_empty_ambiguous_and_eog(const llama_model * model, const std::vector<token_piece> & t) {
    auto p = spec_params();
    common_speculative_ptr spec(common_speculative_init(p, 1));
    assert(spec);
    common_params_sampling no_grammar;
    auto none = common_sampler_ptr(common_sampler_init(model, no_grammar));
    assert(draft(spec.get(), none.get(), 8).empty());
    auto ambiguous = sampler_for(model, "root ::= " + marker(t[0]) + " | " + marker(t[1]));
    assert(draft(spec.get(), ambiguous.get(), 8).empty());

    auto eog_sampler = sampler_for(model, "root ::= " + marker(t[0]));
    llama_tokens expected;
    const auto direct = common_sampler_grammar_forced_prefix(eog_sampler.get(), 8, expected);
    assert(draft(spec.get(), eog_sampler.get(), 8) == expected);
    assert(!expected.empty() && expected.front() == t[0].id);
    if (direct.stop == COMMON_SAMPLER_FORCED_PREFIX_EOG) {
        assert(expected.size() == 2 && llama_vocab_is_eog(llama_model_get_vocab(model), expected.back()));
    } else if (direct.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON) {
        assert(expected.size() == 1);
    }
}

static void test_multiple_eog(const llama_model * model, const token_piece & t) {
    auto sampler = sampler_for(model, "root ::= " + marker(t));
    auto p = spec_params();
    common_speculative_ptr spec(common_speculative_init(p, 1));
    assert(spec);
    llama_tokens expected;
    const auto direct = common_sampler_grammar_forced_prefix(sampler.get(), 8, expected);
    assert(direct.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON);
    assert(draft(spec.get(), sampler.get(), 8) == expected);
    assert(expected.size() == 1 && expected.front() == t.id);
}

static void test_invalid_and_workspace_modes() {
    for (const int32_t bad : {0, 1025}) {
        auto p = spec_params(bad);
        bool rejected = false;
        try { common_speculative_ptr ignored(common_speculative_init(p, 1)); }
        catch (const std::invalid_argument &) { rejected = true; }
        assert(rejected);
    }
    auto synthetic = spec_params();
    synthetic.synth_len = 1.5;
    assert(!common_speculative_ngram_rebuild_supported(synthetic));
    bool synth_rejected = false;
    try { common_speculative_ptr ignored(common_speculative_init(synthetic, 1)); }
    catch (const std::invalid_argument &) { synth_rejected = true; }
    assert(synth_rejected);

    auto mixed = spec_params();
    mixed.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    common_speculative_ptr spec(common_speculative_init(mixed, 1));
    assert(spec);
    common_speculative_state_workspace workspace;
    assert(!common_speculative_state_workspace_query(spec.get(), 0, workspace));
    assert(common_speculative_ngram_rebuild_init(spec.get()) == nullptr);
}

int main(int argc, char ** argv) {
    assert(argc == 2 && "usage: test-speculative-grammar <vocab-only-gguf>");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true; mp.n_gpu_layers = 0;
    llama_model_kv_override overrides[3]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "tokenizer.ggml.eos_token_id");
    overrides[0].val_i64 = 0;
    mp.kv_overrides = overrides;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    const auto tokens = find_tokens(llama_model_get_vocab(model), 3);
    test_server_limit_guard();
    test_mode(model, tokens);
    test_empty_ambiguous_and_eog(model, tokens);
    test_invalid_and_workspace_modes();
    llama_model_free(model);

    // A second in-memory EOG exercises the ambiguous-ending fail-closed path.
    overrides[1].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[1].key, "tokenizer.ggml.eot_token_id");
    overrides[1].val_i64 = 1;
    model = llama_model_load_from_file(argv[1], mp);
    assert(model);
    test_multiple_eog(model, find_tokens(llama_model_get_vocab(model), 1).front());
    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "speculative grammar tests passed\n");
}
