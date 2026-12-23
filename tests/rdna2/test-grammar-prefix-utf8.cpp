#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common.h"
#include "sampling.h"
#include "llama.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static common_sampler_ptr make_grammar(const llama_model * model, const std::string & body) {
    common_params_sampling params;
    params.grammar = {COMMON_GRAMMAR_TYPE_USER, "root ::= \"" + body + "\""};
    params.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    return common_sampler_ptr(common_sampler_init(model, params));
}

static std::vector<llama_token> find_byte_tokens(const llama_vocab * vocab) {
    std::vector<llama_token> result(256, LLAMA_TOKEN_NULL);
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        char piece[8];
        const int32_t size = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (size == 1) {
            const auto byte = static_cast<unsigned char>(piece[0]);
            if (result[byte] == LLAMA_TOKEN_NULL) result[byte] = id;
        }
    }
    return result;
}

static std::string bytes(const std::vector<uint8_t> & utf8) {
    std::string result;
    for (const uint8_t byte : utf8) result.push_back(static_cast<char>(byte));
    return result;
}

static void test_forced_suffix(
        const llama_model * model,
        const std::vector<llama_token> & byte_token_ids,
        const std::vector<uint8_t> & utf8) {
    auto sampler = make_grammar(model, bytes(utf8));
    // BPE may propose a whole code point or a prefix from a fresh grammar.
    // Enter the exact partial-byte state explicitly instead.
    common_sampler_accept(sampler.get(), byte_token_ids[utf8[0]], true);
    auto control = common_sampler_ptr(common_sampler_clone(sampler.get()));
    for (size_t i = 1; i < utf8.size(); ++i) {
        llama_tokens proposed, control_proposed, repeated;
        const auto r = common_sampler_grammar_forced_prefix(sampler.get(), 1, proposed);
        const auto rc = common_sampler_grammar_forced_prefix(control.get(), 1, control_proposed);
        assert(rc.stop == r.stop && rc.n_tokens == r.n_tokens);
        assert(proposed == control_proposed);

        if (i + 1 == utf8.size()) {
            // Once only the final continuation byte remains, the grammar must
            // force that exact one-byte token.
            assert(r.stop == COMMON_SAMPLER_FORCED_PREFIX_LIMIT);
            assert(r.n_tokens == 1 && proposed == llama_tokens{byte_token_ids[utf8[i]]});
        } else if (r.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON) {
            // Different valid BPE continuations may cover the remaining
            // partial code point. Do not select one arbitrarily.
            assert(r.n_tokens == 0 && proposed.empty());
        } else {
            assert(r.stop == COMMON_SAMPLER_FORCED_PREFIX_LIMIT);
            assert(r.n_tokens == 1 && proposed == llama_tokens{byte_token_ids[utf8[i]]});
        }

        // A second probe of the same live state must produce the same result.
        const auto repeated_result = common_sampler_grammar_forced_prefix(sampler.get(), 1, repeated);
        assert(repeated_result.stop == r.stop && repeated_result.n_tokens == r.n_tokens);
        assert(repeated == proposed);
        if (i + 1 < utf8.size()) {
            common_sampler_accept(sampler.get(), byte_token_ids[utf8[i]], true);
            common_sampler_accept(control.get(), byte_token_ids[utf8[i]], true);
        }
    }
}

static void test_ambiguous_continuation(
        const llama_model * model,
        const std::vector<llama_token> & byte_token_ids) {
    const std::string grammar = std::string("root ::= \"") + char(0xc3) + char(0xa9) +
            "\" | \"" + char(0xc3) + char(0xaa) + "\"";
    common_params_sampling params;
    params.grammar = {COMMON_GRAMMAR_TYPE_USER, grammar};
    params.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    auto sampler = common_sampler_ptr(common_sampler_init(model, params));
    common_sampler_accept(sampler.get(), byte_token_ids[0xc3], true);
    auto control = common_sampler_ptr(common_sampler_clone(sampler.get()));
    llama_tokens proposed, unprobed;
    const auto r = common_sampler_grammar_forced_prefix(sampler.get(), 2, proposed);
    const auto rc = common_sampler_grammar_forced_prefix(control.get(), 2, unprobed);
    assert(r.stop == COMMON_SAMPLER_FORCED_PREFIX_NOT_SINGLETON);
    assert(rc.stop == r.stop && proposed.empty() && unprobed.empty());
}

int main(int argc, char ** argv) {
    assert(argc == 2 && "usage: test-grammar-prefix-utf8 <vocab-only-gguf>");
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    assert(model != nullptr);

    const auto byte_token_ids = find_byte_tokens(llama_model_get_vocab(model));
    for (const uint8_t byte : {uint8_t(0xc3), uint8_t(0xa9), uint8_t(0xaa),
             uint8_t(0xe2), uint8_t(0x82), uint8_t(0xac),
             uint8_t(0xf0), uint8_t(0x9f), uint8_t(0x98), uint8_t(0x80)}) {
        assert(byte_token_ids[byte] != LLAMA_TOKEN_NULL);
    }

    test_forced_suffix(model, byte_token_ids, {0xc3, 0xa9});             // 2-byte code point
    test_forced_suffix(model, byte_token_ids, {0xe2, 0x82, 0xac});      // 3-byte code point
    test_forced_suffix(model, byte_token_ids, {0xf0, 0x9f, 0x98, 0x80}); // 4-byte code point
    test_ambiguous_continuation(model, byte_token_ids);

    llama_model_free(model);
    llama_backend_free();
    std::fprintf(stderr, "grammar prefix UTF-8 tests passed\n");
}
