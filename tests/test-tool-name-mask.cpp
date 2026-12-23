#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../common/tool-name-mask.h"
#include "../src/llama-grammar.h"
#include "../src/llama-vocab.h"
#include "llama.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int32_t needed = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, false, false);
    assert(needed < 0);
    const int32_t capacity = -needed;
    std::vector<llama_token> result(static_cast<size_t>(capacity));
    const int32_t written = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                           result.data(), capacity, false, false);
    assert(written == capacity);
    return result;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    std::string result;
    for (const llama_token token : tokens) {
        result += vocab->token_to_piece(token);
    }
    return result;
}

static void test_live_grammar_bias(const char * vocab_path) {
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.vocab_only = true;
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(vocab_path, model_params);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string name = "read";
    const std::string other_name = "write";
    const auto read_tokens = tokenize(vocab, name);
    const auto write_tokens = tokenize(vocab, other_name);
    assert(!read_tokens.empty() && !write_tokens.empty());
    assert(detokenize(vocab, read_tokens) == name);
    assert(detokenize(vocab, write_tokens) == other_name);
    assert(read_tokens.front() != write_tokens.front());

    // Find a real vocabulary token which completes the name and crosses into
    // following syntax. The suffix is inserted into the test grammar so the
    // candidate is valid, while still testing the production boundary guard.
    llama_token crossing_token = LLAMA_TOKEN_NULL;
    std::string crossing_piece;
    const uint32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (llama_token id = 0; id < static_cast<llama_token>(n_vocab); ++id) {
        const std::string piece = vocab->token_to_piece(id);
        if (piece.size() <= name.size() || piece.compare(0, name.size(), name) != 0) continue;
        const bool safe_literal = std::all_of(piece.begin() + name.size(), piece.end(), [](unsigned char c) {
            return c >= 0x20 && c <= 0x7e && c != '\\' && c != '"';
        });
        if (safe_literal) {
            crossing_token = id;
            crossing_piece = piece;
            break;
        }
    }
    assert(crossing_token != LLAMA_TOKEN_NULL);

    const std::string crossing_suffix = crossing_piece.substr(name.size());
    const std::string grammar_text =
        "root ::= (tool-name-mask-72656164 \"" + crossing_suffix + "\" | tool-name-mask-7772697465) \" \" argument-enum\n"
        "tool-name-mask-72656164 ::= \"read\"\n"
        "tool-name-mask-7772697465 ::= \"write\"\n"
        "argument-enum ::= \"read\" | \"write\"\n";
    llama_sampler * sampler = llama_sampler_init_grammar(vocab, grammar_text.c_str(), "root");
    assert(sampler != nullptr);
    const auto rule_name = common_tool_name_rule_name(name);
    assert(llama_sampler_set_tool_name_bias(sampler, rule_name.c_str(), 1.0f));

    std::vector<llama_token_data> candidates = {
        {read_tokens.front(), 0.0f, 0.0f},
        {write_tokens.front(), 0.0f, 0.0f},
        {crossing_token, 0.0f, 0.0f},
    };
    llama_token_data_array cur_p = {candidates.data(), candidates.size(), -1, true};
    const size_t biased = llama_sampler_apply_tool_name_bias(sampler, &cur_p);
    assert(biased == 1);
    assert(!cur_p.sorted);
    assert(candidates[0].logit > 0.0f);
    assert(std::isfinite(candidates[1].logit) && candidates[1].logit == 0.0f);
    assert(std::isfinite(candidates[2].logit) && candidates[2].logit == 0.0f);

    // UTF-8 tool-name bytes become parser-safe rule-name hex while the literal
    // accepted by the grammar remains unchanged.
    const std::string utf8_name = "caf\xc3\xa9";
    assert(common_tool_name_rule_name(utf8_name) == "tool-name-mask-636166c3a9");
    const std::string utf8_grammar =
        "root ::= tool-name-mask-636166c3a9\n"
        "tool-name-mask-636166c3a9 ::= \"caf\xc3\xa9\"\n";
    llama_sampler * utf8_sampler = llama_sampler_init_grammar(vocab, utf8_grammar.c_str(), "root");
    assert(utf8_sampler != nullptr);
    const auto utf8_rule = common_tool_name_rule_name(utf8_name);
    assert(llama_sampler_set_tool_name_bias(utf8_sampler, utf8_rule.c_str(), 0.75f));
    const auto utf8_tokens = tokenize(vocab, utf8_name);
    assert(!utf8_tokens.empty() && detokenize(vocab, utf8_tokens) == utf8_name);
    std::vector<llama_token_data> utf8_candidates = {{utf8_tokens.front(), 0.0f, 0.0f}};
    llama_token_data_array utf8_p = {utf8_candidates.data(), utf8_candidates.size(), -1, false};
    assert(llama_sampler_apply_tool_name_bias(utf8_sampler, &utf8_p) == 1);
    assert(utf8_candidates.front().logit > 0.0f);
    llama_sampler_free(utf8_sampler);

    // Cloning and reset preserve the configured names, but only the live name
    // rule is eligible. The same spelling in argument-enum gets no preference.
    llama_sampler * clone = llama_sampler_clone(sampler);
    assert(clone != nullptr);
    llama_sampler_reset(clone);
    for (const llama_token token : read_tokens) {
        llama_sampler_accept(clone, token);
    }
    for (const llama_token token : tokenize(vocab, crossing_suffix)) {
        llama_sampler_accept(clone, token);
    }
    const auto space_tokens = tokenize(vocab, " ");
    assert(!space_tokens.empty());
    for (const llama_token token : space_tokens) {
        llama_sampler_accept(clone, token);
    }
    candidates[0].logit = 0.0f;
    candidates[1].logit = 0.0f;
    cur_p.selected = -1;
    assert(llama_sampler_apply_tool_name_bias(clone, &cur_p) == 0);
    assert(candidates[0].logit == 0.0f && candidates[1].logit == 0.0f);

    llama_sampler * disabled = llama_sampler_clone(sampler);
    assert(disabled != nullptr);
    llama_sampler_reset(disabled);
    assert(llama_sampler_set_tool_name_bias(disabled, rule_name.c_str(), 0.0f));
    candidates[0].logit = 0.0f;
    candidates[1].logit = 0.0f;
    assert(llama_sampler_apply_tool_name_bias(disabled, &cur_p) == 0);
    assert(candidates[0].logit == 0.0f && candidates[1].logit == 0.0f);

    llama_sampler_free(disabled);
    llama_sampler_free(clone);
    llama_sampler_free(sampler);
    llama_model_free(model);
    llama_backend_free();
}

int main(int argc, char ** argv) {
    assert(argc >= 2 && "usage: test-tool-name-mask <vocab-only-gguf>");
    const std::string tool_name = "read";
    const std::string name_rule = common_tool_name_rule_name(tool_name);
    assert(name_rule == "tool-name-mask-72656164");

    // Both the function name and a JSON argument enum contain the exact same
    // string. Only the separately named function-name rule is eligible.
    const std::string grammar_text =
        "root ::= tool-name-mask-72656164 \" \" argument-enum\n"
        "tool-name-mask-72656164 ::= \"read\"\n"
        "argument-enum ::= \"read\"\n";
    llama_grammar * grammar = llama_grammar_init_impl(
        nullptr, grammar_text.c_str(), "root", false, nullptr, 0, nullptr, 0);
    assert(grammar != nullptr);
    const auto found = grammar->tool_name_rule_ids.find(name_rule);
    assert(found != grammar->tool_name_rule_ids.end());
    const uint32_t name_rule_id = found->second;

    auto any_stack_in_name = [&]() {
        for (const auto & stack : grammar->stacks) {
            if (llama_grammar_stack_is_in_rule(*grammar, stack, name_rule_id)) {
                return true;
            }
        }
        return false;
    };
    assert(any_stack_in_name());

    for (char c : std::string("read ")) {
        llama_grammar_accept(grammar, static_cast<uint32_t>(c));
    }
    // The argument enum still permits "read", but the exact tool-name rule
    // has ended, so it cannot receive the function-name bias.
    assert(!any_stack_in_name());

    const auto biases = common_tool_name_biases({
        {"read", 0.7f}, {"write", 4.0f}, {"read", 0.9f}, {"ignored", NAN}, {"", 1.0f}
    });
    assert(biases.size() == 2);
    assert(biases[0].name == "read" && std::fabs(biases[0].bias - 0.9f) < 1e-6f);
    assert(biases[1].name == "write" && std::fabs(biases[1].bias - 1.5f) < 1e-6f);
    assert(common_tool_name_biases({{"write", 1.0f}}, 0.0f).front().bias == 0.0f);

    const std::vector<common_tool_name_description> tools = {
        {"archive_search", "Search archived records by query"},
        {"archive_get", "Retrieve a record by ID"},
        {"read_file", "Read the contents of a file"},
        {"write_file", "Write new file contents"},
        {"shell", "Run a command in a shell"},
        {"browser", "Open and inspect a webpage"},
    };
    const auto relevance = common_tool_name_relevance_biases("please search archived records", tools, 5, 1.25f);
    assert(relevance.size() == tools.size());
    assert(relevance[0].name == "archive_search" && relevance[0].bias > 0.0f);
    size_t positive = 0;
    for (const auto & entry : relevance) {
        assert(entry.bias >= 0.0f && entry.bias <= 1.25f && std::isfinite(entry.bias));
        positive += entry.bias > 0.0f;
    }
    assert(positive <= 5);
    const auto empty_query = common_tool_name_relevance_biases("", tools);
    assert(empty_query.size() == tools.size());
    for (const auto & entry : empty_query) assert(entry.bias == 0.0f);

    llama_grammar_free_impl(grammar);
    test_live_grammar_bias(argv[1]);
    return 0;
}
