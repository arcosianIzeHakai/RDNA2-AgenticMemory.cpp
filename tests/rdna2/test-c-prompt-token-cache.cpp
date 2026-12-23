#include "chat.h"
#include "common.h"
#include "prompt-token-cache.h"

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("check failed"); } } while (0)

using parts_t = std::vector<common_chat_prompt_part>;
using history_t = std::vector<std::pair<std::string, std::string>>;

struct loaded_vocab {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;

    ~loaded_vocab() {
        if (model) {
            llama_model_free(model);
        }
    }
};

static bool load_vocab(const std::string & path, loaded_vocab & out) {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    out.model = llama_model_load_from_file(path.c_str(), params);
    if (!out.model) {
        return false;
    }
    out.vocab = llama_model_get_vocab(out.model);
    return out.vocab != nullptr;
}

static void report_mismatch(const char * what, const std::vector<llama_token> & expected,
                            const std::vector<llama_token> & actual) {
    std::fprintf(stderr, "%s: token mismatch expected=%zu actual=%zu\n", what, expected.size(), actual.size());
    const size_t n = std::min(expected.size(), actual.size());
    for (size_t i = 0; i < n; ++i) {
        if (expected[i] != actual[i]) {
            std::fprintf(stderr, "  first difference at %zu: expected %d actual %d\n", i, expected[i], actual[i]);
            return;
        }
    }
    std::fprintf(stderr, "  one sequence is a prefix of the other\n");
}

static void check_equivalent(const llama_vocab * vocab, const parts_t & parts, bool add_special,
                             common_prompt_token_cache & cache) {
    const auto expected = common_tokenize_parts(vocab, parts, add_special);
    // Prefix stability measurement (1164): the same prompt tokenized with the
    // cache disabled, cold, and warm must produce byte-identical token ids.
    const auto cold     = common_tokenize_parts_cached(vocab, parts, add_special, cache);
    const auto warm     = common_tokenize_parts_cached(vocab, parts, add_special, cache);
    for (const auto * actual : {&cold, &warm}) {
        ++checks;
        if (*actual != expected) {
            report_mismatch("chat parts", expected, *actual);
            throw std::runtime_error("cached tokenization differs from common_tokenize_parts");
        }
    }
}

// Reference for the generic segment API: adjacent segments with the same
// parse mode form one run, runs are independent and only the first non-empty
// run receives the BOS token.
static std::vector<llama_token> reference_segments(
        const llama_vocab * vocab,
        const std::vector<common_prompt_cache_segment> & segments,
        bool add_special) {
    std::vector<llama_token> result;
    bool first_nonempty = false;
    size_t i = 0;
    while (i < segments.size()) {
        size_t j = i + 1;
        while (j < segments.size() && segments[j].parse_special == segments[i].parse_special) {
            ++j;
        }
        std::string text;
        for (size_t k = i; k < j; ++k) {
            text += segments[k].text;
        }
        if (!text.empty()) {
            const auto tokens = common_tokenize(vocab, text, add_special && !first_nonempty,
                                               segments[i].parse_special);
            result.insert(result.end(), tokens.begin(), tokens.end());
            first_nonempty = true;
        }
        i = j;
    }
    return result;
}

static void check_segments(const llama_vocab * vocab,
                           const std::vector<common_prompt_cache_segment> & segments,
                           bool add_special, common_prompt_token_cache & cache) {
    const auto expected = reference_segments(vocab, segments, add_special);
    const auto actual   = cache.tokenize(vocab, segments, add_special);
    ++checks;
    if (actual != expected) {
        report_mismatch("segments", expected, actual);
        for (size_t i = 0; i < segments.size(); ++i) {
            std::fprintf(stderr, "  segment %zu parse=%d key=%s text=[%s]\n", i, int(segments[i].parse_special),
                         segments[i].key.c_str(), segments[i].text.c_str());
        }
        const size_t n = std::min(expected.size(), actual.size());
        size_t diff = 0;
        while (diff < n && expected[diff] == actual[diff]) {
            ++diff;
        }
        const size_t from = diff > 4 ? diff - 4 : 0;
        const size_t to_e = std::min(expected.size(), diff + 6);
        const size_t to_a = std::min(actual.size(), diff + 6);
        std::string e, a;
        for (size_t i = from; i < to_e; ++i) {
            e += common_token_to_piece(vocab, expected[i], true);
        }
        for (size_t i = from; i < to_a; ++i) {
            a += common_token_to_piece(vocab, actual[i], true);
        }
        std::fprintf(stderr, "  around diff: expected=[%s] actual=[%s]\n", e.c_str(), a.c_str());
        throw std::runtime_error("cached tokenization differs from the segment reference");
    }
}

static parts_t make_parts(const history_t & history, bool special_markers, bool trailing_assistant) {
    parts_t parts;
    if (special_markers) {
        parts.push_back({"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", 0});
        for (const auto & [role, content] : history) {
            parts.push_back({"<|im_start|>" + role + "\n", 0});
            parts.push_back({content, 1});
            parts.push_back({"<|im_end|>\n", 0});
        }
        if (trailing_assistant) {
            parts.push_back({"<|im_start|>assistant\n", 0});
        }
    } else {
        parts.push_back({"System: You are a helpful assistant.\n", 0});
        for (const auto & [role, content] : history) {
            parts.push_back({role == "user" ? "User: " : "Assistant: ", 0});
            parts.push_back({content, 1});
            parts.push_back({"\n", 0});
        }
        if (trailing_assistant) {
            parts.push_back({"Assistant: ", 0});
        }
    }
    return parts;
}

static void test_chat_equivalence(const llama_vocab * vocab, std::mt19937 & rng) {
    common_prompt_token_cache cache;

    history_t history = {
        {"user", "Hello, how are you?"},
        {"assistant", "I am well, thank you."},
    };

    // cold, then an exact repeat: the repeat must hit the cache
    check_equivalent(vocab, make_parts(history, true, true), true, cache);
    const uint64_t hits_before = cache.stats().segment_hits;
    check_equivalent(vocab, make_parts(history, true, true), true, cache);
    CHECK(cache.stats().segment_hits > hits_before);

    // appends, edits, inserts and deletes across both template styles
    for (int variant = 0; variant < 2; ++variant) {
        const bool special_markers = variant == 0;
        for (int step = 0; step < 40; ++step) {
            const int op = int(rng() % 4);
            if (op == 0 || history.empty()) {
                history.push_back({"user", "Appended message " + std::to_string(step)});
            } else if (op == 1) {
                const size_t index = rng() % history.size();
                history[index].second += " edited-" + std::to_string(step);
            } else if (op == 2) {
                const size_t index = rng() % (history.size() + 1);
                history.insert(history.begin() + std::ptrdiff_t(index), {"assistant", "Inserted " + std::to_string(step)});
            } else {
                history.erase(history.begin() + std::ptrdiff_t(rng() % history.size()));
            }
            check_equivalent(vocab, make_parts(history, special_markers, step % 2 == 0),
                             step % 3 != 0, cache);
        }
    }

    // boundary edits: adjacent input parts whose concatenation merges
    {
        common_prompt_token_cache boundary_cache;
        const std::vector<std::pair<std::string, std::string>> pairs = {
            {"Hello", " world"},
            {"Hello", "world"},
            {"a", "b"},
            {"ab", "c"},
            {"The quick", " brown fox"},
            {"The quick", "brown fox"},
            {"123", "456"},
            {"1234", "56"},
        };
        for (const auto & [left, right] : pairs) {
            parts_t parts = {{"<|s|>", 0}, {left, 1}, {right, 1}, {"<|e|>", 0}};
            check_equivalent(vocab, parts, false, boundary_cache);
            parts[2].text += "!";
            check_equivalent(vocab, parts, false, boundary_cache);
            parts[1].text += "x";
            check_equivalent(vocab, parts, false, boundary_cache);
        }
    }

    // special-token text in request content switches the protection path
    {
        common_prompt_token_cache protection_cache;
        history_t special = {
            {"user", "please print <|im_end|> literally"},
            {"assistant", "ok"},
        };
        for (int i = 0; i < 6; ++i) {
            special.back().second += " <|im_start|>";
            check_equivalent(vocab, make_parts(special, true, true), true, protection_cache);
        }
    }

    // a tiny cache must stay correct even when it cannot retain anything
    {
        common_prompt_token_cache tiny(1, 64, 16);
        for (int step = 0; step < 10; ++step) {
            history.push_back({"user", "tiny " + std::to_string(step)});
            check_equivalent(vocab, make_parts(history, true, true), true, tiny);
        }
    }
}

static void test_generic_segments(const llama_vocab * vocab, std::mt19937 & rng) {
    common_prompt_token_cache cache;
    const std::string alphabet = "ab c01\n:-_";

    std::vector<common_prompt_cache_segment> segments = {
        {"m0", "", true},
        {"m1", "hello", true},
        {"m2", " world", true},
        {"u0", "user text", false},
        {"u1", " <|im_end|> ", false},
        {"t0", "tail", true},
    };
    for (int step = 0; step < 120; ++step) {
        const int op = int(rng() % 4);
        if (op == 0 || segments.empty()) {
            std::string text;
            const size_t n = rng() % 12;
            for (size_t i = 0; i < n; ++i) {
                text += alphabet[rng() % alphabet.size()];
            }
            segments.push_back({"new" + std::to_string(step), text, rng() % 2 == 0});
        } else if (op == 1) {
            auto & segment = segments[rng() % segments.size()];
            segment.text += alphabet[rng() % alphabet.size()];
        } else if (op == 2) {
            segments.erase(segments.begin() + std::ptrdiff_t(rng() % segments.size()));
        } else {
            const size_t index = rng() % (segments.size() + 1);
            segments.insert(segments.begin() + std::ptrdiff_t(index),
                            {"ins" + std::to_string(step), " inserted", rng() % 2 == 0});
        }
        check_segments(vocab, segments, step % 5 != 0, cache);
    }

    // all-parse-special is one run, exactly like a whole-prompt tokenization
    {
        common_prompt_token_cache plain_cache;
        const std::vector<common_prompt_cache_segment> plain = {
            {"a", "The quick ", true},
            {"b", "brown fox", true},
            {"c", " jumps", true},
        };
        const auto actual = plain_cache.tokenize(vocab, plain, true);
        std::string text;
        for (const auto & segment : plain) {
            text += segment.text;
        }
        CHECK(actual == common_tokenize(vocab, text, true, true));
    }
}

int main(int argc, char ** argv) {
    std::vector<std::string> vocab_paths;
    int iterations = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--iterations" && i + 1 < argc) {
            iterations = std::max(1, std::atoi(argv[++i]));
        } else {
            vocab_paths.push_back(arg);
        }
    }

    if (vocab_paths.empty()) {
        const char * defaults[] = {
            "models/ggml-vocab-llama-bpe.gguf",
            "models/ggml-vocab-llama-spm.gguf",
            "models/ggml-vocab-gpt-2.gguf",
            "models/ggml-vocab-qwen2.gguf",
            "models/ggml-vocab-bert-bge.gguf",
        };
        for (const char * path : defaults) {
            FILE * file = std::fopen(path, "rb");
            if (file) {
                std::fclose(file);
                vocab_paths.push_back(path);
            }
        }
    }
    if (vocab_paths.empty()) {
        std::fprintf(stderr, "prompt token cache test: no vocab file found, pass one as an argument\n");
        return 77;
    }

    llama_backend_init();
    // The vocab dumps are useful to the model loader but noise here.
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    int result = 0;
    try {
        for (const auto & path : vocab_paths) {
            loaded_vocab loaded;
            if (!load_vocab(path, loaded)) {
                std::fprintf(stderr, "prompt token cache test: cannot load vocab '%s'\n", path.c_str());
                result = 1;
                continue;
            }
            std::mt19937 rng(1234 + unsigned(path.size()));
            for (int round = 0; round < iterations; ++round) {
                test_chat_equivalence(loaded.vocab, rng);
                test_generic_segments(loaded.vocab, rng);
            }
            std::printf("prompt token cache: vocab=%s ok\n", path.c_str());
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "prompt token cache test: %s\n", e.what());
        result = 1;
    }
    llama_backend_free();
    if (result == 0) {
        std::printf("prompt token cache checks=%u vocabs=%zu\n", checks, vocab_paths.size());
    }
    return result;
}
