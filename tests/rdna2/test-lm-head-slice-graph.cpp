// 118 - the allowed-token lm-head slice through the production graph:
// with the slice enabled and a set published, the allowed rows equal the
// dense logits exactly and every other row is -inf; without a set, with an
// empty set, with a set above the cap, or when the head sees several output
// positions, the dense head is used unchanged. CPU only, no sampling.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", reason);
        std::exit(1);
    }
}

void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct batch_scope {
    llama_batch value;

    batch_scope(int rows, int sequences) : value(llama_batch_init(rows, 0, sequences)) {}
    ~batch_scope() { llama_batch_free(value); }
    batch_scope(const batch_scope &) = delete;
    batch_scope & operator=(const batch_scope &) = delete;

    void add(llama_token token, llama_pos position, bool logits) {
        const int row = value.n_tokens++;
        value.token[row] = token;
        value.pos[row] = position;
        value.logits[row] = logits ? 1 : 0;
        value.n_seq_id[row] = 1;
        value.seq_id[row][0] = 0;
    }
};

using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using model_ptr   = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

context_ptr make_context(llama_model * model, bool slice) {
    // the flag is read when the context is created
    set_env("LLAMA_LM_HEAD_SLICE", slice ? "1" : nullptr);

    auto settings = llama_context_default_params();
    settings.n_ctx           = 128;
    settings.n_batch         = 32;
    settings.n_ubatch        = 32;
    settings.n_seq_max       = 1;
    settings.n_threads       = 2;
    settings.n_threads_batch = 2;
    settings.offload_kqv     = false;
    settings.op_offload      = false;

    context_ptr ctx(llama_init_from_model(model, settings), llama_free);
    require(ctx != nullptr, "failed to create the context");

    set_env("LLAMA_LM_HEAD_SLICE", nullptr);
    return ctx;
}

std::vector<float> logits(llama_context * ctx, int index, int n_vocab) {
    const float * row = llama_get_logits_ith(ctx, index);
    require(row != nullptr, "missing logits");
    return { row, row + n_vocab };
}

// Decodes `tokens` one by one (logits on the last one) so both contexts reach
// the same state before the measured decode.
void prefill(llama_context * ctx, const std::vector<llama_token> & tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch_scope batch(1, 1);
        batch.add(tokens[i], (llama_pos) i, i + 1 == tokens.size());
        require(llama_decode(ctx, batch.value) == 0, "prefill decode failed");
    }
}

struct pair {
    context_ptr dense;
    context_ptr sliced;
};

pair make_pair(llama_model * model) {
    return { make_context(model, false), make_context(model, true) };
}

// Publishes `allowed`, decodes one token in both contexts and requires the
// allowed rows to equal the dense logits exactly and every other row to be -inf.
void require_sliced(pair & p, llama_token token, llama_pos position,
        const std::vector<llama_token> & allowed, int n_vocab, const char * what) {
    llama_set_next_allowed_tokens(p.sliced.get(), allowed.data(), allowed.size());

    batch_scope batch_d(1, 1);
    batch_d.add(token, position, true);
    require(llama_decode(p.dense.get(), batch_d.value) == 0, "dense decode failed");

    batch_scope batch_s(1, 1);
    batch_s.add(token, position, true);
    require(llama_decode(p.sliced.get(), batch_s.value) == 0, "sliced decode failed");

    const auto ref = logits(p.dense.get(), 0, n_vocab);
    const auto got = logits(p.sliced.get(), 0, n_vocab);

    size_t n_checked = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const bool is_allowed = std::find(allowed.begin(), allowed.end(), llama_token(i)) != allowed.end();
        if (is_allowed) {
            if (ref[i] != got[i]) {
                std::fprintf(stderr, "%s: allowed row %d differs (%.9g vs %.9g)\n", what, i, (double) ref[i], (double) got[i]);
                require(false, what);
            }
            require(std::isfinite(got[i]), "allowed row is not finite");
            ++n_checked;
        } else if (!(std::isinf(got[i]) && got[i] < 0.0f)) {
            std::fprintf(stderr, "%s: row %d is not -inf (%.9g)\n", what, i, (double) got[i]);
            require(false, what);
        }
    }
    require(n_checked == allowed.size(), "not every allowed row was checked");
}

// Decodes one token in both contexts and requires identical dense logits.
void require_dense_fallback(pair & p, llama_token token, llama_pos position, int n_vocab, const char * what) {
    batch_scope batch_d(1, 1);
    batch_d.add(token, position, true);
    require(llama_decode(p.dense.get(), batch_d.value) == 0, "dense decode failed");

    batch_scope batch_s(1, 1);
    batch_s.add(token, position, true);
    require(llama_decode(p.sliced.get(), batch_s.value) == 0, "sliced decode failed");

    const auto ref = logits(p.dense.get(), 0, n_vocab);
    const auto got = logits(p.sliced.get(), 0, n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        if (ref[i] != got[i]) {
            std::fprintf(stderr, "%s: row %d differs (%.9g vs %.9g)\n", what, i, (double) ref[i], (double) got[i]);
            require(false, what);
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-lm-head-slice-graph <tiny-gguf>");

    llama_backend_init();

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_ptr model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
    require(model != nullptr, "failed to load the model");

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    require(n_vocab > 16, "fixture vocabulary too small");

    const std::vector<llama_token> prefix = { 1, 2 };
    const llama_token probe = 3;

    // Allowed set: a handful of rows away from the probe token.
    std::vector<llama_token> allowed;
    for (int i = 0; i < n_vocab && allowed.size() < 6; i += 5) {
        if (i != probe) {
            allowed.push_back(i);
        }
    }
    require(!allowed.empty(), "no allowed rows");

    // 1) enabled + valid set: allowed rows equal dense, everything else -inf.
    {
        auto p = make_pair(model.get());
        prefill(p.dense.get(), prefix);
        prefill(p.sliced.get(), prefix);

        const llama_pos pos = (llama_pos) prefix.size();
        require_sliced(p, probe, pos, allowed, n_vocab, "six allowed rows");

        // A different set size must rebuild the graph instead of reusing the
        // six-row one with stale ids.
        const std::vector<llama_token> one = { allowed.front() };
        require_sliced(p, probe + 1, pos + 1, one, n_vocab, "one allowed row after six");

        // 2) empty set: clears, dense head.
        llama_set_next_allowed_tokens(p.sliced.get(), nullptr, 0);
        require_dense_fallback(p, probe + 2, pos + 2, n_vocab, "empty set");

        // 3) set above the cap: cleared, dense head.
        std::vector<llama_token> huge(LLAMA_NEXT_ALLOWED_MAX + 1);
        for (size_t i = 0; i < huge.size(); ++i) {
            huge[i] = llama_token(i % size_t(n_vocab));
        }
        llama_set_next_allowed_tokens(p.sliced.get(), huge.data(), huge.size());
        require_dense_fallback(p, probe + 3, pos + 3, n_vocab, "oversized set");

        // 4) out-of-vocabulary id: cleared, dense head.
        const llama_token invalid = n_vocab;
        llama_set_next_allowed_tokens(p.sliced.get(), &invalid, 1);
        require_dense_fallback(p, probe + 4, pos + 4, n_vocab, "invalid id");

        // 5) nothing published (no grammar): dense head.
        require_dense_fallback(p, probe + 5, pos + 5, n_vocab, "no set");
    }

    // 6) several output positions in one batch: every position stays dense.
    {
        auto p = make_pair(model.get());
        prefill(p.dense.get(), prefix);
        prefill(p.sliced.get(), prefix);

        llama_set_next_allowed_tokens(p.sliced.get(), allowed.data(), allowed.size());

        batch_scope batch_d(2, 1);
        batch_d.add(probe,     (llama_pos) prefix.size(),     true);
        batch_d.add(probe + 1, (llama_pos) prefix.size() + 1, true);
        require(llama_decode(p.dense.get(), batch_d.value) == 0, "dense multi decode failed");

        batch_scope batch_s(2, 1);
        batch_s.add(probe,     (llama_pos) prefix.size(),     true);
        batch_s.add(probe + 1, (llama_pos) prefix.size() + 1, true);
        require(llama_decode(p.sliced.get(), batch_s.value) == 0, "sliced multi decode failed");

        for (int row = 0; row < 2; ++row) {
            const auto ref = logits(p.dense.get(), row, n_vocab);
            const auto got = logits(p.sliced.get(), row, n_vocab);
            for (int i = 0; i < n_vocab; ++i) {
                if (ref[i] != got[i]) {
                    std::fprintf(stderr, "multi-position row %d col %d differs (%.9g vs %.9g)\n",
                            row, i, (double) ref[i], (double) got[i]);
                    require(false, "multi-position batch was not dense");
                }
            }
        }
    }

    std::fprintf(stderr, "PASS lm_head_slice_graph vocab=%d allowed=%zu no_GPU=true\n",
            n_vocab, allowed.size());

    llama_backend_free();
    return 0;
}
