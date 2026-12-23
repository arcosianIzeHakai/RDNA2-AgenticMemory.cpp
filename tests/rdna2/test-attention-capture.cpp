// 1265 - public per-head attention API: opt-in capture of one layer's attention
// weights for the last token, CPU only on a tiny model, no GPU.
//
// The captured weights are checked against an independent exact-softmax reader
// over the captured pre-softmax scores, and against the shape/GQA invariants.
#include "llama.h"
#include "llama-context.h"
#include "llama-model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
static void check(bool value, const char * what) {
    if (!value) { throw std::runtime_error(what); }
    ++checks;
}

// One full capture sequence. fa selects the attention path: the plain path
// materializes the softmax directly, the FA path needs the auxiliary capture
// (1118). Both must produce the same [n_head, n_kv] weights and scores.
static void run_capture(llama_model * model, llama_flash_attn_type fa) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * fa_name = fa == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : "off";

    // Per-layer head accessors.
    const int32_t n_layer = llama_model_n_layer(model);
    check(n_layer > 0, "model has layers");
    const int32_t layer = n_layer / 2;
    const int32_t n_head    = llama_model_n_head_per_layer(model, layer);
    const int32_t n_head_kv = llama_model_n_head_kv_per_layer(model, layer);
    check(n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0, "per-layer head counts");
    check(llama_model_n_head_per_layer(model, -1) == -1, "negative layer refused");
    check(llama_model_n_head_kv_per_layer(model, n_layer) == -1, "layer past the end refused");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 128;
    cparams.n_ubatch = 128;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = fa;
    llama_context * ctx = llama_init_from_model(model, cparams);
    check(ctx != nullptr, "context creates");

        // Capture off: the empty state.
        int32_t got_head = -7, got_kv = -7;
        check(llama_get_attention_weights(ctx, layer, &got_head, &got_kv) == nullptr, "capture off is empty");
        check(got_head == -7 && got_kv == -7, "capture off leaves the shape untouched");

        // Capture on for one layer. The KV extent can exceed n_ctx (the cache is
        // padded), so the buffer is sized generously.
        std::vector<float> weights(size_t(n_head) * 1024, 0.0f);
        check(llama_set_attention_capture(ctx, layer, weights.data(), weights.size()), "capture enabled");
        check(!llama_set_attention_capture(ctx, n_layer, weights.data(), weights.size()), "out-of-range layer refused");
        check(!llama_set_attention_capture(ctx, layer, weights.data(), 0), "zero-sized buffer refused");

        const std::string prompt = "The quick brown fox jumps over the lazy dog.";
        std::vector<llama_token> tokens(prompt.size() + 8);
        int n_tokens = llama_tokenize(vocab, prompt.c_str(), int(prompt.size()),
                tokens.data(), int(tokens.size()), true, false);
        check(n_tokens > 1, "prompt tokenizes");
        tokens.resize(size_t(n_tokens));

        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        check(batch != nullptr, "batch init");
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[size_t(i)]);
            check(idx >= 0, "batch add token");
            const llama_pos pos = i;
            check(llama_batch_ext_set_pos(batch, idx, &pos), "batch set pos");
        }
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode succeeds");
        llama_batch_ext_free(batch);
        batch = nullptr;

        // 1118 SAFETY BOUND: with FA the auxiliary capture runs only on a
        // single-token decode step, never on a multi-token prefill (the score
        // matrix grows with the batch and crashed the driver when it was
        // unbounded). The plain path keeps its existing prefill capture.
        if (fa == LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            check(llama_get_attention_weights(ctx, layer, nullptr, nullptr) == nullptr,
                    "multi-token prefill must not capture on the FA path");
        } else {
            check(llama_get_attention_weights(ctx, layer, nullptr, nullptr) != nullptr,
                    "the plain path still captures the prefill");
        }

        // One more token: a decode step, which both paths capture.
        {
            llama_batch_ext * next = llama_batch_ext_init(ctx);
            check(next != nullptr, "decode batch init");
            const int32_t idx = llama_batch_ext_add_token(next, 0, tokens.back());
            check(idx >= 0, "decode batch add token");
            const llama_pos pos = n_tokens;
            check(llama_batch_ext_set_pos(next, idx, &pos), "decode batch set pos");
            check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, next) == 0, "decode step succeeds");
            llama_batch_ext_free(next);
        }
        const int n_visible = n_tokens + 1; // rows the decoded token can attend to

        const float * captured = llama_get_attention_weights(ctx, layer, &got_head, &got_kv);
        check(captured == weights.data(), "captured into the caller buffer");
        check(got_head == n_head, "captured head count");
        check(got_kv >= n_visible, "captured KV rows cover the prompt");

        const size_t n_kv = size_t(got_kv);
        for (int32_t h = 0; h < n_head; ++h) {
            double sum = 0.0;
            for (size_t r = 0; r < n_kv; ++r) {
                const float w = weights[size_t(h) * n_kv + r];
                check(w >= 0.0f && w <= 1.0f, "weight in [0, 1]");
                sum += w;
            }
            check(std::fabs(sum - 1.0) < 1e-5, "each head sums to one");
        }

        // GQA: query heads are grouped over one shared KV axis - the capture is
        // [n_head, n_kv] with no per-head KV extent and the counts divide. The
        // weights are per query head (GQA shares K/V, not the queries), and the
        // reference softmax below re-checks every head's row.
        check(n_head % n_head_kv == 0, "GQA groups divide the query heads");
        check(got_kv == int32_t(n_kv), "one KV extent is shared by every head");

        // Reference reader: an independent exact softmax over the captured
        // pre-softmax scores with the model's own attention scale. The mask is
        // causal, so every row up to the decoded token's position is visible
        // and the unused rows beyond it must carry no weight.
        const float * scores = static_cast<llama_context *>(ctx)->get_attention_scores(layer, &got_head, &got_kv);
        check(scores != nullptr, "scores captured for the reference");
        check(got_head == n_head && size_t(got_kv) == n_kv, "scores have the weights shape");
        const llama_hparams & hp = model->hparams;
        check(hp.f_max_alibi_bias == 0.0f, "reference assumes no alibi bias");
        const float scale = hp.f_attention_scale == 0.0f
                ? 1.0f / std::sqrt(float(hp.n_embd_head_k(uint32_t(layer))))
                : hp.f_attention_scale;
        double worst = 0.0;
        for (int32_t h = 0; h < n_head; ++h) {
            const float * row = scores + size_t(h) * n_kv;
            double max_score = -INFINITY;
            for (int r = 0; r < n_visible; ++r) max_score = std::max(max_score, double(row[r]) * scale);
            double sum = 0.0;
            std::vector<double> exp_row(size_t(n_visible), 0.0);
            for (int r = 0; r < n_visible; ++r) {
                exp_row[size_t(r)] = std::exp(double(row[r]) * scale - max_score);
                sum += exp_row[size_t(r)];
            }
            for (int r = 0; r < n_visible; ++r) {
                worst = std::max(worst, std::fabs(exp_row[size_t(r)] / sum - double(weights[size_t(h) * n_kv + size_t(r)])));
            }
            for (size_t r = size_t(n_visible); r < n_kv; ++r) {
                check(weights[size_t(h) * n_kv + r] <= 1e-7f, "unused rows carry no weight");
            }
        }
        check(worst < 1e-5, "captured weights match the reference reader");

        // Capture off again: the next computation produces nothing.
        check(llama_set_attention_capture(ctx, layer, nullptr, 0), "capture disabled");
        llama_batch_ext * next = llama_batch_ext_init(ctx);
        check(next != nullptr, "second batch init");
        const int32_t idx = llama_batch_ext_add_token(next, 0, tokens.back());
        check(idx >= 0, "second batch add token");
        const llama_pos pos = n_tokens + 1;
        check(llama_batch_ext_set_pos(next, idx, &pos), "second batch set pos");
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, next) == 0, "second decode succeeds");
        llama_batch_ext_free(next);
        check(llama_get_attention_weights(ctx, layer, nullptr, nullptr) == nullptr, "capture off after disable");

        std::printf("CAPTURE attention_capture fa=%s checks=%u layer=%d n_head=%d n_head_kv=%d n_kv=%zu "
                "reference_max|diff|=%.2e\n",
                fa_name, checks, layer, n_head, n_head_kv, n_kv, worst);

        llama_free(ctx);
}

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : std::getenv("LLAMA_TEST_MODEL");
    if (model_path == nullptr || model_path[0] == '\0') {
        std::printf("SKIP attention_capture: no model path (argv[1] or LLAMA_TEST_MODEL)\n");
        return 0;
    }
    try {
        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0; // CPU only
        llama_model * model = llama_model_load_from_file(model_path, mparams);
        check(model != nullptr, "model loads");
        // The plain path is the baseline; the FA path must capture through the
        // auxiliary scores added in 1118.
        run_capture(model, LLAMA_FLASH_ATTN_TYPE_DISABLED);
        run_capture(model, LLAMA_FLASH_ATTN_TYPE_ENABLED);
        llama_model_free(model);
        llama_backend_free();
        std::printf("PASS attention_capture checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL attention_capture checks=%u: %s\n", checks, e.what());
        llama_backend_free();
        return 1;
    }
}
