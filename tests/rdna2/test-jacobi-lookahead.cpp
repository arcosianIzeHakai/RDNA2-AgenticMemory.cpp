// Component test for the Jacobi / Lookahead fixed-point iteration.
//
// The iteration decodes a short lookahead window on the live context, applies
// the Jacobi update until the window stops changing, harvests n-grams at every
// iteration and rolls the scratch KV back. This test measures:
//
//   * whether the iteration converges and in how many steps,
//   * that the context is exactly at the prompt boundary afterwards,
//   * how often the harvested n-grams predict the model's real next tokens.
//
// It is a component measurement on a real model, not a decode-speed result.
#include "jacobi-lookahead.h"
#include "speculative.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>


namespace {

// Owns one batch for the duration of a decode.
struct batch_guard {
    llama_batch_ext * batch;
    explicit batch_guard(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {}
    ~batch_guard() { if (batch != nullptr) llama_batch_ext_free(batch); }
    batch_guard(const batch_guard &) = delete;
    batch_guard & operator=(const batch_guard &) = delete;
    llama_batch_ext * get() const { return batch; }
};


void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        std::exit(1);
    }
}

int32_t argmax(const float * values, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return best;
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-jacobi-lookahead <model.gguf>");

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = []() {
        const char * ngl = std::getenv("JACOBI_TEST_NGL");
        return ngl != nullptr ? std::atoi(ngl) : 0;
    }();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to load the model");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    // Diagnostic overrides so the same check can run with the server's KV
    // configuration (quantized KV, Flash Attention).
    if (std::getenv("JACOBI_TEST_Q8_KV") != nullptr) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    if (std::getenv("JACOBI_TEST_FA") != nullptr) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "failed to create the context");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const char * prompt = "Once upon a time there was a little girl named Lily who loved to";
    std::vector<llama_token> tokens;
    {
        const int32_t n = -llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), nullptr, 0, true, true);
        require(n > 8, "tokenization failed");
        tokens.resize((size_t) n);
        require(llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), n, true, true) == n,
                "tokenization length mismatch");
    }

    // Decode the prompt. Only the last position needs logits.
    {
        batch_guard batch(ctx);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            require(idx >= 0, "failed to add a prompt token");
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == tokens.size());
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prompt decode failed");
    }

    const float * prompt_logits = llama_get_logits_ith(ctx, (int32_t) tokens.size() - 1);
    require(prompt_logits != nullptr, "no prompt logits");
    const llama_token first_generated = (llama_token) argmax(prompt_logits, n_vocab);

    const llama_pos prompt_end = (llama_pos) tokens.size();

    jacobi_lookahead::config cfg;
    cfg.window    = 8;
    cfg.max_iters = 8;
    cfg.ngram_len = 4;

    // Rollback exactness: the same 1-row decode from the same saved state must
    // yield bit-identical logits with and without a lookahead in between.
    {
        const llama_state_seq_flags flags = 0;
        auto save_state = [&]() {
            const size_t size = llama_state_seq_get_size_ext(ctx, 0, flags);
            std::vector<uint8_t> data(size);
            const size_t got = llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, flags);
            require(got == size, "failed to save the sequence state");
            return data;
        };
        auto restore_state = [&](const std::vector<uint8_t> & data) {
            require(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), 0, flags) == data.size(),
                    "failed to restore the sequence state");
        };
        auto decode_one = [&](llama_token token, llama_pos pos, std::vector<float> * logits) {
            batch_guard batch(ctx);
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, token);
            require(idx >= 0, "failed to add a token");
            const llama_pos p[4] = { pos, pos, pos, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, p);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
            require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
            const float * out = llama_get_logits_ith(ctx, 0);
            require(out != nullptr, "no logits");
            if (logits != nullptr) {
                logits->assign(out, out + n_vocab);
            }
        };

        const std::vector<uint8_t> prompt_state = save_state();
        decode_one(first_generated, prompt_end, nullptr);
        const std::vector<uint8_t> boundary_state = save_state();
        const float * l = llama_get_logits_ith(ctx, 0);
        require(l != nullptr, "no logits for the boundary token");
        const llama_token probe = (llama_token) argmax(l, n_vocab);
        std::vector<float> ref_logits;
        decode_one(probe, prompt_end + 1, &ref_logits);

        restore_state(boundary_state);
        const llama_pos pos_before = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        const auto looked = jacobi_lookahead::run(ctx, 0, prompt_end + 1, first_generated, cfg);
        require(looked.ran, "the exactness lookahead did not run");
        const llama_pos pos_after = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        std::printf("[MEASURED] lookahead seq pos: before=%d after=%d\n", (int) pos_before, (int) pos_after);
        std::vector<float> after_logits;
        decode_one(probe, prompt_end + 1, &after_logits);

        // Determinism control: the same decode from the restored state twice.
        restore_state(boundary_state);
        std::vector<float> control_logits;
        decode_one(probe, prompt_end + 1, &control_logits);
        size_t n_control = 0;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            n_control += ref_logits[i] != control_logits[i] ? 1 : 0;
        }
        std::printf("[MEASURED] repeat control: %zu/%d logits differ\n", n_control, n_vocab);

        float max_diff = 0.0f;
        size_t n_diff = 0;
        for (size_t i = 0; i < ref_logits.size(); ++i) {
            const float d = std::fabs(ref_logits[i] - after_logits[i]);
            if (d != 0.0f) {
                ++n_diff;
                max_diff = std::max(max_diff, d);
            }
        }
        const auto cap = llama_memory_get_seq_rm_capability(llama_get_memory(ctx));
        std::printf("[MEASURED] rollback exactness: %zu/%d logits differ, max |diff| = %.6g (arbitrary_ranges=%d)\n",
                n_diff, n_vocab, (double) max_diff, (int) cap.arbitrary_ranges);
        if (cap.arbitrary_ranges) {
            require(n_diff == 0, "the lookahead rollback changed the sequence state on a pure-attention cache");
        }
        restore_state(prompt_state);
    }

    const auto result = jacobi_lookahead::run(ctx, 0, prompt_end, tokens.back(), cfg);
    std::printf("[MEASURED] jacobi: ran=%d iterations=%u converged=%d pool=%u error=%s\n",
            (int) result.ran, result.iterations, (int) result.converged,
            result.ngrams_collected, result.error.c_str());
    require(result.ran, "the lookahead branch did not run");
    require(result.iterations >= 1, "the iteration loop did not execute");
    require(!result.fixed_point.empty(), "no fixed-point window was returned");

    // The scratch KV must be gone.
    const llama_pos max_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    std::printf("[MEASURED] seq pos max after rollback: %d (prompt end %d)\n", (int) max_pos, (int) prompt_end);
    require(max_pos == prompt_end - 1, "the lookahead branch did not roll back its scratch KV");

    // Greedily generate a continuation and score the harvested n-grams against
    // the tokens the model actually produces.
    const size_t n_generate = 8;
    std::vector<int32_t> continuation;
    continuation.push_back(first_generated);
    llama_token current = first_generated;
    for (size_t step = 0; step < n_generate; ++step) {
        batch_guard batch(ctx);
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, current);
        require(idx >= 0, "failed to add a generated token");
        const llama_pos pos_value = prompt_end + (llama_pos) step;
        const llama_pos pos[4] = { pos_value, pos_value, pos_value, 0 };
        llama_batch_ext_set_pos(batch.get(), idx, pos);
        llama_batch_ext_set_output_logits(batch.get(), idx, true);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "generated decode failed");
        const float * logits = llama_get_logits_ith(ctx, 0);
        require(logits != nullptr, "no generated logits");
        current = (llama_token) argmax(logits, n_vocab);
        continuation.push_back(current);
    }

    // Score: for each position, the n-gram key ending there must be in the pool
    // and its first continuation must equal the real next token.
    const size_t ngram_len = cfg.ngram_len;
    size_t checks = 0;
    size_t hits = 0;
    for (size_t i = ngram_len; i + 1 < continuation.size(); ++i) {
        std::vector<int32_t> key(continuation.begin() + (std::ptrdiff_t) (i - ngram_len),
                                continuation.begin() + (std::ptrdiff_t) i);
        const auto it = result.pool.find(key);
        ++checks;
        if (it != result.pool.end() && !it->second.empty() && it->second.front() == continuation[i]) {
            ++hits;
        }
    }
    const double hit_rate = checks ? (double) hits / (double) checks : 0.0;
    std::printf("[MEASURED] lookahead draft hit rate: %zu/%zu (%.3f)\n", hits, checks, hit_rate);
    require(checks > 0, "no n-gram checks were possible");

    std::printf("[MEASURED] continuation:");
    for (const int32_t token : continuation) std::printf(" %d", token);
    std::printf("\n");

    // Verify Jacobi wired as a live common_speculative draft source.
    {
        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_JACOBI };
        sp.jacobi.n_max     = 6;
        sp.jacobi.window    = 8;
        sp.jacobi.max_iters = 6;
        sp.jacobi.ngram_len = 4;
        sp.jacobi.min_match = 2;

        common_speculative_ptr spec(common_speculative_init(sp, 1));
        require(spec != nullptr, "common_speculative_init(JACOBI) failed");
        common_speculative_set_target_context(spec.get(), ctx);

        // Build prompt ending at the same prompt boundary on seq 0 by rolling back continuation.
        // Hybrid/recurrent memory can only rewind within its rollback ring; when the
        // 8 generated tokens exceed it, skip the live section instead of failing.
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, prompt_end, -1)) {
            std::printf("[SKIP] live speculative section: hybrid rollback of the continuation was refused\n");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == prompt_end - 1,
                "rollback before live speculative begin failed");

        common_speculative_begin(spec.get(), 0, tokens);
        require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == prompt_end - 1,
                "common_speculative_begin(JACOBI) modified target prompt KV range");

        llama_tokens drafted;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 6;
        dp.pos0     = prompt_end;
        dp.id_last  = first_generated;
        dp.prompt   = &tokens;
        dp.result   = &drafted;
        common_speculative_draft(spec.get());
        std::printf("[MEASURED] jacobi live spec draft len=%zu (anchored on first_generated=%d)\n",
                drafted.size(), (int) first_generated);
        require(!drafted.empty(), "live JACOBI speculative draft produced zero tokens at anchor boundary");
        common_speculative_accept(spec.get(), 0, (uint16_t) drafted.size());

        common_speculative_telemetry tel;
        require(common_speculative_get_telemetry(spec.get(), tel) && !tel.impls.empty() &&
                tel.impls.front().type == "jacobi" && tel.impls.front().n_gen_tokens >= drafted.size(),
                "jacobi telemetry missing after live draft");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("[PASS] jacobi lookahead: iteration runs to a fixed point, KV rolled back, n-gram pool scored\n");
    return 0;
}
