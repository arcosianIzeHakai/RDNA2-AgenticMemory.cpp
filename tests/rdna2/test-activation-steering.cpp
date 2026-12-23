// Regression test for the activation steering (CAA-style) hook.
//
// The test proves that the steering vector is really added to the residual
// stream inside the forward pass: with a steering vector installed, the
// next-token logits change measurably, and clearing the vector restores the
// original logits.
//
// The model is the small CPU fixture used by the other storage tests.
#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        std::exit(1);
    }
}

// Decodes a fixed prompt and returns the logits of the last position.
// Only the last token requests logits, exactly like a prefill in the server:
// the earlier rows are prompt rows whose KV entries must stay identical to an
// unsteered run.
std::vector<float> decode_prompt(llama_context * ctx, const std::vector<llama_token> & tokens) {
    llama_memory_clear(llama_get_memory(ctx), true);

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
        require(idx >= 0, "failed to add a token to the batch");
        const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
        llama_batch_ext_set_pos(batch.get(), idx, pos);
        llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == tokens.size());
    }

    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    require(rc == 0, "the decode failed");

    const float * logits = llama_get_logits_ith(ctx, (int32_t) tokens.size() - 1);
    require(logits != nullptr, "no logits were produced");

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<float> out((size_t) n_vocab);
    std::memcpy(out.data(), logits, out.size()*sizeof(float));
    return out;
}

// Decodes one additional token at the given position (the first generated
// position) and returns the resulting logits.
std::vector<float> decode_one(llama_context * ctx, llama_token token, llama_pos pos) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, token);
    require(idx >= 0, "failed to add a token to the batch");
    const llama_pos p[4] = { pos, pos, pos, 0 };
    llama_batch_ext_set_pos(batch.get(), idx, p);
    llama_batch_ext_set_output_logits(batch.get(), idx, true);

    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    require(rc == 0, "the decode of the generated token failed");

    const float * logits = llama_get_logits_ith(ctx, 0);
    require(logits != nullptr, "no logits were produced");

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<float> out((size_t) n_vocab);
    std::memcpy(out.data(), logits, out.size()*sizeof(float));
    return out;
}

// The KV state of the sequence, used to prove that the reusable prefix is
// byte-identical with and without steering.
std::vector<uint8_t> sequence_state(llama_context * ctx) {
    const size_t size = llama_state_seq_get_size(ctx, 0);
    require(size > 0, "the sequence state is empty");
    std::vector<uint8_t> data(size);
    const size_t written = llama_state_seq_get_data(ctx, data.data(), size, 0);
    require(written == size, "the sequence state could not be read");
    return data;
}

double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "logit vectors have different sizes");
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, (double) std::fabs(a[i] - b[i]));
    }
    return worst;
}

double l2_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double acc = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) (a[i] - b[i]);
        acc += d*d;
    }
    return std::sqrt(acc);
}

int32_t argmax(const std::vector<float> & v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = (int32_t) i;
    }
    return best;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test-activation-steering <model.gguf>\n");
        return 1;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to load the model");

    const int32_t n_embd  = llama_model_n_embd(model);
    const int32_t n_layer = llama_model_n_layer(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    require(vocab != nullptr, "no vocab");
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    require(n_embd > 0 && n_layer > 1, "unexpected model dimensions");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx          = 256;
    cp.n_batch        = 64;
    cp.n_ubatch       = 64;
    cp.n_threads      = 4;
    cp.n_threads_batch = 4;
    cp.embeddings     = false;

    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "failed to create the context");

    // A fixed, deterministic prompt.
    const char * prompt = "Once upon a time in a small village near the river, there lived";
    std::vector<llama_token> tokens;
    {
        const int32_t n = -llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), nullptr, 0, true, true);
        require(n > 0, "tokenization failed");
        tokens.resize((size_t) n);
        const int32_t written = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), n, true, true);
        require(written == n, "tokenization length mismatch");
    }

    const std::vector<float> base_logits = decode_prompt(ctx, tokens);
    const int32_t base_argmax = argmax(base_logits);

    // A deterministic unit-norm steering vector over the embedding space.
    std::vector<float> steer((size_t) n_embd, 0.0f);
    double norm = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        steer[(size_t) i] = std::sin(0.37f*(float) i) + 0.5f*std::cos(0.11f*(float) i);
        norm += (double) steer[(size_t) i] * (double) steer[(size_t) i];
    }
    norm = std::sqrt(norm);
    for (auto & v : steer) {
        v = (float) (v / norm);
    }

    const int32_t layer    = n_layer / 2;
    const float   strength = 1.0f;

    const int32_t first_generated_pos = (int32_t) tokens.size();
    const llama_token next_token      = (llama_token) argmax(base_logits);

    // 1. Unsteered reference for the generated position.
    const std::vector<uint8_t> base_state = sequence_state(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    decode_prompt(ctx, tokens);
    const std::vector<float> generated_plain = decode_one(ctx, next_token, first_generated_pos);

    // 2. Install the steering. It starts at the first generated position,
    //    exactly like the server does it, so the prompt rows are never steered.
    const int32_t applied = llama_set_activation_steering_range(
            ctx, layer, steer.data(), n_embd, strength, first_generated_pos);
    require(applied == n_embd, "the steering vector was rejected by the runtime");

    // Cache reuse invariant: the prompt prefix and its KV entries must be
    // byte-identical to the unsteered run.
    const std::vector<float> steered_prompt_logits = decode_prompt(ctx, tokens);
    const std::vector<uint8_t> steered_state = sequence_state(ctx);
    const bool prefix_identical = base_state.size() == steered_state.size() &&
            std::memcmp(base_state.data(), steered_state.data(), base_state.size()) == 0;
    std::printf("[MEASURED] prompt KV state identical with steering: %s (%zu bytes)\n",
                prefix_identical ? "yes" : "no", base_state.size());
    require(prefix_identical, "the steering modified the reusable prompt prefix");

    // The prompt logits themselves must be unchanged for the same reason.
    const double prompt_max = max_abs_diff(base_logits, steered_prompt_logits);
    std::printf("[MEASURED] prompt logit delta under steering: max=%.6f\n", prompt_max);
    require(prompt_max < 1e-3, "the steering changed the prompt logits");

    // 3. The generated position must be steered.
    const std::vector<float> generated_steered = decode_one(ctx, next_token, first_generated_pos);
    const double max_diff = max_abs_diff(generated_plain, generated_steered);
    const double l2 = l2_diff(generated_plain, generated_steered);
    std::printf("[MEASURED] generated-position logit delta: max=%.6f l2=%.6f\n", max_diff, l2);
    require(max_diff > 1e-3, "the steering vector did not change the generated position");

    // 4. Clearing the steering must restore the original computation.
    llama_clear_activation_steering(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    decode_prompt(ctx, tokens);
    const std::vector<float> restored_logits = decode_one(ctx, next_token, first_generated_pos);
    const double restore_max = max_abs_diff(generated_plain, restored_logits);
    const double restore_l2  = l2_diff(generated_plain, restored_logits);
    std::printf("[MEASURED] restored logit delta after clear: max=%.6f l2=%.6f\n", restore_max, restore_l2);
    require(restore_max < 1e-3, "clearing the steering did not restore the original logits");

    // A vector with the wrong size must be refused outright.
    std::vector<float> wrong((size_t) (n_embd / 2), 0.1f);
    require(llama_set_activation_steering(ctx, layer, wrong.data(), n_embd / 2, 1.0f) == 0,
            "a wrong-sized steering vector was accepted");
    // An out-of-range layer must be refused.
    require(llama_set_activation_steering(ctx, n_layer + 5, steer.data(), n_embd, 1.0f) == 0,
            "an out-of-range steering layer was accepted");

    // The vocabulary must not change.
    require(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))) == n_vocab, "the vocabulary changed");

    std::printf("[MEASURED] base_argmax=%d generated_argmax=%d\n", base_argmax, argmax(generated_steered));

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("[PASS] activation steering hook: applied to the generated position, prompt prefix byte-identical, cleared cleanly, invalid vectors refused\n");
    return 0;
}
