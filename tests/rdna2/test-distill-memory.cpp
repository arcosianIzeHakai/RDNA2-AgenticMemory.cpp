// 1192 TT-Distill second slice: the O(1) ring wired to a real llama memory.
// Runs the ring against a real context: save/swap/restore/evict through
// llama_memory_seq_*, timed switches, and exact attention output after a
// restore (same prefix -> same logits).
//
// usage: test-distill-memory <model.gguf>
// env: DISTILL_TEST_NGL, DISTILL_TEST_CTX, DISTILL_TEST_UB, DISTILL_TEST_Q8_KV,
//      DISTILL_TEST_FA, DISTILL_TEST_SWITCHES, DISTILL_TEST_PROMPT_TOKENS
#include "common.h"
#include "llama.h"
#include "server-distill-memory.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        std::exit(1);
    }
}

int env_int(const char * name, int fallback) {
    const char * value = std::getenv(name);
    return value != nullptr ? std::atoi(value) : fallback;
}

int32_t argmax(const float * values, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return best;
}

struct logits_probe {
    size_t n_diff = 0;
    double max_abs = 0.0;
    int32_t ref_argmax = -1;
    int32_t got_argmax = -1;
};

logits_probe compare(const std::vector<float> & ref, const std::vector<float> & got) {
    logits_probe out;
    out.ref_argmax = argmax(ref.data(), (int32_t) ref.size());
    out.got_argmax = argmax(got.data(), (int32_t) got.size());
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
        if (ref[i] != got[i]) ++out.n_diff;
        out.max_abs = std::max(out.max_abs, std::fabs(double(ref[i]) - double(got[i])));
    }
    return out;
}

double ns_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::nano>(b - a).count();
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test-distill-memory <model.gguf>\n");
        return 2;
    }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = env_int("DISTILL_TEST_NGL", 0);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to load the model");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) env_int("DISTILL_TEST_CTX", 512);
    cp.n_batch = (uint32_t) env_int("DISTILL_TEST_UB", 64);
    cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 4;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    if (env_int("DISTILL_TEST_Q8_KV", 0) != 0) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    if (env_int("DISTILL_TEST_FA", 0) != 0) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "failed to create the context");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const char * text = "Once upon a time there was a little girl named Lily who loved to read stories about";
    std::vector<llama_token> tokens;
    {
        std::string prompt = text;
        while ((int) prompt.size() < env_int("DISTILL_TEST_PROMPT_TOKENS", 64) * 5) prompt += " the wide green valley and";
        const int32_t n = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
        require(n > 8, "tokenization failed");
        tokens.resize((size_t) n);
        require(llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), n, true, true) == n,
                "tokenization length mismatch");
        const size_t cap = (size_t) std::max(8, env_int("DISTILL_TEST_PROMPT_TOKENS", 64));
        if (tokens.size() > cap) tokens.resize(cap);
    }

    auto process = [&](const std::vector<llama_token> & batch_tokens, llama_pos start, llama_seq_id seq, bool logits) {
        common_batch batch(ctx);
        for (size_t i = 0; i < batch_tokens.size(); ++i) {
            const int32_t idx = batch.add(batch_tokens[i], start + (llama_pos) i, seq, logits && i + 1 == batch_tokens.size());
            require(idx >= 0, "failed to add a token");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
    };
    auto probe_logits = [&]() {
        const float * out = llama_get_logits_ith(ctx, -1);
        require(out != nullptr, "no probe logits");
        return std::vector<float>(out, out + n_vocab);
    };
    auto decode_one = [&](llama_token token, llama_pos pos) {
        process({ token }, pos, 0, true);
        return probe_logits();
    };

    // Live sequence 0 is prefilled with the shared prefix.
    process(tokens, 0, 0, true);
    const llama_pos prefix_end = (llama_pos) tokens.size(); // next position
    const std::vector<float> logits_prefix = probe_logits();
    std::printf("[MEASURED] prompt_n=%zu n_ctx=%u n_ubatch=%u n_seq_max=%u ngl=%d q8_kv=%d fa=%d\n",
            tokens.size(), llama_n_ctx(ctx), llama_n_ubatch(ctx), llama_n_seq_max(ctx), mp.n_gpu_layers,
            env_int("DISTILL_TEST_Q8_KV", 0), env_int("DISTILL_TEST_FA", 0));

    llama_memory_t memory = llama_get_memory(ctx);
    require(memory != nullptr, "context has no memory");

    server_distill::memory_ring ring;
    std::string error;
    require(server_distill::memory_ring::create(memory, 3, 0, 0, ring, error), error.c_str());
    require(ring.valid() && ring.slots() == 3, "ring did not bind");
    require(ring.sequence(0) == 0, "live slot must map to sequence 0");

    // Save context A (the prefix), then advance the live context by one token
    // and save context B.
    const auto save_a_start = std::chrono::steady_clock::now();
    require(ring.save(1, error), error.c_str());
    const auto save_a_end = std::chrono::steady_clock::now();
    const llama_token token_x = (llama_token) argmax(logits_prefix.data(), n_vocab);
    const std::vector<float> logits_x = decode_one(token_x, prefix_end);
    const auto save_b_start = std::chrono::steady_clock::now();
    require(ring.save(2, error), error.c_str());
    const auto save_b_end = std::chrono::steady_clock::now();
    const llama_token token_y = (llama_token) argmax(logits_x.data(), n_vocab);
    const std::vector<float> logits_y = decode_one(token_y, prefix_end + 1);

    // O(1) swaps: only the permutation moves, timed per switch.
    const int switches = std::max(1, env_int("DISTILL_TEST_SWITCHES", 1000));
    std::vector<double> switch_ns;
    switch_ns.reserve((size_t) switches);
    for (int i = 0; i < switches; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        require(ring.swap(1, 2, error), error.c_str());
        const auto end = std::chrono::steady_clock::now();
        switch_ns.push_back(ns_between(begin, end));
    }
    std::sort(switch_ns.begin(), switch_ns.end());
    const size_t slot_a = (switches % 2 == 0) ? 1 : 2;
    const size_t slot_b = slot_a == 1 ? 2 : 1;

    // Restore both saved contexts and prove the attention output is identical.
    const auto restore_a_start = std::chrono::steady_clock::now();
    require(ring.restore(slot_a, error), error.c_str());
    const auto restore_a_end = std::chrono::steady_clock::now();
    const std::vector<float> after_a = decode_one(token_x, prefix_end);

    const auto restore_b_start = std::chrono::steady_clock::now();
    require(ring.restore(slot_b, error), error.c_str());
    const auto restore_b_end = std::chrono::steady_clock::now();
    const std::vector<float> after_b = decode_one(token_y, prefix_end + 1);

    const auto probe_a = compare(logits_x, after_a);
    const auto probe_b = compare(logits_y, after_b);
    std::printf("[MEASURED] switch_ns min=%.0f p50=%.0f p99=%.0f max=%.0f n=%d\n",
            switch_ns.front(), switch_ns[switch_ns.size() / 2], switch_ns[(size_t) (switch_ns.size() * 0.99)],
            switch_ns.back(), switches);
    std::printf("[MEASURED] save_a_ms=%.3f save_b_ms=%.3f restore_a_ms=%.3f restore_b_ms=%.3f\n",
            ns_between(save_a_start, save_a_end) / 1e6, ns_between(save_b_start, save_b_end) / 1e6,
            ns_between(restore_a_start, restore_a_end) / 1e6, ns_between(restore_b_start, restore_b_end) / 1e6);
    std::printf("[MEASURED] extents after restore: A pos=[%d,%d] B pos=[%d,%d] prefix_end=%d\n",
            (int) ring.pos_min(slot_a), (int) ring.pos_max(slot_a),
            (int) ring.pos_min(slot_b), (int) ring.pos_max(slot_b), (int) prefix_end);
    std::printf("[MEASURED] attention output A: %zu/%zu logits differ max|diff|=%.6g argmax %d/%d\n",
            probe_a.n_diff, logits_x.size(), probe_a.max_abs, probe_a.ref_argmax, probe_a.got_argmax);
    std::printf("[MEASURED] attention output B: %zu/%zu logits differ max|diff|=%.6g argmax %d/%d\n",
            probe_b.n_diff, logits_y.size(), probe_b.max_abs, probe_b.ref_argmax, probe_b.got_argmax);

    // Eviction goes through the real memory too, and the live slot is refused.
    require(!ring.evict(0, error), "evicting the live sequence must be refused");
    require(ring.evict(slot_a, error), error.c_str());
    require(ring.pos_max(slot_a) < 0, "evicted slot still holds positions");

    require(probe_a.n_diff == 0, "restored context A did not reproduce its attention output");
    require(probe_b.n_diff == 0, "restored context B did not reproduce its attention output");
    std::printf("[PASS] distill_memory switches=%d swaps=%llu exact_output=true\n",
            switches, (unsigned long long) ring.swaps());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
