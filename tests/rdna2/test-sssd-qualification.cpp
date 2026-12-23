// SSSD qualification: greedy equivalence, per-token KLD, top-1 agreement and
// exact one-row rollback after rejected drafts, driven through the same
// draft / verify / accept / rollback sequence the server uses.
//
// Two contexts are decoded from the same prompt: the no-speculation arm
// decodes one token at a time and records the full logits of every step; the
// SSSD arm drafts with common_speculative, verifies the draft batch, accepts
// greedily with the server's sampler helper and, when the verify suffix cannot
// be removed exactly, restores a PARTIAL_ONLY checkpoint and replays the
// accepted prefix - exactly the server's rollback path. If that path is exact,
// both arms produce identical tokens and identical per-position distributions.
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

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

// KL(base || got) over the softmax of both rows, plus the top-1 agreement.
double row_kld(const std::vector<float> & base, const std::vector<float> & got, bool * top1) {
    const int32_t n = (int32_t) base.size();
    if (top1 != nullptr) *top1 = argmax(base.data(), n) == argmax(got.data(), n);
    auto log_softmax = [n](const std::vector<float> & v) {
        std::vector<double> out((size_t) n);
        double mx = v[0];
        for (int32_t i = 1; i < n; ++i) mx = std::max<double>(mx, v[i]);
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) sum += std::exp(double(v[i]) - mx);
        const double lse = mx + std::log(sum);
        for (int32_t i = 0; i < n; ++i) out[(size_t) i] = double(v[i]) - lse;
        return out;
    };
    const std::vector<double> lb = log_softmax(base);
    const std::vector<double> lg = log_softmax(got);
    double kld = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double p = std::exp(lb[(size_t) i]);
        if (p > 0.0) kld += p * (lb[(size_t) i] - lg[(size_t) i]);
    }
    return kld;
}

struct arm_result {
    std::vector<llama_token> tokens;
    std::vector<std::vector<float>> logits; // per generated token, the row it was sampled from
    double ms = 0.0;
};

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-sssd-qualification <model.gguf>");

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = []() {
        const char * ngl = std::getenv("SSSD_TEST_NGL");
        return ngl != nullptr ? std::atoi(ngl) : 0;
    }();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to load the model");

    const int n_ctx = []() {
        const char * v = std::getenv("SSSD_TEST_CTX");
        return v != nullptr ? std::max(256, std::atoi(v)) : 1024;
    }();
    const int n_batch = []() {
        const char * v = std::getenv("SSSD_TEST_BATCH");
        return v != nullptr ? std::max(128, std::atoi(v)) : 128;
    }();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    const int kv = []() {
        const char * v = std::getenv("SSSD_TEST_Q8_KV");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    const bool fa = []() {
        const char * v = std::getenv("SSSD_TEST_FA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (kv != 0) {
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
    }
    if (fa) {
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    auto make_context = [&]() {
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr && kv != 0 && std::getenv("SSSD_TEST_Q8_KV") == nullptr) {
            cp.type_k = GGML_TYPE_F16;
            cp.type_v = GGML_TYPE_F16;
            ctx = llama_init_from_model(model, cp);
            std::printf("[MEASURED] q8_0 KV unavailable for this model, using f16 KV\n");
        }
        return ctx;
    };
    llama_context * ctx_base = make_context();
    require(ctx_base != nullptr, "failed to create the baseline context");
    llama_context * ctx_sssd = make_context();
    require(ctx_sssd != nullptr, "failed to create the SSSD context");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // A repetitive prompt gives the suffix-array drafter real matches. It ends
    // mid-sentence so the longest suffix match has a deterministic
    // continuation the target will accept. SSSD_TEST_PROMPT=prose switches to a
    // prompt whose continuation the drafter mostly gets wrong, which exercises
    // the rejected-draft rollback path.
    const bool prose_prompt = []() {
        const char * v = std::getenv("SSSD_TEST_PROMPT");
        return v != nullptr && std::strcmp(v, "prose") == 0;
    }();
    // SSSD_TEST_PROMPT_FILE feeds a saved workload (for example an agent
    // replay transcript) through the same equivalence and rollback checks.
    std::string prompt_file_text;
    if (const char * prompt_file = std::getenv("SSSD_TEST_PROMPT_FILE"); prompt_file != nullptr) {
        std::ifstream in(prompt_file, std::ios::binary);
        require(in.good(), "prompt file could not be opened");
        prompt_file_text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        require(!prompt_file_text.empty(), "prompt file is empty");
    }
    const char * prompt = !prompt_file_text.empty()
            ? prompt_file_text.c_str()
            : prose_prompt
            ? "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "Once upon a time"
            : "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy dog. "
              "The quick brown fox jumps over the lazy";
    llama_tokens prompt_tokens;
    {
        const int32_t n = -llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), nullptr, 0, true, true);
        require(n > 8, "tokenization failed");
        prompt_tokens.resize((size_t) n);
        require(llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), prompt_tokens.data(), n, true, true) == n,
                "tokenization length mismatch");
    }

    const int n_generate = []() {
        const char * v = std::getenv("SSSD_TEST_N_GEN");
        return v != nullptr ? std::atoi(v) : 48;
    }();

    common_params_sampling sparams;
    sparams.seed     = 42;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sparams.top_k    = 1;
    sparams.temp     = 0.0f;

    auto decode_prompt = [&](llama_context * ctx) {
        common_batch batch(ctx);
        for (size_t i = 0; i < prompt_tokens.size(); ++i) {
            batch.add(prompt_tokens[i], (llama_pos) i, 0, i + 1 == prompt_tokens.size());
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prompt decode failed");
    };
    auto decode_batch = [&](llama_context * ctx, common_batch & batch) {
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };
    auto row = [&](llama_context * ctx, int32_t idx) {
        const float * values = llama_get_logits_ith(ctx, idx);
        require(values != nullptr, "missing logits row");
        return std::vector<float>(values, values + n_vocab);
    };
    auto save_state = [&](llama_context * ctx, llama_state_seq_flags flags) {
        const size_t size = llama_state_seq_get_size_ext(ctx, 0, flags);
        std::vector<uint8_t> data(size);
        if (size == 0) return data;
        require(llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, flags) == size,
                "failed to save the sequence state");
        return data;
    };
    auto restore_state = [&](llama_context * ctx, const std::vector<uint8_t> & data, llama_state_seq_flags flags) {
        require(llama_state_seq_set_data_ext(ctx, data.data(), data.size(), 0, flags) == data.size(),
                "failed to restore the sequence state");
    };

    decode_prompt(ctx_base);
    decode_prompt(ctx_sssd);
    const std::vector<uint8_t> boundary_partial = save_state(ctx_sssd, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    // ---- no-speculation arm -------------------------------------------------
    arm_result baseline;
    {
        common_sampler_ptr smpl(common_sampler_init(model, sparams));
        require(smpl != nullptr, "failed to init the baseline sampler");
        const auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < n_generate; ++step) {
            const llama_token token = common_sampler_sample(smpl.get(), ctx_base, -1);
            baseline.logits.push_back(row(ctx_base, -1));
            baseline.tokens.push_back(token);
            common_sampler_accept(smpl.get(), token, true);
            common_batch batch(ctx_base);
            batch.add(token, (llama_pos) prompt_tokens.size() + step, 0, true);
            require(decode_batch(ctx_base, batch), "baseline decode failed");
        }
        baseline.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- SSSD arm -----------------------------------------------------------
    arm_result sssd;
    struct rollback_probe {
        bool   performed = false;
        bool   top1_match = false;
        size_t n_diff = 0;
        double max_abs = 0.0;
    };
    std::vector<rollback_probe> probes;
    size_t n_rollbacks = 0;
    size_t n_drafts = 0;
    size_t n_accepted_drafts = 0;

    {
        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_SSSD };
        sp.sssd.n_max     = 12;
        sp.sssd.min_match = 2;
        common_speculative_ptr spec(common_speculative_init(sp, 1));
        require(spec != nullptr, "failed to init SSSD");
        common_speculative_set_target_context(spec.get(), ctx_sssd);
        common_speculative_begin(spec.get(), 0, prompt_tokens);

        common_sampler_ptr smpl(common_sampler_init(model, sparams));
        require(smpl != nullptr, "failed to init the SSSD sampler");

        llama_tokens all = prompt_tokens;
        std::vector<float> id_last_logits = row(ctx_sssd, -1);
        llama_token id_last = common_sampler_sample(smpl.get(), ctx_sssd, -1);

        const auto t0 = std::chrono::steady_clock::now();
        while ((int) sssd.tokens.size() < n_generate) {
            llama_tokens drafted;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max    = std::min<int32_t>(12, n_generate - (int) sssd.tokens.size());
            dp.pos0     = llama_memory_seq_pos_max(llama_get_memory(ctx_sssd), 0) + 1;
            dp.id_last  = id_last;
            dp.prompt   = &all;
            dp.result   = &drafted;
            common_speculative_draft(spec.get());

            if (drafted.empty()) {
                sssd.logits.push_back(id_last_logits);
                sssd.tokens.push_back(id_last);
                all.push_back(id_last);
                common_sampler_accept(smpl.get(), id_last, true);
                common_batch batch(ctx_sssd);
                batch.add(id_last, dp.pos0, 0, true);
                require(decode_batch(ctx_sssd, batch), "single-token decode failed");
                id_last_logits = row(ctx_sssd, -1);
                id_last = common_sampler_sample(smpl.get(), ctx_sssd, -1);
                continue;
            }

            n_drafts += drafted.size();
            const llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_sssd), 0) + 1;
            const std::vector<uint8_t> verify_ckpt = save_state(ctx_sssd, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            const llama_pos ckpt_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_sssd), 0);

            common_batch batch(ctx_sssd);
            std::vector<int32_t> idxs;
            idxs.push_back(batch.add(id_last, pos, 0, true));
            for (size_t i = 0; i < drafted.size(); ++i) {
                idxs.push_back(batch.add(drafted[i], pos + 1 + (llama_pos) i, 0, true));
            }
            require(common_speculative_process(spec.get(), batch), "spec process failed");
            require(decode_batch(ctx_sssd, batch), "verify decode failed");

            common_sampler_ptr smpl_save(common_sampler_clone(smpl.get()));
            const std::vector<llama_token> accepted =
                    common_sampler_sample_and_accept_n(smpl.get(), ctx_sssd, idxs, drafted, false);
            require(!accepted.empty(), "verify accepted nothing");

            const size_t g_before = sssd.tokens.size();

            // The verify rows are id_last at idxs[0] and draft i at idxs[i+1].
            // accepted[0] is the continuation after id_last, so the generated
            // sequence gains id_last plus accepted[0..A-2]; accepted.back() is
            // the next id_last and is not yet in the KV.
            sssd.logits.push_back(id_last_logits);
            sssd.tokens.push_back(id_last);
            for (size_t i = 1; i < accepted.size(); ++i) {
                if ((int) sssd.tokens.size() >= n_generate) break;
                // accepted[i-1] = t(g+i) was sampled at row idxs[i-1].
                sssd.logits.push_back(row(ctx_sssd, idxs[i - 1]));
                sssd.tokens.push_back(accepted[i - 1]);
            }
            n_accepted_drafts += accepted.size() - 1;
            const std::vector<float> next_id_last_logits = row(ctx_sssd, idxs[accepted.size() - 1]);

            // Keep the accepted prefix, drop the rest of the verify batch. A
            // suffix removal the memory can do exactly is the fast path;
            // otherwise restore the PARTIAL_ONLY checkpoint and replay the
            // accepted prefix, which is the server's checkpoint path.
            const bool suffix_removable =
                    llama_memory_can_seq_rm(llama_get_memory(ctx_sssd), 0, pos + (llama_pos) accepted.size(), -1);
            if (suffix_removable) {
                if (llama_memory_seq_pos_max(llama_get_memory(ctx_sssd), 0) >= pos + (llama_pos) accepted.size()) {
                    require(llama_memory_seq_rm(llama_get_memory(ctx_sssd), 0, pos + (llama_pos) accepted.size(), -1),
                            "fast suffix removal failed");
                }
            } else {
                ++n_rollbacks;
                restore_state(ctx_sssd, verify_ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                require(llama_memory_seq_rm(llama_get_memory(ctx_sssd), 0, ckpt_pos_max + 1, -1),
                        "suffix removal after rejected drafts was refused");
                require(llama_memory_seq_pos_max(llama_get_memory(ctx_sssd), 0) == ckpt_pos_max,
                        "rollback position mismatch after rejected drafts");
                common_sampler_copy(smpl_save.get(), smpl.get());

                // One-row probe after the rejected drafts: from the rolled-back
                // state, decoding id_last at pos must reproduce the no-spec
                // distribution for token g_before + 1.
                if (g_before + 1 < baseline.logits.size()) {
                    rollback_probe probe;
                    probe.performed = true;
                    const std::vector<uint8_t> probe_ckpt = save_state(ctx_sssd, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    common_batch probe_batch(ctx_sssd);
                    const int32_t probe_idx = probe_batch.add(id_last, pos, 0, true);
                    require(decode_batch(ctx_sssd, probe_batch), "rollback probe decode failed");
                    const std::vector<float> probe_logits = row(ctx_sssd, probe_idx);
                    probe.top1_match = argmax(probe_logits.data(), (int32_t) probe_logits.size()) ==
                            argmax(baseline.logits[g_before + 1].data(), (int32_t) baseline.logits[g_before + 1].size());
                    for (size_t i = 0; i < probe_logits.size(); ++i) {
                        if (probe_logits[i] != baseline.logits[g_before + 1][i]) ++probe.n_diff;
                        probe.max_abs = std::max(probe.max_abs,
                                std::fabs(double(probe_logits[i]) - double(baseline.logits[g_before + 1][i])));
                    }
                    probes.push_back(probe);
                    restore_state(ctx_sssd, probe_ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    require(llama_memory_seq_rm(llama_get_memory(ctx_sssd), 0, pos, -1),
                            "probe row removal was refused");
                }

                // Replay the accepted prefix so the KV is exactly the state the
                // fast path would have kept: id_last at pos, accepted[0..A-2]
                // at pos+1..pos+A-1.
                {
                    common_batch replay(ctx_sssd);
                    replay.add(id_last, pos, 0, true);
                    for (size_t i = 0; i + 1 < accepted.size(); ++i) {
                        replay.add(accepted[i], pos + 1 + (llama_pos) i, 0, true);
                    }
                    require(decode_batch(ctx_sssd, replay), "accepted-prefix replay failed");
                }
            }

            all.insert(all.end(), accepted.begin(), accepted.begin() + (std::ptrdiff_t) (accepted.size() - 1));
            id_last_logits = next_id_last_logits;
            id_last = accepted.back();
            common_speculative_accept(spec.get(), 0, (uint16_t) (accepted.size() - 1));
        }
        sssd.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // ---- comparison ---------------------------------------------------------
    size_t n_token_diff = 0;
    size_t first_divergence = std::min(sssd.tokens.size(), baseline.tokens.size());
    for (size_t i = 0; i < std::min(sssd.tokens.size(), baseline.tokens.size()); ++i) {
        if (sssd.tokens[i] != baseline.tokens[i]) {
            ++n_token_diff;
            if (i < first_divergence) first_divergence = i;
        }
    }

    double kld_sum = 0.0, kld_max = 0.0;
    size_t top1_hits = 0, n_kld = 0;
    for (size_t i = 0; i < std::min(sssd.logits.size(), baseline.logits.size()); ++i) {
        bool top1 = false;
        const double kld = row_kld(baseline.logits[i], sssd.logits[i], &top1);
        kld_sum += kld;
        kld_max = std::max(kld_max, kld);
        top1_hits += top1 ? 1 : 0;
        ++n_kld;
    }

    double margin = -1.0;
    if (first_divergence < baseline.logits.size()) {
        const auto & row_ref = baseline.logits[first_divergence];
        std::vector<float> sorted = row_ref;
        std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
        margin = double(sorted[0]) - double(sorted[1]);
    }

    std::printf("[MEASURED] config: KV type id=%d flash attention=%d ngl=%d n_gen=%d\n",
            kv, (int) fa, (int) mp.n_gpu_layers, n_generate);
    std::printf("[MEASURED] without SSSD: %.1f ms, %.2f tok/s\n",
            baseline.ms, baseline.ms > 0 ? 1000.0 * baseline.tokens.size() / baseline.ms : 0.0);
    std::printf("[MEASURED] with SSSD:    %.1f ms, %.2f tok/s\n",
            sssd.ms, sssd.ms > 0 ? 1000.0 * sssd.tokens.size() / sssd.ms : 0.0);
    std::printf("[MEASURED] drafts=%zu accepted_drafts=%zu rollbacks=%zu\n",
            n_drafts, n_accepted_drafts, n_rollbacks);
    std::printf("[MEASURED] partial checkpoint bytes: %zu\n", boundary_partial.size());
    std::printf("[MEASURED] greedy equivalence: %zu/%zu tokens differ, first divergence=%zu\n",
            n_token_diff, std::min(sssd.tokens.size(), baseline.tokens.size()), first_divergence);
    if (n_token_diff > 0) {
        std::printf("[MEASURED] first divergence at token %zu: baseline=%d sssd=%d, baseline top-2 margin=%.6g\n",
                first_divergence, (int) baseline.tokens[first_divergence],
                (int) sssd.tokens[first_divergence], margin);
    }
    std::printf("[MEASURED] KLD vs no-spec over %zu aligned rows: mean=%.3e max=%.3e, top-1 agreement=%zu/%zu (%.4f)\n",
            n_kld, n_kld ? kld_sum / double(n_kld) : 0.0, kld_max, top1_hits, n_kld,
            n_kld ? double(top1_hits) / double(n_kld) : 0.0);
    for (size_t i = 0; i < probes.size(); ++i) {
        if (probes[i].performed) {
            std::printf("[MEASURED] rollback probe %zu: %zu/%d logits differ, max |diff| = %.6g\n",
                    i, probes[i].n_diff, n_vocab, probes[i].max_abs);
        }
    }
    if (!probes.empty()) {
        // On CPU the probe must reproduce the no-spec row bit for bit. On a GPU
        // the restored KV was itself produced by multi-row verify batches whose
        // GEMM accumulation order differs from the no-spec single-row decodes,
        // so small numerical differences are expected; the top-1 token must
        // still agree.
        const size_t top1_bad = (size_t) std::count_if(probes.begin(), probes.end(),
                [](const rollback_probe & p) { return p.performed && !p.top1_match; });
        require(top1_bad == 0, "one-row probe after a rejected draft changed the top-1 token");
        if (mp.n_gpu_layers == 0) {
            const size_t exact_bad = (size_t) std::count_if(probes.begin(), probes.end(),
                    [](const rollback_probe & p) { return p.performed && p.n_diff != 0; });
            require(exact_bad == 0, "one-row probe after a rejected draft did not match the no-spec state on CPU");
        }
    }
    require(n_token_diff == 0, "greedy SSSD output differs from no-spec output");

    llama_free(ctx_base);
    llama_free(ctx_sssd);
    llama_model_free(model);
    llama_backend_free();

    std::printf("[PASS] SSSD qualification probes completed\n");
    return 0;
}
