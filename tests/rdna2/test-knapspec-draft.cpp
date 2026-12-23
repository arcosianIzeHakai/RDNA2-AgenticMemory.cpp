#include "llama.h"
#include "common.h"
#include "knapspec.h"
#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "test-knapspec-draft FAILED: %s\n", msg);
        std::exit(1);
    }
}

int32_t argmax(const float * v, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "logit size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

} // namespace

int main(int argc, char ** argv) {
    require(argc == 2, "usage: test-knapspec-draft <model.gguf>");

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    require(model != nullptr, "failed loading test model");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_layer = llama_model_n_layer(model);
    require(n_layer >= 4, "expected model with >= 4 layers");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 512;
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    llama_context * ctx = llama_init_from_model(model, cparams);
    require(ctx != nullptr, "failed creating context");

    const std::string prompt_text = "Once upon a time there was a little robot who wanted to learn math.";
    std::vector<llama_token> prompt(128);
    int n_tok = llama_tokenize(vocab, prompt_text.c_str(), int32_t(prompt_text.size()),
                               prompt.data(), int32_t(prompt.size()), true, true);
    require(n_tok >= 8, "expected prompt >= 8 tokens");
    prompt.resize(size_t(n_tok));

    // Evaluate prefix prompt except last token, so we can test 1-token step variants cleanly.
    auto decode_slice = [&](const std::vector<llama_token> & toks, llama_pos pos0, std::vector<float> * logits_out) {
        llama_batch batch = llama_batch_init(int32_t(toks.size()), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.token[i]    = toks[i];
            batch.pos[i]      = pos0 + llama_pos(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]   = (i + 1 == toks.size()) ? 1 : 0;
        }
        batch.n_tokens = int32_t(toks.size());
        const int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        require(rc == 0, "llama_decode failed");
        if (logits_out) {
            const float * l = llama_get_logits_ith(ctx, int32_t(toks.size()) - 1);
            require(l != nullptr, "missing logits");
            logits_out->assign(l, l + n_vocab);
        }
    };

    const llama_pos p_anchor = llama_pos(prompt.size() - 1);
    const llama_token anchor_tok = prompt.back();
    std::vector<llama_token> prefix(prompt.begin(), prompt.end() - 1);
    decode_slice(prefix, 0, nullptr);

    // 1. Baseline full-model logits at p_anchor
    std::vector<float> logits_base;
    decode_slice({anchor_tok}, p_anchor, &logits_base);
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, p_anchor, -1), "rollback baseline failed");

    // 2. Skip non-boundary attention layers -> logits must shift
    std::vector<uint8_t> skip_attn(size_t(n_layer), 0);
    std::vector<uint8_t> skip_mlp(size_t(n_layer), 0);
    for (int32_t il = 1; il + 1 < n_layer; ++il) {
        skip_attn[size_t(il)] = 1;
    }
    require(llama_set_knapspec_skip_mask(ctx, skip_attn.data(), skip_mlp.data(), n_layer) == n_layer,
            "set skip_attn failed");
    std::vector<float> logits_no_attn;
    decode_slice({anchor_tok}, p_anchor, &logits_no_attn);
    require(max_abs_diff(logits_base, logits_no_attn) > 1e-3f, "skip_attn did not alter logits");
    llama_clear_knapspec_skip_mask(ctx);
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, p_anchor, -1), "rollback skip_attn failed");

    // 3. Skip non-boundary MLP layers -> logits must differ from both baseline and skip_attn
    std::fill(skip_attn.begin(), skip_attn.end(), 0);
    for (int32_t il = 1; il + 1 < n_layer; ++il) {
        skip_mlp[size_t(il)] = 1;
    }
    require(llama_set_knapspec_skip_mask(ctx, skip_attn.data(), skip_mlp.data(), n_layer) == n_layer,
            "set skip_mlp failed");
    std::vector<float> logits_no_mlp;
    decode_slice({anchor_tok}, p_anchor, &logits_no_mlp);
    require(max_abs_diff(logits_base, logits_no_mlp) > 1e-3f, "skip_mlp did not alter logits");
    require(max_abs_diff(logits_no_attn, logits_no_mlp) > 1e-3f, "decoupled attn vs mlp skip should differ");
    llama_clear_knapspec_skip_mask(ctx);
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, p_anchor, -1), "rollback skip_mlp failed");

    // 4. Cleared mask restores exact baseline logits
    std::vector<float> logits_restored;
    decode_slice({anchor_tok}, p_anchor, &logits_restored);
    require(max_abs_diff(logits_base, logits_restored) < 1e-5f, "clear_knapspec_skip_mask did not restore baseline");
    const llama_token expected_next = argmax(logits_base.data(), n_vocab);

    // 5. Hardware depth profiling at two distinct depths preserves KV cache
    knapspec::depth_sample sample1;
    std::string cal_err;
    require(knapspec::measure_depth_profile(ctx, 0, p_anchor + 1, expected_next, sample1, &cal_err),
            "measure_depth_profile depth 1 failed");
    require(sample1.measured && sample1.full_pass_ms > 0.0, "invalid sample1 measurements");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == p_anchor,
            "calibration leaked KV tokens at depth 1");

    // Grow KV depth and recalibrate
    std::vector<llama_token> filler(120, anchor_tok);
    decode_slice(filler, p_anchor + 1, nullptr);
    const llama_pos deep_pos = p_anchor + 1 + llama_pos(filler.size());
    knapspec::depth_sample sample2;
    require(knapspec::measure_depth_profile(ctx, 0, deep_pos, expected_next, sample2, &cal_err),
            "measure_depth_profile depth 2 failed");
    require(sample2.kv_depth > sample1.kv_depth, "expected larger kv_depth on second sample");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == deep_pos - 1,
            "calibration leaked KV tokens at depth 2");

    // 6. Decoupled 0/1 knapsack behavior verification:
    // High attn cost -> drops more Attention than MLP; High MLP cost -> drops more MLP than Attention.
    knapspec::depth_sample synth_attn_heavy = sample1;
    synth_attn_heavy.full_attn_ms_per_layer = 5.0;
    synth_attn_heavy.mlp_ms_per_layer       = 0.5;
    synth_attn_heavy.full_pass_ms           = double(n_layer) * (5.0 + 0.5);
    const auto plan_attn_heavy = knapspec::solve_decoupled_knapsack(model, synth_attn_heavy, 0.45);
    require(plan_attn_heavy.valid && plan_attn_heavy.kept_attn_count < plan_attn_heavy.kept_mlp_count,
            "expected attn-heavy knapsack to drop more attention layers");

    knapspec::depth_sample synth_mlp_heavy = sample1;
    synth_mlp_heavy.full_attn_ms_per_layer = 0.5;
    synth_mlp_heavy.mlp_ms_per_layer       = 5.0;
    synth_mlp_heavy.full_pass_ms           = double(n_layer) * (0.5 + 5.0);
    const auto plan_mlp_heavy = knapspec::solve_decoupled_knapsack(model, synth_mlp_heavy, 0.45);
    require(plan_mlp_heavy.valid && plan_mlp_heavy.kept_mlp_count < plan_mlp_heavy.kept_attn_count,
            "expected mlp-heavy knapsack to drop more mlp layers");

    // 7. End-to-end COMMON_SPECULATIVE_TYPE_KNAPSPEC draft + rollback verification
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_KNAPSPEC };
    sp.knapspec.n_max = 4;
    sp.knapspec.budget_ratio = 0.55;
    common_speculative * spec = common_speculative_init(sp, 1);
    require(spec != nullptr, "common_speculative_init failed");
    common_speculative_set_target_context(spec, ctx);

    llama_tokens full_hist = prompt;
    full_hist.insert(full_hist.end(), filler.begin(), filler.end());
    common_speculative_begin(spec, 0, full_hist);

    llama_tokens drafted;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.n_max    = 4;
    dp.pos0     = deep_pos;
    dp.id_last  = expected_next;
    dp.prompt   = &full_hist;
    dp.result   = &drafted;

    common_speculative_draft(spec);
    require(!drafted.empty() && drafted.size() <= 4, "knapspec drafted 0 tokens or exceeded n_max");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == deep_pos - 1,
            "knapspec draft left unrolled-back KV tokens");

    common_speculative_knapspec_telemetry ktel;
    require(common_speculative_get_knapspec_telemetry(spec, 0, ktel), "missing knapspec telemetry");
    require(ktel.enabled && ktel.active_plan.valid && !ktel.calibration_history.empty(),
            "knapspec telemetry missing active plan or calibration history");
    require(ktel.active_plan.kept_attn_count < ktel.active_plan.total_attn_count ||
            ktel.active_plan.kept_mlp_count < ktel.active_plan.total_mlp_count,
            "knapspec plan did not skip any attention or mlp subblocks under budget");

    // Verify full target logits at deep_pos match clean un-skipped target pass after draft rollback
    std::vector<float> logits_after_draft;
    decode_slice({expected_next}, deep_pos, &logits_after_draft);
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, deep_pos, -1), "cleanup rollback failed");
    std::vector<float> logits_clean_deep;
    decode_slice({expected_next}, deep_pos, &logits_clean_deep);
    require(max_abs_diff(logits_after_draft, logits_clean_deep) < 1e-5f,
            "knapspec draft polluted target KV or left skip mask active");

    std::printf(
        "test-knapspec-draft PASSED: n_layer=%d full=%.3fms attn=%.3fms mlp=%.3fms kept_attn=%u/%u kept_mlp=%u/%u drafted=%zu\n",
        n_layer,
        ktel.active_plan.full_pass_ms,
        ktel.active_plan.sample.full_attn_ms_per_layer,
        ktel.active_plan.sample.mlp_ms_per_layer,
        ktel.active_plan.kept_attn_count,
        ktel.active_plan.total_attn_count,
        ktel.active_plan.kept_mlp_count,
        ktel.active_plan.total_mlp_count,
        drafted.size());

    common_speculative_free(spec);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
