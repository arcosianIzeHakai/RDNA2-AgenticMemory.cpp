#include "knapspec.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace knapspec {

namespace {

int32_t argmax(const float * values, int32_t n) {
    int32_t best = 0;
    float best_val = values[0];
    for (int32_t i = 1; i < n; ++i) {
        if (values[i] > best_val) {
            best_val = values[i];
            best = i;
        }
    }
    return best;
}

bool capture_partial_ckpt(
        llama_context * ctx,
        llama_seq_id    seq_id,
        bool          & need_ckpt,
        std::vector<uint8_t> & ckpt,
        std::string   * error) {
    auto * mem = llama_get_memory(ctx);
    if (!mem) {
        if (error) *error = "missing sequence memory";
        return false;
    }
    const auto cap = llama_memory_get_seq_rm_capability(mem);
    need_ckpt = !cap.arbitrary_ranges;
    if (!need_ckpt) {
        ckpt.clear();
        return true;
    }
    const size_t sz = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (sz == 0) {
        if (error) *error = "hybrid/recurrent partial checkpoint unavailable";
        return false;
    }
    ckpt.resize(sz);
    const size_t got = llama_state_seq_get_data_ext(
            ctx, ckpt.data(), ckpt.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (got == 0) {
        if (error) *error = "failed capturing partial checkpoint";
        return false;
    }
    ckpt.resize(got);
    return true;
}

bool rollback_state(
        llama_context * ctx,
        llama_seq_id    seq_id,
        llama_pos       start_pos,
        bool            need_ckpt,
        const std::vector<uint8_t> & ckpt) {
    auto * mem = llama_get_memory(ctx);
    if (!mem) {
        return false;
    }
    if (need_ckpt && !ckpt.empty()) {
        const size_t restored = llama_state_seq_set_data_ext(
                ctx, ckpt.data(), ckpt.size(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (restored != ckpt.size()) {
            return false;
        }
    }
    // No seq_pos_max shortcut: on hybrid memory it is the min over the
    // sub-caches, so the restored recurrent cache can hide attention rows
    // beyond start_pos. seq_rm succeeds when no row is in range.
    return llama_memory_seq_rm(mem, seq_id, start_pos, -1);
}

struct batch_guard {
    llama_batch_ext * batch = nullptr;
    explicit batch_guard(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {}
    ~batch_guard() {
        if (batch) {
            llama_batch_ext_free(batch);
        }
    }
    batch_guard(const batch_guard &) = delete;
    batch_guard & operator=(const batch_guard &) = delete;
};

// Always clears any installed skip mask and rolls back scratch tokens on exit.
struct knapspec_scope_guard {
    llama_context * ctx = nullptr;
    llama_seq_id    seq_id = 0;
    llama_pos       start_pos = 0;
    bool            need_ckpt = false;
    const std::vector<uint8_t> * ckpt = nullptr;

    ~knapspec_scope_guard() {
        if (ctx) {
            llama_clear_knapspec_skip_mask(ctx);
            rollback_state(ctx, seq_id, start_pos, need_ckpt, ckpt ? *ckpt : std::vector<uint8_t>{});
        }
    }
};

bool decode_one(llama_context * ctx, llama_seq_id seq_id, llama_pos pos, llama_token tok,
        double & elapsed_ms, llama_token * next_tok = nullptr, int32_t n_vocab = 0) {
    batch_guard bg(ctx);
    if (!bg.batch) {
        return false;
    }
    const int32_t idx = llama_batch_ext_add_token(bg.batch, seq_id, tok);
    if (idx < 0) {
        return false;
    }
    const llama_pos p[4] = { pos, pos, pos, 0 };
    llama_batch_ext_set_pos(bg.batch, idx, p);
    llama_batch_ext_set_output_logits(bg.batch, idx, next_tok != nullptr);
    const int64_t t0 = ggml_time_us();
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bg.batch);
    llama_synchronize(ctx);
    const int64_t t1 = ggml_time_us();
    elapsed_ms = double(std::max<int64_t>(t1 - t0, 1)) / 1000.0;
    if (rc != 0) {
        return false;
    }
    if (next_tok && n_vocab > 0) {
        const float * logits = llama_get_logits_ith(ctx, 0);
        if (!logits) {
            return false;
        }
        *next_tok = argmax(logits, n_vocab);
    }
    return true;
}

// Measures steady-state single-token compute latency by firing two single-token
// decodes when `n_ctx` allows, taking the second token's timing (graph reuse, no rebuild),
// then rolling back `[start_pos, -1)`.
bool timed_probe(
        llama_context * ctx,
        llama_seq_id    seq_id,
        llama_pos       start_pos,
        llama_token     anchor_token,
        bool            need_ckpt,
        const std::vector<uint8_t> & ckpt,
        double        & out_ms) {
    const llama_pos n_ctx = (llama_pos) llama_n_ctx(ctx);
    double ms0 = 0.0;
    double ms1 = 0.0;
    if (!decode_one(ctx, seq_id, start_pos, anchor_token, ms0)) {
        rollback_state(ctx, seq_id, start_pos, need_ckpt, ckpt);
        return false;
    }
    if (start_pos + 1 < n_ctx) {
        if (decode_one(ctx, seq_id, start_pos + 1, anchor_token, ms1)) {
            out_ms = ms1;
        } else {
            out_ms = ms0;
        }
    } else {
        out_ms = ms0;
    }
    rollback_state(ctx, seq_id, start_pos, need_ckpt, ckpt);
    return true;
}

} // namespace

bool measure_depth_profile(
        llama_context * ctx,
        llama_seq_id    seq_id,
        llama_pos       start_pos,
        llama_token     anchor_token,
        depth_sample  & out,
        std::string   * error) {
    out = {};
    if (!ctx || start_pos < 0 || anchor_token < 0) {
        if (error) *error = "invalid context, start_pos, or anchor_token";
        return false;
    }
    const llama_model * model = llama_get_model(ctx);
    if (!model) {
        if (error) *error = "missing model on context";
        return false;
    }
    const llama_pos n_ctx = (llama_pos) llama_n_ctx(ctx);
    if (start_pos >= n_ctx) {
        if (error) *error = "start_pos exceeds n_ctx";
        return false;
    }

    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        if (error) *error = "model reports 0 layers";
        return false;
    }

    bool need_ckpt = false;
    std::vector<uint8_t> ckpt;
    if (!capture_partial_ckpt(ctx, seq_id, need_ckpt, ckpt, error)) {
        return false;
    }

    knapspec_scope_guard guard{ctx, seq_id, start_pos, need_ckpt, &ckpt};

    std::vector<int32_t> full_attn_layers;
    std::vector<int32_t> recr_layers;
    std::vector<int32_t> mlp_layers;
    int32_t first_full_attn = -1;
    int32_t first_recr = -1;

    for (int32_t il = 0; il < n_layer; ++il) {
        const bool has_a = llama_model_layer_has_attn(model, il);
        const bool has_m = llama_model_layer_has_ffn(model, il);
        const bool is_r  = llama_model_layer_is_recurrent(model, il);
        if (has_a) {
            if (is_r) {
                recr_layers.push_back(il);
                if (first_recr < 0) first_recr = il;
            } else {
                full_attn_layers.push_back(il);
                if (first_full_attn < 0) first_full_attn = il;
            }
        }
        if (has_m) {
            mlp_layers.push_back(il);
        }
    }

    out.kv_depth           = start_pos;
    out.n_full_attn_layers = uint32_t(full_attn_layers.size());
    out.n_recr_layers      = uint32_t(recr_layers.size());
    out.n_mlp_layers       = uint32_t(mlp_layers.size());

    // 1. Full un-skipped baseline pass latency at kv_depth.
    llama_clear_knapspec_skip_mask(ctx);
    double t_full = 0.0;
    if (!timed_probe(ctx, seq_id, start_pos, anchor_token, need_ckpt, ckpt, t_full)) {
        if (error) *error = "knapspec full baseline calibration probe failed";
        return false;
    }
    out.full_pass_ms = std::max(0.05, t_full);

    // 2. Skip non-boundary full-attention layers to isolate marginal full-attn cost at kv_depth.
    uint32_t skipped_fa = 0;
    if (full_attn_layers.size() > 1) {
        std::vector<uint8_t> sa(size_t(n_layer), 0);
        std::vector<uint8_t> sm(size_t(n_layer), 0);
        for (size_t i = 1; i + 1 < full_attn_layers.size(); ++i) {
            sa[size_t(full_attn_layers[i])] = 1;
            ++skipped_fa;
        }
        if (skipped_fa == 0 && full_attn_layers.size() == 2) {
            sa[size_t(full_attn_layers[1])] = 1;
            skipped_fa = 1;
        }
        if (skipped_fa > 0) {
            llama_set_knapspec_skip_mask(ctx, sa.data(), sm.data(), n_layer);
            double t_no_fa = out.full_pass_ms;
            if (timed_probe(ctx, seq_id, start_pos, anchor_token, need_ckpt, ckpt, t_no_fa)) {
                const double delta = std::max(0.0, out.full_pass_ms - t_no_fa);
                out.full_attn_ms_per_layer = std::max(0.002, delta / double(skipped_fa));
            }
        }
    }

    // 3. Skip non-boundary recurrent/SSM layers if hybrid/SSM model.
    uint32_t skipped_recr = 0;
    if (recr_layers.size() > 1) {
        std::vector<uint8_t> sa(size_t(n_layer), 0);
        std::vector<uint8_t> sm(size_t(n_layer), 0);
        for (size_t i = 1; i + 1 < recr_layers.size(); ++i) {
            sa[size_t(recr_layers[i])] = 1;
            ++skipped_recr;
        }
        if (skipped_recr == 0 && recr_layers.size() == 2) {
            sa[size_t(recr_layers[1])] = 1;
            skipped_recr = 1;
        }
        if (skipped_recr > 0) {
            llama_set_knapspec_skip_mask(ctx, sa.data(), sm.data(), n_layer);
            double t_no_r = out.full_pass_ms;
            if (timed_probe(ctx, seq_id, start_pos, anchor_token, need_ckpt, ckpt, t_no_r)) {
                const double delta = std::max(0.0, out.full_pass_ms - t_no_r);
                out.recr_ms_per_layer = std::max(0.002, delta / double(skipped_recr));
            }
        }
    }

    // 4. Skip non-boundary MLP/FFN layers to isolate constant FFN cost.
    uint32_t skipped_mlp = 0;
    if (mlp_layers.size() > 1) {
        std::vector<uint8_t> sa(size_t(n_layer), 0);
        std::vector<uint8_t> sm(size_t(n_layer), 0);
        for (size_t i = 1; i + 1 < mlp_layers.size(); ++i) {
            sm[size_t(mlp_layers[i])] = 1;
            ++skipped_mlp;
        }
        if (skipped_mlp == 0 && mlp_layers.size() == 2) {
            sm[size_t(mlp_layers[1])] = 1;
            skipped_mlp = 1;
        }
        if (skipped_mlp > 0) {
            llama_set_knapspec_skip_mask(ctx, sa.data(), sm.data(), n_layer);
            double t_no_m = out.full_pass_ms;
            if (timed_probe(ctx, seq_id, start_pos, anchor_token, need_ckpt, ckpt, t_no_m)) {
                const double delta = std::max(0.0, out.full_pass_ms - t_no_m);
                out.mlp_ms_per_layer = std::max(0.002, delta / double(skipped_mlp));
            }
        }
    }

    const double fa_tot   = out.full_attn_ms_per_layer * double(out.n_full_attn_layers);
    const double recr_tot = out.recr_ms_per_layer      * double(out.n_recr_layers);
    const double mlp_tot  = out.mlp_ms_per_layer       * double(out.n_mlp_layers);
    const double sum_meas = fa_tot + recr_tot + mlp_tot;
    if (sum_meas <= 1e-6) {
        // Fallback apportionment of actual measured full_pass_ms if all skipped deltas were ~0
        const uint32_t total_blocks = std::max(1u, out.n_full_attn_layers + out.n_recr_layers + out.n_mlp_layers);
        const double per_block = out.full_pass_ms / double(total_blocks);
        if (out.n_full_attn_layers > 0) out.full_attn_ms_per_layer = per_block;
        if (out.n_recr_layers > 0)      out.recr_ms_per_layer      = per_block;
        if (out.n_mlp_layers > 0)       out.mlp_ms_per_layer       = per_block;
    }

    const double denom = std::max(1e-6, out.full_pass_ms);
    out.full_attn_share = std::min(1.0, (out.full_attn_ms_per_layer * out.n_full_attn_layers) / denom);
    out.recr_share      = std::min(1.0, (out.recr_ms_per_layer      * out.n_recr_layers)      / denom);
    out.mlp_share       = std::min(1.0, (out.mlp_ms_per_layer       * out.n_mlp_layers)       / denom);
    out.measured = true;
    return true;
}

knapspec_plan solve_decoupled_knapsack(
        const llama_model  * model,
        const depth_sample & sample,
        double               budget_ratio) {
    knapspec_plan plan;
    if (!model) {
        return plan;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        return plan;
    }

    const double clamped_ratio = std::clamp(budget_ratio, 0.10, 0.95);
    plan.n_layers     = uint32_t(n_layer);
    plan.budget_ratio = clamped_ratio;
    plan.sample       = sample;
    plan.skip_attn.assign(size_t(n_layer), 0);
    plan.skip_mlp.assign(size_t(n_layer), 0);

    std::vector<subblock_item> items;
    items.reserve(size_t(n_layer) * 2);

    int32_t first_full_attn = -1;
    int32_t last_full_attn  = -1;
    int32_t first_recr      = -1;
    int32_t first_mlp       = -1;
    int32_t last_mlp        = -1;

    for (int32_t il = 0; il < n_layer; ++il) {
        if (llama_model_layer_has_attn(model, il)) {
            ++plan.total_attn_count;
            if (llama_model_layer_is_recurrent(model, il)) {
                if (first_recr < 0) first_recr = il;
            } else {
                if (first_full_attn < 0) first_full_attn = il;
                last_full_attn = il;
            }
        }
        if (llama_model_layer_has_ffn(model, il)) {
            ++plan.total_mlp_count;
            if (first_mlp < 0) first_mlp = il;
            last_mlp = il;
        }
    }

    double sum_item_lat = 0.0;
    for (int32_t il = 0; il < n_layer; ++il) {
        const double depth_norm = n_layer > 1 ? double(il) / double(n_layer - 1) : 0.0;
        // U-shaped sensitivity heuristic from layer-skip literature: early & final layers matter most.
        const double u_shape = 1.0 + 0.8 * std::pow(2.0 * depth_norm - 1.0, 2.0);

        if (llama_model_layer_has_attn(model, il)) {
            const bool is_r = llama_model_layer_is_recurrent(model, il);
            const double lat = is_r
                    ? std::max(0.002, sample.recr_ms_per_layer)
                    : std::max(0.002, sample.full_attn_ms_per_layer);
            subblock_item it;
            it.layer_index = uint32_t(il);
            it.is_mlp      = false;
            it.is_recr     = is_r;
            it.must_keep   = (il == 0 || il == n_layer - 1 || il == first_full_attn || il == last_full_attn || il == first_recr);
            it.latency_ms  = lat;
            it.importance  = u_shape * (is_r ? 0.90 : 1.15);
            sum_item_lat  += lat;
            items.push_back(it);
        }
        if (llama_model_layer_has_ffn(model, il)) {
            const double lat = std::max(0.002, sample.mlp_ms_per_layer);
            subblock_item it;
            it.layer_index = uint32_t(il);
            it.is_mlp      = true;
            it.is_recr     = false;
            it.must_keep   = (il == 0 || il == n_layer - 1 || il == first_mlp || il == last_mlp);
            it.latency_ms  = lat;
            it.importance  = u_shape * 1.00;
            sum_item_lat  += lat;
            items.push_back(it);
        }
    }

    // Budget applies to the measurable skippable subblock compute (`sum_item_lat`),
    // excluding fixed unskippable head/norm/launch overhead inside `full_pass_ms`.
    const double layer_total_ms = sum_item_lat;
    const double non_layer_overhead_ms = std::max(0.0, sample.full_pass_ms - layer_total_ms);
    plan.full_pass_ms      = std::max(layer_total_ms, sample.full_pass_ms);
    plan.latency_budget_ms = layer_total_ms * clamped_ratio;

    std::vector<bool> keep(items.size(), false);
    double must_lat = 0.0;
    std::vector<size_t> opt;
    opt.reserve(items.size());

    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].must_keep) {
            keep[i] = true;
            must_lat += items[i].latency_ms;
        } else {
            opt.push_back(i);
        }
    }

    const double rem_budget = std::max(0.0, plan.latency_budget_ms - must_lat);
    if (!opt.empty() && rem_budget > 0.0) {
        constexpr uint32_t kCap = 2048;
        const double scale = double(kCap) / rem_budget;

        std::vector<double> dp(kCap + 1, 0.0);
        std::vector<uint8_t> take(opt.size() * (kCap + 1), 0);

        for (size_t idx = 0; idx < opt.size(); ++idx) {
            const auto & it = items[opt[idx]];
            const uint32_t w = std::max<uint32_t>(1, uint32_t(std::ceil(it.latency_ms * scale - 1e-12)));
            if (w > kCap) {
                continue;
            }
            for (uint32_t c = kCap; c >= w; --c) {
                const double cand = dp[c - w] + it.importance;
                if (cand > dp[c] + 1e-12) {
                    dp[c] = cand;
                    take[idx * (kCap + 1) + c] = 1;
                }
            }
        }

        uint32_t best_c = 0;
        for (uint32_t c = 1; c <= kCap; ++c) {
            if (dp[c] > dp[best_c]) {
                best_c = c;
            }
        }

        uint32_t c = best_c;
        for (size_t idx = opt.size(); idx-- > 0;) {
            if (take[idx * (kCap + 1) + c]) {
                const size_t orig = opt[idx];
                keep[orig] = true;
                const uint32_t w = std::max<uint32_t>(1, uint32_t(std::ceil(items[orig].latency_ms * scale - 1e-12)));
                c = c >= w ? c - w : 0;
            }
        }
    }

    double kept_lat = 0.0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto & it = items[i];
        if (keep[i]) {
            kept_lat += it.latency_ms;
            if (it.is_mlp) ++plan.kept_mlp_count;
            else           ++plan.kept_attn_count;
        } else {
            if (it.is_mlp) plan.skip_mlp[it.layer_index]  = 1;
            else           plan.skip_attn[it.layer_index] = 1;
        }
    }

    plan.predicted_draft_ms = kept_lat + non_layer_overhead_ms;
    plan.valid = true;
    return plan;
}

std::vector<llama_token> draft(
        llama_context       * ctx,
        llama_seq_id          seq_id,
        llama_pos             start_pos,
        llama_token           anchor_token,
        const knapspec_plan & plan,
        int32_t               n_max,
        draft_stats         * stats) {
    std::vector<llama_token> result;
    if (stats) *stats = {};
    if (!ctx || !plan.valid || start_pos < 0 || anchor_token < 0 || n_max <= 0) {
        if (stats) stats->error = "invalid arguments to knapspec::draft";
        return result;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    if (!model || !vocab) {
        if (stats) stats->error = "missing model or vocab";
        return result;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_layer = llama_model_n_layer(model);
    const llama_pos n_ctx = (llama_pos) llama_n_ctx(ctx);
    if (start_pos >= n_ctx || int32_t(plan.skip_attn.size()) != n_layer || int32_t(plan.skip_mlp.size()) != n_layer) {
        if (stats) stats->error = "plan layer count or position out of bounds";
        return result;
    }

    bool need_ckpt = false;
    std::vector<uint8_t> ckpt;
    std::string ckpt_err;
    if (!capture_partial_ckpt(ctx, seq_id, need_ckpt, ckpt, &ckpt_err)) {
        if (stats) stats->error = ckpt_err;
        return result;
    }

    knapspec_scope_guard guard{ctx, seq_id, start_pos, need_ckpt, &ckpt};

    if (llama_set_knapspec_skip_mask(ctx, plan.skip_attn.data(), plan.skip_mlp.data(), n_layer) <= 0) {
        if (stats) stats->error = "failed activating knapspec skip mask";
        return result;
    }

    const int64_t t_start = ggml_time_us();
    llama_token cur_tok = anchor_token;
    const int32_t limit = std::min<int32_t>(n_max, int32_t(n_ctx - start_pos));
    result.reserve(size_t(limit));

    for (int32_t step = 0; step < limit; ++step) {
        double step_ms = 0.0;
        llama_token sampled = LLAMA_TOKEN_NULL;
        if (!decode_one(ctx, seq_id, start_pos + step, cur_tok, step_ms, &sampled, n_vocab)) {
            if (stats) stats->error = "knapspec draft forward failed";
            break;
        }
        result.push_back(sampled);
        if (llama_vocab_is_eog(vocab, sampled)) {
            break;
        }
        cur_tok = sampled;
    }

    const int64_t t_end = ggml_time_us();
    if (stats) {
        stats->ran = !result.empty();
        stats->draft_elapsed_ms = double(std::max<int64_t>(t_end - t_start, 0)) / 1000.0;
    }
    return result;
}

} // namespace knapspec
