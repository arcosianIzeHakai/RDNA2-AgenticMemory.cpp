#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

namespace knapspec {

// Measured hardware latency profile at a specific KV cache depth.
struct depth_sample {
    bool      measured                 = false;
    llama_pos kv_depth                 = 0;
    double    full_pass_ms             = 0.0;
    double    full_attn_ms_per_layer   = 0.0;
    double    recr_ms_per_layer        = 0.0;
    double    mlp_ms_per_layer         = 0.0;
    uint32_t  n_full_attn_layers       = 0;
    uint32_t  n_recr_layers            = 0;
    uint32_t  n_mlp_layers             = 0;
    double    full_attn_share          = 0.0;
    double    recr_share               = 0.0;
    double    mlp_share                = 0.0;
};

struct subblock_item {
    uint32_t layer_index = 0;
    bool     is_mlp      = false;
    bool     is_recr     = false;
    bool     must_keep   = false;
    double   latency_ms  = 0.0;
    double   importance  = 1.0;
};

// Decoupled Attention/MLP keep/skip plan solved by 0/1 knapsack.
struct knapspec_plan {
    bool                 valid              = false;
    uint32_t             n_layers           = 0;
    double               budget_ratio       = 0.45;
    double               full_pass_ms       = 0.0;
    double               latency_budget_ms  = 0.0;
    double               predicted_draft_ms = 0.0;
    uint32_t             kept_attn_count    = 0;
    uint32_t             total_attn_count   = 0;
    uint32_t             kept_mlp_count     = 0;
    uint32_t             total_mlp_count    = 0;
    std::vector<uint8_t> skip_attn;
    std::vector<uint8_t> skip_mlp;
    depth_sample         sample;
};

struct draft_stats {
    bool   ran              = false;
    double draft_elapsed_ms = 0.0;
    std::string error;
};

// Probe actual single-token forward latencies on `ctx` at current KV depth
// (`start_pos`), cleanly rolling back the 1-2 scratch tokens so KV/recurrent
// state stays identical.
bool measure_depth_profile(
        llama_context * ctx,
        llama_seq_id    seq_id,
        llama_pos       start_pos,
        llama_token     anchor_token,
        depth_sample  & out,
        std::string   * error = nullptr);

// Solve the 0/1 decoupled Attention/MLP knapsack for `model` under `budget_ratio`
// using the measured `sample` latencies.
knapspec_plan solve_decoupled_knapsack(
        const llama_model  * model,
        const depth_sample & sample,
        double               budget_ratio);

// Generate up to `n_max` draft tokens by activating `plan`'s decoupled skip mask
// on `ctx` during single-token draft passes, then clearing the mask and rolling
// back KV/recurrent state to `start_pos`.
std::vector<llama_token> draft(
        llama_context      * ctx,
        llama_seq_id         seq_id,
        llama_pos            start_pos,
        llama_token          anchor_token,
        const knapspec_plan & plan,
        int32_t              n_max,
        draft_stats        * stats = nullptr);

} // namespace knapspec
