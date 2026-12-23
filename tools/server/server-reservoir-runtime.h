#pragma once
// 1242 Reservoir computing - runtime integration.
//
// The reservoir and its ridge readout run inside the ggml eval callback of the
// real model graph: the layer-L output tensor ("kqv_out-<L>", the residual stream
// after attention) is read once per token, its mean feeds the fixed reservoir, and the trained readout predicts
// whether the token is being copied from the recent window. While the readout is
// confident, a bounded vector is added back to the same layer output (the same
// in-place residual intervention the activation-steering path performs), so the
// reservoir readout drives generation. Default off: without LLAMA_RESERVOIR the
// callback is never installed. It fails closed when the layer tensor never
// appears or its shape does not match the model embedding size.

#include "server-reservoir.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

struct ggml_tensor;

namespace server_reservoir_runtime {

struct config {
    bool   enabled          = false;
    int    layer            = -1;    // layer whose output is read and steered
    size_t units            = 64;
    double spectral_radius  = 0.9;
    double leak             = 0.3;
    double input_scale      = 0.5;
    double ridge            = 1e-3;
    double assist           = 0.0;   // maximum added magnitude
    int    window           = 4;     // recent tokens treated as copy sources
    int    warmup           = 16;    // labelled pairs before any steering
    int    retrain_every    = 8;
    size_t history          = 256;   // bounded training pairs
    uint64_t seed           = 7;
};

// LLAMA_RESERVOIR="layer=8,units=64,assist=0.05" (layer is required to enable).
config config_from_env();

struct stats {
    int64_t tokens      = 0;
    int64_t captures    = 0;
    int64_t copy_labels = 0;
    int64_t trains      = 0;
    int64_t steers      = 0;
    bool    layer_seen  = false;
};

// Selection/plan logic, kept free of ggml so it can be unit tested:
//   - the layer tensor is the "l_out-<layer>" node,
//   - a token is a copy when it repeats one of the previous `window` tokens,
//   - steering is allowed only after `warmup` labelled pairs and a trained readout.
bool layer_name_matches(const char * tensor_name, int layer);
bool is_copy_token(const std::vector<int32_t> & recent, int32_t token, int window);
bool steering_allowed(const config & cfg, bool readout_trained, int64_t pairs);

class runtime {
public:
    explicit runtime(config cfg);

    // ggml_backend_sched_eval_callback body (the C trampoline is eval_cb).
    bool eval(ggml_tensor * tensor, bool ask);
    static bool eval_cb(ggml_tensor * tensor, bool ask, void * user_data);

    const stats & get_stats() const { return st; }
    const config & get_config() const { return cfg_; }
    bool available() const { return st.layer_seen; }

private:
    void observe(ggml_tensor * tensor);
    void steer(ggml_tensor * tensor);

    config cfg_;
    stats  st;
    server_reservoir::reservoir res_;
    server_reservoir::readout   readout_;
    std::vector<double>         direction_;
    std::deque<int32_t>         recent_tokens_;
    std::vector<int32_t>        batch_tokens_;
    std::vector<std::vector<double>> train_states_;
    std::vector<double>         train_targets_;
    int64_t                     pairs_ = 0;
    int64_t                     since_train_ = 0;
};

} // namespace server_reservoir_runtime
