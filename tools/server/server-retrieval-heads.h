#pragma once
// 1265 Retrieval heads - first pure-math slice in the server layer.
//
// Related source: src/llama-block-sparse.h already has a per-head reference
// attention in the head-major layout (q: [head_dim, n_head, n_tokens],
// k/v: [head_dim, n_kv_tokens, n_head_kv], GQA via h % n_head_kv), and
// src/llama-hparams.h carries n_head_arr / n_head_kv_arr per layer. The public
// API (include/llama.h) exposes only llama_model_n_head() and
// llama_model_n_head_kv(): there is no public accessor for per-head attention
// weights, per-layer KV tensors or a hook into the attention graph, which is
// the documented gap this slice works around with a pure-math reference.
//
// This slice: per-head attention over head-major multi-head K/Q/V plus a
// retrieval-head scorer (needle weight, normalized entropy, needle rank,
// distractor mass, retrieval-like classification by a threshold).

#include <cstdint>
#include <string>
#include <vector>

namespace server_retrieval_heads {

struct attention_shape {
    uint32_t n_head = 0;    // query heads
    uint32_t n_head_kv = 0; // KV heads (n_head must be a multiple)
    uint32_t head_dim = 0;
    uint32_t n_kv = 0;     // KV tokens
    uint32_t n_tokens = 0; // query tokens
};

// Exact softmax attention for every head over the given KV rows (the caller
// selects the visible rows; this reference is not causal by itself).
//   q:       [head_dim, n_head, n_tokens]       f32
//   k, v:    [head_dim, n_kv, n_head_kv]        f32
//   out:     [head_dim, n_head, n_tokens]       f32
//   weights: optional [n_head, n_tokens, n_kv] f32, normalized per head/token
bool attention(const float * q, const float * k, const float * v, const attention_shape & shape,
        float * out, float * weights = nullptr, std::string * error = nullptr);

struct head_score {
    uint32_t head = 0;
    uint32_t kv_head = 0;
    double needle_weight = 0.0;   // attention on the needle token
    double distractor_mass = 0.0; // 1 - needle weight
    double entropy = 0.0;         // normalized entropy, 0 = sharp, 1 = uniform
    uint32_t needle_rank = 0;     // 0 = needle is the top attention target
    bool retrieval_like = false;  // needle weight >= threshold
};

struct scorer_config {
    uint32_t needle_token = 0;     // KV index of the needle
    uint32_t query_token = 0;      // query row whose weights are scored
    double needle_threshold = 0.5; // classification threshold in [0, 1]
};

// Scores every head from the weights of one query token.
bool score_heads(const std::vector<float> & weights, const attention_shape & shape,
        const scorer_config & cfg, std::vector<head_score> & out, std::string * error = nullptr);

// Retrieval-likeness order: classified heads first, then needle weight
// descending, entropy ascending, head index ascending. Deterministic.
std::vector<uint32_t> rank_heads(const std::vector<head_score> & scores);

} // namespace server_retrieval_heads
