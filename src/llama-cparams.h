#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

// Activation steering (CAA-style hidden-state addition).
//
// The vector is added to the residual stream at the selected layer during the
// forward pass. It is owned by the llama_context and referenced by the graph
// parameters, so the graph builder can apply it on the live decode path.
//
// `generation` is bumped on every change. The graph input compares it to
// decide whether the cached graph may be reused, so changing or clearing the
// steering vector always forces a graph rebuild.
struct llama_activation_steering {
    bool                enabled   = false;
    int32_t             layer     = -1;
    int32_t             n_dims    = 0;
    float               strength  = 0.0f;
    // Only rows whose position is at or above this value are steered. The
    // runtime sets it to the length of the prompt so that the reusable prefix
    // is never modified: the prompt rows keep exactly the activations (and
    // therefore the KV entries) of an unsteered run, so cache reuse and
    // near-lossless prefix restore are preserved. A negative value steers
    // every row.
    int32_t             min_position = -1;
    uint64_t            generation = 0;
    std::vector<float>  vector;
};

// KnapSpec decoupled self-speculative subblock skip mask.
// Owned by llama_context; generation increments whenever active skip state
// changes so llm_graph_params::allow_reuse() rebuilds the graph cleanly without
// triggering a full backend scheduler re-reservation.
struct llama_knapspec_skip {
    bool                 enabled    = false;
    uint64_t             generation = 0;
    std::vector<uint8_t> skip_attn;
    std::vector<uint8_t> skip_mlp;
};

class llama_moe_router;

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs
    bool lm_head_slice;      // env LLAMA_LM_HEAD_SLICE: restrict the lm head to the published allowed tokens

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    // Structured KVarN cache settings.  Kept in the internal context params so
    // memory creation does not need to depend on the public params object.
    llama_kvarn_params kvarn;

    uint32_t  kv_tail_tokens = 0;
    uint32_t  kv_tail_tokens_swa = 0;
    uint32_t  kv_tail_tokens_requested = 0;
    uint32_t  kv_tail_tokens_swa_requested = 0;
    bool      kv_tail_native_exact = false;
    bool      kv_tail_native_exact_swa = false;
    uint32_t  kv_tail_rollback_tokens = 0;
    ggml_type kv_tail_type   = GGML_TYPE_COUNT;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;

    // Activation steering state (owned by the llama_context).
    llama_activation_steering * activation_steering = nullptr;

    // KnapSpec decoupled self-speculative layer-skip state (owned by the llama_context).
    llama_knapspec_skip * knapspec_skip = nullptr;

    // 1274 - ReMoE router delta tensors (owned by the llama_context), nullptr when
    // no delta is configured. The graph applies it to the router logits.
    llama_moe_router * moe_router = nullptr;

    // 1112 - block-sparse attention configuration resolved from the environment
    // once per context. ``block_sparse_enabled`` is the GGML_BLOCK_SPARSE gate;
    // a block size of 0 means no sparsity even when the gate is on. The graph
    // reads this; no behavior changes while the gate is off.
    bool     block_sparse_enabled    = false;
    uint32_t block_sparse_block_size = 0;
    uint32_t block_sparse_top_k      = 0;
    uint32_t block_sparse_local      = 0;
};
