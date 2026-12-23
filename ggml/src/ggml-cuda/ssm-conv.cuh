#include "common.cuh"

// mode: 0 = raw conv_x [K-1+n_t, C, S], 1 = concat(past [K-1, C, S], qkv^T [n_t, C, S]) + write cell_dst, 2 = cols [C, K-1+n_t, S]^T
struct ggml_cuda_ssm_conv_fused_args {
    int             mode;
    const float *   src0;
    int64_t         src0_nb1;
    int64_t         src0_nb2;
    const float *   qkv;
    int64_t         qkv_s1;
    int64_t         qkv_s2;
    const float *   w;
    int64_t         w_nb1;
    float *         cell_dst;
    int64_t         cell_s1;
    float *         silu_dst;
    int64_t         silu_nb0;
    int64_t         silu_nb1;
    int64_t         silu_nb2;
    float *         q_dst;
    float *         k_dst;
    float           eps_q;
    float           scale_q;
    float           eps_k;
    float           scale_k;
    int64_t         nc;
    int64_t         nr;
    int64_t         n_t;
    int64_t         n_s;
    int64_t         n_qk_heads;
};

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);
void ggml_cuda_op_ssm_conv_fused_qkl2(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_fused_args & args);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const float *   x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);
