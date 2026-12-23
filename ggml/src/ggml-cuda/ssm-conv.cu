#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// the arithmetic of ssm_conv_f32<true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

template <int mode, size_t d_conv>
__launch_bounds__(128)
static __global__ void ssm_conv_silu_qkl2_f32(
        const float * __restrict__ src0,
        const int                  src0_s1,
        const int                  src0_s2,
        const float * __restrict__ qkv,
        const int                  qkv_s1,
        const int                  qkv_s2,
        const float * __restrict__ w_ptr,
        const int                  w_s1,
        float * __restrict__       cell_dst,
        const int                  cell_s1,
        float * __restrict__       silu_dst,
        const int                  silu_s1,
        const int                  silu_s2,
        float * __restrict__       q_dst,
        float * __restrict__       k_dst,
        const float                eps_q,
        const float                scale_q,
        const float                eps_k,
        const float                scale_k,
        const int64_t              n_t,
        const int64_t              n_qk_heads) {
    constexpr size_t split_d_inner = 128;
    constexpr int    k1            = int(d_conv) - 1;

    const int     tid  = threadIdx.x;
    const int64_t seq  = blockIdx.x;
    const int64_t bidy = blockIdx.y;
    const int64_t ch   = bidy * split_d_inner + tid;

    __shared__ __align__(16) float s_y[128];
    __shared__ float               s_norm;

    float hist[k1];
    float w[d_conv];

    const float * w_row = w_ptr + ch * w_s1;
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        w[j] = w_row[j];
    }

    if constexpr (mode == 0) {
        const float * x_row = src0 + seq * src0_s2 + ch * src0_s1;
#pragma unroll
        for (int j = 0; j < k1; ++j) {
            hist[j] = x_row[j];
        }
    } else if constexpr (mode == 1) {
        const float * p_row = src0 + seq * src0_s2 + ch * src0_s1;
#pragma unroll
        for (int j = 0; j < k1; ++j) {
            hist[j] = p_row[j];
        }
    } else {
        const float * c_base = src0 + seq * src0_s2 + ch;
#pragma unroll
        for (int j = 0; j < k1; ++j) {
            hist[j] = c_base[j * src0_s1];
        }
    }

    float *       y_base   = silu_dst + seq * silu_s2 + ch;
    const float * x0_row   = (mode == 0) ? (src0 + seq * src0_s2 + ch * src0_s1 + k1) : nullptr;
    const float * qkv_base = (mode == 1) ? (qkv  + seq * qkv_s2  + ch) : nullptr;
    const float * col_base = (mode == 2) ? (src0 + seq * src0_s2 + ch + k1 * src0_s1) : nullptr;

    const bool is_q = bidy < n_qk_heads;
    const bool is_k = !is_q && bidy < 2 * n_qk_heads;

    for (int64_t t = 0; t < n_t; ++t) {
        float x_new;
        if constexpr (mode == 0) {
            x_new = x0_row[t];
        } else if constexpr (mode == 1) {
            x_new = qkv_base[t * qkv_s1];
        } else {
            x_new = col_base[t * src0_s1];
        }

        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < k1; ++j) {
            sumf += hist[j] * w[j];
        }
        sumf += x_new * w[k1];
#pragma unroll
        for (int j = 0; j + 1 < k1; ++j) {
            hist[j] = hist[j + 1];
        }
        hist[k1 - 1] = x_new;

        const float y = ggml_cuda_op_silu_single(sumf);
        y_base[t * silu_s1] = y;

        if (is_q || is_k) {
            if (t > 0) {
                __syncthreads();
            }
            s_y[tid] = y;
            __syncthreads();
            if (tid < 32) {
                const float4 ys  = ((const float4 *) s_y)[tid];
                float        sum = ys.x * ys.x + ys.y * ys.y + ys.z * ys.z + ys.w * ys.w;
                sum = warp_reduce_sum<32>(sum);
                if (tid == 0) {
                    s_norm = rsqrtf(sum * (1.0f / 128.0f) + (is_q ? eps_q : eps_k));
                }
            }
            __syncthreads();
            const float norm = s_norm;
            if (is_q) {
                q_dst[((seq * n_t + t) * n_qk_heads + bidy) * 128 + tid] = (norm * y) * scale_q;
            } else {
                k_dst[((seq * n_t + t) * n_qk_heads + (bidy - n_qk_heads)) * 128 + tid] = (norm * y) * scale_k;
            }
        }
    }

    if constexpr (mode == 1) {
        if (cell_dst != nullptr) {
            float * c_out = cell_dst + seq * cell_s1 + ch * k1;
#pragma unroll
            for (int j = 0; j < k1; ++j) {
                c_out[j] = hist[j];
            }
        }
    }
}

template <size_t split_d_inner, size_t d_conv, int64_t split_n_t>
__launch_bounds__(split_d_inner)
static __global__ void ssm_conv_long_token_silu_qkl2_f32(
        const float * __restrict__ src0,
        const float * __restrict__ src1,
        const int                  src0_nb0,
        const int                  src0_nb1,
        const int                  src0_nb2,
        const int                  src1_nb1,
        float * __restrict__       silu_dst,
        const int                  dst_nb0,
        const int                  dst_nb1,
        const int                  dst_nb2,
        float * __restrict__       q_dst,
        float * __restrict__       k_dst,
        const float                eps_q,
        const float                scale_q,
        const float                eps_k,
        const float                scale_k,
        const int64_t              n_t,
        const int64_t              n_qk_heads) {
    const int     tid  = threadIdx.x;
    const int64_t seq  = blockIdx.x;
    const int64_t bidy = blockIdx.y;
    const int64_t bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + seq * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) silu_dst + seq * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / int(sizeof(float));
    const int stride_w = src1_nb1 / int(sizeof(float));
    const int stride_y = dst_nb1  / int(sizeof(float));

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = int(d_conv) - 1 + int(split_n_t);

    extern __shared__ float smem[];
    float *                 s_y    = smem + int(split_d_inner) * n_cols;
    float *                 s_norm = s_y + 128;

    constexpr int load_cols   = int(d_conv) - 1 + int(split_n_t);
    constexpr int total_elems = int(split_d_inner) * load_cols;
    int           row         = tid / load_cols;
    int           col         = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += int(split_d_inner)) {
        if (row < int(split_d_inner)) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += int(split_d_inner);
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - int(split_d_inner)) {
            break;
        }
    }
    __syncthreads();

    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        w[j] = w_block[tid * stride_w + j];
    }

    const bool is_q = bidy < n_qk_heads;
    const bool is_k = !is_q && bidy < 2 * n_qk_heads;

    for (int64_t i = 0; i < local_n_t; ++i) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; ++j) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        const float y = ggml_cuda_op_silu_single(sumf);
        y_block[i * stride_y + tid] = y;

        if (is_q || is_k) {
            if (i > 0) {
                __syncthreads();
            }
            s_y[tid] = y;
            __syncthreads();
            if (tid < 32) {
                const float4 ys  = ((const float4 *) s_y)[tid];
                float        sum = ys.x * ys.x + ys.y * ys.y + ys.z * ys.z + ys.w * ys.w;
                sum = warp_reduce_sum<32>(sum);
                if (tid == 0) {
                    *s_norm = rsqrtf(sum * (1.0f / 128.0f) + (is_q ? eps_q : eps_k));
                }
            }
            __syncthreads();
            const float   norm     = *s_norm;
            const int64_t t_global = bidz * split_n_t + i;
            if (is_q) {
                q_dst[((seq * n_t + t_global) * n_qk_heads + bidy) * 128 + tid] = (norm * y) * scale_q;
            } else {
                k_dst[((seq * n_t + t_global) * n_qk_heads + (bidy - n_qk_heads)) * 128 + tid] = (norm * y) * scale_k;
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_fused_qkl2(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_fused_args & args) {
    const int threads = 128;
    GGML_ASSERT(args.nr % threads == 0);
    GGML_ASSERT(args.n_qk_heads > 0 && 2 * args.n_qk_heads * threads <= args.nr);
    GGML_ASSERT(args.silu_nb0 == sizeof(float));

    cudaStream_t stream = ctx.stream();
    const int    src0_s1 = int(args.src0_nb1 / sizeof(float));
    const int    src0_s2 = int(args.src0_nb2 / sizeof(float));
    const int    qkv_s1  = int(args.qkv_s1);
    const int    qkv_s2  = int(args.qkv_s2);
    const int    w_s1    = int(args.w_nb1    / sizeof(float));
    const int    cell_s1 = int(args.cell_s1);
    const int    silu_s1 = int(args.silu_nb1 / sizeof(float));
    const int    silu_s2 = int(args.silu_nb2 / sizeof(float));

    auto launch_nc = [&](auto nc_c) {
        constexpr size_t kNC = size_t(decltype(nc_c)::value);
        if (args.n_t <= 32) {
            const dim3 blocks(args.n_s, args.nr / threads, 1);
            const ggml_cuda_kernel_launch_params lp(blocks, threads, 0, stream);
            if (args.mode == 0) {
                ggml_cuda_kernel_launch(ssm_conv_silu_qkl2_f32<0, kNC>, lp,
                    args.src0, src0_s1, src0_s2, args.qkv, qkv_s1, qkv_s2,
                    args.w, w_s1, args.cell_dst, cell_s1, args.silu_dst, silu_s1, silu_s2,
                    args.q_dst, args.k_dst, args.eps_q, args.scale_q, args.eps_k, args.scale_k,
                    args.n_t, args.n_qk_heads);
            } else if (args.mode == 1) {
                ggml_cuda_kernel_launch(ssm_conv_silu_qkl2_f32<1, kNC>, lp,
                    args.src0, src0_s1, src0_s2, args.qkv, qkv_s1, qkv_s2,
                    args.w, w_s1, args.cell_dst, cell_s1, args.silu_dst, silu_s1, silu_s2,
                    args.q_dst, args.k_dst, args.eps_q, args.scale_q, args.eps_k, args.scale_k,
                    args.n_t, args.n_qk_heads);
            } else {
                ggml_cuda_kernel_launch(ssm_conv_silu_qkl2_f32<2, kNC>, lp,
                    args.src0, src0_s1, src0_s2, args.qkv, qkv_s1, qkv_s2,
                    args.w, w_s1, args.cell_dst, cell_s1, args.silu_dst, silu_s1, silu_s2,
                    args.q_dst, args.k_dst, args.eps_q, args.scale_q, args.eps_k, args.scale_k,
                    args.n_t, args.n_qk_heads);
            }
        } else {
            GGML_ASSERT(args.mode == 0);
            constexpr int64_t split_n_t = 32;
            const dim3        blocks(args.n_s, args.nr / threads, (args.n_t + split_n_t - 1) / split_n_t);
            const size_t      smem_size = (threads * (kNC - 1 + split_n_t) + 132) * sizeof(float);
            const ggml_cuda_kernel_launch_params lp(blocks, threads, smem_size, stream);
            ggml_cuda_kernel_launch(ssm_conv_long_token_silu_qkl2_f32<threads, kNC, split_n_t>, lp,
                args.src0, args.w, int(sizeof(float)), int(args.src0_nb1), int(args.src0_nb2), int(args.w_nb1),
                args.silu_dst, int(args.silu_nb0), int(args.silu_nb1), int(args.silu_nb2),
                args.q_dst, args.k_dst, args.eps_q, args.scale_q, args.eps_k, args.scale_k,
                args.n_t, args.n_qk_heads);
        }
    };

    switch (args.nc) {
        case 2:  launch_nc(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_nc(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_nc(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_nc(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_nc(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_nc(std::integral_constant<int, 9 >{}); break;
        case 15: launch_nc(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}
