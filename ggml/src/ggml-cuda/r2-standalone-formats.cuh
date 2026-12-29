#pragma once

// Phase R2/R3: Standalone first-class formats (FITQ 2.0, QTIP, AQLM)
// Isolated compilation units: zero shared macro bloat in existing Q8_0/IQ4_XS kernels,
// zero global-memory weight-dequant buffers, exact int8 -> Q8_1 dp4a/sdot4 accumulation,
// and constexpr bool HasFWHT activation pre-rotation (zero overhead when false).

#include "common.cuh"

void ggml_cuda_r2_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    bool has_fwht = false,
    const int8_t * fwht_signs = nullptr);

void ggml_cuda_r2_mul_mat_id(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst,
    bool has_fwht = false,
    const int8_t * fwht_signs = nullptr);

bool ggml_cuda_r2_is_type(ggml_type type);

void ggml_cuda_fitq2_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, bool has_fwht, const int8_t * fwht_signs);
void ggml_cuda_qtip_mul_mat (ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, bool has_fwht, const int8_t * fwht_signs);
void ggml_cuda_aqlm_mul_mat (ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, bool has_fwht, const int8_t * fwht_signs);

void ggml_cuda_fitq2_dequant_f32(const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_qtip_dequant_f32 (const void * vx, float * y, int64_t k, cudaStream_t stream);
void ggml_cuda_aqlm_dequant_f32 (const void * vx, float * y, int64_t k, cudaStream_t stream);

// Shared templated Q8_1 activation quantizer with constexpr bool HasFWHT.
// When HasFWHT == false, zero extra instructions/registers are emitted.
template <bool HasFWHT>
static __global__ void r2_quantize_q8_1_kernel(
        const float  * __restrict__ src,
        block_q8_1   * __restrict__ dst,
        const int8_t * __restrict__ fwht_signs,
        const int64_t ne0,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t ne3,
        const int64_t nb1_f,
        const int64_t nb2_f,
        const int64_t nb3_f) {
    const int64_t nblocks_per_row = ne0 / QK8_1;
    const int64_t total_rows      = ne1 * ne2 * ne3;
    const int64_t row_idx         = int64_t(blockIdx.x);
    if (row_idx >= total_rows) {
        return;
    }

    const int64_t i3  = row_idx / (ne1 * ne2);
    const int64_t rem = row_idx % (ne1 * ne2);
    const int64_t i2  = rem / ne1;
    const int64_t i1  = rem % ne1;

    const float * src_row = src + i1 * nb1_f + i2 * nb2_f + i3 * nb3_f;
    block_q8_1  * dst_row = dst + row_idx * nblocks_per_row;

    const int lane = int(threadIdx.x); // 0..31 (one wave per row chunk)
    if constexpr (HasFWHT) {
        const int64_t n_chunks = ne0 / 128;
        for (int64_t c = int64_t(threadIdx.y); c < n_chunks; c += int64_t(blockDim.y)) {
            const int64_t base = c * 128;
            float v0 = src_row[base + lane +  0];
            float v1 = src_row[base + lane + 32];
            float v2 = src_row[base + lane + 64];
            float v3 = src_row[base + lane + 96];
            if (fwht_signs != nullptr) {
                v0 *= float(fwht_signs[base + lane +  0]);
                v1 *= float(fwht_signs[base + lane + 32]);
                v2 *= float(fwht_signs[base + lane + 64]);
                v3 *= float(fwht_signs[base + lane + 96]);
            }
            float a0 = v0 + v1; float b0 = v0 - v1;
            float a1 = v2 + v3; float b1 = v2 - v3;
            v0 = a0 + a1; v2 = a0 - a1;
            v1 = b0 + b1; v3 = b0 - b1;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float o0 = ggml_cuda_shfl_xor(v0, offset, 32);
                const float o1 = ggml_cuda_shfl_xor(v1, offset, 32);
                const float o2 = ggml_cuda_shfl_xor(v2, offset, 32);
                const float o3 = ggml_cuda_shfl_xor(v3, offset, 32);
                const bool hi = (lane & offset) != 0;
                v0 = hi ? (o0 - v0) : (v0 + o0);
                v1 = hi ? (o1 - v1) : (v1 + o1);
                v2 = hi ? (o2 - v2) : (v2 + o2);
                v3 = hi ? (o3 - v3) : (v3 + o3);
            }
            constexpr float inv_sqrt_128 = 0.08838834764831845f;
            float vals[4] = { v0 * inv_sqrt_128, v1 * inv_sqrt_128, v2 * inv_sqrt_128, v3 * inv_sqrt_128 };
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const float x  = vals[sub];
                float amax     = fabsf(x);
                amax           = warp_reduce_max(amax);
                const float d  = amax / 127.0f;
                const int8_t q = d != 0.0f ? int8_t(roundf(x / d)) : int8_t(0);
                const int64_t b = c * 4 + sub;
                dst_row[b].qs[lane] = q;
                const float s = warp_reduce_sum(float(q) * d);
                if (lane == 0) {
                    dst_row[b].ds = make_half2(__float2half(d), __float2half(s));
                }
            }
        }
    } else {
        for (int64_t b = int64_t(threadIdx.y); b < nblocks_per_row; b += int64_t(blockDim.y)) {
            const float x  = src_row[b * QK8_1 + lane];
            float amax     = fabsf(x);
            amax           = warp_reduce_max(amax);
            const float d  = amax / 127.0f;
            const int8_t q = d != 0.0f ? int8_t(roundf(x / d)) : int8_t(0);
            dst_row[b].qs[lane] = q;
            const float s = warp_reduce_sum(float(q) * d);
            if (lane == 0) {
                dst_row[b].ds = make_half2(__float2half(d), __float2half(s));
            }
        }
    }
}

static inline void r2_quantize_activations_q8_1(
        const ggml_tensor * src1,
        block_q8_1 * dst_q8_1,
        bool has_fwht,
        const int8_t * fwht_signs,
        cudaStream_t stream) {
    const int64_t ne0 = src1->ne[0];
    const int64_t ne1 = src1->ne[1];
    const int64_t ne2 = src1->ne[2];
    const int64_t ne3 = src1->ne[3];
    const int64_t total_rows = ne1 * ne2 * ne3;
    const int64_t nb1_f = int64_t(src1->nb[1]) / sizeof(float);
    const int64_t nb2_f = int64_t(src1->nb[2]) / sizeof(float);
    const int64_t nb3_f = int64_t(src1->nb[3]) / sizeof(float);
    const dim3 block(32, 4, 1);
    const dim3 grid(uint32_t(total_rows), 1, 1);
    if (has_fwht && (ne0 % 128) == 0) {
        r2_quantize_q8_1_kernel<true><<<grid, block, 0, stream>>>(
            (const float *) src1->data, dst_q8_1, fwht_signs, ne0, ne1, ne2, ne3, nb1_f, nb2_f, nb3_f);
    } else {
        r2_quantize_q8_1_kernel<false><<<grid, block, 0, stream>>>(
            (const float *) src1->data, dst_q8_1, nullptr, ne0, ne1, ne2, ne3, nb1_f, nb2_f, nb3_f);
    }
}

// Helper: pack 4 signed int8 bytes into one int32 for dp4a/sdot4.
static __device__ __forceinline__ int r2_pack4_i8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return int(uint8_t(b0))
        | (int(uint8_t(b1)) << 8)
        | (int(uint8_t(b2)) << 16)
        | (int(uint8_t(b3)) << 24);
}
