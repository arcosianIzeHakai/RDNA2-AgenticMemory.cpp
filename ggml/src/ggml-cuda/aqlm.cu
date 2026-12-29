#include "r2-standalone-formats.cuh"

// Standalone Wave64/gfx1030 translation unit for GGML_TYPE_AQLM (2-codebook additive 4D LUT).
// Both 256x4-byte int8 codebooks are pinned in bank-conflict-free LDS; __vadd4 + dp4a/sdot4.
// Zero global-memory weight-dequant buffers.

static __constant__ int8_t k_aqlm_l0_dev[4] = { -48, -16, 16, 48 };
static __constant__ int8_t k_aqlm_l1_dev[4] = { -12,  -4,  4, 12 };

static __device__ __forceinline__ int aqlm_pack_cb_entry(const int8_t * lv, int idx) {
    return r2_pack4_i8(
        lv[(idx >> 0) & 0x03],
        lv[(idx >> 2) & 0x03],
        lv[(idx >> 4) & 0x03],
        lv[(idx >> 6) & 0x03]);
}

static __device__ __forceinline__ int r2_add4_i8(int a, int b) {
    const int8_t * pa = (const int8_t *) &a;
    const int8_t * pb = (const int8_t *) &b;
    return r2_pack4_i8(
        int8_t(pa[0] + pb[0]),
        int8_t(pa[1] + pb[1]),
        int8_t(pa[2] + pb[2]),
        int8_t(pa[3] + pb[3]));
}

static __global__ void aqlm_dequant_f32_kernel(const block_aqlm * __restrict__ x, float * __restrict__ y, const int64_t nb) {
    __shared__ int smem_cb0[256];
    __shared__ int smem_cb1[256];
    for (int i = int(threadIdx.x); i < 256; i += int(blockDim.x)) {
        smem_cb0[i] = aqlm_pack_cb_entry(k_aqlm_l0_dev, i);
        smem_cb1[i] = aqlm_pack_cb_entry(k_aqlm_l1_dev, i);
    }
    __syncthreads();

    const int64_t idx = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (idx >= nb) {
        return;
    }
    const float d = __half2float(x[idx].d);
#pragma unroll
    for (int g = 0; g < QK_AQLM / 4; ++g) {
        const int v = r2_add4_i8(smem_cb0[x[idx].cb0[g]], smem_cb1[x[idx].cb1[g]]);
        const int8_t * w4 = (const int8_t *) &v;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            y[idx * QK_AQLM + 4*g + l] = d * float(w4[l]);
        }
    }
}

void ggml_cuda_aqlm_dequant_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_AQLM;
    const int block = 128;
    const int grid = int((nb + block - 1) / block);
    aqlm_dequant_f32_kernel<<<grid, block, 0, stream>>>((const block_aqlm *) vx, y, nb);
}

template <bool IsMulMatId>
static __global__ void aqlm_mul_mat_q8_1_kernel(
        const block_aqlm * __restrict__ w,
        const block_q8_1 * __restrict__ x_q8,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ dst,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t ne02,
        const int64_t ne03,
        const int64_t ne11,
        const int64_t ne12,
        const int64_t ne13,
        const int64_t s01_blk,
        const int64_t s02_blk,
        const int64_t s03_blk,
        const int64_t s_dst1,
        const int64_t s_dst2,
        const int64_t s_dst3,
        const int64_t ids_nb0,
        const int64_t ids_nb1,
        const int64_t ids_ne0) {
    __shared__ int smem_cb0[256];
    __shared__ int smem_cb1[256];
    const int lin = int(threadIdx.y) * 32 + int(threadIdx.x);
    for (int i = lin; i < 256; i += int(blockDim.x * blockDim.y)) {
        smem_cb0[i] = aqlm_pack_cb_entry(k_aqlm_l0_dev, i);
        smem_cb1[i] = aqlm_pack_cb_entry(k_aqlm_l1_dev, i);
    }
    __syncthreads();

    const int64_t row = int64_t(blockIdx.x) * int64_t(blockDim.y) + int64_t(threadIdx.y);
    const int64_t col = int64_t(blockIdx.y);
    const int64_t b23 = int64_t(blockIdx.z);
    if (row >= ne01) {
        return;
    }

    const int64_t nb = ne00 / QK_AQLM;
    const int lane   = int(threadIdx.x);

    const block_aqlm * w_row = nullptr;
    const block_q8_1 * x_col = nullptr;
    float * dst_ptr = nullptr;

    if constexpr (IsMulMatId) {
        const int64_t i_used = col;
        const int64_t i_tok  = b23;
        if (i_used >= ids_ne0 || i_tok >= ne12) {
            return;
        }
        const int32_t expert = *(const int32_t *)((const char *)ids + i_used * ids_nb0 + i_tok * ids_nb1);
        dst_ptr = dst + row + i_used * s_dst1 + i_tok * s_dst2;
        if (expert < 0) {
            if (lane == 0) { *dst_ptr = 0.0f; }
            return;
        }
        const int64_t x_slot = (ne11 == 1 ? 0 : i_used) + i_tok * ne11;
        w_row   = w + expert * s02_blk + row * s01_blk;
        x_col   = x_q8 + x_slot * nb;
    } else {
        const int64_t i3 = b23 / ne12;
        const int64_t i2 = b23 % ne12;
        const int64_t r2 = ne12 / ne02;
        const int64_t r3 = ne13 / ne03;
        const int64_t x_slot = col + i2 * ne11 + i3 * ne11 * ne12;
        w_row   = w + (i2 / (r2 > 0 ? r2 : 1)) * s02_blk + (i3 / (r3 > 0 ? r3 : 1)) * s03_blk + row * s01_blk;
        x_col   = x_q8 + x_slot * nb;
        dst_ptr = dst + row + col * s_dst1 + i2 * s_dst2 + i3 * s_dst3;
    }

    float sumf = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const block_aqlm & wb = w_row[b];
        const block_q8_1 & xb = x_col[b];
        int sumi = 0;
#pragma unroll
        for (int g = 0; g < QK_AQLM / 4; ++g) {
            const int w4 = r2_add4_i8(smem_cb0[wb.cb0[g]], smem_cb1[wb.cb1[g]]);
            int x4;
            memcpy(&x4, xb.qs + 4*g, sizeof(int));
            sumi = ggml_cuda_dp4a(w4, x4, sumi);
        }
        sumf += float(sumi) * (__half2float(wb.d) * __low2float(xb.ds));
    }
    sumf = warp_reduce_sum(sumf);
    if (lane == 0) {
        *dst_ptr = sumf;
    }
}

void ggml_cuda_aqlm_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool has_fwht,
        const int8_t * fwht_signs) {
    GGML_ASSERT(src0->type == GGML_TYPE_AQLM);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] % QK_AQLM == 0);

    cudaStream_t stream = ctx.stream();
    const int64_t total_x_rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t nb = src0->ne[0] / QK_AQLM;
    ggml_cuda_pool_alloc<block_q8_1> x_q8(ctx.pool(), size_t(total_x_rows * nb));
    r2_quantize_activations_q8_1(src1, x_q8.get(), has_fwht, fwht_signs, stream);

    const int64_t s01_blk = int64_t(src0->nb[1]) / sizeof(block_aqlm);
    const int64_t s02_blk = int64_t(src0->nb[2]) / sizeof(block_aqlm);
    const int64_t s03_blk = int64_t(src0->nb[3]) / sizeof(block_aqlm);
    const int64_t s_dst1  = int64_t(dst->nb[1])  / sizeof(float);
    const int64_t s_dst2  = int64_t(dst->nb[2])  / sizeof(float);
    const int64_t s_dst3  = int64_t(dst->nb[3])  / sizeof(float);

    constexpr int rows_per_block = 4;
    const dim3 block(32, rows_per_block, 1);

    if (ids != nullptr) {
        const dim3 grid(uint32_t((src0->ne[1] + rows_per_block - 1) / rows_per_block),
                        uint32_t(ids->ne[0]),
                        uint32_t(src1->ne[2]));
        aqlm_mul_mat_q8_1_kernel<true><<<grid, block, 0, stream>>>(
            (const block_aqlm *) src0->data, x_q8.get(), (const int32_t *) ids->data,
            (float *) dst->data,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src1->ne[1], src1->ne[2], src1->ne[3],
            s01_blk, s02_blk, s03_blk, s_dst1, s_dst2, s_dst3,
            int64_t(ids->nb[0]), int64_t(ids->nb[1]), ids->ne[0]);
    } else {
        const dim3 grid(uint32_t((src0->ne[1] + rows_per_block - 1) / rows_per_block),
                        uint32_t(src1->ne[1]),
                        uint32_t(src1->ne[2] * src1->ne[3]));
        aqlm_mul_mat_q8_1_kernel<false><<<grid, block, 0, stream>>>(
            (const block_aqlm *) src0->data, x_q8.get(), nullptr,
            (float *) dst->data,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src1->ne[1], src1->ne[2], src1->ne[3],
            s01_blk, s02_blk, s03_blk, s_dst1, s_dst2, s_dst3,
            0, 0, 0);
    }
}
