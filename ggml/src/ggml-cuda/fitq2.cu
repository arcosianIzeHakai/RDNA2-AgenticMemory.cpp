#include "r2-standalone-formats.cuh"

// Standalone Wave64/gfx1030 translation unit for GGML_TYPE_FITQ2 (15-code non-uniform fq ladder).
// Zero global-memory weight-dequant buffers; exact int8 register unpack -> Q8_1 dp4a/sdot4.

static __constant__ int8_t k_fitq2_lut_dev[16] = {
    -96, -72, -54, -38, -26, -16, -8, 0, 8, 16, 26, 38, 54, 72, 96, 0
};

static __global__ void fitq2_dequant_f32_kernel(const block_fitq2 * __restrict__ x, float * __restrict__ y, const int64_t nb) {
    const int64_t idx = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (idx >= nb) {
        return;
    }
    const float d = __half2float(x[idx].d);
#pragma unroll
    for (int j = 0; j < QK_FITQ2 / 2; ++j) {
        const uint8_t q = x[idx].qs[j];
        y[idx * QK_FITQ2 + 2*j + 0] = d * float(k_fitq2_lut_dev[q & 0x0F]);
        y[idx * QK_FITQ2 + 2*j + 1] = d * float(k_fitq2_lut_dev[q >> 4]);
    }
}

void ggml_cuda_fitq2_dequant_f32(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_FITQ2;
    const int block = 128;
    const int grid = int((nb + block - 1) / block);
    fitq2_dequant_f32_kernel<<<grid, block, 0, stream>>>((const block_fitq2 *) vx, y, nb);
}

// Each warp computes one (row, col_group) output. Zero global weight dequant.
template <bool IsMulMatId>
static __global__ void fitq2_mul_mat_q8_1_kernel(
        const block_fitq2 * __restrict__ w,
        const block_q8_1  * __restrict__ x_q8,
        const int32_t     * __restrict__ ids,
        float             * __restrict__ dst,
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
    __shared__ int8_t smem_lut[16];
    if (threadIdx.x < 16 && threadIdx.y == 0) {
        smem_lut[threadIdx.x] = k_fitq2_lut_dev[threadIdx.x];
    }
    __syncthreads();

    const int64_t row = int64_t(blockIdx.x) * int64_t(blockDim.y) + int64_t(threadIdx.y);
    const int64_t col = int64_t(blockIdx.y);
    const int64_t b23 = int64_t(blockIdx.z);
    if (row >= ne01) {
        return;
    }

    const int64_t nb = ne00 / QK_FITQ2;
    const int lane   = int(threadIdx.x);

    const block_fitq2 * w_row = nullptr;
    const block_q8_1  * x_col = nullptr;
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
        const block_fitq2 & wb = w_row[b];
        const block_q8_1  & xb = x_col[b];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < QK_FITQ2 / 4; ++j) {
            const uint8_t p0 = wb.qs[2*j + 0];
            const uint8_t p1 = wb.qs[2*j + 1];
            const int w4 = r2_pack4_i8(
                smem_lut[p0 & 0x0F], smem_lut[p0 >> 4],
                smem_lut[p1 & 0x0F], smem_lut[p1 >> 4]);
            int x4;
            memcpy(&x4, xb.qs + 4*j, sizeof(int));
            sumi = ggml_cuda_dp4a(w4, x4, sumi);
        }
        sumf += float(sumi) * (__half2float(wb.d) * __low2float(xb.ds));
    }
    sumf = warp_reduce_sum(sumf);
    if (lane == 0) {
        *dst_ptr = sumf;
    }
}

void ggml_cuda_fitq2_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        bool has_fwht,
        const int8_t * fwht_signs) {
    GGML_ASSERT(src0->type == GGML_TYPE_FITQ2);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] % QK_FITQ2 == 0);

    cudaStream_t stream = ctx.stream();
    const int64_t total_x_rows = src1->ne[1] * src1->ne[2] * src1->ne[3];
    const int64_t nb = src0->ne[0] / QK_FITQ2;
    ggml_cuda_pool_alloc<block_q8_1> x_q8(ctx.pool(), size_t(total_x_rows * nb));
    r2_quantize_activations_q8_1(src1, x_q8.get(), has_fwht, fwht_signs, stream);

    const int64_t s01_blk = int64_t(src0->nb[1]) / sizeof(block_fitq2);
    const int64_t s02_blk = int64_t(src0->nb[2]) / sizeof(block_fitq2);
    const int64_t s03_blk = int64_t(src0->nb[3]) / sizeof(block_fitq2);
    const int64_t s_dst1  = int64_t(dst->nb[1])  / sizeof(float);
    const int64_t s_dst2  = int64_t(dst->nb[2])  / sizeof(float);
    const int64_t s_dst3  = int64_t(dst->nb[3])  / sizeof(float);

    constexpr int rows_per_block = 4;
    const dim3 block(32, rows_per_block, 1);

    if (ids != nullptr) {
        const dim3 grid(uint32_t((src0->ne[1] + rows_per_block - 1) / rows_per_block),
                        uint32_t(ids->ne[0]),
                        uint32_t(src1->ne[2]));
        fitq2_mul_mat_q8_1_kernel<true><<<grid, block, 0, stream>>>(
            (const block_fitq2 *) src0->data, x_q8.get(), (const int32_t *) ids->data,
            (float *) dst->data,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src1->ne[1], src1->ne[2], src1->ne[3],
            s01_blk, s02_blk, s03_blk, s_dst1, s_dst2, s_dst3,
            int64_t(ids->nb[0]), int64_t(ids->nb[1]), ids->ne[0]);
    } else {
        const dim3 grid(uint32_t((src0->ne[1] + rows_per_block - 1) / rows_per_block),
                        uint32_t(src1->ne[1]),
                        uint32_t(src1->ne[2] * src1->ne[3]));
        fitq2_mul_mat_q8_1_kernel<false><<<grid, block, 0, stream>>>(
            (const block_fitq2 *) src0->data, x_q8.get(), nullptr,
            (float *) dst->data,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src1->ne[1], src1->ne[2], src1->ne[3],
            s01_blk, s02_blk, s03_blk, s_dst1, s_dst2, s_dst3,
            0, 0, 0);
    }
}
