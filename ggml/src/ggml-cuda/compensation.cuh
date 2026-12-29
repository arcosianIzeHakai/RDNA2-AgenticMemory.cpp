#pragma once

// Phase B0 — Shared Track B compensation path (split-K safe) + FWHT activation rotation.
//
// Execution rules (gfx1030 / RDNA2, zero global weight-dequant buffers):
//   1. FWHT rotation (QuaRot / SpinQuant / rotated Q4/MXFP4/IQ*) operates strictly
//      in VGPRs/LDS on activations x ahead of Q8_1 quantization.
//   2. Low-rank residual A * B (E ~ A @ B, rank r):
//        z = B @ x    (computed once per input column/tile, [r, ncols])
//        y += A @ z   (folded into reduced output tile before write)
//   3. Sparse exact outliers S (CSR: row_ptr[rows+1], col_idx[nnz], val[nnz] fp16):
//        y += S @ x   (accumulated over matching K-slice alongside main loop)
//
// No per-format compensation logic lives inside any unpacker.

#include "common.cuh"

#include <cstdint>

struct ggml_cuda_comp_desc {
    // Low-rank A [rows, rank] and B [rank, cols] stored as FP16 (row-major).
    const half * A = nullptr;
    const half * B = nullptr;
    int64_t      rank = 0;

    // Sparse exact outlier CSR matrix S [rows, cols].
    const int32_t  * s_row_ptr = nullptr;
    const uint32_t * s_col_idx = nullptr;
    const half     * s_val     = nullptr;
    int64_t          s_nnz     = 0;

    // Optional block-128 Hadamard sign vector (+1/-1) for rotated formats.
    const int8_t * fwht_signs = nullptr;
    int64_t        fwht_block = 128;

    bool active() const {
        return (rank > 0 && A != nullptr && B != nullptr) ||
               (s_nnz > 0 && s_row_ptr != nullptr && s_col_idx != nullptr && s_val != nullptr);
    }
};

// In-register/LDS block-128 Fast Walsh-Hadamard Transform (normalized by 1/sqrt(128))
// applied directly to activations x ahead of Q8_1 quantization.
// Grid: one block per (row, 128-element chunk); blockDim.x = 32 (one RDNA2 wave).
static __global__ void ggml_cuda_fwht_128_f32_kernel(
        const float  * __restrict__ src,
        float        * __restrict__ dst,
        const int8_t * __restrict__ signs,
        const int64_t cols,
        const int64_t n_rows) {
    const int64_t chunks_per_row = cols / 128;
    const int64_t global_chunk   = int64_t(blockIdx.x);
    const int64_t row            = global_chunk / chunks_per_row;
    if (row >= n_rows) {
        return;
    }
    const int64_t chunk = global_chunk % chunks_per_row;
    const int     lane  = int(threadIdx.x); // 0..31

    const int64_t base = row * cols + chunk * 128;

    float v0 = src[base + lane +  0];
    float v1 = src[base + lane + 32];
    float v2 = src[base + lane + 64];
    float v3 = src[base + lane + 96];

    if (signs != nullptr) {
        const int64_t sbase = chunk * 128;
        v0 *= float(signs[sbase + lane +  0]);
        v1 *= float(signs[sbase + lane + 32]);
        v2 *= float(signs[sbase + lane + 64]);
        v3 *= float(signs[sbase + lane + 96]);
    }

    // Intra-lane butterflies (strides 32, 64)
    float a0 = v0 + v1; float b0 = v0 - v1;
    float a1 = v2 + v3; float b1 = v2 - v3;
    v0 = a0 + a1; v2 = a0 - a1;
    v1 = b0 + b1; v3 = b0 - b1;

    // Warp shuffle butterflies (strides 1, 2, 4, 8, 16)
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float o0 = ggml_cuda_shfl_xor(v0, offset, 32);
        const float o1 = ggml_cuda_shfl_xor(v1, offset, 32);
        const float o2 = ggml_cuda_shfl_xor(v2, offset, 32);
        const float o3 = ggml_cuda_shfl_xor(v3, offset, 32);
        const bool  hi = (lane & offset) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }

    constexpr float inv_sqrt_128 = 0.08838834764831845f; // 1 / sqrt(128)
    dst[base + lane +  0] = v0 * inv_sqrt_128;
    dst[base + lane + 32] = v1 * inv_sqrt_128;
    dst[base + lane + 64] = v2 * inv_sqrt_128;
    dst[base + lane + 96] = v3 * inv_sqrt_128;
}

// Compute z[col, r] = sum_k B[r, k] * x[col, k]
// B: [rank, cols] FP16 row-major; x: [ncols_x, cols] F32 row-major; z: [ncols_x, rank] F32.
static __global__ void ggml_cuda_comp_bx_f16_kernel(
        const half  * __restrict__ B,
        const float * __restrict__ x,
        float       * __restrict__ z,
        const int64_t rank,
        const int64_t cols,
        const int64_t ncols_x) {
    const int64_t r   = int64_t(blockIdx.x);
    const int64_t col = int64_t(blockIdx.y);
    if (r >= rank || col >= ncols_x) {
        return;
    }

    const half  * b_row = B + r * cols;
    const float * x_col = x + col * cols;

    float sum = 0.0f;
    for (int64_t k = int64_t(threadIdx.x); k < cols; k += int64_t(blockDim.x)) {
        sum += __half2float(b_row[k]) * x_col[k];
    }

    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    const int wid  = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    if (lane == 0) {
        smem[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        const int nwarps = int(blockDim.x) / 32;
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            z[col * rank + r] = val;
        }
    }
}

// Fold y[col, row] += (A @ z)[col, row] + (S @ x)[col, row]
// Split-K safe: applied once on the reduced output tile dst[col, row].
static __global__ void ggml_cuda_comp_apply_ab_s_kernel(
        const half     * __restrict__ A,
        const float    * __restrict__ z,
        const int32_t  * __restrict__ s_row_ptr,
        const uint32_t * __restrict__ s_col_idx,
        const half     * __restrict__ s_val,
        const float    * __restrict__ x,
        float          * __restrict__ dst,
        const int64_t rows,
        const int64_t cols,
        const int64_t rank,
        const int64_t ncols_x,
        const bool    has_ab,
        const bool    has_s) {
    const int64_t row = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    const int64_t col = int64_t(blockIdx.y);
    if (row >= rows || col >= ncols_x) {
        return;
    }

    float acc = 0.0f;
    if (has_ab) {
        const half  * a_row = A + row * rank;
        const float * z_col = z + col * rank;
        for (int64_t r = 0; r < rank; ++r) {
            acc += __half2float(a_row[r]) * z_col[r];
        }
    }
    if (has_s) {
        const int32_t beg   = s_row_ptr[row];
        const int32_t end   = s_row_ptr[row + 1];
        const float * x_col = x + col * cols;
        for (int32_t idx = beg; idx < end; ++idx) {
            acc += __half2float(s_val[idx]) * x_col[s_col_idx[idx]];
        }
    }
    dst[col * rows + row] += acc;
}

static inline void ggml_cuda_comp_launch(
        const ggml_cuda_comp_desc & desc,
        const float * x,
        float       * dst,
        float       * z_scratch,
        const int64_t rows,
        const int64_t cols,
        const int64_t ncols_x,
        cudaStream_t  stream) {
    if (!desc.active() || rows <= 0 || cols <= 0 || ncols_x <= 0) {
        return;
    }
    const bool has_ab = desc.rank > 0 && desc.A != nullptr && desc.B != nullptr && z_scratch != nullptr;
    const bool has_s  = desc.s_nnz > 0 && desc.s_row_ptr != nullptr && desc.s_col_idx != nullptr && desc.s_val != nullptr;

    if (has_ab) {
        const dim3 grid_b(uint32_t(desc.rank), uint32_t(ncols_x), 1);
        const dim3 block_b(256, 1, 1);
        ggml_cuda_comp_bx_f16_kernel<<<grid_b, block_b, 0, stream>>>(
            desc.B, x, z_scratch, desc.rank, cols, ncols_x);
    }

    if (has_ab || has_s) {
        constexpr int64_t kBlock = 128;
        const dim3 grid_a(uint32_t((rows + kBlock - 1) / kBlock), uint32_t(ncols_x), 1);
        const dim3 block_a(uint32_t(kBlock), 1, 1);
        ggml_cuda_comp_apply_ab_s_kernel<<<grid_a, block_a, 0, stream>>>(
            desc.A, z_scratch,
            desc.s_row_ptr, desc.s_col_idx, desc.s_val,
            x, dst, rows, cols, desc.rank, ncols_x,
            has_ab, has_s);
    }
}

static inline void ggml_cuda_fwht_128_launch(
        const float  * src,
        float        * dst,
        const int8_t * signs,
        const int64_t  cols,
        const int64_t  n_rows,
        cudaStream_t   stream) {
    if (cols <= 0 || (cols % 128) != 0 || n_rows <= 0) {
        return;
    }
    const int64_t total_chunks = (cols / 128) * n_rows;
    ggml_cuda_fwht_128_f32_kernel<<<uint32_t(total_chunks), 32, 0, stream>>>(
        src, dst, signs, cols, n_rows);
}
