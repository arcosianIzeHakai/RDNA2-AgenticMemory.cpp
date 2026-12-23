// 1117 - mixed-format attention score kernel (HIP/CUDA).
//
// Mirrors the CPU reference (tools/server/server-palquant.cpp): each KV block
// stores one fp32 scale followed by signed codes bit-packed LSB-first at the
// format's width, and the 4-bit-per-block header names that width. One thread
// computes one score q . k_t, reading block t at its own format.

#include "palquant-attn.cuh"

#include <hip/hip_runtime.h>

namespace {

// Reads `bits` bits starting at stream bit `bit` (LSB first, up to 8 bits).
__device__ __forceinline__ int palquant_unpack(const unsigned char * codes, long long bit, int bits) {
    const long long byte = bit >> 3;
    const int shift = int(bit & 7);
    unsigned int value = unsigned(codes[byte]) >> shift;
    if (shift + bits > 8) {
        value |= unsigned(codes[byte + 1]) << (8 - shift);
    }
    return int(value & ((1u << bits) - 1u));
}

} // namespace

extern "C" __global__ void palquant_attn_score_f32(
        const float * __restrict__ query,
        const unsigned char * __restrict__ k_payload,
        const int * __restrict__ header,
        float * __restrict__ scores,
        const int n_blocks,
        const int head_dim) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n_blocks) {
        return;
    }
    const int bits = (header[t >> 3] >> ((t & 7) * 4)) & 0xF;
    if (bits < 1 || bits > 8) {
        scores[t] = 0.0f;
        return;
    }
    const long long code_bytes = (static_cast<long long>(head_dim) * bits + 7) / 8;
    const unsigned char * block = k_payload + static_cast<long long>(t) * (sizeof(float) + code_bytes);
    const unsigned int scale_bits = unsigned(block[0]) | (unsigned(block[1]) << 8) |
            (unsigned(block[2]) << 16) | (unsigned(block[3]) << 24);
    const float scale = __int_as_float(int(scale_bits));
    const unsigned char * codes = block + sizeof(float);
    const int sign_bit = 1 << (bits - 1);
    const int span = 1 << bits;
    float dot = 0.0f;
    for (int i = 0; i < head_dim; ++i) {
        const int field = palquant_unpack(codes, static_cast<long long>(i) * bits, bits);
        const int code = field >= sign_bit ? field - span : field;
        dot += query[i] * float(code) * scale;
    }
    scores[t] = dot;
}

bool palquant_attn_score_launch(
        const float * query, const unsigned char * k_payload, const int * header,
        float * scores, int n_blocks, int head_dim, hipStream_t stream) {
    if (query == nullptr || k_payload == nullptr || header == nullptr || scores == nullptr ||
            n_blocks <= 0 || head_dim <= 0) {
        return false;
    }
    // The payload size depends on each block's format: validate the header and
    // sum the block extents before allocating.
    size_t payload_bytes = 0;
    for (int t = 0; t < n_blocks; ++t) {
        const int bits = (header[t / 8] >> ((t % 8) * 4)) & 0xF;
        if (bits < 1 || bits > 8) {
            return false;
        }
        payload_bytes += sizeof(float) + (size_t(head_dim) * bits + 7) / 8;
    }
    const size_t query_bytes  = size_t(head_dim) * sizeof(float);
    const size_t header_bytes = size_t((n_blocks + 7) / 8) * sizeof(int);
    const size_t score_bytes  = size_t(n_blocks) * sizeof(float);

    float * d_query = nullptr;
    unsigned char * d_payload = nullptr;
    int * d_header = nullptr;
    float * d_scores = nullptr;
    bool ok = hipMalloc(&d_query, query_bytes) == hipSuccess &&
              hipMalloc(&d_payload, payload_bytes) == hipSuccess &&
              hipMalloc(&d_header, header_bytes) == hipSuccess &&
              hipMalloc(&d_scores, score_bytes) == hipSuccess;
    if (ok) {
        ok = hipMemcpyAsync(d_query, query, query_bytes, hipMemcpyHostToDevice, stream) == hipSuccess &&
             hipMemcpyAsync(d_payload, k_payload, payload_bytes, hipMemcpyHostToDevice, stream) == hipSuccess &&
             hipMemcpyAsync(d_header, header, header_bytes, hipMemcpyHostToDevice, stream) == hipSuccess;
    }
    if (ok) {
        const int threads = 128;
        const int blocks = (n_blocks + threads - 1) / threads;
        palquant_attn_score_f32<<<blocks, threads, 0, stream>>>(
                d_query, d_payload, d_header, d_scores, n_blocks, head_dim);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) {
        ok = hipMemcpyAsync(scores, d_scores, score_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
             hipStreamSynchronize(stream) == hipSuccess;
    }
    if (d_query)   hipFree(d_query);
    if (d_payload) hipFree(d_payload);
    if (d_header)  hipFree(d_header);
    if (d_scores)  hipFree(d_scores);
    return ok;
}
