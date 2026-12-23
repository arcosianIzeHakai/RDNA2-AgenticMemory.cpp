#pragma once

// Experimental, opt-in HIP path for architectures without matrix instructions.
// Keep persistent KVarN records and reconstruct only one bounded K/V window.
// The existing generic F16 tile kernel supplies normalized output plus FP32
// (maximum, denominator); an online FP32 merge preserves one global softmax.
#include "fattn.cuh"
#include "fattn-tile.cuh"
#include "fattn-mma-kvarn-case-decl.cuh"
#include "fattn-mma-kvarn-impl.cuh"

#if defined(GGML_USE_HIP) && defined(GGML_CUDA_KVARN)

static bool ggml_cuda_fattn_kvarn_tile_window_requested(int device, const ggml_tensor * dst) {
    const char * enabled = getenv("GGML_KVARN_RDNA2_WINDOW");
    const char * window = getenv("GGML_KVARN_WINDOW");
    const char * decode = getenv("GGML_KVARN_RDNA2_WINDOW_DECODE");
    if (enabled == nullptr || atoi(enabled) == 0 ||
            (window != nullptr && atoi(window) == 0) || dst == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    const auto & info = ggml_cuda_info().devices[device];
    const auto * q = dst->src[0];
    // D128, one stream. Decode is independently opt-in so the validated
    // prefill-only behavior remains available without changing cache records.
    return !amd_wmma_available(info.cc) && !amd_mfma_available(info.cc) &&
        q->ne[0] == 128 && q->ne[3] == 1 &&
        (q->ne[1] > 16 || (q->ne[1] > 0 && decode != nullptr && atoi(decode) != 0));
}

// D128-only padded dequantizer. Invalid padded rows never read records.
// All waves reach barriers; storage head stride is padded_length, not true_length.
static __global__ void ggml_cuda_fattn_kvarn_tile_dequant_padded(
        const ggml_cuda_fattn_kvarn_desc * k_descs,
        const ggml_cuda_fattn_kvarn_desc * v_descs,
        half * k_f16, half * v_f16,
        int begin, int true_length, int padded_length, int n_kv_heads) {
    constexpr int D = 128;
    constexpr int wave = ggml_cuda_get_physical_warp_size();
    const int token = blockIdx.x;
    const int head = blockIdx.y;
    const int stream = blockIdx.z;
    const int side = threadIdx.x / wave;
    const int lane = threadIdx.x % wave;
    if (side >= 2 || token >= padded_length) {
        return;
    }
    const auto & desc = (side == 0 ? k_descs : v_descs)[size_t(stream) * n_kv_heads + head];
    __shared__ float scratch[2][2][D];
    float * row = scratch[side][0];
    float * work = scratch[side][1];
    ggml_cuda_fattn_kvarn_load_rotated_slice_warp(desc, begin + token, 0, token < true_length, row, lane);
    __syncthreads();
    float * output = row;
    if (desc.original_domain != 0) {
        output = ggml_cuda_fattn_kvarn_inverse_wht_128_warp(row, work, lane);
    }
    half * out = (side == 0 ? k_f16 : v_f16) +
        ((size_t(stream) * n_kv_heads + head) * padded_length + token) * D;
    for (int d = lane; d < D; d += wave) {
        out[d] = __float2half(output[d]);
    }
}

static __global__ void ggml_cuda_fattn_kvarn_tile_pack_mask(
        const char * source, half * packed,
        size_t nb0, size_t nb1, size_t nb2, size_t nb3,
        int begin, int true_length, int length, int n_query, int n_head, int n_stream) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t count = size_t(length) * n_query * n_head * n_stream;
    if (i >= count) {
        return;
    }
    size_t rest = i;
    const int key = int(rest % length); rest /= length;
    const int query = int(rest % n_query); rest /= n_query;
    const int head = int(rest % n_head); rest /= n_head;
    const int stream = int(rest);
    if (key >= true_length) {
        packed[i] = __float2half(-INFINITY);
        return;
    }
    packed[i] = *reinterpret_cast<const half *>(
        source + size_t(begin + key) * nb0 + size_t(query) * nb1 +
        size_t(head) * nb2 + size_t(stream) * nb3);
}

// Inputs from the stock tile kernel are normalized O and its original FP32
// max/denominator. Accumulator remains unnormalized until the final division.
// Zero-denominator chunks (e.g. entirely masked future keys) contribute zero.
template<int D>
static __global__ void ggml_cuda_fattn_kvarn_tile_merge(
        const float * partial, const float2 * partial_meta,
        float * accumulated, float2 * accumulated_meta, bool first) {
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float factors[4];
    if (d == 0) {
        const float2 a = first ? make_float2(-INFINITY, 0.0f) : accumulated_meta[row];
        const float2 b = partial_meta[row];
        const bool have_a = a.y > 0.0f;
        const bool have_b = b.y > 0.0f;
        const float m = have_a && have_b ? fmaxf(a.x, b.x) :
            have_a ? a.x : have_b ? b.x : -INFINITY;
        const float wa = have_a ? expf(a.x - m) : 0.0f;
        const float wb = have_b ? expf(b.x - m) : 0.0f;
        factors[0] = wa;
        factors[1] = have_b ? b.y * wb : 0.0f;
        factors[2] = m;
        factors[3] = a.y * wa + (have_b ? b.y * wb : 0.0f);
    }
    __syncthreads();
    const size_t i = size_t(row) * D + d;
    const float old_value = !first && factors[0] > 0.0f ? accumulated[i] * factors[0] : 0.0f;
    // Avoid 0 * NaN when an all-masked partial has no defined normalized O.
    const float new_value = factors[1] > 0.0f ? partial[i] * factors[1] : 0.0f;
    accumulated[i] = old_value + new_value;
    if (d == 0) {
        accumulated_meta[row] = make_float2(factors[2], factors[3]);
    }
}

static void ggml_cuda_fattn_kvarn_tile_shape(
        ggml_tensor & tensor, ggml_type type, void * data,
        int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    tensor.type = type;
    tensor.data = data;
    tensor.op = GGML_OP_NONE;
    tensor.view_src = nullptr;
    tensor.view_offs = 0;
    for (auto & source : tensor.src) {
        source = nullptr;
    }
    tensor.ne[0] = n0; tensor.ne[1] = n1; tensor.ne[2] = n2; tensor.ne[3] = n3;
    tensor.nb[0] = ggml_type_size(type);
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        tensor.nb[axis] = tensor.nb[axis - 1] * tensor.ne[axis - 1];
    }
}

static bool ggml_cuda_fattn_kvarn_try_tile_window(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_cuda_fattn_kvarn_plan & plan) {
    constexpr int D = 128;
    if (!ggml_cuda_fattn_kvarn_tile_window_requested(ctx.device, dst) ||
            plan.head_dim != D || plan.n_stream != 1 || plan.n_kv <= 0 ||
            ggml_cuda_fattn_kvarn_domain(dst) != GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_ROTATED ||
            dst->src[4] != nullptr || dst->src[5] != nullptr || dst->src[6] != nullptr ||
            dst->src[7] != nullptr || dst->src[9] != nullptr ||
            dst->src[10] != nullptr || dst->src[11] != nullptr ||
            (dst->src[8] != nullptr && dst->src[8]->type != GGML_TYPE_F32) ||
            ggml_flash_attn_ext_has_indexed_bias(dst)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    if (!mask || q->type != GGML_TYPE_F32 || q->ne[2] % plan.n_kv_heads != 0 ||
            (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] < plan.n_kv))) {
        return false;
    }
    // The CLI chunk controls scratch only, never retained context. A hard64K
    // cap prevents an accidental whole750k F16 allocation. Align the scratch
    // chunk to the stock tile kernel's key-block contract.
    const int requested = ggml_get_op_params_i32(dst, GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK);
    const int configured = requested > 0 ? requested : 4096;
    const int chunk = GGML_PAD(std::min(plan.n_kv, std::min(65536, std::max(256, configured))), 256);
    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();
    const size_t n_desc = size_t(plan.n_stream) * plan.n_kv_heads;
    const size_t n_rows = size_t(q->ne[1]) * q->ne[2] * q->ne[3];
    ggml_cuda_pool_alloc<ggml_cuda_fattn_kvarn_desc> kd(pool, n_desc), vd(pool, n_desc);
    ggml_cuda_fattn_kvarn_init_descs(plan, kd.get(), vd.get(), 0, 0, stream);
    ggml_cuda_pool_alloc<half> k_data(pool, size_t(chunk) * plan.n_kv_heads * plan.n_stream * D);
    ggml_cuda_pool_alloc<half> v_data(pool, size_t(chunk) * plan.n_kv_heads * plan.n_stream * D);
    ggml_cuda_pool_alloc<float2> partial_meta(pool, n_rows), acc_meta(pool, n_rows);
    const size_t mask_count = mask ? size_t(chunk) * mask->ne[1] * mask->ne[2] * mask->ne[3] : 0;
    ggml_cuda_pool_alloc<half> packed_mask(pool, std::max(size_t(1), mask_count));
    ggml_tensor k = *dst->src[1], v = *dst->src[2], m = mask ? *mask : ggml_tensor{};
    ggml_tensor meta = {}, pass = *dst;
    ggml_cuda_fattn_kvarn_tile_shape(k, GGML_TYPE_F16, k_data.get(), D, chunk, plan.n_kv_heads, plan.n_stream);
    ggml_cuda_fattn_kvarn_tile_shape(v, GGML_TYPE_F16, v_data.get(), D, chunk, plan.n_kv_heads, plan.n_stream);
    ggml_cuda_fattn_kvarn_tile_shape(meta, GGML_TYPE_F32, partial_meta.get(), 2, q->ne[2], q->ne[1], q->ne[3]);
    if (mask) {
        ggml_cuda_fattn_kvarn_tile_shape(m, GGML_TYPE_F16, packed_mask.get(), chunk, mask->ne[1], mask->ne[2], mask->ne[3]);
    }
    for (auto & source : pass.src) {
        source = nullptr;
    }
    pass.src[0] = dst->src[0]; pass.src[1] = &k; pass.src[2] = &v;
    pass.src[3] = mask ? &m : nullptr; pass.src[8] = &meta;
    pass.view_src = nullptr; pass.view_offs = 0; pass.data = nullptr;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_DOMAIN] = GGML_FLASH_ATTN_EXT_KVARN_DOMAIN_AUTO;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_WINDOW_CHUNK] = 0;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_KVARN_NON_CAUSAL_MASK] = 0;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_BODYLESS] = 0;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_TAIL_HISTORY_SLOTS] = 0;
    pass.op_params[GGML_FLASH_ATTN_EXT_OP_PARAM_INDEXED_BIAS] = 0;
    // Stock FA uses output-adjacent fixup storage. Reserve its full advertised
    // size, not merely n_rows*D, before calling its public host dispatcher.
    const size_t pass_bytes = ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, &pass);
    ggml_cuda_pool_alloc<char> partial(pool, pass_bytes + 256);
    pass.data = partial.get();
    GGML_ASSERT(ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, &pass) <= partial.actual_size);
    const auto finalize = ggml_cuda_fattn_kvarn_window_finalize_get_kernel<D>();
    const int physical_wave = ggml_cuda_info().devices[ctx.device].warp_size;
    const dim3 dequant_block(2 * plan.slices * physical_wave, 1, 1);
    for (int begin = 0; begin < plan.n_kv; begin += chunk) {
        const int true_length = std::min(chunk, plan.n_kv - begin);
        const int length = GGML_PAD(true_length, 256);
        ggml_cuda_fattn_kvarn_tile_shape(k, GGML_TYPE_F16, k_data.get(), D, length, plan.n_kv_heads, plan.n_stream);
        ggml_cuda_fattn_kvarn_tile_shape(v, GGML_TYPE_F16, v_data.get(), D, length, plan.n_kv_heads, plan.n_stream);
        const dim3 dequant_grid(length, plan.n_kv_heads, plan.n_stream);
        ggml_cuda_fattn_kvarn_tile_dequant_padded<<<dequant_grid, dequant_block, 0, stream>>>(
            kd.get(), vd.get(), k_data.get(), v_data.get(), begin, true_length, length, plan.n_kv_heads);
        if (mask) {
            ggml_cuda_fattn_kvarn_tile_shape(m, GGML_TYPE_F16, packed_mask.get(), length, mask->ne[1], mask->ne[2], mask->ne[3]);
            const size_t count = size_t(length) * mask->ne[1] * mask->ne[2] * mask->ne[3];
            ggml_cuda_fattn_kvarn_tile_pack_mask<<<(count + 255) / 256, 256, 0, stream>>>(
                static_cast<const char *>(mask->data), packed_mask.get(),
                mask->nb[0], mask->nb[1], mask->nb[2], mask->nb[3],
                begin, true_length, length, mask->ne[1], mask->ne[2], mask->ne[3]);
        }
        ggml_cuda_flash_attn_ext_tile(ctx, &pass);
        ggml_cuda_fattn_kvarn_tile_merge<D><<<n_rows, D, 0, stream>>>(
            static_cast<const float *>(pass.data), partial_meta.get(),
            static_cast<float *>(dst->data), acc_meta.get(), begin == 0);
    }
    float2 * output_meta = dst->src[8] ? static_cast<float2 *>(dst->src[8]->data) : nullptr;
    ggml_cuda_kernel_launch_params final_params(dim3(n_rows, 1, 1), dim3(D, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(finalize, final_params,
        static_cast<float *>(dst->data), acc_meta.get(), output_meta, int(n_rows));
    CUDA_CHECK(cudaGetLastError());
    const uint64_t descriptor_bytes = kd.actual_size + vd.actual_size;
    const uint64_t output_bytes = partial.actual_size + k_data.actual_size + v_data.actual_size + packed_mask.actual_size;
    const uint64_t metadata_bytes = partial_meta.actual_size + acc_meta.actual_size;
    ggml_cuda_kv_memory_transient_stats_record_kvarn(descriptor_bytes, output_bytes, metadata_bytes,
        descriptor_bytes + output_bytes + metadata_bytes);
    return true;
}

#endif
