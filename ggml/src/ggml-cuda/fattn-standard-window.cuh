#pragma once
// Opt-in bounded scratch for standard Q4_0 K / Q3_0, Q3_1 or Q4_0 V on RDNA2.
// Every KV row is visited; chunks change temporary storage, not attention span.
// Included after fattn.cuh/fattn-tile.cuh by its single owning TU.
#include "dequantize.cuh"

#if defined(GGML_USE_HIP)
static bool ggml_cuda_fattn_standard_window_requested(int device, const ggml_tensor * dst) {
    const char * enabled = getenv("GGML_KVARN_RDNA2_WINDOW");
    if (!enabled || atoi(enabled) == 0 || !dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) return false;
    const auto & info = ggml_cuda_info().devices[device];
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * m=dst->src[3];
    // Keep the existing direct-quantized one/two-query decode route unchanged.
    if (amd_wmma_available(info.cc) || amd_mfma_available(info.cc) || info.warp_size != 32 ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_Q4_0 ||
        (v->type != GGML_TYPE_Q3_0 && v->type != GGML_TYPE_Q3_1 && v->type != GGML_TYPE_Q4_0) ||
        q->ne[0] != 256 || k->ne[0] != 256 || v->ne[0] != 256 ||
        q->ne[1] <= 2 || q->ne[1] > 16 || q->ne[3] != 1 ||
        k->ne[1] <= 0 || k->ne[1] != v->ne[1] || k->ne[2] != 4 || v->ne[2] != 4 ||
        q->ne[2] != 16 || k->ne[3] != 1 || v->ne[3] != 1 ||
        k->nb[0] != sizeof(block_q4_0) ||
        v->nb[0] != ggml_type_size(v->type) ||
        !m || m->type != GGML_TYPE_F16 || m->ne[0] < k->ne[1] || m->ne[1] < q->ne[1] ||
        m->ne[2] != 1 || m->ne[3] != 1 || ggml_flash_attn_ext_has_indexed_bias(dst)) return false;
    for (int i=4;i<GGML_MAX_SRC;++i) if (dst->src[i]) return false;
    float max_bias=0; memcpy(&max_bias, reinterpret_cast<const float *>(dst->op_params)+1, sizeof(max_bias));
    return max_bias == 0.0f;
}

static __global__ void ggml_cuda_fattn_standard_dequant_padded(
        const char * source_k, const char * source_v, half * dest_k, half * dest_v,
        size_t kn1, size_t kn2, size_t vn1, size_t vn2,
        int begin, int true_length, int padded_length, int value_type) {
    constexpr int D=256, pairs=D/2;
    const int token=blockIdx.x, head=blockIdx.y;
    const int side=threadIdx.x/pairs, pair=threadIdx.x%pairs;
    const int ib=pair/16, iqs=pair%16;
    float2 value=make_float2(0.0f,0.0f);
    if (token < true_length) {
        const char * row = side == 0 ? source_k + size_t(begin+token)*kn1 + size_t(head)*kn2 :
                                      source_v + size_t(begin+token)*vn1 + size_t(head)*vn2;
        if (side == 0 || value_type == GGML_TYPE_Q4_0) dequantize_q4_0(row,ib,iqs,value);
        else if (value_type == GGML_TYPE_Q3_0) dequantize_q3_0(row,ib,iqs,value);
        else dequantize_q3_1(row,ib,iqs,value);
    }
    half * out=(side == 0 ? dest_k : dest_v) + (size_t(head)*padded_length+token)*D+ib*32;
    out[iqs]=__float2half(value.x); out[iqs+16]=__float2half(value.y);
}
static __global__ void ggml_cuda_fattn_standard_tile_pack_mask(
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
static __global__ void ggml_cuda_fattn_standard_tile_merge(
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

static void ggml_cuda_fattn_standard_tile_shape(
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


static __global__ void ggml_cuda_fattn_standard_finalize(
        float * output, const float2 * metadata, int rows) {
    const int row=blockIdx.x, d=threadIdx.x;
    if (row >= rows) return;
    const float den=metadata[row].y;
    output[size_t(row)*256+d]=den > 0.0f ? output[size_t(row)*256+d]/den : 0.0f;
}

static bool ggml_cuda_fattn_standard_try_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_fattn_standard_window_requested(ctx.device,dst)) return false;
    constexpr int D=256, heads=4;
    const auto * q=dst->src[0], * source_k=dst->src[1], * source_v=dst->src[2], * source_mask=dst->src[3];
    const int n_kv=int(source_k->ne[1]);
    // Limit the stock tile's FP16 local accumulation; merge each partial in FP32.
    const int chunk=GGML_PAD(std::min(n_kv,1024),256);
    const size_t n_rows=size_t(q->ne[1])*q->ne[2];
    auto & pool=ctx.pool(); const auto stream=ctx.stream();
    ggml_cuda_pool_alloc<half> k_data(pool,size_t(chunk)*heads*D),v_data(pool,size_t(chunk)*heads*D);
    ggml_cuda_pool_alloc<float2> partial_meta(pool,n_rows),acc_meta(pool,n_rows);
    ggml_cuda_pool_alloc<half> packed_mask(pool,size_t(chunk)*source_mask->ne[1]);
    ggml_tensor k=*source_k,v=*source_v,m=*source_mask,meta={},pass=*dst;
    ggml_cuda_fattn_standard_tile_shape(k,GGML_TYPE_F16,k_data.get(),D,chunk,heads,1);
    ggml_cuda_fattn_standard_tile_shape(v,GGML_TYPE_F16,v_data.get(),D,chunk,heads,1);
    ggml_cuda_fattn_standard_tile_shape(m,GGML_TYPE_F16,packed_mask.get(),chunk,source_mask->ne[1],1,1);
    ggml_cuda_fattn_standard_tile_shape(meta,GGML_TYPE_F32,partial_meta.get(),2,q->ne[2],q->ne[1],1);
    for (auto & source:pass.src) source=nullptr;
    pass.src[0]=dst->src[0];pass.src[1]=&k;pass.src[2]=&v;pass.src[3]=&m;pass.src[8]=&meta;
    pass.view_src=nullptr;pass.view_offs=0;pass.data=nullptr;
    const size_t pass_bytes=ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device,&pass);
    ggml_cuda_pool_alloc<char> partial(pool,pass_bytes+256);
    pass.data=partial.get();
    for (int begin=0;begin<n_kv;begin+=chunk) {
        const int true_length=std::min(chunk,n_kv-begin),length=GGML_PAD(true_length,256);
        ggml_cuda_fattn_standard_tile_shape(k,GGML_TYPE_F16,k_data.get(),D,length,heads,1);
        ggml_cuda_fattn_standard_tile_shape(v,GGML_TYPE_F16,v_data.get(),D,length,heads,1);
        ggml_cuda_fattn_standard_dequant_padded<<<dim3(length,heads,1),256,0,stream>>>(
            static_cast<const char *>(source_k->data),static_cast<const char *>(source_v->data),
            k_data.get(),v_data.get(),source_k->nb[1],source_k->nb[2],source_v->nb[1],source_v->nb[2],
            begin,true_length,length,int(source_v->type));
        ggml_cuda_fattn_standard_tile_shape(m,GGML_TYPE_F16,packed_mask.get(),length,source_mask->ne[1],1,1);
        const size_t count=size_t(length)*source_mask->ne[1];
        ggml_cuda_fattn_standard_tile_pack_mask<<<(count+255)/256,256,0,stream>>>(
            static_cast<const char *>(source_mask->data),packed_mask.get(),
            source_mask->nb[0],source_mask->nb[1],source_mask->nb[2],source_mask->nb[3],
            begin,true_length,length,source_mask->ne[1],1,1);
        ggml_cuda_flash_attn_ext_tile(ctx,&pass);
        ggml_cuda_fattn_standard_tile_merge<D><<<n_rows,D,0,stream>>>(
            static_cast<const float *>(pass.data),partial_meta.get(),
            static_cast<float *>(dst->data),acc_meta.get(),begin == 0);
    }
    ggml_cuda_fattn_standard_finalize<<<n_rows,D,0,stream>>>(static_cast<float *>(dst->data),acc_meta.get(),int(n_rows));
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif
