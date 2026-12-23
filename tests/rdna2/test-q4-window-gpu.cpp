// Isolated q4_0/q4_0 RDNA2 fixture. Does not load a model or alter presets.
// Adapted from tests/rdna2/test-standard-window-gpu.cpp.
// Golden calculation independently decodes the SAME quantized K/V bytes, then
// performs scalar FP64 dot products, softmax and weighted sums on the CPU.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

static constexpr int D=256, KV_HEADS=4, GQA=4, HEADS=KV_HEADS*GQA;
static constexpr size_t MiB=1024ull*1024ull;
static size_t initial_gpu_free=0;
static void require(bool value,const char *message) {
    if (!value) throw std::runtime_error(message);
}
static void check_ram() {
    MEMORYSTATUSEX state{}; state.dwLength=sizeof(state);
    require(GlobalMemoryStatusEx(&state) && state.ullAvailPhys>=3ull*1024*MiB,
            "less than 3 GiB free RAM; fixture stopped");
}
static float sample(uint32_t index,uint32_t salt) {
    uint32_t h=index+salt; h^=h>>16; h*=0x7feb352du;
    h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    return (float(h>>8)/16777215.0f-.5f)*.8f;
}
// q4_0: 32 elements, FP16 scale, 16 bytes containing low/high 4-bit halves.
// No ggml/GPU dequantization routine is used by this golden decoder.
static std::vector<float> decode_q4(const std::vector<uint8_t> &bytes,size_t elements) {
    require(elements%32==0 && bytes.size()==elements/32*18,"unexpected q4_0 layout");
    std::vector<float> out(elements);
    for (size_t block=0;block<elements/32;++block) {
        const auto *p=bytes.data()+block*18;
        ggml_fp16_t half; std::memcpy(&half,p,sizeof(half));
        const float scale=ggml_fp16_to_fp32(half);
        for (int j=0;j<16;++j) {
            out[block*32+j]=float(int(p[2+j]&15)-8)*scale;
            out[block*32+j+16]=float(int(p[2+j]>>4)-8)*scale;
        }
    }
    return out;
}
static bool visible(int mode,int length,int nq,int query,int key) {
    if (key>=length) return false;
    if (mode==2 && query==0 && nq>2) return false; // fully masked prefill row
    if (mode==2 && query==1) return key==0; // singleton row
    return key<=std::max(0,length-nq+query); // ordinary causal row
}
static std::vector<double> golden(const std::vector<float> &q,
        const std::vector<float> &k,const std::vector<float> &v,
        int nq,int length,int mode,float cap) {
    std::vector<double> result(size_t(nq)*HEADS*D,0.0),scores(length);
    for (int query=0;query<nq;++query) for (int head=0;head<HEADS;++head) {
        const int kv_head=head/GQA;
        double max_score=-std::numeric_limits<double>::infinity();
        for (int token=0;token<length;++token) {
            if (!visible(mode,length,nq,query,token)) {
                scores[token]=-std::numeric_limits<double>::infinity(); continue;
            }
            const size_t qi=(size_t(head)*nq+query)*D;
            const size_t ki=(size_t(token)*KV_HEADS+kv_head)*D;
            double dot=0;
            for (int d=0;d<D;++d) dot+=double(q[qi+d])*double(k[ki+d]);
            double value=dot/16.0;
            if (cap!=0) value=double(cap)*std::tanh(value/double(cap));
            scores[token]=value; max_score=std::max(max_score,value);
        }
        if (!std::isfinite(max_score)) continue; // defined zero for all masked
        double sum=0;
        for (double &score:scores) { score=std::exp(score-max_score); sum+=score; }
        require(sum>0 && std::isfinite(sum),"invalid scalar softmax denominator");
        const size_t output=(size_t(query)*HEADS+head)*D;
        for (int token=0;token<length;++token) {
            const double weight=scores[token]/sum;
            if (weight==0) continue;
            const size_t vi=(size_t(token)*KV_HEADS+kv_head)*D;
            for (int d=0;d<D;++d) result[output+d]+=weight*double(v[vi+d]);
        }
    }
    return result;
}
struct Result {
    double max_abs,relative_rms;
    size_t buffer_bytes,gpu_delta,op_alloc,stock_alloc;
    bool small_bitwise_unchanged;
};
static Result run_case(ggml_backend_t backend,int nq,int length,int mode,float cap) {
    check_ram();
    const int nk=(length+255)/256*256;
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    ggml_init_params params{8*MiB,nullptr,true};
    ggml_context *ctx=ggml_init(params); require(ctx,"context allocation failed");
    ggml_tensor *q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,D,nq,HEADS,1);
    ggml_tensor *kb=ggml_new_tensor_4d(ctx,GGML_TYPE_Q4_0,D,KV_HEADS,nk,1);
    ggml_tensor *vb=ggml_new_tensor_4d(ctx,GGML_TYPE_Q4_0,D,KV_HEADS,nk,1);
    // Actual llama cache layout: head slices inside each token row.
    ggml_tensor *k=ggml_permute(ctx,kb,0,2,1,3),*v=ggml_permute(ctx,vb,0,2,1,3);
    constexpr int MASK_QUERIES=64;
    ggml_tensor *mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,nk,MASK_QUERIES,1,1);
    ggml_tensor *actual=ggml_flash_attn_ext(ctx,q,k,v,mask,1.0f/16.0f,0.0f,cap);
    ggml_cgraph *graph=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(graph,actual);
    auto buft=ggml_backend_get_default_buffer_type(backend);
    const size_t op_alloc=ggml_backend_buft_get_alloc_size(buft,actual);
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","0");
    const size_t stock_alloc=ggml_backend_buft_get_alloc_size(buft,actual);
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    // Plan/allocation MUST use the candidate gate. The stock large FP16 path is
    // only queried above; it is never reserved/executed for nq>2 in this test.
    require(op_alloc==ggml_nbytes(actual),
            "candidate reserved full FP16 K/V or extra output staging");
    if (nq<=2) require(op_alloc==stock_alloc,"decode alloc changed under window gate");
    else require(op_alloc<stock_alloc,"bounded route did not remove stock fullcast reservation");
    ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    require(buffer,"backend buffer allocation failed");
    const size_t buffer_bytes=ggml_backend_buffer_get_size(buffer);
    require(buffer_bytes<32*MiB,"fixture tensor buffer exceeded 32 MiB");
    std::vector<float> qh(ggml_nelements(q)),source(size_t(D)*KV_HEADS*nk);
    for (size_t i=0;i<qh.size();++i) qh[i]=sample(uint32_t(i),7319);
    ggml_backend_tensor_set(q,qh.data(),0,qh.size()*sizeof(float));
    std::vector<uint8_t> k_bytes(ggml_nbytes(kb)),v_bytes(ggml_nbytes(vb));
    for (int side=0;side<2;++side) {
        for (size_t i=0;i<source.size();++i) source[i]=sample(uint32_t(i),side?93419:37139);
        auto &bytes=side?v_bytes:k_bytes;
        auto *target=side?vb:kb;
        ggml_get_type_traits(GGML_TYPE_Q4_0)->from_float_ref(source.data(),bytes.data(),source.size());
        ggml_backend_tensor_set(target,bytes.data(),0,bytes.size());
    }
    const auto kh=decode_q4(k_bytes,source.size()),vh=decode_q4(v_bytes,source.size());
    std::vector<ggml_fp16_t> mask_data(size_t(nk)*MASK_QUERIES);
    for (int row=0;row<MASK_QUERIES;++row) for (int token=0;token<nk;++token)
        mask_data[size_t(row)*nk+token]=ggml_fp32_to_fp16(visible(mode,length,nq,row,token)?0.0f:-INFINITY);
    ggml_backend_tensor_set(mask,mask_data.data(),0,mask_data.size()*sizeof(ggml_fp16_t));
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"candidate compute failed");
    ggml_backend_synchronize(backend);
    size_t free_gpu=0,total_gpu=0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend),&free_gpu,&total_gpu);
    const size_t gpu_delta=initial_gpu_free>free_gpu?initial_gpu_free-free_gpu:0;
    require(gpu_delta<=256*MiB,"fixture GPU delta exceeded 256 MiB");
    std::vector<float> output(ggml_nelements(actual));
    ggml_backend_tensor_get(actual,output.data(),0,output.size()*sizeof(float));
    bool same_small=true;
    if (nq<=2) {
        _putenv_s("GGML_KVARN_RDNA2_WINDOW","0");
        require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"direct decode comparison failed");
        ggml_backend_synchronize(backend);
        std::vector<float> stock(output.size());
        ggml_backend_tensor_get(actual,stock.data(),0,stock.size()*sizeof(float));
        same_small=std::memcmp(output.data(),stock.data(),output.size()*sizeof(float))==0;
        require(same_small,"one/two query output changed under window gate");
        _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    }
    // This golden path does not invoke a stock FA kernel or reuse its output.
    const auto expected=golden(qh,kh,vh,nq,length,mode,cap);
    double max_abs=0,squared_error=0,squared_energy=0;
    for (size_t i=0;i<output.size();++i) {
        require(std::isfinite(output[i]),"nonfinite candidate output");
        if (mode==2 && nq>2 && i<size_t(D)*HEADS) require(output[i]==0.0f,"all-masked output was not exactly zero");
        const double delta=double(output[i])-expected[i];
        max_abs=std::max(max_abs,std::abs(delta));
        squared_error+=delta*delta; squared_energy+=expected[i]*expected[i];
    }
    const double relative_rms=std::sqrt(squared_error/std::max(squared_energy,1e-30));
    // Quantized vector decode also quantizes Q internally; retain the absolute
    // gate and allow 2% relative error for those two rows. Tiled prefill uses
    // the stricter 0.2% gate. Both are compared to independent FP64 attention.
    const double relative_limit=nq<=2?.02:.002;
    std::cout<<"CASE {\"nq\":"<<nq<<",\"length\":"<<length<<",\"padded_length\":"<<nk
             <<",\"mask\":"<<mode<<",\"softcap\":"<<cap
             <<",\"max_abs\":"<<max_abs<<",\"relative_rms\":"<<relative_rms
             <<",\"relative_limit\":"<<relative_limit<<",\"op_alloc_bytes\":"<<op_alloc
             <<",\"stock_op_alloc_bytes\":"<<stock_alloc<<",\"fixture_buffer_bytes\":"<<buffer_bytes
             <<",\"gpu_delta_bytes\":"<<gpu_delta
             <<",\"small_bitwise_unchanged\":"<<(same_small?"true":"false")
             <<",\"golden\":\"independent_q4_bytes_fp64\"}"<<std::endl;
    require(max_abs<=.002 && relative_rms<=relative_limit,"independent golden numerical tolerance failed");
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return {max_abs,relative_rms,buffer_bytes,gpu_delta,op_alloc,stock_alloc,same_small};
}
int main() {
    try {
        require(SetProcessAffinityMask(GetCurrentProcess(),255),"eight-thread affinity failed");
        require(SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS),"priority failed");
        _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
        _putenv_s("GGML_KVARN_DEBUG_ROUTES","1");
        check_ram();
        ggml_backend_t backend=ggml_backend_cuda_init(0); require(backend,"HIP backend unavailable");
        size_t total_gpu=0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend),&initial_gpu_free,&total_gpu);
        require(initial_gpu_free>=512*MiB,"less than 512 MiB GPU memory free");
        std::cout<<std::setprecision(10);
        int count=0; double worst_abs=0,worst_relative=0; size_t max_bytes=0;
        // 32 focused cases: every query count x boundary length x two masks.
        // Alternating softcaps covers both cap settings with each mask/query.
        const int lengths[]={1023,1024,1025,4097};
        for (int nq:{1,2,3,16}) for (int i=0;i<4;++i) for (int mode:{1,2}) {
            const float cap=((i+mode)%2)?1.7f:0.0f;
            const auto result=run_case(backend,nq,lengths[i],mode,cap);
            ++count; worst_abs=std::max(worst_abs,result.max_abs);
            worst_relative=std::max(worst_relative,result.relative_rms);
            max_bytes=std::max(max_bytes,result.buffer_bytes);
        }
        ggml_backend_free(backend);
        std::cout<<"Q4_WINDOW_GPU_PASS cases="<<count<<" worst_abs="<<worst_abs
                 <<" worst_relative_rms="<<worst_relative<<" max_fixture_buffer="<<max_bytes<<std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr<<"FAIL: "<<error.what()<<std::endl; return 1;
    }
}
