#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <fstream>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

static void require(bool x,const char * message) { if(!x)throw std::runtime_error(message); }
static bool want_memory() {
    MEMORYSTATUSEX m{};m.dwLength=sizeof(m);
    return GlobalMemoryStatusEx(&m) && m.ullAvailPhys>=3ull*1024*1024*1024;
}
static size_t initial_gpu_free=0;
struct Result { double max_abs,relative_rms;size_t bytes,gpu_delta,bounded_alloc,stock_alloc;bool same_small,golden_required;std::string dump_id; };

static Result run_case(ggml_backend_t backend,ggml_type value_type,int nq,int length,int mode,float cap) {
    require(want_memory(),"RAM below3GiB before case");
    constexpr int D=256,heads=4,gqa=4;
    const int nk=(length+255)/256*256;
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    ggml_init_params params{64*1024*1024,nullptr,true};
    ggml_context * ctx=ggml_init(params);require(ctx!=nullptr,"context allocation failed");
    ggml_tensor * q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,D,nq,heads*gqa,1);
    ggml_tensor * kb=ggml_new_tensor_4d(ctx,GGML_TYPE_Q4_0,D,heads,nk,1);
    ggml_tensor * vb=ggml_new_tensor_4d(ctx,value_type,D,heads,nk,1);
    // Actual llama cache layout: head slices inside each token row.
    ggml_tensor * k=ggml_permute(ctx,kb,0,2,1,3),*v=ggml_permute(ctx,vb,0,2,1,3);
    constexpr int mask_queries=64;
    ggml_tensor * mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,nk,mask_queries,1,1);
    const float scale=1.0f/std::sqrt(float(D));
    ggml_tensor * actual=ggml_flash_attn_ext(ctx,q,k,v,mask,scale,0.0f,cap);
    ggml_cgraph * graph=ggml_new_graph_custom(ctx,2048,false);
    ggml_build_forward_expand(graph,actual);
    auto buft=ggml_backend_get_default_buffer_type(backend);
    const size_t bounded_alloc=ggml_backend_buft_get_alloc_size(buft,actual);
    // Reserve the original route's scratch too, then execute the same graph
    // under each flag. Reference is actual original generic FA dequant+tile.
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","0");
    const size_t stock_alloc=ggml_backend_buft_get_alloc_size(buft,actual);
    ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    require(buffer!=nullptr,"backend buffer allocation failed");
    const size_t buffer_bytes=ggml_backend_buffer_get_size(buffer);
    require(buffer_bytes<128ull*1024*1024,"fixture buffer exceeded128MiB");
    std::vector<float> qh(ggml_nelements(q)),source(size_t(D)*heads*nk);
    for(size_t i=0;i<qh.size();++i)qh[i]=(float((uint32_t(i)*1664525u+1013904223u)>>8)/16777215.0f-.5f)*.8f;
    ggml_backend_tensor_set(q,qh.data(),0,qh.size()*sizeof(float));
    std::vector<unsigned char> quantized(std::max(ggml_nbytes(kb),ggml_nbytes(vb)));
    for(int which=0;which<2;++which) {
        for(size_t i=0;i<source.size();++i)source[i]=(float((uint32_t(i)*1664525u+1013904223u+uint32_t(which)*7334147u)>>8)/16777215.0f-.5f)*.8f;
        auto * target=which==0?kb:vb;
        ggml_get_type_traits(target->type)->from_float_ref(source.data(),quantized.data(),source.size());
        ggml_backend_tensor_set(target,quantized.data(),0,ggml_nbytes(target));
    }
    std::vector<ggml_fp16_t> mask_data(size_t(nk)*mask_queries);
    for(int row=0;row<mask_queries;++row)for(int key=0;key<nk;++key) {
        bool visible=key<length;
        if(mode==1)visible=visible && key<=std::max(0,length-nq+row);
        if(mode==2 && row==0)visible=false;
        if(mode==2 && row==1)visible=key==0;
        mask_data[size_t(row)*nk+key]=ggml_fp32_to_fp16(visible?0.0f:-INFINITY);
    }
    ggml_backend_tensor_set(mask,mask_data.data(),0,mask_data.size()*sizeof(ggml_fp16_t));
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"backend compute failed");
    ggml_backend_synchronize(backend);
    size_t free_gpu=0,total_gpu=0;
    ggml_backend_dev_memory(ggml_backend_get_device(backend),&free_gpu,&total_gpu);
    const size_t gpu_delta=initial_gpu_free>free_gpu?initial_gpu_free-free_gpu:0;
    require(gpu_delta<=256ull*1024*1024,"fixture GPU allocation exceeded256MiB");
    std::vector<float> a(ggml_nelements(actual)),r(a.size());
    ggml_backend_tensor_get(actual,a.data(),0,a.size()*sizeof(float));
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","0");
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"original generic reference compute failed");
    ggml_backend_synchronize(backend);ggml_backend_tensor_get(actual,r.data(),0,r.size()*sizeof(float));
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    const bool same_small=nq>2 || std::memcmp(a.data(),r.data(),a.size()*sizeof(float))==0;
    if(nq<=2) {
        require(same_small,"one/two-query route changed");
        require(bounded_alloc==stock_alloc,"one/two-query allocation changed");
    } else {
        require(bounded_alloc<stock_alloc,"bounded route did not eliminate fullcast allocation");
    }
    double max_abs=0,error=0,energy=0;
    for(size_t i=0;i<a.size();++i) {
        const int query=int(i/(D*heads*gqa));
        if(mode==2 && query==0) { if(nq>2)require(a[i]==0.0f,"all-masked row not zero");continue; }
        require(std::isfinite(a[i]),"nonfinite candidate output");
        require(std::isfinite(r[i]),"nonfinite valid reference output");
        const double delta=double(a[i])-r[i];max_abs=std::max(max_abs,std::abs(delta));error+=delta*delta;energy+=double(r[i])*r[i];
    }
    const double relative=std::sqrt(error/std::max(energy,1e-30));
    const bool golden_required=nq>2 && !(max_abs<=.002 && relative<=.002);
    const std::string dump_id=std::string(ggml_type_name(value_type))+"-q"+std::to_string(nq)+"-n"+std::to_string(length)+"-m"+std::to_string(mode)+"-c"+std::to_string(cap);
    if(golden_required) {
        const auto directory=std::filesystem::path(__FILE__).parent_path().parent_path()/"standard-window-review";
        auto dump=[&](const char * name,const void * data,size_t bytes){std::ofstream f(directory/name,std::ios::binary);f.write(static_cast<const char *>(data),bytes);require(bool(f),"diagnostic dump failed");};
        dump((dump_id+"-q.bin").c_str(),qh.data(),qh.size()*sizeof(float));dump((dump_id+"-candidate.bin").c_str(),a.data(),a.size()*sizeof(float));dump((dump_id+"-reference.bin").c_str(),r.data(),r.size()*sizeof(float));
        std::vector<unsigned char> data(std::max(ggml_nbytes(kb),ggml_nbytes(vb)));
        const std::string common=std::string(ggml_type_name(value_type))+"-nk"+std::to_string(nk);
        if(!std::filesystem::exists(directory/(common+"-k.bin"))) {ggml_backend_tensor_get(kb,data.data(),0,ggml_nbytes(kb));dump((common+"-k.bin").c_str(),data.data(),ggml_nbytes(kb));}
        if(!std::filesystem::exists(directory/(common+"-v.bin"))) {ggml_backend_tensor_get(vb,data.data(),0,ggml_nbytes(vb));dump((common+"-v.bin").c_str(),data.data(),ggml_nbytes(vb));}
        const auto worst=std::max_element(a.begin(),a.end(),[&](float lhs,float rhs){return std::abs(lhs)<std::abs(rhs);});
        std::cerr<<"RAW_GOLDEN_REVIEW nq="<<nq<<" length="<<length<<" mode="<<mode<<" cap="<<cap<<" max_abs="<<max_abs<<" relative_rms="<<relative<<" max_candidate_magnitude="<<std::abs(*worst)<<std::endl;
    }
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
    return {max_abs,relative,buffer_bytes,gpu_delta,bounded_alloc,stock_alloc,same_small,golden_required,dump_id};
}

int main() {
 try {
    require(SetProcessAffinityMask(GetCurrentProcess(),255),"affinity failed");
    require(SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS),"priority failed");
    _putenv_s("GGML_KVARN_RDNA2_WINDOW","1");
    _putenv_s("GGML_KVARN_DEBUG_ROUTES","1");
    ggml_backend_t backend=ggml_backend_cuda_init(0);require(backend!=nullptr,"HIP backend unavailable");
    size_t total_gpu=0;ggml_backend_dev_memory(ggml_backend_get_device(backend),&initial_gpu_free,&total_gpu);
    int count=0;double worst_abs=0,worst_relative=0;size_t max_bytes=0;
    for(ggml_type value_type:{GGML_TYPE_Q3_0,GGML_TYPE_Q3_1})for(int nq:{1,2,3,8,16})for(int n:{4095,4096,4097,8191,8192,8193})for(int mode:{0,1,2})for(float cap:{0.0f,1.7f}) {
        const auto result=run_case(backend,value_type,nq,n,mode,cap);
        ++count;worst_abs=std::max(worst_abs,result.max_abs);worst_relative=std::max(worst_relative,result.relative_rms);max_bytes=std::max(max_bytes,result.bytes);
        std::cout<<"CASE {\"value_type\":"<<int(value_type)<<",\"nq\":"<<nq<<",\"length\":"<<n<<",\"mask\":"<<mode<<",\"softcap\":"<<cap
                 <<",\"max_abs\":"<<result.max_abs<<",\"relative_rms\":"<<result.relative_rms<<",\"buffer_bytes\":"<<result.bytes
                 <<",\"gpu_delta_bytes\":"<<result.gpu_delta
                 <<",\"bounded_op_alloc\":"<<result.bounded_alloc<<",\"stock_op_alloc\":"<<result.stock_alloc
                 <<",\"golden_required\":"<<(result.golden_required?"true":"false")<<",\"dump_id\":\""<<result.dump_id<<"\""
                 <<",\"small_route_unchanged\":"<<(result.same_small?"true":"false")<<"}"<<std::endl;
    }
    ggml_backend_free(backend);
    std::cout<<"GPU_CASES_COMPLETE cases="<<count<<" max_abs="<<worst_abs<<" relative_rms="<<worst_relative<<" fixture_buffer_max="<<max_bytes<<" GOLDEN_QUALIFICATION_PENDING"<<std::endl;
    return 0;
 }catch(const std::exception & e){std::cerr<<"FAIL: "<<e.what()<<std::endl;return 1;}
}
