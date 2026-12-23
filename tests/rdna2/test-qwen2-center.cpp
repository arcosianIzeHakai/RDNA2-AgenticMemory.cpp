#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

struct test_rope { float freq_base = 10000000.0f; float freq_scale = 1.0f; };
static std::vector<float> patched_mean(const std::vector<float> & source, int64_t head_dim, int64_t kv_heads, const test_rope & rope, uint32_t prefix) {
    std::vector<float> center;
        center.resize(source.size());
        const int64_t half = head_dim / 2;
        for (int64_t head = 0; head < kv_heads; ++head) {
            const int64_t offset = head * head_dim;
            for (int64_t d = 0; d < half; ++d) {
                const double theta = std::pow(double(rope.freq_base), -2.0 * d / head_dim) * rope.freq_scale;
                const double amplitude = prefix == 1 ? 1.0 :
                    std::sin(double(prefix) * theta / 2.0) / (double(prefix) * std::sin(theta / 2.0));
                const double phase = double(prefix - 1) * theta / 2.0;
                const double c = amplitude * std::cos(phase);
                const double s = amplitude * std::sin(phase);
                const double a = source[size_t(offset + d)];
                const double b = source[size_t(offset + d + half)];
                center[size_t(offset + d)] = float(a * c - b * s);
                center[size_t(offset + d + half)] = float(a * s + b * c);
            }
        }
    return center;
}


static void check(bool value, const char * message) {
    if (!value) { throw std::runtime_error(message); }
}

static std::vector<float> probabilities(const std::vector<float> & scores) {
    const float maximum = *std::max_element(scores.begin(),scores.end());
    std::vector<float> result(scores.size()); float total = 0.0f;
    for (size_t i=0;i<scores.size();++i) { result[i]=std::exp(scores[i]-maximum); total+=result[i]; }
    for (auto & x:result) { x/=total; }
    return result;
}

int main(int argc, char ** argv) {
    try {
        check(argc==3,"Expected synthetic bias-vector fixture and CPU-backend path");
        std::ifstream data(argv[1],std::ios::binary);
        std::vector<float> source(512);
        double max_mean_error=0.0, max_softmax_error=0.0;
        int layers=0,attention_rows=0;
        while (data.read(reinterpret_cast<char *>(source.data()),512*sizeof(float))) {
            const test_rope rope;
            const auto center=patched_mean(source,128,4,rope,32768);
            const auto zero=patched_mean(source,128,4,rope,1);
            const auto short_mean=patched_mean(source,128,4,rope,101);
            for (int h=0;h<4;++h) {
                for (int d=0;d<64;++d) {
                    const double theta=std::pow(1e7,-2.0*d/128.0);
                    double x=0.0,y=0.0;
                    for (int pos=0;pos<101;++pos) {
                        const double c=std::cos(pos*theta),s=std::sin(pos*theta);
                        x+=source[h*128+d]*c-source[h*128+d+64]*s;
                        y+=source[h*128+d]*s+source[h*128+d+64]*c;
                    }
                    max_mean_error=std::max(max_mean_error,std::abs(short_mean[h*128+d]-x/101));
                    max_mean_error=std::max(max_mean_error,std::abs(short_mean[h*128+d+64]-y/101));
                }
            }
            for (size_t i=0;i<512;++i) { check(zero[i]==source[i],"Position0 centering changed the original bias"); }
            // Synthetic28-head/4-KV-head GQA7 numerical fixtures; no model weights.
            for (int query_head=0;query_head<28;++query_head) {
                const int h=query_head/7;
                std::vector<float> original,shifted;
                for (int key=0;key<9;++key) {
                    const int position=key==8?750000:key*4096;
                    float raw=0.0f,centered=0.0f;
                    for (int d=0;d<64;++d) {
                        const double theta=position*std::pow(1e7,-2.0*d/128.0);
                        const double c=std::cos(theta),s=std::sin(theta);
                        const float a=source[h*128+d]+float(.2*std::sin(key+d*.17));
                        const float b=source[h*128+d+64]+float(.2*std::cos(key+d*.13));
                        const float k0=float(a*c-b*s),k1=float(a*s+b*c);
                        const float q0=float(.1*std::sin(query_head+d*.23));
                        const float q1=float(.1*std::cos(query_head+d*.31));
                        raw+=q0*k0+q1*k1;
                        centered+=q0*(k0-center[h*128+d])+q1*(k1-center[h*128+d+64]);
                    }
                    original.push_back(raw/std::sqrt(128.0f));shifted.push_back(centered/std::sqrt(128.0f));
                }
                const auto a=probabilities(original),b=probabilities(shifted);
                for (size_t j=0;j<a.size();++j) { max_softmax_error=std::max(max_softmax_error,double(std::abs(a[j]-b[j]))); }
                ++attention_rows;
            }
            ++layers;
        }
        check(layers==112,"Expected112 synthetic bias-vector groups");
        check(max_mean_error<4e-5,"Analytic mean differs from independent direct RoPE averaging");
        check(max_softmax_error<2e-4,"F32 softmax invariance tolerance exceeded");

        // Only the approved CPU backend is explicitly loaded. No GPU backend,
        // model, tokenizer, CLI model generation or inference HTTP is used.
        check(ggml_backend_load(argv[2])!=nullptr,"CPU backend failed to register");
        ggml_backend_t backend=ggml_backend_init_by_name("CPU",nullptr);
        check(backend!=nullptr,"CPU backend init failed");
        ggml_context * ctx=ggml_init({2*1024*1024,nullptr,true});
        check(ctx!=nullptr,"GGML context failed");
        auto * keys=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,4,3);
        auto * bias=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,4,1);
        auto * sub=ggml_sub(ctx,keys,bias);
        auto * graph=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(graph,sub);
        ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
        check(buffer!=nullptr,"GGML buffer failed");
        std::vector<float> k(1536),b(512),out(1536);
        for (size_t i=0;i<k.size();++i) { k[i]=float(i%31)*.25f; }
        for (size_t i=0;i<b.size();++i) { b[i]=float(i%17)*.125f; }
        ggml_backend_tensor_set(keys,k.data(),0,k.size()*sizeof(float));
        ggml_backend_tensor_set(bias,b.data(),0,b.size()*sizeof(float));
        check(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"CPU GGML_SUB graph failed");
        ggml_backend_tensor_get(sub,out.data(),0,out.size()*sizeof(float));
        for (size_t i=0;i<out.size();++i) { check(out[i]==k[i]-b[i%512],"GGML_SUB broadcast128x4x1 failed"); }
        ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
        std::cout << "{\"passed\":true,\"actual_patch_math_extracted\":true,\"synthetic_bias_groups\":" << layers
                  << ",\"GQA7_attention_rows\":" << attention_rows << ",\"max_direct_mean_error\":" << max_mean_error
                  << ",\"max_F32_softmax_error\":" << max_softmax_error
                  << ",\"CPU_GGML_SUB_broadcast_values\":1536,\"GPU_or_model_inference_executed\":false}" << std::endl;
    } catch (const std::exception & e) { std::cerr<<e.what()<<std::endl;return 1; }
}
