// Regression test: companion tensors like blk.3.attn_k.weight.sinq_scale2
// ([n_embd]) must not overwrite kv_dim from blk.3.attn_k.weight ([n_embd, kv_dim]).
#include "common.h"
#include "vram-preflight.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        throw std::runtime_error(msg);
    }
}

int main() {
    const fs::path tmp = fs::temp_directory_path() / "test-vram-preflight-sinq.gguf";
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove(p, ec); }
    } cleanup{tmp};

    gguf_context * gf = gguf_init_empty();
    check(gf != nullptr, "gguf_init_empty");
    gguf_set_val_str(gf, "general.architecture", "qwen35");
    gguf_set_val_u32(gf, "qwen35.block_count", 4);
    gguf_set_val_u32(gf, "qwen35.context_length", 262144);
    gguf_set_val_u32(gf, "qwen35.embedding_length", 4096);
    gguf_set_val_u32(gf, "qwen35.attention.head_count", 16);
    gguf_set_val_u32(gf, "qwen35.attention.head_count_kv", 4);
    gguf_set_val_u32(gf, "qwen35.attention.key_length", 256);
    gguf_set_val_u32(gf, "qwen35.attention.value_length", 256);

    ggml_init_params gp = { /*mem_size=*/ 1024 * 1024, /*mem_buffer=*/ nullptr, /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(gp);
    check(ctx != nullptr, "ggml_init");

    // 1 attention layer (blk.3) with kv_dim = 1024, followed by 1D sinq_scale2 ([4096]).
    auto * k_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 4096, 1024);
    ggml_set_name(k_w, "blk.3.attn_k.weight");
    gguf_add_tensor(gf, k_w);

    auto * k_s = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4096);
    ggml_set_name(k_s, "blk.3.attn_k.weight.sinq_scale2");
    gguf_add_tensor(gf, k_s);

    auto * v_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 4096, 1024);
    ggml_set_name(v_w, "blk.3.attn_v.weight");
    gguf_add_tensor(gf, v_w);

    auto * v_s = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4096);
    ggml_set_name(v_s, "blk.3.attn_v.weight.sinq_scale2");
    gguf_add_tensor(gf, v_s);

    check(gguf_write_to_file(gf, tmp.string().c_str(), /*only_meta=*/ true), "gguf_write_to_file");
    ggml_free(ctx);
    gguf_free(gf);

    common_params params;
    params.model.path = tmp.string();
    params.n_ctx = 262144;
    params.n_batch = 512;
    params.n_ubatch = 512;
    params.n_parallel = 1;
    params.n_gpu_layers = 99;
    params.cache_type_k = GGML_TYPE_Q8_0;
    params.cache_type_v = GGML_TYPE_Q8_0;

    common_vram_estimate est;
    if (!common_vram_estimate_fill(params, est)) {
        std::puts("SKIP: no GPU device available for common_vram_estimate_fill");
        return 77;
    }

    // Q8_0 bpe = 34/32 = 1.0625. 1 attn layer * 262144 tokens * (1024 K + 1024 V) * 1.0625 = 570,425,344 bytes (~0.53 GiB).
    // With the old bug (kv_dim overwritten to 4096), est.kv was 4x larger (~2,281,701,376 bytes).
    const uint64_t expected_kv = (uint64_t) (262144.0 * (1024.0 + 1024.0) * (34.0 / 32.0));
    const uint64_t max_allowed = expected_kv + expected_kv / 20;
    std::printf("est.kv=%llu expected_kv=%llu\n",
            (unsigned long long) est.kv, (unsigned long long) expected_kv);
    check(est.kv > 0 && est.kv <= max_allowed, "est.kv must use .weight kv_dim=1024, not .sinq_scale2 ne[0]=4096");
    std::puts("PASS: test-vram-preflight-kv");
    return 0;
}
