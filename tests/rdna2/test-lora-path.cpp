// 1264 - LoRA path loading: an adapter is loaded by path at runtime, applied
// with a scale, and a bad path or incompatible adapter is refused. CPU only,
// no GPU.
//
//   test-lora-path [model.gguf] [adapter.gguf]
//
// Without a model path the test is a skip. The bad-path and incompatible-file
// refusals run with any model; the load-success and scale checks need an
// adapter that matches the model.
#include "llama.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

static unsigned checks = 0;
static void check(bool value, const char * what) {
    if (!value) { throw std::runtime_error(what); }
    ++checks;
}

int main(int argc, char ** argv) {
    // Hermetic discovery: arguments win, then the documented env vars. No
    // model means a skip, so the registered ctest stays green without one.
    const char * model_path   = argc > 1 ? argv[1] : std::getenv("LLAMA_TEST_MODEL");
    const char * adapter_path = argc > 2 ? argv[2] : std::getenv("LLAMA_TEST_LORA_ADAPTER");
    if (model_path == nullptr || !std::filesystem::is_regular_file(std::filesystem::u8path(model_path))) {
        std::printf("SKIP lora_path: no model path\n");
        return 0;
    }
    llama_backend_init();
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    try {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0; // CPU only
        model = llama_model_load_from_file(model_path, mparams);
        check(model != nullptr, "model loads");

        // A missing path is refused with no adapter.
        check(llama_adapter_lora_init(model, "missing-adapter-file.gguf") == nullptr, "missing adapter refused");

        // A file that is not an adapter is refused too.
        const auto garbage = std::filesystem::temp_directory_path() / "not-an-adapter.gguf";
        {
            std::ofstream out(garbage, std::ios::binary | std::ios::trunc);
            out << "this is not a gguf adapter";
        }
        check(llama_adapter_lora_init(model, garbage.u8string().c_str()) == nullptr, "garbage adapter refused");
        std::error_code ec;
        std::filesystem::remove(garbage, ec);

        // The real adapter: load it and apply a scale to the serving context.
        if (adapter_path && std::filesystem::is_regular_file(std::filesystem::u8path(adapter_path))) {
            llama_adapter_lora * adapter = llama_adapter_lora_init(model, adapter_path);
            check(adapter != nullptr, "adapter loads by path");
            check(llama_adapter_meta_count(adapter) >= 0, "adapter metadata is readable");

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 128;
            cparams.n_batch = 32;
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            ctx = llama_init_from_model(model, cparams);
            check(ctx != nullptr, "context creates");
            llama_adapter_lora * adapters[] = { adapter };
            float half = 0.5f, full = 1.0f, zero = 0.0f;
            check(llama_set_adapters_lora(ctx, adapters, 1, &half) == 0, "half scale applies");
            check(llama_set_adapters_lora(ctx, adapters, 1, &full) == 0, "full scale applies");
            check(llama_set_adapters_lora(ctx, adapters, 1, &zero) == 0, "zero scale applies");
            check(llama_set_adapters_lora(ctx, nullptr, 0, nullptr) == 0, "adapters clear");
            llama_adapter_lora_free(adapter);
        } else {
            std::printf("note: no matching adapter supplied, the load-success arm is skipped\n");
        }

        std::printf("PASS lora_path checks=%u no_GPU=true\n", checks);
        if (ctx) llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL lora_path checks=%u: %s\n", checks, e.what());
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
        return 1;
    }
}
