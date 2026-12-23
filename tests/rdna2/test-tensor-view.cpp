// Bounded read-only Q8_0 tensor view over the public llama API.
// Runs on any local GGUF: a Q8_0 tensor is accepted, everything else is refused
// with its type reported, unknown names report type -1, and nothing is writable.
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("SKIP tensor_view: no model path\n");
        return 77;
    }
    try {
        llama_backend_init();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[1], mparams);
        if (!model) {
            std::printf("SKIP tensor_view: could not load %s\n", argv[1]);
            llama_backend_free();
            return 77;
        }
        // Unknown names are empty views with the sentinel type.
        const auto unknown = llama_model_get_tensor_view(model, "definitely.not.a.tensor");
        CHECK(unknown.data == nullptr && unknown.nbytes == 0 && unknown.type == -1);
        CHECK(llama_model_get_tensor_view(model, nullptr).type == -1);
        CHECK(llama_model_get_tensor_view(nullptr, "x").type == -1);

        // The output tensor exists; it is exposed only when it is Q8_0.
        const auto output = llama_model_get_tensor_view(model, "output.weight");
        CHECK(output.type != -1); // the name is known
        if (output.type == 8 /* GGML_TYPE_Q8_0 */) {
            CHECK(output.data != nullptr);
            CHECK(output.nbytes > 0 && output.nbytes % 34 == 0); // Q8_0 blocks are 34 bytes
            std::printf("tensor_view: Q8_0 output.weight exposed, nbytes=%zu\n", output.nbytes);
        } else {
            CHECK(output.data == nullptr && output.nbytes == 0);
            std::printf("tensor_view: output.weight refused, type=%d\n", output.type);
        }
        // Bounded row readback: exactly the row size, never a partial copy.
        if (output.type == 8) {
            const size_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
            const size_t row_bytes = output.nbytes / n_vocab;
            std::vector<uint8_t> row(row_bytes);
            CHECK(llama_model_copy_tensor_row(model, "output.weight", 0, row.data(), row.size()) == row_bytes);
            CHECK(llama_model_copy_tensor_row(model, "output.weight", 0, row.data(), row.size() - 1) == 0);
            CHECK(llama_model_copy_tensor_row(model, "output.weight", n_vocab, row.data(), row.size()) == 0);
            CHECK(llama_model_copy_tensor_row(model, "missing.tensor", 0, row.data(), row.size()) == 0);
            CHECK(llama_model_copy_tensor_row(model, "output.weight", 0, nullptr, row.size()) == 0);
        }

        llama_model_free(model);
        llama_backend_free();
        std::printf("PASS tensor_view checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL tensor_view checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
