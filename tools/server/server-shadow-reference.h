#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

struct ggml_tensor;
struct llama_model;

namespace server_shadow_reference {

enum class outcome { unavailable, matched, mismatch };

struct result {
    outcome status = outcome::unavailable;
    const char * detail = "no supported resident projection";
    size_t first_row = 0;
    size_t rows = 0;
    double max_abs_error = 0;
};

// Run the normal full-width decode projection on its owning backend. Compare
// a bounded row sample against separately dequantized scalar dot products.
result compare_projection(const ggml_tensor & weight, uint32_t seed,
        const std::function<bool()> & should_yield);

// Rotate over supported resident ROCm layers without selecting another device.
bool supported(const llama_model & model);
result run(const llama_model & model, size_t & next_layer,
        const std::function<bool()> & should_yield);

} // namespace server_shadow_reference
