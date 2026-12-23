#include "llama-palquant.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

float llama_palquant_error(const float * values, uint32_t n, ggml_type type) {
    if (values == nullptr || n == 0) {
        return std::numeric_limits<float>::infinity();
    }
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (traits == nullptr || traits->from_float_ref == nullptr || traits->to_float == nullptr) {
        return std::numeric_limits<float>::infinity();
    }
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || n % (uint32_t) blck != 0) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<uint8_t> quantized(ggml_row_size(type, n));
    std::vector<float>   restored(n, 0.0f);
    traits->from_float_ref(values, quantized.data(), (int64_t) n);
    traits->to_float(quantized.data(), restored.data(), (int64_t) n);

    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double diff = (double) values[i] - (double) restored[i];
        sum += diff * diff;
    }
    return (float) (sum / (double) n);
}

llama_palquant_choice llama_palquant_select(
        const float * values, uint32_t n, const llama_palquant_config & cfg) {
    llama_palquant_choice out;

    std::vector<llama_palquant_format> sorted = cfg.codebook;
    std::sort(sorted.begin(), sorted.end(), [](const llama_palquant_format & a, const llama_palquant_format & b) {
        if (a.bits != b.bits) {
            return a.bits < b.bits;
        }
        return (int) a.type < (int) b.type;
    });

    out.floor_error = llama_palquant_error(values, n, cfg.floor_type);
    out.error       = std::numeric_limits<float>::infinity();
    out.type        = cfg.floor_type;
    out.bits        = 8;

    // the cheapest format whose error is no worse than the floor's
    for (uint32_t f = 0; f < sorted.size(); ++f) {
        const float err = llama_palquant_error(values, n, sorted[f].type);
        if (!std::isfinite(err)) {
            continue; // cannot represent this block
        }
        // a tiny epsilon absorbs the float round-off of equal-error formats
        if (err <= out.floor_error * (1.0f + 1e-6f) + 1e-12f) {
            out.format = f;
            out.type   = sorted[f].type;
            out.error  = err;
            out.bits   = sorted[f].bits;
            return out;
        }
    }

    // nothing beats the floor on this block: keep the floor format
    for (uint32_t f = 0; f < sorted.size(); ++f) {
        if (sorted[f].type == cfg.floor_type) {
            out.format = f;
            break;
        }
    }
    return out;
}

std::vector<llama_palquant_choice> llama_palquant_select_chunks(
        const float * values, uint32_t n, uint32_t chunk,
        const llama_palquant_config & cfg) {
    std::vector<llama_palquant_choice> out;
    if (values == nullptr || chunk == 0) {
        return out;
    }
    for (uint64_t off = 0; off < n; off += chunk) {
        const uint32_t len = (uint32_t) std::min<uint64_t>(chunk, n - off);
        out.push_back(llama_palquant_select(values + off, len, cfg));
    }
    return out;
}
