#pragma once
// 1214 Workload-calibrated quantization - first slice.
//
// Given a measured error for each candidate bit width on each layer, choose
// one width per layer that minimizes the total expected error under a byte
// budget. This is the decision mechanism ("choose per-layer or per-block
// quantization based on measured workload sensitivity"); the calibration that
// fills the sensitivities from a real workload is a later slice.

#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"

namespace server_quant_planner {

struct option {
    int    bits  = 4;
    double error = 0.0; // measured reconstruction error at this width
};

struct layer {
    std::string   name;
    std::vector<option> options; // at least one; any bit widths
};

struct allocation {
    bool             feasible = false;
    std::vector<int> bits;          // chosen width per layer
    double           expected_error = 0.0;
    int64_t          bytes = 0;
};

// Exact multiple-choice knapsack over integer byte costs
// (ceil(bits * weights_per_layer / 8) per layer). Ties prefer the lower byte
// cost, then the lower bit width, so the result is deterministic.
allocation plan(const std::vector<layer> & layers, int64_t byte_budget, int64_t weights_per_layer);

// ---- measured sensitivities ----
// The calibration input is a probe's per-tensor measurement, as JSON:
//   {"schema":"quant_sensitivity_v1",
//    "tensors":[{"tensor":"blk.0.attn_q.weight","bits":4,"error":0.0123}, ...]}
// bits is the candidate width (1..32), error the measured reconstruction error
// (finite, >= 0); a (tensor, bits) pair must be unique, so one tensor can carry
// several measured widths. serialize produces exactly this document; parse
// validates it strictly (schema, shape, ranges, repeats).
struct sensitivity {
    std::string tensor;
    int    bits  = 0;
    double error = 0.0;
};

struct sensitivity_profile {
    std::vector<sensitivity> tensors;
};

std::string serialize_sensitivities(const sensitivity_profile & profile);
bool parse_sensitivities(const std::string & text, sensitivity_profile & out,
        std::string * error = nullptr);

// A per-tensor width override, consumed by the quantization path's
// tensor_type mechanism.
struct tensor_override {
    std::string pattern; // tensor name
    int         bits = 0;
};

// One override per profile entry in profile order; an empty profile yields no
// overrides (the default path). Widths outside the supported map are refused.
bool overrides_for_profile(const sensitivity_profile & profile,
        std::vector<tensor_override> & out, std::string * error = nullptr);

// The ggml type used for a planned bit width (2/3/4/5/6/8 -> the matching
// K-quant or Q8_0); GGML_TYPE_COUNT when the width is not mapped.
ggml_type type_for_bits(int bits);

} // namespace server_quant_planner
