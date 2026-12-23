#pragma once
// 1231 Activation sparsity (opt-in) - first slice.
//
// A reference threshold-skip matvec: activations whose magnitude is below the
// threshold contribute nothing, so their weight columns are not read. The
// default configuration (disabled) is the ordinary dense matvec. This slice is
// the reference kernel and its measured skip/accuracy trade-off; wiring it
// into the ggml CPU/GPU kernels is a later slice.

#include <cstddef>

namespace server_sparsity {

struct config {
    bool  enabled   = false;
    float threshold = 0.0f; // skip |x| < threshold (never skips on 0 when disabled)
};

struct stats {
    size_t skipped = 0; // activation entries skipped
    size_t total   = 0; // activation entries seen
};

// y[rows] = W[rows, cols] x[cols], skipping activation entries below the
// threshold when enabled. `out_stats` is optional.
void matvec(const float * w, const float * x, float * y,
        size_t rows, size_t cols, const config & cfg, stats * out_stats = nullptr);

} // namespace server_sparsity
