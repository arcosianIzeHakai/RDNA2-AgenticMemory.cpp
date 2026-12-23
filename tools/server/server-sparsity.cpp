#include "server-sparsity.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace server_sparsity {

void matvec(const float * w, const float * x, float * y,
        size_t rows, size_t cols, const config & cfg, stats * out_stats) {
    if (w == nullptr || x == nullptr || y == nullptr || rows == 0 || cols == 0) {
        throw std::invalid_argument("sparse matvec needs non-empty operands");
    }
    if (cfg.threshold < 0.0f) {
        throw std::invalid_argument("sparsity threshold must be non-negative");
    }
    // The skip decision is per activation entry, counted once, not per row.
    std::vector<uint8_t> keep(cols, 1);
    stats local;
    local.total = cols;
    for (size_t c = 0; c < cols; ++c) {
        if (cfg.enabled && std::fabs(x[c]) < cfg.threshold) {
            keep[c] = 0;
            ++local.skipped;
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        const float * row = w + r * cols;
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            if (!keep[c]) continue; // the weight column is not read
            sum += row[c] * x[c];
        }
        y[r] = sum;
    }
    if (out_stats) *out_stats = local;
}

} // namespace server_sparsity
