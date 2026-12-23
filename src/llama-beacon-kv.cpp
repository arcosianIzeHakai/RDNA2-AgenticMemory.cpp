#include "llama-beacon-kv.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

// FPS over the segment; returns the picked indices in pick order and the
// max-min distance of each pick. The first pick is token 0 so the trace keeps
// its anchor.
void fps_pick(const float * queries, uint32_t n, uint32_t dim, uint32_t n_pick,
              std::vector<uint32_t> & picks, std::vector<float> & trace) {
    std::vector<float> nearest(n, std::numeric_limits<float>::infinity());
    std::vector<uint8_t> picked(n, 0);
    uint32_t next = 0;
    for (uint32_t p = 0; p < n_pick && p < n; ++p) {
        const uint32_t pick = next;
        picked[pick] = 1;
        picks.push_back(pick);

        float worst = -1.0f;
        uint32_t worst_i = 0;
        const float * qp = queries + (size_t) pick * dim;
        for (uint32_t i = 0; i < n; ++i) {
            const float * qi = queries + (size_t) i * dim;
            float d = 0.0f;
            for (uint32_t j = 0; j < dim; ++j) {
                const float diff = qi[j] - qp[j];
                d += diff * diff;
            }
            if (d < nearest[i]) {
                nearest[i] = d;
            }
            // already picked points are distance 0 and must not win again
            if (!picked[i] && nearest[i] > worst) {
                worst = nearest[i];
                worst_i = i;
            }
        }
        trace.push_back(p > 0 && worst > 0.0f ? std::sqrt(worst) : 0.0f);
        next = worst_i;
    }
}

} // namespace

std::vector<uint32_t> llama_beacon_select(
        const float * queries, uint32_t n, uint32_t dim,
        const llama_beacon_config & cfg) {
    std::vector<uint32_t> out;
    if (n == 0 || dim == 0 || queries == nullptr) {
        return out;
    }
    std::vector<uint32_t> picks;
    std::vector<float> trace;
    const uint32_t n_pick = std::min(cfg.n_beacons, n);
    fps_pick(queries, n, dim, n_pick, picks, trace);
    out = picks;
    for (uint32_t i = 0; i < cfg.recent_window && i < n; ++i) {
        out.push_back(n - 1 - i);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<float> llama_beacon_fps_trace(
        const float * queries, uint32_t n, uint32_t dim,
        const llama_beacon_config & cfg) {
    std::vector<float> trace;
    if (n == 0 || dim == 0 || queries == nullptr) {
        return trace;
    }
    std::vector<uint32_t> picks;
    fps_pick(queries, n, dim, std::min(cfg.n_beacons, n), picks, trace);
    return trace;
}
