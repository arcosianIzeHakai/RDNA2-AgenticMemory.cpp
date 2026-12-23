#pragma once

// 1118 - BeaconKV: reasoning-aware eviction for the thinking segment.
//
// While a model reasons, most of the thinking trace is low-value for later
// tokens, but a few "beacon" queries anchor it. Beacons are picked online by
// farthest-point sampling (FPS) over the segment's query embeddings - the next
// beacon is the token farthest from everything already picked - and the newest
// `recent_window` tokens are always resident. The full trace is never dropped:
// it stays in the archive, only the resident KV set is reduced.

#include <cstdint>
#include <vector>

#include "llama.h"

struct llama_beacon_config {
    uint32_t n_beacons     = 8;  // FPS picks besides the forced recent window
    uint32_t recent_window = 64; // newest tokens always resident
};

// queries: [dim, n] f32, one embedding per token of the thinking segment.
// Returns the ascending resident token indices: the FPS beacons plus the
// recent window, deduplicated. Deterministic: equal distances break on the
// lower token index.
LLAMA_API std::vector<uint32_t> llama_beacon_select(
        const float * queries, uint32_t n, uint32_t dim,
        const llama_beacon_config & cfg);

// The FPS max-min distance after each pick, for diagnostics/tests: monotone
// non-increasing, size = number of beacons picked.
LLAMA_API std::vector<float> llama_beacon_fps_trace(
        const float * queries, uint32_t n, uint32_t dim,
        const llama_beacon_config & cfg);
