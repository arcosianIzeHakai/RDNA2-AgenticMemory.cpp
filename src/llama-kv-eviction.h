#pragma once

// 1113 - emergency KV eviction: attention sinks plus heavy hitters.
//
// Last resort before a hard KV compaction: when the cache has no free cell and
// no sequence can be dropped, keep the tokens that carry the most attention
// mass instead of truncating blindly. The policy preserves
//   - the attention sinks: the oldest `n_sink_tokens` live cells,
//   - the recency window: the newest `n_recent_tokens` live cells,
//   - the heavy hitters: the remaining cells with the highest accumulated
//     attention, up to the keep budget.
// The plan is deterministic: equal attention breaks on the newer position,
// then on the lower cell id.

#include <cstdint>
#include <vector>

#include "llama.h"

struct llama_kv_evict_config {
    uint32_t n_sink_tokens      = 4;    // oldest live cells always kept
    uint32_t n_recent_tokens    = 64;   // newest live cells always kept
    // refuse the eviction when the kept attention mass would fall below this
    // fraction of the total: the caller compacts instead of silently dropping
    // most of what the model attends to
    float    min_kept_fraction  = 0.0f; // 0 = always evict
};

struct llama_kv_evict_plan {
    std::vector<int32_t> keep;  // ascending cell ids
    std::vector<int32_t> evict; // ascending cell ids
    float kept_fraction = 1.0f; // kept attention mass / total attention mass
    bool  worthwhile    = true; // false: kept_fraction < min_kept_fraction
};

// `attention` is the accumulated attention mass per cell (e.g. the sum of the
// softmax probabilities that hit the cell over the window) and `positions` the
// position of each cell (-1 = free cell, never kept or evicted). n_keep is the
// number of live cells the cache can hold afterwards. Cells beyond n_keep are
// evicted; with fewer live cells than n_keep nothing is evicted.
LLAMA_API llama_kv_evict_plan llama_kv_evict_plan_make(
        const float * attention, const llama_pos * positions, uint32_t n_cells,
        uint32_t n_keep, const llama_kv_evict_config & cfg);

// ---- tiered emergency eviction ----
//
// The single-shot planner above is extended into a pressure-aware mechanism:
// pressure is classified into soft / hard / emergency tiers by the live-row
// fill ratio, eviction happens in deterministic batches, and a protected set
// (pinned/checkpoint cells, sinks, recent window) is never evicted. The plan
// reports the tier it acted at, the freed rows, the kept attention fraction and
// whether the pressure was relieved. Evicted rows are ordered for a later
// rebuild from a slower tier through a pure accounting callback - the policy
// itself performs no storage I/O.

#include <string>

enum llama_kv_pressure_tier : uint8_t {
    LLAMA_KV_TIER_NONE      = 0,
    LLAMA_KV_TIER_SOFT      = 1,
    LLAMA_KV_TIER_HARD      = 2,
    LLAMA_KV_TIER_EMERGENCY = 3,
};

struct llama_kv_evict_tiers {
    float soft      = 0.75f; // live / capacity thresholds, strictly increasing
    float hard      = 0.90f;
    float emergency = 0.98f;
};

struct llama_kv_evict_request {
    const float *     attention = nullptr; // per cell, may be null
    const llama_pos * positions = nullptr; // per cell, -1 = free
    const uint8_t *   pinned    = nullptr; // per cell, 1 = pinned/checkpoint (may be null)
    uint32_t n_cells   = 0;
    uint32_t capacity  = 0; // hard bound on live rows
    uint32_t batch_rows = 0; // deterministic eviction batch (0 = exact)
    llama_kv_evict_config cfg;
    llama_kv_evict_tiers  tiers;
};

// One evicted row, ready for a slower-tier rebuild/reload.
struct llama_kv_evicted_row {
    int32_t cell = -1;
    llama_pos position = -1;
    float attention = 0.0f;
    llama_kv_pressure_tier tier = LLAMA_KV_TIER_NONE; // tier that evicted it
};

// Pure accounting reload hook: no storage I/O is performed by the policy.
typedef bool (*llama_kv_reload_fn)(void * ctx, const llama_kv_evicted_row * row);

struct llama_kv_evict_tiered_plan {
    llama_kv_pressure_tier tier = LLAMA_KV_TIER_NONE; // tier acted at
    std::vector<int32_t> keep;  // ascending cell ids
    std::vector<int32_t> evict; // ascending cell ids
    std::vector<llama_kv_evicted_row> evicted_rows; // reload order, most valuable first
    uint32_t live_before = 0;
    uint32_t freed = 0;
    float kept_fraction = 1.0f;
    bool pressure_relieved = true; // the triggering tier no longer applies
    bool worthwhile = true;        // kept_fraction >= cfg.min_kept_fraction
};

// Classifies the pressure of a cache holding `live` rows with `capacity`.
LLAMA_API llama_kv_pressure_tier llama_kv_pressure_tier_for(
        uint32_t live, uint32_t capacity, const llama_kv_evict_tiers & tiers);

// Builds the tiered plan. Protected cells (pinned, then sinks, then the recent
// window) are never evicted; if they alone exceed capacity the plan reports
// pressure_relieved = false and frees only what it may. Malformed requests
// (missing positions, unordered tiers, invalid fraction) are refused.
LLAMA_API bool llama_kv_evict_plan_tiered(const llama_kv_evict_request & request,
        llama_kv_evict_tiered_plan & plan, std::string * error = nullptr);

// Invokes `reload` over the plan's evicted rows in reload order and returns how
// many the callback accepted. The policy never touches storage itself.
LLAMA_API uint32_t llama_kv_evict_reload(const llama_kv_evict_tiered_plan & plan,
        llama_kv_reload_fn reload, void * ctx);
