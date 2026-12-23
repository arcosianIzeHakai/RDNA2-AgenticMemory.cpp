#include "llama-kv-eviction.h"

#include <algorithm>
#include <cmath>
#include <limits>

llama_kv_evict_plan llama_kv_evict_plan_make(
        const float * attention, const llama_pos * positions, uint32_t n_cells,
        uint32_t n_keep, const llama_kv_evict_config & cfg) {
    llama_kv_evict_plan plan;

    std::vector<int32_t> live;
    live.reserve(n_cells);
    for (uint32_t c = 0; c < n_cells; ++c) {
        if (positions[c] >= 0) {
            live.push_back((int32_t) c);
        }
    }
    // cells in position order: the sinks are the oldest, the window the newest
    std::sort(live.begin(), live.end(), [&](int32_t a, int32_t b) {
        if (positions[a] != positions[b]) {
            return positions[a] < positions[b];
        }
        return a < b;
    });

    const uint32_t n_live = (uint32_t) live.size();
    const uint32_t keep_budget = std::min(n_keep, n_live);

    std::vector<uint8_t> kept(n_cells, 0);
    const auto keep = [&](int32_t cell) {
        if (!kept[(size_t) cell]) {
            kept[(size_t) cell] = 1;
            plan.keep.push_back(cell);
        }
    };

    // sinks: the oldest live cells
    for (uint32_t i = 0; i < cfg.n_sink_tokens && i < n_live && plan.keep.size() < keep_budget; ++i) {
        keep(live[i]);
    }
    // recency window: the newest live cells
    for (uint32_t i = 0; i < cfg.n_recent_tokens && i < n_live && plan.keep.size() < keep_budget; ++i) {
        keep(live[n_live - 1 - i]);
    }
    // heavy hitters among the rest
    if (plan.keep.size() < keep_budget) {
        std::vector<int32_t> rest;
        rest.reserve(n_live);
        for (const int32_t cell : live) {
            if (!kept[(size_t) cell]) {
                rest.push_back(cell);
            }
        }
        const float * attn = attention;
        std::sort(rest.begin(), rest.end(), [&](int32_t a, int32_t b) {
            const float sa = attn ? attn[a] : 0.0f;
            const float sb = attn ? attn[b] : 0.0f;
            if (sa != sb) {
                return sa > sb; // highest attention first
            }
            if (positions[a] != positions[b]) {
                return positions[a] > positions[b]; // deterministic: newer first
            }
            return a < b;
        });
        for (size_t i = 0; i < rest.size() && plan.keep.size() < keep_budget; ++i) {
            keep(rest[i]);
        }
    }

    std::sort(plan.keep.begin(), plan.keep.end());

    double total = 0.0;
    double kept_mass = 0.0;
    for (const int32_t cell : live) {
        const double a = attention ? (double) std::max(attention[cell], 0.0f) : 1.0;
        total += a;
        if (kept[(size_t) cell]) {
            kept_mass += a;
        }
    }
    plan.kept_fraction = total > 0.0 ? (float) (kept_mass / total) : 1.0f;
    plan.worthwhile = plan.kept_fraction >= cfg.min_kept_fraction;

    for (const int32_t cell : live) {
        if (!kept[(size_t) cell]) {
            plan.evict.push_back(cell);
        }
    }
    return plan;
}

// ---- tiered emergency eviction ----

namespace {

float tier_threshold(llama_kv_pressure_tier tier, const llama_kv_evict_tiers & tiers) {
    switch (tier) {
        case LLAMA_KV_TIER_SOFT:      return tiers.soft;
        case LLAMA_KV_TIER_HARD:      return tiers.hard;
        case LLAMA_KV_TIER_EMERGENCY: return tiers.emergency;
        default:                     return 1.0f;
    }
}

float cell_attention(const float * attention, int32_t cell) {
    return attention ? attention[cell] : 0.0f;
}

} // namespace

llama_kv_pressure_tier llama_kv_pressure_tier_for(
        uint32_t live, uint32_t capacity, const llama_kv_evict_tiers & tiers) {
    if (capacity == 0) {
        return live > 0 ? LLAMA_KV_TIER_EMERGENCY : LLAMA_KV_TIER_NONE;
    }
    const float ratio = float(live) / float(capacity);
    if (ratio >= tiers.emergency) return LLAMA_KV_TIER_EMERGENCY;
    if (ratio >= tiers.hard)      return LLAMA_KV_TIER_HARD;
    if (ratio >= tiers.soft)      return LLAMA_KV_TIER_SOFT;
    return LLAMA_KV_TIER_NONE;
}

bool llama_kv_evict_plan_tiered(const llama_kv_evict_request & request,
        llama_kv_evict_tiered_plan & plan, std::string * error) {
    plan = {};
    if (!(request.tiers.soft > 0.0f && request.tiers.soft < request.tiers.hard &&
            request.tiers.hard < request.tiers.emergency && request.tiers.emergency <= 1.0f)) {
        if (error) *error = "tiers must satisfy 0 < soft < hard < emergency <= 1";
        return false;
    }
    if (!(request.cfg.min_kept_fraction >= 0.0f && request.cfg.min_kept_fraction <= 1.0f)) {
        if (error) *error = "min kept fraction must be in [0, 1]";
        return false;
    }
    if (request.n_cells > 0 && request.positions == nullptr) {
        if (error) *error = "positions are required";
        return false;
    }

    std::vector<int32_t> live;
    live.reserve(request.n_cells);
    for (uint32_t c = 0; c < request.n_cells; ++c) {
        if (request.positions[c] >= 0) live.push_back((int32_t) c);
    }
    std::sort(live.begin(), live.end(), [&](int32_t a, int32_t b) {
        if (request.positions[a] != request.positions[b]) return request.positions[a] < request.positions[b];
        return a < b;
    });
    const uint32_t n_live = (uint32_t) live.size();
    plan.live_before = n_live;
    plan.tier = llama_kv_pressure_tier_for(n_live, request.capacity, request.tiers);

    // Protected set: pinned/checkpoint cells, then the sinks (oldest), then the
    // recent window (newest). Protected cells are never evicted.
    std::vector<uint8_t> protected_rows(request.n_cells, 0);
    for (const int32_t cell : live) {
        if (request.pinned && request.pinned[cell]) protected_rows[(size_t) cell] = 1;
    }
    for (uint32_t i = 0; i < request.cfg.n_sink_tokens && i < n_live; ++i) {
        protected_rows[(size_t) live[i]] = 1;
    }
    for (uint32_t i = 0; i < request.cfg.n_recent_tokens && i < n_live; ++i) {
        protected_rows[(size_t) live[n_live - 1 - i]] = 1;
    }

    std::vector<uint8_t> evicted(request.n_cells, 0);
    if (plan.tier != LLAMA_KV_TIER_NONE) {
        const float threshold = tier_threshold(plan.tier, request.tiers);
        uint32_t target = 0;
        if (request.capacity > 0) {
            // Largest row count that is no longer at the triggering tier.
            target = std::min((uint32_t) std::floor(float(request.capacity) * threshold), request.capacity);
            while (target > 0 && llama_kv_pressure_tier_for(target, request.capacity, request.tiers) >= plan.tier) {
                --target;
            }
        }
        const uint32_t overflow = n_live > request.capacity ? n_live - request.capacity : 0;
        const uint32_t desired  = n_live > target ? n_live - target : 0;
        uint32_t to_evict = std::max(overflow, desired);
        if (request.batch_rows > 0 && to_evict > 0) {
            to_evict = ((to_evict + request.batch_rows - 1) / request.batch_rows) * request.batch_rows;
        }
        std::vector<int32_t> victims;
        for (const int32_t cell : live) {
            if (!protected_rows[(size_t) cell]) victims.push_back(cell);
        }
        to_evict = std::min(to_evict, (uint32_t) victims.size());
        // lowest score first: attention, then oldest, then cell id
        std::sort(victims.begin(), victims.end(), [&](int32_t a, int32_t b) {
            const float sa = cell_attention(request.attention, a);
            const float sb = cell_attention(request.attention, b);
            if (sa != sb) return sa < sb;
            if (request.positions[a] != request.positions[b]) return request.positions[a] < request.positions[b];
            return a < b;
        });
        for (uint32_t i = 0; i < to_evict; ++i) evicted[(size_t) victims[i]] = 1;
        plan.freed = to_evict;
    }

    for (uint32_t c = 0; c < request.n_cells; ++c) {
        if (request.positions[c] < 0) continue;
        if (evicted[c]) plan.evict.push_back((int32_t) c);
        else            plan.keep.push_back((int32_t) c);
    }

    double total_mass = 0.0;
    double kept_mass = 0.0;
    for (const int32_t cell : live) {
        const double a = request.attention ? (double) std::max(request.attention[cell], 0.0f) : 1.0;
        total_mass += a;
        if (!evicted[(size_t) cell]) kept_mass += a;
    }
    plan.kept_fraction = total_mass > 0.0 ? (float) (kept_mass / total_mass) : 1.0f;
    plan.worthwhile = plan.kept_fraction >= request.cfg.min_kept_fraction;

    // Pressure is relieved when the triggering tier no longer applies.
    if (plan.tier == LLAMA_KV_TIER_NONE) {
        plan.pressure_relieved = true;
    } else {
        const uint32_t after = n_live - plan.freed;
        if (request.capacity == 0) {
            plan.pressure_relieved = after == 0;
        } else {
            const float threshold = tier_threshold(plan.tier, request.tiers);
            plan.pressure_relieved = (float(after) / float(request.capacity)) < threshold;
        }
    }

    // Reload order for a slower tier: most valuable (highest attention) first.
    std::vector<int32_t> reload = plan.evict;
    std::sort(reload.begin(), reload.end(), [&](int32_t a, int32_t b) {
        const float sa = cell_attention(request.attention, a);
        const float sb = cell_attention(request.attention, b);
        if (sa != sb) return sa > sb;
        if (request.positions[a] != request.positions[b]) return request.positions[a] > request.positions[b];
        return a < b;
    });
    plan.evicted_rows.reserve(reload.size());
    for (const int32_t cell : reload) {
        llama_kv_evicted_row row;
        row.cell = cell;
        row.position = request.positions[cell];
        row.attention = cell_attention(request.attention, cell);
        row.tier = plan.tier;
        plan.evicted_rows.push_back(row);
    }
    return true;
}

uint32_t llama_kv_evict_reload(const llama_kv_evict_tiered_plan & plan,
        llama_kv_reload_fn reload, void * ctx) {
    if (reload == nullptr) return 0;
    uint32_t accepted = 0;
    for (const auto & row : plan.evicted_rows) {
        if (reload(ctx, &row)) ++accepted;
    }
    return accepted;
}
