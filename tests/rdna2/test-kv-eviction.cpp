// 1113 tiered emergency eviction: pressure tiers, protected rows, batched
// eviction, pressure-relief reporting and the pure reload hook. No model, no GPU.
#include "llama-kv-eviction.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool has(const std::vector<int32_t> & v, int32_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

struct fixture {
    std::vector<llama_pos> positions;
    std::vector<float> attention;
    std::vector<uint8_t> pinned;
    llama_kv_evict_request request;

    void init(uint32_t n, uint32_t capacity) {
        positions.resize(n);
        attention.resize(n);
        pinned.assign(n, 0);
        for (uint32_t i = 0; i < n; ++i) {
            positions[i] = (llama_pos) i;
            attention[i] = float(i + 1) / float(n); // increasing mass with position
        }
        request = {};
        request.attention = attention.data();
        request.positions = positions.data();
        request.pinned = pinned.data();
        request.n_cells = n;
        request.capacity = capacity;
        request.cfg.n_sink_tokens = 0;
        request.cfg.n_recent_tokens = 0;
    }
};

struct reload_ctx {
    std::vector<int32_t> cells;
    size_t calls = 0;
};

static bool reload_cb(void * ctx, const llama_kv_evicted_row * row) {
    auto * state = static_cast<reload_ctx *>(ctx);
    state->cells.push_back(row->cell);
    ++state->calls;
    return (row->cell % 2) == 0;
}

int main() {
    try {
        const llama_kv_evict_tiers tiers;
        // ---- pressure tier classification ----
        CHECK(llama_kv_pressure_tier_for(50, 100, tiers) == LLAMA_KV_TIER_NONE);
        CHECK(llama_kv_pressure_tier_for(75, 100, tiers) == LLAMA_KV_TIER_SOFT);
        CHECK(llama_kv_pressure_tier_for(89, 100, tiers) == LLAMA_KV_TIER_SOFT);
        CHECK(llama_kv_pressure_tier_for(90, 100, tiers) == LLAMA_KV_TIER_HARD);
        CHECK(llama_kv_pressure_tier_for(97, 100, tiers) == LLAMA_KV_TIER_HARD);
        CHECK(llama_kv_pressure_tier_for(98, 100, tiers) == LLAMA_KV_TIER_EMERGENCY);
        CHECK(llama_kv_pressure_tier_for(120, 100, tiers) == LLAMA_KV_TIER_EMERGENCY);
        CHECK(llama_kv_pressure_tier_for(0, 0, tiers) == LLAMA_KV_TIER_NONE);
        CHECK(llama_kv_pressure_tier_for(5, 0, tiers) == LLAMA_KV_TIER_EMERGENCY);
        llama_kv_evict_tiers custom;
        custom.soft = 0.5f;
        custom.hard = 0.6f;
        custom.emergency = 0.7f;
        CHECK(llama_kv_pressure_tier_for(55, 100, custom) == LLAMA_KV_TIER_SOFT);
        CHECK(llama_kv_pressure_tier_for(65, 100, custom) == LLAMA_KV_TIER_HARD);
        CHECK(llama_kv_pressure_tier_for(75, 100, custom) == LLAMA_KV_TIER_EMERGENCY);

        // ---- tier transitions as the bound shrinks (live rows fixed) ----
        fixture f;
        llama_kv_evict_tiered_plan plan;
        std::string error;
        int previous_tier = -1;
        uint32_t previous_freed = 0;
        for (const uint32_t capacity : { 200u, 133u, 111u, 102u, 100u, 50u }) {
            f.init(100, capacity);
            CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
            CHECK(plan.tier == llama_kv_pressure_tier_for(100, capacity, tiers));
            CHECK(int(plan.tier) >= previous_tier);       // pressure never drops as the bound shrinks
            CHECK(plan.freed >= previous_freed);          // and more rows are freed
            CHECK(plan.keep.size() + plan.evict.size() == 100);
            CHECK(plan.keep.size() + plan.freed == 100);
            CHECK(plan.pressure_relieved);
            previous_tier = int(plan.tier);
            previous_freed = plan.freed;
        }

        // ---- protected rows are never evicted ----
        f.init(100, 20);
        f.request.cfg.n_sink_tokens = 4;
        f.request.cfg.n_recent_tokens = 8;
        f.pinned[42] = 1;
        f.pinned[43] = 1;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        bool protected_kept = true;
        for (int32_t c = 0; c < 4; ++c) protected_kept = protected_kept && has(plan.keep, c) && !has(plan.evict, c);
        for (int32_t c = 92; c < 100; ++c) protected_kept = protected_kept && has(plan.keep, c) && !has(plan.evict, c);
        protected_kept = protected_kept && has(plan.keep, 42) && has(plan.keep, 43) &&
                !has(plan.evict, 42) && !has(plan.evict, 43);
        CHECK(protected_kept);
        CHECK(plan.freed == plan.evict.size());
        CHECK(plan.pressure_relieved);

        // ---- determinism ----
        f.init(100, 30);
        f.request.cfg.n_sink_tokens = 2;
        f.request.cfg.n_recent_tokens = 4;
        f.request.batch_rows = 8;
        llama_kv_evict_tiered_plan plan_a, plan_b;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan_a, &error));
        CHECK(llama_kv_evict_plan_tiered(f.request, plan_b, &error));
        CHECK(plan_a.keep == plan_b.keep && plan_a.evict == plan_b.evict);
        CHECK(plan_a.freed == plan_b.freed && plan_a.tier == plan_b.tier &&
                plan_a.kept_fraction == plan_b.kept_fraction);
        bool rows_equal = plan_a.evicted_rows.size() == plan_b.evicted_rows.size();
        for (size_t i = 0; rows_equal && i < plan_a.evicted_rows.size(); ++i) {
            rows_equal = plan_a.evicted_rows[i].cell == plan_b.evicted_rows[i].cell &&
                    plan_a.evicted_rows[i].position == plan_b.evicted_rows[i].position;
        }
        CHECK(rows_equal);

        // ---- edge cases ----
        // Empty cache.
        llama_kv_evict_request empty_request;
        CHECK(llama_kv_evict_plan_tiered(empty_request, plan, &error));
        CHECK(plan.keep.empty() && plan.evict.empty() && plan.evicted_rows.empty());
        CHECK(plan.tier == LLAMA_KV_TIER_NONE && plan.pressure_relieved && plan.kept_fraction == 1.0f);
        // Bound 0 with nothing protected: everything goes.
        f.init(10, 0);
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.keep.empty() && plan.evict.size() == 10 && plan.freed == 10);
        CHECK(plan.pressure_relieved);
        // Bound 0 with protected rows: they survive and pressure is not relieved.
        f.init(10, 0);
        f.request.cfg.n_sink_tokens = 3;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.keep.size() == 3 && has(plan.keep, 0) && has(plan.keep, 1) && has(plan.keep, 2));
        CHECK(plan.freed == 7);
        CHECK(!plan.pressure_relieved);
        // All rows protected.
        f.init(10, 5);
        f.request.cfg.n_sink_tokens = 10;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.keep.size() == 10 && plan.evict.empty() && plan.freed == 0);
        CHECK(!plan.pressure_relieved);
        // Capacity at or above the live count: no eviction.
        f.init(10, 20);
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.tier == LLAMA_KV_TIER_NONE && plan.evict.empty() && plan.pressure_relieved);
        // Free cells are neither kept nor evicted.
        f.init(10, 30);
        f.positions[5] = -1;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.keep.size() + plan.evict.size() == 9);
        CHECK(!has(plan.keep, 5) && !has(plan.evict, 5));

        // ---- pressure relief and batched eviction ----
        f.init(120, 100);
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.tier == LLAMA_KV_TIER_EMERGENCY);
        CHECK(plan.freed == 23); // max(overflow 20, drop below 0.98*100 = 23)
        CHECK(plan.pressure_relieved);
        f.init(120, 100);
        f.request.batch_rows = 10;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.freed == 30); // rounded up to the batch
        CHECK(plan.freed % 10 == 0);
        CHECK(plan.pressure_relieved);
        // Not enough victims: the hard bound cannot be met.
        f.init(120, 100);
        f.request.cfg.n_sink_tokens = 100;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.freed == 20);
        CHECK(!plan.pressure_relieved);
        // worthwhile follows the kept mass fraction.
        f.init(120, 100);
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(plan.kept_fraction < 1.0f && plan.worthwhile);
        f.request.cfg.min_kept_fraction = 1.0f;
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        CHECK(!plan.worthwhile);

        // ---- pure reload hook ----
        f.init(120, 100);
        CHECK(llama_kv_evict_plan_tiered(f.request, plan, &error));
        reload_ctx ctx;
        const uint32_t accepted = llama_kv_evict_reload(plan, reload_cb, &ctx);
        CHECK(ctx.calls == plan.evicted_rows.size());
        bool order_matches = ctx.cells.size() == plan.evicted_rows.size();
        for (size_t i = 0; order_matches && i < ctx.cells.size(); ++i) {
            order_matches = ctx.cells[i] == plan.evicted_rows[i].cell;
        }
        CHECK(order_matches);
        uint32_t expected_accepted = 0;
        for (const auto & row : plan.evicted_rows) {
            if ((row.cell % 2) == 0) ++expected_accepted;
        }
        CHECK(accepted == expected_accepted);
        // Reload order is most-valuable first.
        bool ordered = true;
        for (size_t i = 1; i < plan.evicted_rows.size(); ++i) {
            ordered = ordered && plan.evicted_rows[i - 1].attention >= plan.evicted_rows[i].attention;
        }
        CHECK(ordered);
        CHECK(llama_kv_evict_reload(plan, nullptr, nullptr) == 0);

        // ---- the legacy single-shot planner is unchanged ----
        std::vector<llama_pos> legacy_positions(16);
        for (int i = 0; i < 16; ++i) legacy_positions[i] = i;
        std::vector<float> legacy_attention(16, 1.0f);
        llama_kv_evict_config legacy_cfg;
        const llama_kv_evict_plan legacy = llama_kv_evict_plan_make(
                legacy_attention.data(), legacy_positions.data(), 16, 6, legacy_cfg);
        CHECK(legacy.keep.size() <= 6);
        CHECK(legacy.keep.size() + legacy.evict.size() == 16);
        CHECK(legacy.worthwhile);

        // ---- invalid inputs are refused ----
        llama_kv_evict_tiered_plan refused;
        llama_kv_evict_request bad = f.request;
        bad.positions = nullptr;
        CHECK(!llama_kv_evict_plan_tiered(bad, refused, &error));
        CHECK(!error.empty());
        bad = f.request;
        bad.tiers.soft = 0.95f; // soft >= hard
        CHECK(!llama_kv_evict_plan_tiered(bad, refused, &error));
        bad = f.request;
        bad.tiers.emergency = 1.5f;
        CHECK(!llama_kv_evict_plan_tiered(bad, refused, &error));
        bad = f.request;
        bad.cfg.min_kept_fraction = 2.0f;
        CHECK(!llama_kv_evict_plan_tiered(bad, refused, &error));

        std::printf("PASS kv_eviction checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL kv_eviction checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
