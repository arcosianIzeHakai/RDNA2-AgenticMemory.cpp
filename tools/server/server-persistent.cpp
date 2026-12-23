#include "server-persistent.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace server_persistent {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

struct block_state {
    std::array<double, 3> engine_free = { 0.0, 0.0, 0.0 };
    std::vector<double> inflight_store_end;
    double last_end = 0.0;
    block_stats stats;
};

} // namespace

bool schedule(const std::vector<tile_task> & tiles, const config & cfg,
        schedule_result & out, std::string * error) {
    out = {};
    if (cfg.blocks == 0) return fail(error, "block count must be > 0");
    if (!std::isfinite(cfg.launch_cost) || cfg.launch_cost < 0.0) {
        return fail(error, "launch cost must be finite and >= 0");
    }
    if (cfg.tiles_per_launch == 0) return fail(error, "tiles per launch must be > 0");

    std::unordered_map<int, size_t> index_of;
    index_of.reserve(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (tiles[i].id < 0) return fail(error, "tile id must be >= 0");
        if (!index_of.emplace(tiles[i].id, i).second) return fail(error, "duplicate tile id");
        for (const double cost : tiles[i].stage_cost) {
            if (!std::isfinite(cost) || cost < 0.0) return fail(error, "stage cost must be finite and >= 0");
            out.total_work += cost;
        }
    }
    for (const auto & tile : tiles) {
        for (const int dep : tile.deps) {
            if (index_of.find(dep) == index_of.end()) return fail(error, "unknown dependency");
        }
    }

    const size_t n = tiles.size();
    const size_t buffer_slots = cfg.double_buffer ? 2 : 1;
    std::vector<block_state> states(cfg.blocks);
    std::vector<tile_timing> timings(n);
    std::vector<uint8_t> scheduled(n, 0);
    std::vector<double> store_end(n, 0.0);

    size_t processed = 0;
    while (processed < n) {
        // Smallest id among the ready tiles.
        int pick = -1;
        for (size_t i = 0; i < n; ++i) {
            if (scheduled[i]) continue;
            bool ready = true;
            for (const int dep : tiles[i].deps) ready = ready && scheduled[index_of[dep]] != 0;
            if (ready && (pick < 0 || tiles[i].id < tiles[size_t(pick)].id)) pick = int(i);
        }
        if (pick < 0) {
            out = {};
            return fail(error, "dependency cycle");
        }
        const tile_task & tile = tiles[size_t(pick)];
        double ready_time = 0.0;
        for (const int dep : tile.deps) ready_time = std::max(ready_time, store_end[index_of[dep]]);

        // Earliest block for this tile.
        size_t best_block = 0;
        double best_start = std::numeric_limits<double>::infinity();
        for (size_t b = 0; b < cfg.blocks; ++b) {
            const block_state & state = states[b];
            const double slot_free = state.inflight_store_end.size() >= buffer_slots
                    ? state.inflight_store_end[state.inflight_store_end.size() - buffer_slots] : 0.0;
            const double start = std::max({ state.engine_free[0], slot_free, ready_time });
            if (start < best_start) {
                best_start = start;
                best_block = b;
            }
        }

        block_state & state = states[best_block];
        // Stall accounting for the idle gap before this tile.
        if (best_start > state.last_end + 1e-12) {
            if (ready_time > state.last_end + 1e-12) ++state.stats.stalls[size_t(stall_reason::dependency_wait)];
            else ++state.stats.stalls[size_t(stall_reason::no_ready_tile)];
        }

        const double load_cost = tile.stage_cost[size_t(stage::load)];
        const double compute_cost = tile.stage_cost[size_t(stage::compute)];
        const double store_cost = tile.stage_cost[size_t(stage::store)];
        tile_timing timing;
        timing.id = tile.id;
        timing.block = best_block;
        timing.load_start = best_start;
        timing.load_end = timing.load_start + load_cost;
        timing.compute_start = std::max(state.engine_free[1], timing.load_end);
        timing.compute_end = timing.compute_start + compute_cost;
        timing.store_start = std::max(state.engine_free[2], timing.compute_end);
        timing.store_end = timing.store_start + store_cost;
        state.engine_free = { timing.load_end, timing.compute_end, timing.store_end };
        state.inflight_store_end.push_back(timing.store_end);
        state.last_end = timing.store_end;
        state.stats.tiles.push_back(tile.id);
        state.stats.stage_time[0] += load_cost;
        state.stats.stage_time[1] += compute_cost;
        state.stats.stage_time[2] += store_cost;
        timings[size_t(pick)] = timing;
        store_end[size_t(pick)] = timing.store_end;
        scheduled[size_t(pick)] = 1;
        ++processed;
    }

    // Makespan and per-block wall busy/idle.
    for (const auto & timing : timings) out.makespan = std::max(out.makespan, timing.store_end);
    for (size_t b = 0; b < cfg.blocks; ++b) {
        block_state & state = states[b];
        std::vector<std::pair<double, double>> intervals;
        for (const auto & timing : timings) {
            if (timing.block == b) intervals.push_back({ timing.load_start, timing.store_end });
        }
        std::sort(intervals.begin(), intervals.end());
        double busy = 0.0;
        double cursor_start = -1.0, cursor_end = -1.0;
        for (const auto & interval : intervals) {
            if (cursor_start < 0.0) {
                cursor_start = interval.first;
                cursor_end = interval.second;
            } else if (interval.first <= cursor_end) {
                cursor_end = std::max(cursor_end, interval.second);
            } else {
                busy += cursor_end - cursor_start;
                cursor_start = interval.first;
                cursor_end = interval.second;
            }
        }
        if (cursor_start >= 0.0) busy += cursor_end - cursor_start;
        state.stats.busy_time = busy;
        state.stats.idle_time = out.makespan - busy;
        if (out.makespan > state.last_end + 1e-12) {
            ++state.stats.stalls[size_t(stall_reason::no_ready_tile)]; // drain
        }
        out.blocks.push_back(state.stats);
    }
    out.tiles = timings;
    std::sort(out.tiles.begin(), out.tiles.end(),
            [](const tile_timing & a, const tile_timing & b) { return a.id < b.id; });

    double total_busy = 0.0;
    for (const auto & stats : out.blocks) total_busy += stats.busy_time;
    out.utilization = out.makespan > 0.0 ? total_busy / (double(cfg.blocks) * out.makespan) : 0.0;

    const size_t launches = (n + cfg.tiles_per_launch - 1) / cfg.tiles_per_launch;
    out.baseline_makespan = out.total_work + double(launches) * cfg.launch_cost;
    out.speedup = out.makespan > 0.0 ? out.baseline_makespan / out.makespan : 0.0;
    return true;
}

bool execution_timeline(const std::vector<tile_task> & tiles, server_pipeline::timeline & out,
        std::string * error) {
    out = {};
    std::unordered_map<int, int> store_of;
    store_of.reserve(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (tiles[i].id < 0) return fail(error, "tile id must be >= 0");
        if (!store_of.emplace(tiles[i].id, int(3 * i + 2)).second) return fail(error, "duplicate tile id");
    }
    std::vector<server_pipeline::op> ops;
    ops.reserve(tiles.size() * 3);
    for (size_t i = 0; i < tiles.size(); ++i) {
        const tile_task & tile = tiles[i];
        server_pipeline::op load;
        load.id = int(3 * i);
        load.dev = server_pipeline::device::cpu; // copy stream
        load.duration = tile.stage_cost[size_t(stage::load)];
        for (const int dep : tile.deps) {
            const auto it = store_of.find(dep);
            if (it == store_of.end()) return fail(error, "unknown dependency");
            load.deps.push_back(it->second);
        }
        server_pipeline::op compute;
        compute.id = int(3 * i + 1);
        compute.dev = server_pipeline::device::gpu; // compute stream
        compute.duration = tile.stage_cost[size_t(stage::compute)];
        compute.deps = { load.id };
        server_pipeline::op store;
        store.id = int(3 * i + 2);
        store.dev = server_pipeline::device::cpu;
        store.duration = tile.stage_cost[size_t(stage::store)];
        store.deps = { compute.id };
        ops.push_back(load);
        ops.push_back(compute);
        ops.push_back(store);
    }
    return server_pipeline::schedule(ops, server_pipeline::config{}, out, error);
}

} // namespace server_persistent
