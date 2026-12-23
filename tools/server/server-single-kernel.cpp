#include "server-single-kernel.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace server_single_kernel {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

bool intersects(const std::vector<int> & a, const std::vector<int> & b) {
    for (const int value : a) {
        if (std::find(b.begin(), b.end(), value) != b.end()) return true;
    }
    return false;
}

// WAW or WAR against an earlier member blocks fusion; RAW (a member writes what
// this op reads) is allowed because the kernel runs its ops in order.
bool hazard(const op & previous, const op & next) {
    return intersects(next.writes, previous.reads) || intersects(next.writes, previous.writes);
}

const op * find_op(const std::vector<op> & ops, int id) {
    for (const auto & entry : ops) {
        if (entry.id == id) return &entry;
    }
    return nullptr;
}

} // namespace

bool plan(const std::vector<op> & ops, const config & cfg, result & out, std::string * error) {
    out = {};
    std::vector<int> ids;
    ids.reserve(ops.size());
    for (const auto & entry : ops) {
        if (entry.id < 0) return fail(error, "op id must be >= 0");
        if (!std::isfinite(entry.duration) || entry.duration < 0.0) {
            return fail(error, "duration must be finite and >= 0");
        }
        if (!std::isfinite(entry.launch_cost) || entry.launch_cost < 0.0) {
            return fail(error, "launch cost must be finite and >= 0");
        }
        ids.push_back(entry.id);
        out.duration_total += entry.duration;
        out.launch_cost_before += entry.launch_cost;
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) return fail(error, "duplicate op id");
    out.kernels_before = ops.size();

    for (const auto & entry : ops) {
        bool join = !out.kernels.empty();
        if (join) {
            kernel & current = out.kernels.back();
            if (cfg.max_ops_per_kernel != 0 && current.ops.size() >= cfg.max_ops_per_kernel) join = false;
            if (join && !cfg.allow_cross_type && current.type != entry.type) join = false;
            for (size_t i = 0; join && i < current.ops.size(); ++i) {
                const op * previous = find_op(ops, current.ops[i]);
                if (previous == nullptr || hazard(*previous, entry)) join = false;
            }
            if (join) {
                current.ops.push_back(entry.id);
                current.duration += entry.duration;
                current.launch_cost = std::max(current.launch_cost, entry.launch_cost);
                current.mixed = current.mixed || current.type != entry.type;
                continue;
            }
        }
        kernel fresh;
        fresh.ops.push_back(entry.id);
        fresh.type = entry.type;
        fresh.duration = entry.duration;
        fresh.launch_cost = entry.launch_cost;
        out.kernels.push_back(std::move(fresh));
    }

    out.kernels_after = out.kernels.size();
    for (const auto & entry : out.kernels) out.launch_cost_after += entry.launch_cost;
    out.launch_saved = out.launch_cost_before - out.launch_cost_after;
    out.estimated_before = out.duration_total + out.launch_cost_before;
    out.estimated_after = out.duration_total + out.launch_cost_after;
    return true;
}

bool execution_timeline(const result & r, server_pipeline::timeline & out, std::string * error) {
    out = {};
    std::vector<server_pipeline::op> ops;
    ops.reserve(r.kernels.size());
    for (size_t i = 0; i < r.kernels.size(); ++i) {
        server_pipeline::op entry;
        entry.id = int(i);
        entry.dev = server_pipeline::device::gpu;
        entry.duration = r.kernels[i].duration + r.kernels[i].launch_cost;
        if (i > 0) entry.deps.push_back(int(i) - 1);
        ops.push_back(entry);
    }
    return server_pipeline::schedule(ops, server_pipeline::config{}, out, error);
}

} // namespace server_single_kernel
