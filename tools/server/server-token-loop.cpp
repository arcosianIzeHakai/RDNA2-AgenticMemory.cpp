#include "server-token-loop.h"

#include "server-pipeline.h"

#include <algorithm>
#include <cmath>

namespace server_token_loop {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

server_pipeline::device to_pipeline(device dev) {
    return dev == device::gpu ? server_pipeline::device::gpu : server_pipeline::device::cpu;
}

std::vector<server_pipeline::op> to_pipeline(const std::vector<op> & ops) {
    std::vector<server_pipeline::op> out;
    out.reserve(ops.size());
    for (const auto & entry : ops) {
        server_pipeline::op converted;
        converted.id = entry.id;
        converted.dev = to_pipeline(entry.dev);
        converted.duration = entry.duration;
        converted.deps = entry.deps;
        out.push_back(std::move(converted));
    }
    return out;
}

bool schedule_token(const std::vector<op> & ops, const config & cfg, timeline & out,
        std::string * error) {
    server_pipeline::config pipeline_cfg;
    pipeline_cfg.event_overhead = cfg.host_sync_overhead;
    server_pipeline::timeline pipeline_tl;
    if (!server_pipeline::schedule(to_pipeline(ops), pipeline_cfg, pipeline_tl, error)) {
        return false;
    }
    out = {};
    for (const auto & entry : pipeline_tl.ops) {
        out.ops.push_back({ entry.id, entry.dev == server_pipeline::device::gpu ? device::gpu : device::cpu,
                entry.start, entry.end });
    }
    out.makespan = pipeline_tl.makespan;
    out.gpu_busy = pipeline_tl.gpu_busy;
    out.cpu_busy = pipeline_tl.cpu_busy;
    for (const auto & entry : ops) {
        for (const int dep : entry.deps) {
            const auto it = std::find_if(ops.begin(), ops.end(), [dep](const op & other) { return other.id == dep; });
            if (it != ops.end() && it->dev != entry.dev) ++out.host_syncs;
        }
    }
    out.host_sync_time = double(out.host_syncs) * cfg.host_sync_overhead;
    return true;
}

} // namespace

bool analyze(const std::vector<op> & ops, const config & cfg, plan & out, std::string * error) {
    out = {};
    if (!std::isfinite(cfg.host_sync_overhead) || cfg.host_sync_overhead < 0.0) {
        return fail(error, "host sync overhead must be finite and >= 0");
    }
    if (!std::isfinite(cfg.gpu_fusion_factor) || cfg.gpu_fusion_factor <= 0.0 ||
            cfg.gpu_fusion_factor > 1.0) {
        return fail(error, "GPU fusion factor must be in (0, 1]");
    }
    out.original_ops = ops;
    if (!schedule_token(ops, cfg, out.original, error)) return false;

    // A host round-trip: a CPU op whose output feeds a GPU op (one entry per
    // CPU op, fan-out included once).
    for (const auto & entry : ops) {
        if (entry.dev != device::cpu) continue;
        int consumer = -1;
        for (const auto & dependent : ops) {
            if (dependent.dev != device::gpu) continue;
            if (std::find(dependent.deps.begin(), dependent.deps.end(), entry.id) == dependent.deps.end()) continue;
            consumer = consumer < 0 ? dependent.id : std::min(consumer, dependent.id);
        }
        if (consumer >= 0) out.round_trips.push_back({ entry.id, consumer });
    }
    out.whole_token_on_gpu = out.round_trips.empty();

    // The fused alternative moves every round-trip CPU op to the GPU.
    out.fused_ops = ops;
    for (auto & entry : out.fused_ops) {
        if (entry.dev != device::cpu) continue;
        const bool is_round_trip = std::any_of(out.round_trips.begin(), out.round_trips.end(),
                [&entry](const round_trip & rt) { return rt.cpu_op == entry.id; });
        if (is_round_trip) {
            entry.dev = device::gpu;
            entry.duration *= cfg.gpu_fusion_factor;
        }
    }
    if (!schedule_token(out.fused_ops, cfg, out.fused, error)) return false;
    out.makespan_delta = out.fused.makespan - out.original.makespan;
    return true;
}

bool execution_timeline(const plan & p, bool fused, const config & cfg,
        server_pipeline::timeline & out, std::string * error) {
    out = {};
    const std::vector<op> & ops = fused ? p.fused_ops : p.original_ops;
    server_pipeline::config pipeline_cfg;
    pipeline_cfg.event_overhead = cfg.host_sync_overhead;
    return server_pipeline::schedule(to_pipeline(ops), pipeline_cfg, out, error);
}

} // namespace server_token_loop
