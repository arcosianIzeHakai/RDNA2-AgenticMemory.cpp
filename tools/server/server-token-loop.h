#pragma once
// 1236 Whole-token GPU loop - first pure-math slice.
//
// Related source: ggml_backend_sched_split_graph() in ggml-backend.cpp splits a
// graph into per-backend subgraphs (each split boundary is a host round-trip),
// and src/llama-graph.cpp reduces splits where it can. This slice models a
// per-token op graph, detects host round-trips inside one token (a CPU op whose
// output feeds a GPU op), proposes a fused all-GPU alternative with a cost
// delta, and reports per-token timeline stats through the simple event
// scheduler of server-pipeline.{h,cpp}. Pure math - it never executes anything.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "server-pipeline.h"

namespace server_token_loop {

enum class device : uint8_t { cpu = 0, gpu = 1 };

struct op {
    int id = -1;
    device dev = device::cpu;
    double duration = 0.0;
    std::vector<int> deps; // op ids that must finish first
};

struct config {
    double host_sync_overhead = 0.05; // cost of one cross-stream event (ms)
    double gpu_fusion_factor = 0.9;   // fused GPU op cost = duration * factor
};

struct timeline_entry {
    int id = -1;
    device dev = device::cpu;
    double start = 0.0;
    double end = 0.0;
};

struct timeline {
    std::vector<timeline_entry> ops; // in schedule order
    double makespan = 0.0;
    double gpu_busy = 0.0;
    double cpu_busy = 0.0;
    size_t host_syncs = 0;      // cross-stream dependency edges
    double host_sync_time = 0.0; // host_syncs * overhead
};

struct round_trip {
    int cpu_op = -1;       // the CPU op inside the token chain
    int gpu_consumer = -1; // the first GPU op it feeds
};

struct plan {
    std::vector<op> original_ops; // the graph the plan was built from
    timeline original;
    std::vector<round_trip> round_trips;
    std::vector<op> fused_ops; // round-trip CPU ops moved to the GPU
    timeline fused;
    double makespan_delta = 0.0; // fused - original (negative = faster)
    // True when the token has no host round-trip (an empty or pure-CPU graph
    // has none by this definition).
    bool whole_token_on_gpu = false;
};

// Schedules the token graph, counts host round-trips and re-schedules the fused
// alternative. Deterministic; refusals come from the scheduler (duplicate ids,
// unknown dependencies, cycles, negative/non-finite durations) plus invalid
// overhead/fusion factors.
bool analyze(const std::vector<op> & ops, const config & cfg, plan & out,
        std::string * error = nullptr);

// The same plan as a two-stream server_pipeline timeline, ready for
// server_pipeline::execute(): stream assignment and cross-stream event waits
// come from the same greedy scheduler the analysis uses. `fused` selects the
// all-GPU alternative. `out` must come from a successful analyze() first.
bool execution_timeline(const plan & p, bool fused, const config & cfg,
        server_pipeline::timeline & out, std::string * error = nullptr);

} // namespace server_token_loop
