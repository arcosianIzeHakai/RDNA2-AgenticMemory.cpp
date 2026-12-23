#pragma once
// 1232 Two-stream CPU/GPU pipelining - first pure-math slice.
//
// Related source: src/llama-context.cpp already has multi-device pipeline
// parallelism (cparams.pipeline_parallel) and async tensor copies
// (ggml_backend_tensor_copy_async), and ggml-backend.cpp has the pipeline
// support. This slice is the two-stream (CPU/GPU) model: an ordered op list
// with per-op device, duration and dependencies, an event-based greedy list
// scheduler assigning ops to the two streams with cross-stream events, and a
// timeline with makespan, per-stream idle time and overlap. Pure math - it
// never executes anything.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace server_pipeline {

enum class device : uint8_t { cpu = 0, gpu = 1 };

struct op {
    int id = -1;
    device dev = device::cpu;
    double duration = 0.0;
    std::vector<int> deps; // op ids that must finish first
};

struct config {
    double event_overhead = 0.0;     // extra wait for a cross-stream dependency
    double gpu_launch_overhead = 0.0; // per GPU op on-stream cost
    size_t max_ops = 1u << 20;
};

struct scheduled_op {
    int id = -1;
    device dev = device::cpu;
    int stream = 0; // 0 = CPU, 1 = GPU
    double start = 0.0;
    double end = 0.0;
    std::vector<int> wait_events; // dependency ids waited on
};

struct timeline {
    std::vector<scheduled_op> ops; // in schedule order
    double makespan = 0.0;
    double cpu_busy = 0.0;
    double cpu_idle = 0.0;
    double gpu_busy = 0.0;
    double gpu_idle = 0.0;
    double overlap = 0.0;          // time with both streams busy
    double overlap_fraction = 0.0; // overlap / makespan
    double serial_sum = 0.0;       // one-stream time, launch overhead included
};

// Greedy event-based list scheduler. Ops are processed in a deterministic
// topological order (smallest id among ready ops); each op starts when its
// stream is free and every dependency event has been delivered. An op never
// starts before a dependency ends, so dependency violations cannot occur by
// construction. Refuses duplicate ids, unknown dependencies, cycles, negative
// or non-finite durations/overheads and oversized lists.
bool schedule(const std::vector<op> & ops, const config & cfg, timeline & out,
        std::string * error = nullptr);

// ---------------------------------------------------------------------------
// Executor: runs a scheduled timeline on two real streams.
//
// The schedule() timeline stays the plan. The executor replays it in plan order
// on two stream endpoints (0 = CPU/host-driven, 1 = GPU). Whenever an op
// depends on an op of the other stream, the producer records an event and the
// consumer's stream waits on it - on a GPU stream that is an enqueued wait
// (ggml_backend_event_wait), on a host stream the calling thread blocks
// (ggml_backend_event_synchronize). Same-stream dependencies need no event
// because a stream executes its ops in order.
//
// A backend without event support (event_new returns NULL) falls back to
// draining the producer stream, which is correct but serializes.
struct exec_stream {
    // True when the op bodies run on the calling thread. The host stream has
    // no events of its own: a GPU producer is waited for synchronously.
    bool host = true;
    // Runs one op. GPU stream bodies enqueue work and must not block.
    std::function<void(const scheduled_op &)> run;
    // Records an event after a non-host op. Returns an opaque handle or
    // nullptr when the stream has no events. Called once per non-host op.
    std::function<void *(int op_id)> record;
    // Enqueues a wait for an event on this (non-host) stream.
    std::function<void(void *)> wait;
    // Blocks the calling thread until an event is complete.
    std::function<void(void *)> host_wait;
    // Blocks until all work enqueued on this stream is complete.
    std::function<void()> drain;
};

struct exec_stats {
    double wall = 0.0;          // host wall time of the whole replay
    double stream_busy[2] = { 0.0, 0.0 }; // sum of op body time per stream
    double overlap = 0.0;       // host-visible overlap of the two busy sets
    double overlap_fraction = 0.0;
    size_t ops = 0;
    size_t events = 0;          // events recorded
    size_t waits = 0;           // event waits enqueued on a stream
    size_t host_waits = 0;      // event waits that blocked the host
    size_t drains = 0;         // stream drains forced by a missing event
};

// Replays plan on streams[0] and streams[1]. Both streams need a run body;
// non-host streams get a default drain only when the caller provides one.
bool execute(const timeline & plan, exec_stream streams[2], exec_stats & out,
        std::string * error = nullptr);

} // namespace server_pipeline
