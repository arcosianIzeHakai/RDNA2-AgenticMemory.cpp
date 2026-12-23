#pragma once
// 1244 Mirage persistent kernel - first pure-math slice.
//
// Related source: no persistent-kernel/megakernel/software-pipeline code exists
// in src or ggml; the closest pieces are ggml-backend's pipeline parallelism and
// async tensor copies (ggml_backend_tensor_copy_async) and
// src/llama-context.cpp's pipeline_parallel scheduling. This slice models a
// persistent kernel: resident worker blocks pull tiles from a
// dependency-ordered queue and pipeline the load/compute/store stages with
// double buffering, with per-block utilization, stall reasons and a comparison
// against the conventional per-launch baseline. Pure math - no backend.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "server-pipeline.h"

namespace server_persistent {

enum class stage : uint8_t { load = 0, compute = 1, store = 2 };

struct tile_task {
    int id = -1;
    std::vector<int> deps; // tile ids that must complete first
    std::array<double, 3> stage_cost = { 1.0, 1.0, 1.0 }; // load, compute, store
};

struct config {
    size_t blocks = 4;         // resident worker blocks
    double launch_cost = 2.0;  // conventional baseline: cost per kernel launch
    size_t tiles_per_launch = 1;
    bool double_buffer = true; // two tile slots per block, stages overlap
};

enum class stall_reason : uint8_t { none = 0, no_ready_tile = 1, dependency_wait = 2 };

struct block_stats {
    std::vector<int> tiles; // tile ids in schedule order
    std::array<double, 3> stage_time{};
    double busy_time = 0.0; // wall time with at least one stage running
    double idle_time = 0.0;
    std::array<size_t, 3> stalls{}; // counted by stall_reason
};

struct tile_timing {
    int id = -1;
    size_t block = 0;
    double load_start = 0.0, load_end = 0.0;
    double compute_start = 0.0, compute_end = 0.0;
    double store_start = 0.0, store_end = 0.0;
};

struct schedule_result {
    std::vector<block_stats> blocks;
    std::vector<tile_timing> tiles; // sorted by id
    double makespan = 0.0;          // persistent kernel
    double baseline_makespan = 0.0; // conventional per-launch
    double speedup = 0.0;           // baseline / makespan
    double utilization = 0.0;       // block-busy time / (blocks * makespan)
    double total_work = 0.0;        // sum of all stage costs
};

// Deterministic list scheduler: tiles are dispatched in topological order
// (smallest id among ready) to the block that can start their load earliest
// (ties: lowest block index). Each block pipelines load -> compute -> store on
// three engines with `double_buffer ? 2 : 1` tile slots, so independent tiles
// overlap while dependent tiles wait for their producer's store. Refuses zero
// blocks, duplicate ids, unknown dependencies, cycles, negative or non-finite
// costs and invalid launch settings.
bool schedule(const std::vector<tile_task> & tiles, const config & cfg,
        schedule_result & out, std::string * error = nullptr);

// The tile DAG as an executable two-stream server_pipeline timeline, ready for
// server_pipeline::execute(): per tile the load and the store run on the copy
// stream (0) and the compute on the compute stream (1), with event
// dependencies load -> compute -> store and store(producer) -> load(consumer).
// Block residency and engine sharing are not modelled here - this is the
// staged software pipeline, not the resident mega-kernel.
bool execution_timeline(const std::vector<tile_task> & tiles, server_pipeline::timeline & out,
        std::string * error = nullptr);

} // namespace server_persistent
