#pragma once
// 1243 Single-kernel decode - first pure-math slice.
//
// Related source: src/llama-graph.cpp has the fused-op infrastructure
// (llm_graph_fused_node, LLM_FUSED_OP_* and the cparams.fused_* flags), and
// ggml's CUDA/SYCL backends detect fusible patterns with memory-range checks
// (ggml_sycl_check_fusion_memory_ranges: a source overlapping a destination
// disables fusion unless it is an intermediate node). This slice models the
// decode step as an ordered op list and plans kernel fusion with explicit
// read/write hazards. Pure math - no backend, no execution.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "server-pipeline.h"

namespace server_single_kernel {

enum class op_type : uint8_t { attention = 0, mlp = 1, norm = 2, rope = 3, kv = 4 };

struct op {
    int id = -1;
    std::string name;
    op_type type = op_type::mlp;
    std::vector<int> reads;  // buffer ids
    std::vector<int> writes; // buffer ids
    double duration = 0.0;   // ms of work
    double launch_cost = 0.0; // ms per kernel launch
};

struct config {
    size_t max_ops_per_kernel = 0; // 0 = unbounded
    bool allow_cross_type = true;  // may different op types share a kernel?
};

struct kernel {
    std::vector<int> ops;   // op ids, in order
    op_type type = op_type::mlp; // type of the first op
    bool mixed = false;     // more than one type inside
    double duration = 0.0;  // sum of member durations
    double launch_cost = 0.0; // max of member launch costs (one launch)
};

struct result {
    std::vector<kernel> kernels;
    size_t kernels_before = 0;
    size_t kernels_after = 0;
    double launch_cost_before = 0.0;
    double launch_cost_after = 0.0;
    double launch_saved = 0.0;
    double duration_total = 0.0; // unchanged by fusion
    double estimated_before = 0.0; // duration + launches
    double estimated_after = 0.0;
};

// Greedy left-to-right fusion. An op joins the current kernel only when it
// introduces no write-after-write or write-after-read hazard against any
// member (a producer -> consumer read is allowed: the fused kernel runs its
// ops in order). An op therefore never fuses past a conflicting write. Also
// bounded by max_ops_per_kernel and the cross-type setting. Deterministic.
bool plan(const std::vector<op> & ops, const config & cfg, result & out,
        std::string * error = nullptr);

// The fused plan as a two-stream server_pipeline timeline, ready for
// server_pipeline::execute(): one GPU op per fused kernel, chained in kernel
// order, with duration + launch cost as the op duration. An unfused plan can
// be scheduled the same way from one op per member. `r` must come from a
// successful plan().
bool execution_timeline(const result & r, server_pipeline::timeline & out,
        std::string * error = nullptr);

} // namespace server_single_kernel
