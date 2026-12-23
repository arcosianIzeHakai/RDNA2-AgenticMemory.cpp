// 1243 Single-kernel decode: fusion planner with read/write hazards, launch
// accounting, kernel grouping, and the executable timeline replayed on the
// real HIP backend when a GPU is present.
#include "server-single-kernel.h"
#include "server-pipeline.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_single_kernel;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

// 1243 on the real backend: a 12-node decode-like chain is executed twice on a
// HIP stream - once as 12 single-node backend launches, once as one launch of
// the whole graph - and both must produce the same tensor. Skips without a GPU.
static bool run_hip_single_kernel() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        std::printf("SKIP single-kernel hip: no GPU backend registered\n");
        return true;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    if (gpu == nullptr) {
        std::printf("SKIP single-kernel hip: GPU backend did not initialize\n");
        return true;
    }

    const int n = 512;
    const int n_ops = 12;
    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead() * size_t(n_ops + 2), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    std::vector<ggml_tensor *> nodes;
    ggml_tensor * cur = x;
    for (int i = 0; i < n_ops; ++i) {
        switch (i % 4) {
            case 0: cur = ggml_rms_norm(ctx, cur, 1e-5f); break;
            case 1: cur = ggml_mul(ctx, cur, w); break;
            case 2: cur = ggml_add(ctx, cur, b); break;
            default: cur = ggml_silu(ctx, cur); break;
        }
        nodes.push_back(cur);
    }
    // One graph per node (one backend launch each) and the whole chain.
    std::vector<ggml_cgraph *> node_graphs(n_ops);
    for (int i = 0; i < n_ops; ++i) {
        node_graphs[i] = ggml_new_graph(ctx);
        ggml_graph_add_node(node_graphs[i], nodes[i]);
    }
    ggml_cgraph * whole = ggml_new_graph(ctx);
    ggml_build_forward_expand(whole, nodes.back());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (buf == nullptr) {
        std::printf("SKIP single-kernel hip: cannot allocate device tensors\n");
        ggml_free(ctx);
        ggml_backend_free(gpu);
        return true;
    }
    std::vector<float> host_x(n), host_w(n), host_b(n);
    for (int i = 0; i < n; ++i) {
        host_x[i] = float((i * 7) % 13 - 6) / 8.0f;
        host_w[i] = float((i * 5) % 11 - 5) / 8.0f;
        host_b[i] = float((i * 3) % 7 - 3) / 16.0f;
    }
    ggml_backend_tensor_set(x, host_x.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(w, host_w.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(b, host_b.data(), 0, n * sizeof(float));
    ggml_backend_synchronize(gpu);

    // The planner sees the same read/write discipline: every node reads the
    // previous buffer and writes a fresh one, so the whole chain is fusible.
    std::string error;
    std::vector<op> modeled;
    for (int i = 0; i < n_ops; ++i) {
        op entry;
        entry.id = i;
        entry.name = "node" + std::to_string(i);
        entry.type = (i % 4 == 0) ? op_type::norm : (i % 4 == 1) ? op_type::mlp : (i % 4 == 2) ? op_type::attention : op_type::rope;
        entry.reads = { i };
        if (i % 4 == 1) entry.reads.push_back(1000); // read-only weight buffer
        entry.writes = { i + 1 };
        entry.duration = 0.01;
        entry.launch_cost = 0.01;
        modeled.push_back(entry);
    }
    result fused_plan;
    CHECK(plan(modeled, config{}, fused_plan, &error));
    CHECK(fused_plan.kernels_after == 1);

    server_pipeline::timeline fused_tl;
    CHECK(execution_timeline(fused_plan, fused_tl, &error));
    CHECK(fused_tl.ops.size() == 1);

    server_pipeline::timeline unfused_tl;
    {
        std::vector<server_pipeline::op> ops;
        for (int i = 0; i < n_ops; ++i) {
            server_pipeline::op entry;
            entry.id = i;
            entry.dev = server_pipeline::device::gpu;
            entry.duration = 0.02;
            if (i > 0) entry.deps.push_back(i - 1);
            ops.push_back(entry);
        }
        CHECK(server_pipeline::schedule(ops, server_pipeline::config{}, unfused_tl, &error));
    }

    auto replay = [&](const server_pipeline::timeline & tl, bool fused) {
        server_pipeline::exec_stream streams[2];
        streams[0].host = true;
        streams[0].run = [](const server_pipeline::scheduled_op &) {};
        streams[1].host = false;
        streams[1].run = [&](const server_pipeline::scheduled_op & entry) {
            ggml_backend_graph_compute_async(gpu, fused ? whole : node_graphs[entry.id]);
        };
        streams[1].drain = [&]() { ggml_backend_synchronize(gpu); };
        server_pipeline::exec_stats stats;
        CHECK(server_pipeline::execute(tl, streams, stats, &error));
        return stats.wall;
    };

    // Warmup, then the best of 5 for each variant.
    double unfused_wall = 1e30, fused_wall = 1e30;
    for (int round = 0; round < 6; ++round) {
        const double u = replay(unfused_tl, false);
        const double f = replay(fused_tl, true);
        if (round > 0) {
            unfused_wall = std::min(unfused_wall, u);
            fused_wall = std::min(fused_wall, f);
        }
    }
    // Equivalence: the fused launch and the per-node launches produce the same tensor.
    std::vector<float> result_unfused(n), result_fused(n);
    replay(unfused_tl, false);
    ggml_backend_tensor_get(nodes.back(), result_unfused.data(), 0, n * sizeof(float));
    replay(fused_tl, true);
    ggml_backend_tensor_get(nodes.back(), result_fused.data(), 0, n * sizeof(float));
    bool same = true;
    for (int i = 0; i < n; ++i) same = same && std::abs(result_unfused[i] - result_fused[i]) < 1e-6f;
    CHECK(same);
    std::printf("HIP single-kernel: unfused wall=%.3f ms (%d launches), fused wall=%.3f ms (1 launch), "
            "measured saving=%.3f ms, results match=yes\n",
            unfused_wall * 1000.0, n_ops, fused_wall * 1000.0, (unfused_wall - fused_wall) * 1000.0);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return true;
}

int main() {
    try {
        std::string error;
        config cfg;
        result out;

        // ---- a canonical decode chain fuses to one kernel ----
        std::vector<op> chain = {
            { 0, "norm_in",   op_type::norm,      {},    { 1 }, 0.10, 0.02 },
            { 1, "rope_q",    op_type::rope,      { 1 }, { 2 }, 0.05, 0.02 },
            { 2, "attn",      op_type::attention, { 2 }, { 3 }, 1.00, 0.05 },
            { 3, "norm_out",  op_type::norm,      { 3 }, { 4 }, 0.10, 0.02 },
            { 4, "mlp",       op_type::mlp,       { 4 }, { 5 }, 0.80, 0.05 },
            { 5, "kv_append", op_type::kv,        { 5 }, { 6 }, 0.10, 0.02 },
        };
        CHECK(plan(chain, cfg, out, &error));
        CHECK(out.kernels_before == 6 && out.kernels_after == 1);
        CHECK(out.kernels[0].ops == std::vector<int>({ 0, 1, 2, 3, 4, 5 }));
        CHECK(out.kernels[0].type == op_type::norm); // first op's type
        CHECK(out.kernels[0].mixed);
        // Fusion never changes the work: same total op duration.
        CHECK(std::abs(out.duration_total - 2.15) < 1e-12);
        CHECK(std::abs(out.kernels[0].duration - 2.15) < 1e-12);
        // One launch instead of six, at the most expensive member's cost.
        CHECK(std::abs(out.launch_cost_before - 0.18) < 1e-12);
        CHECK(std::abs(out.kernels[0].launch_cost - 0.05) < 1e-12);
        CHECK(std::abs(out.launch_saved - 0.13) < 1e-12);
        CHECK(std::abs(out.estimated_before - 2.33) < 1e-12);
        CHECK(std::abs(out.estimated_after - 2.20) < 1e-12);

        // ---- a conflicting write blocks fusion across it ----
        std::vector<op> hazard_chain = {
            { 0, "write_a",     op_type::mlp, {},    { 7 }, 0.1, 0.01 },
            { 1, "read_a",      op_type::mlp, { 7 }, { 8 }, 0.1, 0.01 }, // RAW: fuses
            { 2, "write_a_2",   op_type::mlp, {},    { 7 }, 0.1, 0.01 }, // WAW/WAR: blocked
            { 3, "read_b",      op_type::mlp, { 8 }, {},    0.1, 0.01 }, // joins kernel 2
        };
        CHECK(plan(hazard_chain, cfg, out, &error));
        CHECK(out.kernels_after == 2);
        CHECK(out.kernels[0].ops == std::vector<int>({ 0, 1 }));
        CHECK(out.kernels[1].ops == std::vector<int>({ 2, 3 }));
        // A pure WAR hazard blocks too.
        std::vector<op> war = {
            { 0, "read_x",  op_type::norm, { 9 }, { 10 }, 0.1, 0.01 },
            { 1, "write_x", op_type::norm, {},    { 9 },  0.1, 0.01 },
        };
        CHECK(plan(war, cfg, out, &error));
        CHECK(out.kernels_after == 2 && out.launch_saved == 0.0);

        // ---- launch savings are exactly (before - after) * launch cost ----
        std::vector<op> uniform = chain;
        for (auto & entry : uniform) entry.launch_cost = 0.03;
        CHECK(plan(uniform, cfg, out, &error));
        CHECK(out.kernels_after == 1);
        CHECK(std::abs(out.launch_saved -
                double(out.kernels_before - out.kernels_after) * 0.03) < 1e-12);

        // ---- determinism ----
        result again;
        CHECK(plan(chain, cfg, again, &error));
        CHECK(again.kernels.size() == out.kernels.size());
        CHECK(again.kernels_after == 1 && again.launch_saved == 0.13);
        bool same_kernels = again.kernels.size() == 1;
        for (size_t i = 0; same_kernels && i < again.kernels.size(); ++i) {
            same_kernels = again.kernels[i].ops == out.kernels[i].ops;
        }
        CHECK(same_kernels);

        // ---- bounding knobs ----
        config limited;
        limited.max_ops_per_kernel = 2;
        CHECK(plan(chain, limited, out, &error));
        CHECK(out.kernels_after == 3);
        CHECK(out.kernels[0].ops.size() == 2 && out.kernels[2].ops.size() == 2);
        config same_type;
        same_type.allow_cross_type = false;
        std::vector<op> two = {
            { 0, "norm_a", op_type::norm, {}, { 1 }, 0.1, 0.01 },
            { 1, "rope_b", op_type::rope, { 1 }, { 2 }, 0.1, 0.01 },
        };
        CHECK(plan(two, same_type, out, &error));
        CHECK(out.kernels_after == 2);
        two[1].type = op_type::norm;
        CHECK(plan(two, same_type, out, &error));
        CHECK(out.kernels_after == 1);

        // ---- edge cases ----
        CHECK(plan({}, cfg, out, &error));
        CHECK(out.kernels.empty() && out.kernels_before == 0 && out.kernels_after == 0);
        CHECK(out.launch_saved == 0.0 && out.estimated_before == 0.0);
        // Nothing fusible: every op rewrites the same buffer.
        std::vector<op> serial = {
            { 0, "a", op_type::mlp, {}, { 1 }, 0.1, 0.01 },
            { 1, "b", op_type::mlp, {}, { 1 }, 0.1, 0.01 },
            { 2, "c", op_type::mlp, {}, { 1 }, 0.1, 0.01 },
        };
        CHECK(plan(serial, cfg, out, &error));
        CHECK(out.kernels_after == 3 && out.launch_saved == 0.0);
        CHECK(out.estimated_before == out.estimated_after);

        // ---- invalid inputs are refused ----
        result refused;
        CHECK(!plan({ { 0, "a", op_type::mlp, {}, {}, 0.1, 0.01 },
                      { 0, "b", op_type::mlp, {}, {}, 0.1, 0.01 } }, cfg, refused, &error));
        CHECK(!error.empty());
        CHECK(!plan({ { 0, "a", op_type::mlp, {}, {}, -0.1, 0.01 } }, cfg, refused, &error));
        CHECK(!plan({ { 0, "a", op_type::mlp, {}, {}, 0.1, std::numeric_limits<double>::quiet_NaN() } },
                cfg, refused, &error));
        CHECK(!plan({ { -1, "a", op_type::mlp, {}, {}, 0.1, 0.01 } }, cfg, refused, &error));

        // ---- the fused plan as an executable timeline ----
        {
            result chain_result;
            CHECK(plan(chain, cfg, chain_result, &error));
            server_pipeline::timeline tl;
            CHECK(execution_timeline(chain_result, tl, &error));
            CHECK(tl.ops.size() == 1);
            CHECK(tl.ops[0].dev == server_pipeline::device::gpu);
            CHECK(std::abs(tl.makespan - 2.20) < 1e-12); // 2.15 duration + 0.05 launch
            result hazard_result;
            CHECK(plan(hazard_chain, cfg, hazard_result, &error));
            server_pipeline::timeline hazard_tl;
            CHECK(execution_timeline(hazard_result, hazard_tl, &error));
            CHECK(hazard_tl.ops.size() == 2);
            CHECK(hazard_tl.ops[1].wait_events == std::vector<int>{ 0 });
            CHECK(std::abs(hazard_tl.makespan - 0.42) < 1e-12); // (0.2+0.01) twice
            result empty_result;
            CHECK(plan({}, cfg, empty_result, &error));
            server_pipeline::timeline empty_tl;
            CHECK(execution_timeline(empty_result, empty_tl, &error));
            CHECK(empty_tl.ops.empty() && empty_tl.makespan == 0.0);
        }

        // ---- replay fused vs unfused launches on the real HIP backend ----
        run_hip_single_kernel();

        std::printf("PASS single_kernel checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL single_kernel checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
