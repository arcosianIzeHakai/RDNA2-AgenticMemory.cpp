// 1244 Mirage persistent kernel: resident blocks, staged software pipeline,
// stall reasons, per-launch baseline, and the tile DAG replayed on real HIP
// streams when a GPU is present.
#include "server-persistent.h"
#include "server-pipeline.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_persistent;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static const tile_timing * timing_of(const schedule_result & out, int id) {
    for (const auto & timing : out.tiles) if (timing.id == id) return &timing;
    return nullptr;
}

// 1244 on the real backend: three chained tiles, each load (H2D) -> compute
// (matmul) -> store (D2H), replayed through server_pipeline::execute() on two
// real HIP streams (copy + compute) with real events. Stage costs are
// calibrated first so the planner's predicted makespan can be compared with
// the measured wall. Skips (returns true) without a GPU.
static bool run_hip_persistent() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        std::printf("SKIP persistent hip: no GPU backend registered\n");
        return true;
    }
    ggml_backend_t copy_backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t compute_backend = ggml_backend_dev_init(dev, nullptr);
    if (!copy_backend || !compute_backend) {
        if (copy_backend) ggml_backend_free(copy_backend);
        if (compute_backend) ggml_backend_free(compute_backend);
        std::printf("SKIP persistent hip: GPU backend did not initialize\n");
        return true;
    }

    const int K = 64, M = 32, N = 64;
    const int n_tiles = 3;
    const size_t in_bytes = size_t(K) * M * sizeof(float);
    const size_t out_bytes = size_t(N) * M * sizeof(float);
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    std::vector<ggml_tensor *> xs(n_tiles), ys(n_tiles);
    std::vector<ggml_cgraph *> graphs(n_tiles);
    for (int i = 0; i < n_tiles; ++i) {
        xs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ys[i] = ggml_mul_mat(ctx, w, xs[i]);
        graphs[i] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[i], ys[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, compute_backend);
    if (buf == nullptr) {
        std::printf("SKIP persistent hip: cannot allocate device tensors\n");
        ggml_free(ctx);
        ggml_backend_free(copy_backend);
        ggml_backend_free(compute_backend);
        return true;
    }

    std::vector<std::vector<float>> x_host(n_tiles, std::vector<float>(K * M));
    std::vector<std::vector<float>> y_host(n_tiles, std::vector<float>(N * M));
    std::vector<std::vector<float>> ref(n_tiles, std::vector<float>(N * M));
    std::vector<float> w_host(K * N);
    for (size_t i = 0; i < w_host.size(); ++i) w_host[i] = float(int(i * 5) % 11 - 5) / 8.0f;
    for (int t = 0; t < n_tiles; ++t) {
        for (size_t i = 0; i < x_host[t].size(); ++i) x_host[t][i] = float(int((i + t) * 7) % 13 - 6) / 8.0f;
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) sum += w_host[k + n * K] * x_host[t][k + m * K];
                ref[t][n + m * N] = sum;
            }
        }
    }
    ggml_backend_tensor_set(w, w_host.data(), 0, w_host.size() * sizeof(float));
    ggml_backend_synchronize(compute_backend);

    auto run_stage = [&](int tile, int kind) {
        if (kind == 0) ggml_backend_tensor_set_async(copy_backend, xs[tile], x_host[tile].data(), 0, in_bytes);
        else if (kind == 1) ggml_backend_graph_compute_async(compute_backend, graphs[tile]);
        else ggml_backend_tensor_get_async(copy_backend, ys[tile], y_host[tile].data(), 0, out_bytes);
        ggml_backend_synchronize(copy_backend);
        ggml_backend_synchronize(compute_backend);
    };
    std::vector<tile_task> tiles(n_tiles);
    for (int i = 0; i < n_tiles; ++i) {
        tiles[i].id = i;
        if (i > 0) tiles[i].deps = { i - 1 };
    }
    run_stage(0, 0); // x0 resident for the compute calibration
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<double> samples;
        for (int r = 0; r < 3; ++r) {
            const double t0 = now_seconds();
            run_stage(0, kind);
            samples.push_back(now_seconds() - t0);
        }
        std::sort(samples.begin(), samples.end());
        for (auto & tile : tiles) tile.stage_cost[size_t(kind)] = samples[1];
    }
    server_pipeline::timeline tl;
    std::string error;
    CHECK(execution_timeline(tiles, tl, &error));
    CHECK(tl.ops.size() == size_t(n_tiles) * 3);

    std::vector<ggml_backend_event_t> events;
    server_pipeline::exec_stream streams[2];
    streams[0].host = false;
    streams[0].run = [&](const server_pipeline::scheduled_op & entry) {
        const int tile = entry.id / 3;
        if (entry.id % 3 == 0) ggml_backend_tensor_set_async(copy_backend, xs[tile], x_host[tile].data(), 0, in_bytes);
        else if (entry.id % 3 == 2) ggml_backend_tensor_get_async(copy_backend, ys[tile], y_host[tile].data(), 0, out_bytes);
    };
    streams[0].record = [&](int) {
        ggml_backend_event_t ev = ggml_backend_event_new(dev);
        ggml_backend_event_record(ev, copy_backend);
        events.push_back(ev);
        return static_cast<void *>(ev);
    };
    streams[0].wait = [&](void * ev) { ggml_backend_event_wait(copy_backend, static_cast<ggml_backend_event_t>(ev)); };
    streams[0].drain = [&]() { ggml_backend_synchronize(copy_backend); };
    streams[1].host = false;
    streams[1].run = [&](const server_pipeline::scheduled_op & entry) {
        ggml_backend_graph_compute_async(compute_backend, graphs[entry.id / 3]);
    };
    streams[1].record = [&](int) {
        ggml_backend_event_t ev = ggml_backend_event_new(dev);
        ggml_backend_event_record(ev, compute_backend);
        events.push_back(ev);
        return static_cast<void *>(ev);
    };
    streams[1].wait = [&](void * ev) { ggml_backend_event_wait(compute_backend, static_cast<ggml_backend_event_t>(ev)); };
    streams[1].drain = [&]() { ggml_backend_synchronize(compute_backend); };

    server_pipeline::exec_stats stats;
    CHECK(server_pipeline::execute(tl, streams, stats, &error));
    CHECK(stats.ops == size_t(n_tiles) * 3);
    bool same = true;
    for (int t = 0; t < n_tiles; ++t) {
        for (int i = 0; i < N * M; ++i) same = same && std::abs(y_host[t][i] - ref[t][i]) < 1e-4f;
    }
    CHECK(same);
    std::printf("HIP persistent: predicted makespan=%.3f ms, measured wall=%.3f ms, tiles=%d results match=yes\n",
            tl.makespan * 1000.0, stats.wall * 1000.0, n_tiles);

    for (ggml_backend_event_t ev : events) ggml_backend_event_free(ev);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(copy_backend);
    ggml_backend_free(compute_backend);
    return true;
}

int main() {
    try {
        std::string error;
        config cfg;
        schedule_result out;

        // ---- a chain runs, and dependent tiles never start before their deps ----
        std::vector<tile_task> chain = {
            { 0, {}, { 1, 1, 1 } },
            { 1, { 0 }, { 1, 1, 1 } },
            { 2, { 1 }, { 1, 1, 1 } },
            { 3, { 2 }, { 1, 1, 1 } },
        };
        CHECK(schedule(chain, cfg, out, &error));
        CHECK(out.makespan == 12.0); // strictly serial: 4 x (1+1+1)
        bool deps_respected = true;
        for (const auto & tile : chain) {
            for (const int dep : tile.deps) {
                deps_respected = deps_respected &&
                        timing_of(out, tile.id)->load_start >= timing_of(out, dep)->store_end - 1e-12;
            }
        }
        CHECK(deps_respected);
        CHECK(out.blocks[0].tiles.size() == 4); // one block does the whole chain
        CHECK(out.blocks[0].busy_time == 12.0);
        CHECK(std::abs(out.utilization - 0.25) < 1e-12); // 12 / (4 * 12)

        // ---- enough independent tiles keeps every block busy ----
        std::vector<tile_task> independent;
        for (int i = 0; i < 8; ++i) independent.push_back({ i, {}, { 1, 1, 1 } });
        CHECK(schedule(independent, cfg, out, &error));
        CHECK(out.makespan == 4.0); // two tiles per block, pipelined
        bool all_busy = true;
        for (const auto & stats : out.blocks) all_busy = all_busy && stats.tiles.size() == 2;
        CHECK(all_busy);
        CHECK(std::abs(out.utilization - 1.0) < 1e-12);
        CHECK(out.blocks[0].stalls[size_t(stall_reason::no_ready_tile)] == 0);

        // ---- one block: double buffering pipelines, without it nothing overlaps ----
        config single;
        single.blocks = 1;
        CHECK(schedule(independent, single, out, &error));
        CHECK(out.makespan == 13.0); // 2-slot, 3-stage pipeline: period 1.5 after fill
        single.double_buffer = false;
        CHECK(schedule(independent, single, out, &error));
        CHECK(out.makespan == 24.0); // strictly sequential stages
        CHECK(out.blocks[0].stage_time[0] == 8.0 && out.blocks[0].stage_time[1] == 8.0);

        // ---- persistent makespan beats the per-launch baseline when launches dominate ----
        config launch_heavy;
        launch_heavy.launch_cost = 5.0;
        launch_heavy.tiles_per_launch = 1;
        CHECK(schedule(independent, launch_heavy, out, &error));
        CHECK(out.makespan == 4.0);
        CHECK(out.baseline_makespan == 24.0 + 8 * 5.0);
        CHECK(out.speedup == 16.0);
        CHECK(out.makespan < out.baseline_makespan);

        // ---- stall reasons ----
        // Block 0 idles while tile 2 waits for tile 1 on block 1.
        std::vector<tile_task> stalls = {
            { 0, {}, { 1, 1, 1 } },
            { 1, {}, { 10, 10, 10 } },
            { 2, { 1 }, { 1, 1, 1 } },
        };
        config two;
        two.blocks = 2;
        CHECK(schedule(stalls, two, out, &error));
        CHECK(out.blocks[0].stalls[size_t(stall_reason::dependency_wait)] == 1);
        CHECK(out.blocks[1].stalls[size_t(stall_reason::no_ready_tile)] == 1);
        CHECK(out.blocks[1].tiles.size() == 1 && out.blocks[1].tiles[0] == 1);

        // ---- determinism ----
        schedule_result first, second;
        CHECK(schedule(independent, cfg, first, &error));
        CHECK(schedule(independent, cfg, second, &error));
        bool same = first.tiles.size() == second.tiles.size();
        for (size_t i = 0; same && i < first.tiles.size(); ++i) {
            same = first.tiles[i].id == second.tiles[i].id &&
                    first.tiles[i].block == second.tiles[i].block &&
                    first.tiles[i].load_start == second.tiles[i].load_start &&
                    first.tiles[i].store_end == second.tiles[i].store_end;
        }
        CHECK(same);
        CHECK(first.makespan == second.makespan && first.utilization == second.utilization);

        // ---- edge cases ----
        CHECK(schedule({}, cfg, out, &error));
        CHECK(out.makespan == 0.0 && out.baseline_makespan == 0.0 && out.tiles.empty());
        CHECK(out.utilization == 0.0);
        CHECK(schedule({ { 0, {}, { 2, 3, 4 } } }, cfg, out, &error));
        CHECK(out.makespan == 9.0 && out.blocks[0].tiles.size() == 1);

        // ---- invalid inputs are refused ----
        schedule_result refused;
        config no_blocks;
        no_blocks.blocks = 0;
        CHECK(!schedule(independent, no_blocks, refused, &error));
        CHECK(!error.empty());
        CHECK(!schedule({ { 0, {}, { 1, 1, 1 } }, { 0, {}, { 1, 1, 1 } } }, cfg, refused, &error));
        CHECK(!schedule({ { 0, { 1 }, { 1, 1, 1 } }, { 1, { 0 }, { 1, 1, 1 } } }, cfg, refused, &error));
        CHECK(!schedule({ { 0, { 9 }, { 1, 1, 1 } } }, cfg, refused, &error));
        CHECK(!schedule({ { 0, {}, { -1, 1, 1 } } }, cfg, refused, &error));
        config bad_launch;
        bad_launch.launch_cost = -1.0;
        CHECK(!schedule(independent, bad_launch, refused, &error));
        bad_launch = {};
        bad_launch.tiles_per_launch = 0;
        CHECK(!schedule(independent, bad_launch, refused, &error));

        // ---- the tile DAG as an executable timeline ----
        {
            const std::vector<tile_task> two_tiles = {
                { 0, {}, { 1, 1, 1 } },
                { 1, { 0 }, { 1, 1, 1 } },
            };
            server_pipeline::timeline tl;
            CHECK(execution_timeline(two_tiles, tl, &error));
            CHECK(tl.ops.size() == 6);
            const auto * load1 = [&]() {
                for (const auto & entry : tl.ops) if (entry.id == 3) return &entry;
                return static_cast<const server_pipeline::scheduled_op *>(nullptr);
            }();
            CHECK(load1 != nullptr && load1->wait_events == std::vector<int>{ 2 }); // store(0)
            const auto * compute0 = [&]() {
                for (const auto & entry : tl.ops) if (entry.id == 1) return &entry;
                return static_cast<const server_pipeline::scheduled_op *>(nullptr);
            }();
            CHECK(compute0 != nullptr && compute0->wait_events == std::vector<int>{ 0 }); // load(0)
            CHECK(std::abs(tl.makespan - 6.0) < 1e-12); // chain: 2 x (1+1+1)
            // invalid tiles are refused
            server_pipeline::timeline refused_tl;
            CHECK(!execution_timeline({ { 0, {}, { 1, 1, 1 } }, { 0, {}, { 1, 1, 1 } } }, refused_tl, &error));
            CHECK(!execution_timeline({ { 0, { 9 }, { 1, 1, 1 } } }, refused_tl, &error));
            CHECK(!execution_timeline({ { 0, {}, { -1, 1, 1 } } }, refused_tl, &error));
            server_pipeline::timeline empty_tl;
            CHECK(execution_timeline({}, empty_tl, &error));
            CHECK(empty_tl.ops.empty() && empty_tl.makespan == 0.0);
        }

        // ---- replay the tile pipeline on the real HIP backend ----
        run_hip_persistent();

        std::printf("PASS persistent checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL persistent checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
