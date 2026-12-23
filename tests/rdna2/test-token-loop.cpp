// 1236 Whole-token GPU loop: round-trip detection, fused plan, per-token
// timeline, and the executable timeline replayed on real HIP streams when a
// GPU is present.
#include "server-token-loop.h"
#include "server-pipeline.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_token_loop;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static const timeline_entry * entry_of(const timeline & tl, int id) {
    for (const auto & entry : tl.ops) if (entry.id == id) return &entry;
    return nullptr;
}

static const server_pipeline::scheduled_op * scheduled_of(const server_pipeline::timeline & tl, int id) {
    for (const auto & entry : tl.ops) if (entry.id == id) return &entry;
    return nullptr;
}

static size_t count_cross_stream_waits(const server_pipeline::timeline & tl) {
    size_t crossings = 0;
    for (const auto & entry : tl.ops) {
        for (const int dep : entry.wait_events) {
            const server_pipeline::scheduled_op * producer = scheduled_of(tl, dep);
            if (producer != nullptr && producer->stream != entry.stream) ++crossings;
        }
    }
    return crossings;
}

static bool has_cross_stream_wait(const server_pipeline::timeline & tl) {
    return count_cross_stream_waits(tl) > 0;
}

// 1236 on the real backend: a token graph with one host round-trip in the
// middle is replayed twice through server_pipeline::execute() on a real HIP
// stream - original (GPU -> host -> GPU) and fused (all GPU) - and both must
// produce the reference result. Skips (returns true) without a GPU.
static bool run_hip_token_loop() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        std::printf("SKIP token-loop hip: no GPU backend registered\n");
        return true;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    if (gpu == nullptr) {
        std::printf("SKIP token-loop hip: GPU backend did not initialize\n");
        return true;
    }

    const int K = 64, M = 32, N = 64;
    std::vector<float> host_a(K * M), host_b(K * N), host_c(N * M), host_d(N * M), host_e(N * M), ref_e(N * M);
    for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = float(int(i * 7) % 13 - 6) / 8.0f;
    for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = float(int(i * 5) % 11 - 5) / 8.0f;
    // Column-major, like ggml: element (i, j) is flat i + j * rows.
    std::vector<float> ref_c(N * M);
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float c = 0.0f;
            for (int k = 0; k < K; ++k) c += host_b[k + n * K] * host_a[k + m * K];
            ref_c[n + m * N] = c;
        }
    }
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float e = 0.0f;
            for (int k = 0; k < K; ++k) e += host_b[k + n * K] * (3.0f * ref_c[k + m * N]);
            ref_e[n + m * N] = e;
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 4, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * tc = ggml_mul_mat(ctx, tb, ta);
    // td is a leaf: g3 reads it without re-running whatever produced it, so the
    // host round-trip's write is really consumed by the next GPU op.
    ggml_tensor * td = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
    ggml_tensor * t2 = ggml_scale_inplace(ctx, ggml_cpy(ctx, tc, td), 3.0f);
    ggml_tensor * te = ggml_mul_mat(ctx, tb, td);
    ggml_cgraph * g1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, tc);
    ggml_cgraph * g2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g2, t2);
    ggml_cgraph * g3 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g3, te);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (buf == nullptr) {
        std::printf("SKIP token-loop hip: cannot allocate device tensors\n");
        ggml_free(ctx);
        ggml_backend_free(gpu);
        return true;
    }
    // The weight never changes; upload it once (the input does go through the plan).
    ggml_backend_tensor_set(tb, host_b.data(), 0, host_b.size() * sizeof(float));
    ggml_backend_synchronize(gpu);

    // One token: host fill -> GPU matmul -> host round-trip (scale) -> GPU
    // matmul -> host verify.
    const std::vector<op> token_ops = {
        { 0, device::cpu, 1.0, {} },
        { 1, device::gpu, 2.0, {} },
        { 2, device::cpu, 1.0, { 1 } },
        { 3, device::gpu, 2.0, { 2 } },
        { 4, device::cpu, 1.0, { 3 } },
    };
    config cfg;
    plan token_plan;
    std::string error;
    CHECK(analyze(token_ops, cfg, token_plan, &error));
    CHECK(token_plan.round_trips.size() == 1 && token_plan.round_trips[0].cpu_op == 2);
    CHECK(!token_plan.whole_token_on_gpu);

    bool verified[2] = { false, false };
    double walls[2] = { 1e30, 1e30 };
    size_t host_waits[2] = { 0, 0 };
    for (int rep = 0; rep < 3; ++rep) {
        for (int fused = 0; fused < 2; ++fused) {
        server_pipeline::timeline tl;
        CHECK(execution_timeline(token_plan, fused == 1, cfg, tl, &error));
        if (fused == 1) {
            // Only the final host verify crosses streams; the former round-trip
            // op 2 now runs entirely on the GPU stream.
            CHECK(count_cross_stream_waits(tl) == 1);
            const auto * f2 = scheduled_of(tl, 2);
            CHECK(f2 != nullptr && f2->stream == 1);
            for (const int dep : f2->wait_events) {
                const auto * producer = scheduled_of(tl, dep);
                CHECK(producer != nullptr && producer->stream == f2->stream);
            }
        } else {
            CHECK(count_cross_stream_waits(tl) >= 2);
        }

        std::vector<ggml_backend_event_t> events;
        server_pipeline::exec_stream streams[2];
        streams[0].host = true;
        streams[1].host = false;
        auto run = [&](const server_pipeline::scheduled_op & entry) {
            const bool on_gpu = entry.dev == server_pipeline::device::gpu;
            if (!on_gpu) {
                if (entry.id == 2) {
                    ggml_backend_tensor_get(tc, host_c.data(), 0, host_c.size() * sizeof(float));
                    for (size_t i = 0; i < host_d.size(); ++i) host_d[i] = 3.0f * host_c[i];
                    ggml_backend_tensor_set(td, host_d.data(), 0, host_d.size() * sizeof(float));
                } else if (entry.id == 4) {
                    ggml_backend_tensor_get(te, host_e.data(), 0, host_e.size() * sizeof(float));
                    bool same = true;
                    float worst = 0.0f;
                    for (size_t i = 0; i < host_e.size(); ++i) {
                        worst = std::max(worst, std::abs(host_e[i] - ref_e[i]));
                        same = same && std::abs(host_e[i] - ref_e[i]) < 1e-4f;
                    }
                    if (!same) std::printf("  token-loop verify mismatch (fused=%d): max |diff| = %g, e[0]=%g ref=%g\n",
                            fused, worst, host_e[0], ref_e[0]);
                    verified[fused] = same;
                }
                return;
            }
            if (entry.id == 1) {
                ggml_backend_tensor_set_async(gpu, ta, host_a.data(), 0, host_a.size() * sizeof(float));
                const auto status = ggml_backend_graph_compute_async(gpu, g1);
                if (status != GGML_STATUS_SUCCESS) std::printf("  g1 compute status=%d\n", int(status));
            } else if (entry.id == 2) { // fused: the round-trip scale runs on the GPU
                ggml_backend_graph_compute_async(gpu, g2);
            } else if (entry.id == 3) {
                const auto status = ggml_backend_graph_compute_async(gpu, g3);
                if (status != GGML_STATUS_SUCCESS) std::printf("  g3 compute status=%d\n", int(status));
            }
        };
        streams[0].run = run;
        streams[1].run = run;
        streams[0].host_wait = [&](void * ev) { ggml_backend_event_synchronize(static_cast<ggml_backend_event_t>(ev)); };
        streams[1].record = [&](int) {
            ggml_backend_event_t ev = ggml_backend_event_new(dev);
            ggml_backend_event_record(ev, gpu);
            events.push_back(ev);
            return static_cast<void *>(ev);
        };
        streams[1].wait = [&](void * ev) { ggml_backend_event_wait(gpu, static_cast<ggml_backend_event_t>(ev)); };
        streams[1].drain = [&]() { ggml_backend_synchronize(gpu); };

        server_pipeline::exec_stats stats;
        CHECK(server_pipeline::execute(tl, streams, stats, &error));
        CHECK(stats.ops == token_ops.size());
        walls[fused] = std::min(walls[fused], stats.wall);
        host_waits[fused] = stats.host_waits;
        for (ggml_backend_event_t ev : events) ggml_backend_event_free(ev);
        }
    }
    // The round-trip is one host wait in the original and none in the fused plan
    // (the final verify waits in both).
    CHECK(host_waits[0] == 2);
    CHECK(host_waits[1] == 1);
    CHECK(verified[0]);
    CHECK(verified[1]);
    std::printf("HIP token loop: original wall=%.3f ms host_waits=%zu, fused wall=%.3f ms host_waits=%zu, results match=%s\n",
            walls[0] * 1000.0, host_waits[0], walls[1] * 1000.0, host_waits[1],
            verified[0] && verified[1] ? "yes" : "NO");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return true;
}

int main() {
    try {
        std::string error;
        config cfg;

        // ---- a clean all-GPU token has no round-trips ----
        std::vector<op> clean = {
            { 0, device::gpu, 1.0, {} },
            { 1, device::gpu, 2.0, { 0 } },
            { 2, device::gpu, 1.0, { 1 } },
        };
        plan clean_plan;
        CHECK(analyze(clean, cfg, clean_plan, &error));
        CHECK(clean_plan.round_trips.empty());
        CHECK(clean_plan.whole_token_on_gpu);
        CHECK(clean_plan.original.host_syncs == 0 && clean_plan.original.host_sync_time == 0.0);
        CHECK(clean_plan.original.makespan == 4.0);
        CHECK(clean_plan.original.gpu_busy == 4.0);
        CHECK(clean_plan.fused.makespan == clean_plan.original.makespan);
        CHECK(clean_plan.makespan_delta == 0.0);
        CHECK(clean_plan.fused_ops[0].dev == device::gpu && clean_plan.fused_ops[0].duration == 1.0);

        // ---- a CPU op in the middle is exactly one round-trip ----
        std::vector<op> middle = {
            { 0, device::gpu, 2.0, {} },
            { 1, device::cpu, 1.0, { 0 } },
            { 2, device::gpu, 1.0, { 1 } },
            { 3, device::gpu, 1.0, { 2 } },
        };
        plan middle_plan;
        CHECK(analyze(middle, cfg, middle_plan, &error));
        CHECK(middle_plan.round_trips.size() == 1);
        CHECK(middle_plan.round_trips[0].cpu_op == 1 && middle_plan.round_trips[0].gpu_consumer == 2);
        CHECK(!middle_plan.whole_token_on_gpu);
        CHECK(middle_plan.original.host_syncs == 2); // gpu->cpu and cpu->gpu
        CHECK(std::abs(middle_plan.original.host_sync_time - 2 * cfg.host_sync_overhead) < 1e-12);
        // Original: GPU [0,2], CPU [2.05,3.05], GPU [3.10,4.10], GPU [4.10,5.10].
        CHECK(std::abs(middle_plan.original.makespan - 5.10) < 1e-9);
        CHECK(std::abs(middle_plan.original.gpu_busy - 4.0) < 1e-9);
        CHECK(std::abs(middle_plan.original.cpu_busy - 1.0) < 1e-9);

        // ---- the fused plan removes it and lowers the makespan ----
        CHECK(middle_plan.fused_ops[1].dev == device::gpu);
        CHECK(std::abs(middle_plan.fused_ops[1].duration - 0.9) < 1e-12);
        CHECK(middle_plan.fused.host_syncs == 0);
        CHECK(std::abs(middle_plan.fused.makespan - 4.9) < 1e-9);
        CHECK(middle_plan.fused.makespan < middle_plan.original.makespan);
        CHECK(std::abs(middle_plan.makespan_delta - (-0.2)) < 1e-9);
        CHECK(middle_plan.fused.gpu_busy == middle_plan.fused.makespan);

        // ---- fan-out still counts one round-trip ----
        std::vector<op> fanout = {
            { 0, device::cpu, 1.0, {} },
            { 1, device::gpu, 1.0, { 0 } },
            { 2, device::gpu, 1.0, { 0 } },
        };
        plan fanout_plan;
        CHECK(analyze(fanout, cfg, fanout_plan, &error));
        CHECK(fanout_plan.round_trips.size() == 1);
        CHECK(fanout_plan.round_trips[0].gpu_consumer == 1);

        // ---- a pure CPU graph: no round-trips, nothing to fuse ----
        std::vector<op> pure_cpu = {
            { 0, device::cpu, 1.0, {} },
            { 1, device::cpu, 2.0, { 0 } },
        };
        plan pure_plan;
        CHECK(analyze(pure_cpu, cfg, pure_plan, &error));
        CHECK(pure_plan.round_trips.empty());
        CHECK(pure_plan.original.gpu_busy == 0.0);
        CHECK(pure_plan.original.makespan == 3.0);
        CHECK(pure_plan.fused.makespan == pure_plan.original.makespan);
        CHECK(pure_plan.makespan_delta == 0.0);

        // ---- determinism ----
        plan again;
        CHECK(analyze(middle, cfg, again, &error));
        CHECK(again.original.makespan == middle_plan.original.makespan);
        CHECK(again.fused.makespan == middle_plan.fused.makespan);
        CHECK(again.round_trips.size() == middle_plan.round_trips.size());
        bool same_entries = again.original.ops.size() == middle_plan.original.ops.size();
        for (size_t i = 0; same_entries && i < again.original.ops.size(); ++i) {
            same_entries = again.original.ops[i].id == middle_plan.original.ops[i].id &&
                    again.original.ops[i].start == middle_plan.original.ops[i].start &&
                    again.original.ops[i].end == middle_plan.original.ops[i].end;
        }
        CHECK(same_entries);

        // ---- the plan as an executable two-stream timeline ----
        {
            server_pipeline::timeline orig_tl;
            CHECK(execution_timeline(middle_plan, false, cfg, orig_tl, &error));
            CHECK(std::abs(orig_tl.makespan - middle_plan.original.makespan) < 1e-9);
            CHECK(has_cross_stream_wait(orig_tl));
            const auto * e1 = scheduled_of(orig_tl, 1);
            CHECK(e1 != nullptr && e1->wait_events == std::vector<int>{ 0 });
            server_pipeline::timeline fused_tl;
            CHECK(execution_timeline(middle_plan, true, cfg, fused_tl, &error));
            CHECK(std::abs(fused_tl.makespan - middle_plan.fused.makespan) < 1e-9);
            CHECK(!has_cross_stream_wait(fused_tl));
            // the fused plan runs the former CPU op on the GPU stream
            const auto * f1 = scheduled_of(fused_tl, 1);
            CHECK(f1 != nullptr && f1->stream == 1 && f1->dev == server_pipeline::device::gpu);
            // an empty plan has an empty timeline
            plan empty_again;
            CHECK(analyze({}, cfg, empty_again, &error));
            server_pipeline::timeline empty_tl;
            CHECK(execution_timeline(empty_again, false, cfg, empty_tl, &error));
            CHECK(empty_tl.ops.empty() && empty_tl.makespan == 0.0);
        }

        // ---- replay the token graph on real HIP streams when a GPU is present ----
        run_hip_token_loop();

        // ---- edge cases ----
        plan empty_plan;
        CHECK(analyze({}, cfg, empty_plan, &error));
        CHECK(empty_plan.original.makespan == 0.0 && empty_plan.fused.makespan == 0.0);
        CHECK(empty_plan.round_trips.empty() && empty_plan.makespan_delta == 0.0);
        plan one_plan;
        CHECK(analyze({ { 5, device::gpu, 2.0, {} } }, cfg, one_plan, &error));
        CHECK(one_plan.original.makespan == 2.0 && one_plan.round_trips.empty());

        // ---- invalid graphs are refused ----
        plan refused;
        CHECK(!analyze({ { 0, device::cpu, 1.0, { 1 } }, { 1, device::gpu, 1.0, { 0 } } }, cfg, refused, &error));
        CHECK(!error.empty());
        CHECK(!analyze({ { 0, device::cpu, 1.0, { 9 } } }, cfg, refused, &error));
        CHECK(!analyze({ { 0, device::cpu, 1.0, {} }, { 0, device::gpu, 1.0, {} } }, cfg, refused, &error));
        CHECK(!analyze({ { 0, device::cpu, -1.0, {} } }, cfg, refused, &error));
        config bad_cfg;
        bad_cfg.host_sync_overhead = -0.1;
        CHECK(!analyze({ { 0, device::cpu, 1.0, {} } }, bad_cfg, refused, &error));
        bad_cfg = {};
        bad_cfg.gpu_fusion_factor = 0.0;
        CHECK(!analyze({ { 0, device::cpu, 1.0, {} } }, bad_cfg, refused, &error));
        bad_cfg.gpu_fusion_factor = 1.5;
        CHECK(!analyze({ { 0, device::cpu, 1.0, {} } }, bad_cfg, refused, &error));

        std::printf("PASS token_loop checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL token_loop checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
