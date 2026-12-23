// 1232 Two-stream CPU/GPU pipelining: event-based list scheduler and timeline
// statistics (pure math), the executor that replays a timeline on two streams,
// and - when a GPU backend is present - the same executor on real HIP
// streams/events with a real matmul. Without a GPU the wiring test skips.
#include "server-pipeline.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace server_pipeline;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static const scheduled_op * find_op(const timeline & tl, int id) {
    for (const auto & entry : tl.ops) if (entry.id == id) return &entry;
    return nullptr;
}

// Every dependency event must be delivered before the dependent op starts, and
// each stream must run its ops exclusively one after another.
static bool ordering_valid(const timeline & tl, const std::vector<op> & ops, double event_overhead) {
    bool ok = true;
    for (const auto & entry : tl.ops) {
        for (const int dep : entry.wait_events) {
            const scheduled_op * producer = find_op(tl, dep);
            if (!producer) return false;
            double earliest = producer->end;
            if (producer->dev != entry.dev) earliest += event_overhead;
            ok = ok && earliest <= entry.start + 1e-9;
        }
    }
    for (int stream = 0; stream < 2; ++stream) {
        std::vector<const scheduled_op *> stream_ops;
        for (const auto & entry : tl.ops) if (entry.stream == stream) stream_ops.push_back(&entry);
        std::sort(stream_ops.begin(), stream_ops.end(), [](const auto * a, const auto * b) {
            return a->start < b->start;
        });
        for (size_t i = 1; i < stream_ops.size(); ++i) {
            ok = ok && stream_ops[i - 1]->end <= stream_ops[i]->start + 1e-9;
        }
    }
    for (const auto & original : ops) {
        size_t count = 0;
        for (const auto & entry : tl.ops) if (entry.id == original.id) ++count;
        ok = ok && count == 1;
    }
    return ok;
}

// 1232 HIP wiring: replay {copy-in, compute, copy-out} through the executor on
// two real HIP streams of the same device, with real ggml events. Skips
// (returns true) when no GPU backend is registered or cannot be initialized.
static bool run_hip_wiring() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        std::printf("SKIP hip-wiring: no GPU backend registered\n");
        return true;
    }
    ggml_backend_t copy_backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t compute_backend = ggml_backend_dev_init(dev, nullptr);
    if (!copy_backend || !compute_backend) {
        if (copy_backend) ggml_backend_free(copy_backend);
        if (compute_backend) ggml_backend_free(compute_backend);
        std::printf("SKIP hip-wiring: GPU backend did not initialize\n");
        return true;
    }

    const int K = 64, M = 32, N = 64;
    std::vector<float> host_a(K * M), host_b(K * N), host_c(N * M, 0.0f), ref_c(N * M, 0.0f);
    for (size_t i = 0; i < host_a.size(); ++i) host_a[i] = float(int(i * 7) % 13 - 6) / 8.0f;
    for (size_t i = 0; i < host_b.size(); ++i) host_b[i] = float(int(i * 5) % 11 - 5) / 8.0f;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float sum = 0.0f;
            // ggml tensors are column-major: element (i, j) of a [R, C] tensor
            // is flat index i + j * R.
            for (int k = 0; k < K; ++k) sum += host_b[k + n * K] * host_a[k + m * K];
            ref_c[n + m * N] = sum;
        }
    }

    bool ok = true;
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    ggml_backend_buffer_t gbuf = nullptr;
    std::vector<ggml_backend_event_t> events;
    if (gctx) {
        ggml_tensor * ga = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
        ggml_tensor * gb = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, N);
        ggml_tensor * gc = ggml_mul_mat(gctx, gb, ga);
        ggml_cgraph * graph = ggml_new_graph(gctx);
        ggml_build_forward_expand(graph, gc);
        gbuf = ggml_backend_alloc_ctx_tensors(gctx, compute_backend);
        if (gbuf) {
            exec_stream streams[2];
            streams[0].host = false;
            streams[0].run = [&](const scheduled_op & entry) {
                if (entry.id == 0) {
                    ggml_backend_tensor_set_async(copy_backend, ga, host_a.data(), 0, host_a.size() * sizeof(float));
                    ggml_backend_tensor_set_async(copy_backend, gb, host_b.data(), 0, host_b.size() * sizeof(float));
                } else {
                    ggml_backend_tensor_get_async(copy_backend, gc, host_c.data(), 0, host_c.size() * sizeof(float));
                }
            };
            streams[0].record = [&](int) {
                ggml_backend_event_t ev = ggml_backend_event_new(dev);
                ggml_backend_event_record(ev, copy_backend);
                events.push_back(ev);
                return static_cast<void *>(ev);
            };
            streams[0].wait = [&](void * ev) {
                ggml_backend_event_wait(copy_backend, static_cast<ggml_backend_event_t>(ev));
            };
            streams[0].drain = [&]() { ggml_backend_synchronize(copy_backend); };
            streams[1].host = false;
            streams[1].run = [&](const scheduled_op &) {
                ok = ok && ggml_backend_graph_compute(compute_backend, graph) == GGML_STATUS_SUCCESS;
            };
            streams[1].record = [&](int) {
                ggml_backend_event_t ev = ggml_backend_event_new(dev);
                ggml_backend_event_record(ev, compute_backend);
                events.push_back(ev);
                return static_cast<void *>(ev);
            };
            streams[1].wait = [&](void * ev) {
                ggml_backend_event_wait(compute_backend, static_cast<ggml_backend_event_t>(ev));
            };
            streams[1].drain = [&]() { ggml_backend_synchronize(compute_backend); };

            const std::vector<op> wiring_ops = {
                { 0, device::cpu, 1.0, {} },
                { 1, device::gpu, 1.0, { 0 } },
                { 2, device::cpu, 1.0, { 1 } },
            };
            timeline wiring_plan;
            std::string error;
            CHECK(schedule(wiring_ops, config{}, wiring_plan, &error));
            exec_stats stats;
            CHECK(execute(wiring_plan, streams, stats, &error));
            CHECK(stats.ops == 3);
            CHECK(stats.waits == 2);      // copy->compute and compute->copy
            CHECK(stats.host_waits == 0); // both streams are real streams
            CHECK(stats.events >= 2);     // one event per non-host op
            std::printf("HIP wiring: ops=%zu events=%zu waits=%zu wall=%.3f ms\n",
                    stats.ops, stats.events, stats.waits, stats.wall * 1000.0);
            for (size_t i = 0; i < ref_c.size(); ++i) {
                if (std::abs(host_c[i] - ref_c[i]) > 1e-4f) { ok = false; break; }
            }
            CHECK(ok);
        }
    }
    for (ggml_backend_event_t ev : events) ggml_backend_event_free(ev);
    if (gbuf) ggml_backend_buffer_free(gbuf);
    if (gctx) ggml_free(gctx);
    ggml_backend_free(copy_backend);
    ggml_backend_free(compute_backend);
    CHECK(ok && gctx != nullptr && gbuf != nullptr);
    return true;
}

int main() {
    try {
        std::string error;
        config cfg;

        // ---- a pure GPU chain has no overlap ----
        std::vector<op> gpu_chain = {
            { 0, device::gpu, 1.0, {} },
            { 1, device::gpu, 2.0, { 0 } },
            { 2, device::gpu, 1.0, { 1 } },
            { 3, device::gpu, 1.0, { 2 } },
        };
        timeline gpu_tl;
        CHECK(schedule(gpu_chain, cfg, gpu_tl, &error));
        CHECK(gpu_tl.makespan == 5.0);
        CHECK(std::abs(gpu_tl.serial_sum - 5.0) < 1e-9);
        CHECK(gpu_tl.overlap == 0.0 && gpu_tl.overlap_fraction == 0.0);
        CHECK(gpu_tl.cpu_busy == 0.0 && gpu_tl.cpu_idle == gpu_tl.makespan);
        CHECK(gpu_tl.gpu_busy == 5.0 && gpu_tl.gpu_idle == 0.0);
        CHECK(ordering_valid(gpu_tl, gpu_chain, 0.0));

        // ---- a pure CPU chain ditto ----
        std::vector<op> cpu_chain = {
            { 0, device::cpu, 1.0, {} },
            { 1, device::cpu, 2.0, { 0 } },
            { 2, device::cpu, 1.0, { 1 } },
        };
        timeline cpu_tl;
        CHECK(schedule(cpu_chain, cfg, cpu_tl, &error));
        CHECK(cpu_tl.makespan == 4.0);
        CHECK(cpu_tl.overlap == 0.0);
        CHECK(cpu_tl.gpu_busy == 0.0 && cpu_tl.gpu_idle == cpu_tl.makespan);
        CHECK(ordering_valid(cpu_tl, cpu_chain, 0.0));

        // ---- a mixed chain overlaps and beats the serial sum ----
        std::vector<op> mixed = {
            { 0, device::gpu, 4.0, {} },
            { 1, device::cpu, 2.0, {} },
            { 2, device::gpu, 1.0, { 1 } },
            { 3, device::cpu, 1.0, { 0 } },
        };
        timeline mixed_tl;
        CHECK(schedule(mixed, cfg, mixed_tl, &error));
        CHECK(mixed_tl.makespan == 5.0);
        CHECK(mixed_tl.serial_sum == 8.0);
        CHECK(mixed_tl.makespan <= mixed_tl.serial_sum);
        CHECK(mixed_tl.overlap == 3.0); // [0,2] plus the [4,5] tail
        CHECK(std::abs(mixed_tl.overlap_fraction - 0.6) < 1e-9);
        CHECK(mixed_tl.gpu_busy == 5.0 && mixed_tl.cpu_busy == 3.0);
        CHECK(mixed_tl.gpu_idle == 0.0 && mixed_tl.cpu_idle == 2.0);
        CHECK(find_op(mixed_tl, 2)->start == 4.0); // waits for the GPU stream
        CHECK(find_op(mixed_tl, 3)->start == 4.0); // waits for op 0's event
        CHECK(ordering_valid(mixed_tl, mixed, 0.0));

        // ---- determinism ----
        timeline mixed_again;
        CHECK(schedule(mixed, cfg, mixed_again, &error));
        bool same = mixed_again.ops.size() == mixed_tl.ops.size();
        for (size_t i = 0; same && i < mixed_tl.ops.size(); ++i) {
            same = mixed_again.ops[i].id == mixed_tl.ops[i].id &&
                    mixed_again.ops[i].start == mixed_tl.ops[i].start &&
                    mixed_again.ops[i].end == mixed_tl.ops[i].end;
        }
        CHECK(same);
        CHECK(mixed_again.makespan == mixed_tl.makespan && mixed_again.overlap == mixed_tl.overlap);

        // ---- event overhead is charged across streams only ----
        std::vector<op> event_ops = {
            { 0, device::gpu, 1.0, {} },
            { 1, device::cpu, 2.0, {} },
            { 2, device::gpu, 1.0, { 1 } }, // cross-stream wait: 2 + 0.5
        };
        config event_cfg;
        event_cfg.event_overhead = 0.5;
        timeline event_tl;
        CHECK(schedule(event_ops, event_cfg, event_tl, &error));
        CHECK(find_op(event_tl, 2)->start == 2.5);
        // A same-stream dependency costs no event overhead.
        std::vector<op> same_stream = {
            { 0, device::gpu, 1.0, {} },
            { 1, device::gpu, 1.0, { 0 } },
        };
        CHECK(schedule(same_stream, event_cfg, event_tl, &error));
        CHECK(find_op(event_tl, 1)->start == 1.0);
        CHECK(ordering_valid(event_tl, same_stream, event_cfg.event_overhead));

        // ---- GPU launch overhead extends the GPU stream ----
        config launch_cfg;
        launch_cfg.gpu_launch_overhead = 1.0;
        timeline launch_tl;
        CHECK(schedule({ { 0, device::gpu, 2.0, {} } }, launch_cfg, launch_tl, &error));
        CHECK(launch_tl.makespan == 3.0);
        CHECK(launch_tl.serial_sum == 3.0);

        // ---- edge cases ----
        timeline empty_tl;
        CHECK(schedule({}, cfg, empty_tl, &error));
        CHECK(empty_tl.ops.empty() && empty_tl.makespan == 0.0);
        CHECK(empty_tl.overlap_fraction == 0.0 && empty_tl.overlap == 0.0);
        timeline one_tl;
        CHECK(schedule({ { 7, device::cpu, 2.5, {} } }, cfg, one_tl, &error));
        CHECK(one_tl.ops.size() == 1 && one_tl.makespan == 2.5);
        CHECK(one_tl.cpu_busy == 2.5 && one_tl.cpu_idle == 0.0);

        // ---- invalid inputs are refused ----
        timeline refused;
        CHECK(!schedule({ { 0, device::cpu, 1.0, { 1 } }, { 1, device::gpu, 1.0, { 0 } } }, cfg, refused, &error));
        CHECK(!error.empty());
        CHECK(!schedule({ { 0, device::cpu, 1.0, { 0 } } }, cfg, refused, &error)); // self cycle
        CHECK(!schedule({ { 0, device::cpu, 1.0, { 9 } } }, cfg, refused, &error)); // unknown dep
        CHECK(!schedule({ { 0, device::cpu, 1.0, {} }, { 0, device::gpu, 1.0, {} } }, cfg, refused, &error));
        CHECK(!schedule({ { 0, device::cpu, -1.0, {} } }, cfg, refused, &error));
        CHECK(!schedule({ { 0, device::cpu, std::numeric_limits<double>::quiet_NaN(), {} } }, cfg, refused, &error));
        CHECK(!schedule({ { -1, device::cpu, 1.0, {} } }, cfg, refused, &error));
        config bad_cfg;
        bad_cfg.event_overhead = -0.5;
        CHECK(!schedule({ { 0, device::cpu, 1.0, {} } }, bad_cfg, refused, &error));
        bad_cfg = {};
        bad_cfg.gpu_launch_overhead = std::numeric_limits<double>::infinity();
        CHECK(!schedule({ { 0, device::cpu, 1.0, {} } }, bad_cfg, refused, &error));
        config small_limit;
        small_limit.max_ops = 2;
        CHECK(!schedule({ { 0, device::cpu, 1, {} }, { 1, device::cpu, 1, {} }, { 2, device::cpu, 1, {} } },
                small_limit, refused, &error));

        // ---- executor: replay a plan on a host stream and a mock event stream ----
        {
            const std::vector<op> exec_ops = {
                { 0, device::gpu, 2.0, {} },
                { 1, device::cpu, 1.0, { 0 } }, // host op waits for the GPU event
                { 2, device::gpu, 1.0, { 1 } }, // GPU after host: no event wait needed
                { 3, device::gpu, 1.0, { 2 } }, // same stream: no event wait
            };
            timeline exec_plan;
            CHECK(schedule(exec_ops, cfg, exec_plan, &error));

            std::vector<std::string> log;
            int next_event = 1;
            exec_stream streams[2];
            streams[0].host = true;
            streams[0].run = [&](const scheduled_op & entry) { log.push_back("host:" + std::to_string(entry.id)); };
            streams[0].host_wait = [&](void * ev) { log.push_back("host-wait:" + std::to_string(int(reinterpret_cast<intptr_t>(ev)))); };
            streams[1].host = false;
            streams[1].run = [&](const scheduled_op & entry) { log.push_back("gpu:" + std::to_string(entry.id)); };
            streams[1].record = [&](int) { return reinterpret_cast<void *>(intptr_t(next_event++)); };
            streams[1].wait = [&](void * ev) { log.push_back("gpu-wait:" + std::to_string(int(reinterpret_cast<intptr_t>(ev)))); };
            streams[1].drain = [&]() { log.push_back("gpu-drain"); };

            exec_stats stats;
            CHECK(execute(exec_plan, streams, stats, &error));
            CHECK(stats.ops == 4);
            CHECK(stats.events == 3);    // one event per non-host op
            CHECK(stats.host_waits == 1); // only op 1 waits, on op 0's event
            CHECK(stats.waits == 0);     // host -> GPU ordering needs no event
            CHECK(stats.drains == 0);
            const auto pos = [&](const std::string & needle) {
                return std::find(log.begin(), log.end(), needle) - log.begin();
            };
            CHECK(pos("host-wait:1") < pos("host:1"));
            CHECK(log.back() == "gpu-drain");
            CHECK(log.size() == 6); // 4 ops, 1 wait, 1 drain
        }

        // ---- executor: two real streams exchange events in both directions ----
        {
            const std::vector<op> exec_ops = {
                { 0, device::cpu, 1.0, {} },
                { 1, device::gpu, 1.0, { 0 } },
            };
            timeline exec_plan;
            CHECK(schedule(exec_ops, cfg, exec_plan, &error));

            std::vector<std::string> log;
            int next_event = 10;
            exec_stream streams[2];
            for (int s = 0; s < 2; ++s) {
                streams[s].host = false;
                streams[s].run = [&, s](const scheduled_op & entry) { log.push_back((s ? "gpu:" : "copy:") + std::to_string(entry.id)); };
                streams[s].record = [&](int) { return reinterpret_cast<void *>(intptr_t(next_event++)); };
                streams[s].wait = [&, s](void * ev) { log.push_back((s ? "gpu-wait:" : "copy-wait:") + std::to_string(int(reinterpret_cast<intptr_t>(ev)))); };
                streams[s].drain = [&, s]() { log.push_back(s ? "gpu-drain" : "copy-drain"); };
            }
            exec_stats stats;
            CHECK(execute(exec_plan, streams, stats, &error));
            CHECK(stats.waits == 1); // the GPU op waits for the copy stream's event
            CHECK(stats.host_waits == 0);
            CHECK(log.size() == 5); // copy:0, gpu-wait:10, gpu:1, copy-drain, gpu-drain
        }

        // ---- executor: a stream without events falls back to draining ----
        {
            const std::vector<op> exec_ops = {
                { 0, device::gpu, 1.0, {} },
                { 1, device::cpu, 1.0, { 0 } },
            };
            timeline exec_plan;
            CHECK(schedule(exec_ops, cfg, exec_plan, &error));
            exec_stream streams[2];
            bool drained = false;
            streams[0].host = true;
            streams[0].run = [&](const scheduled_op &) {};
            streams[0].host_wait = [&](void *) { throw std::runtime_error("host_wait without event"); };
            streams[1].host = false;
            streams[1].run = [&](const scheduled_op &) {};
            streams[1].record = [&](int) { return static_cast<void *>(nullptr); };
            streams[1].drain = [&]() { drained = true; };
            exec_stats stats;
            CHECK(execute(exec_plan, streams, stats, &error));
            CHECK(stats.drains == 1 && drained && stats.host_waits == 0);
        }

        // ---- executor: malformed plans and missing bodies are refused ----
        {
            exec_stream streams[2];
            streams[0].run = [](const scheduled_op &) {};
            streams[1].run = [](const scheduled_op &) {};
            exec_stats stats;
            timeline bad;
            bad.ops = { { 0, device::gpu, 1, 0.0, 1.0, { 1 } } }; // dep after consumer
            CHECK(!execute(bad, streams, stats, &error));
            bad.ops = { { 0, device::cpu, 0, 0.0, 1.0, {} }, { 0, device::gpu, 1, 0.0, 1.0, {} } };
            CHECK(!execute(bad, streams, stats, &error)); // duplicate id
            exec_stream missing[2];
            missing[0].run = [](const scheduled_op &) {};
            CHECK(!execute(timeline{}, missing, stats, &error)); // stream 1 has no body
            exec_stream invalid[2];
            invalid[0].run = [](const scheduled_op &) {};
            invalid[1].run = [](const scheduled_op &) {};
            timeline bad_stream;
            bad_stream.ops = { { 0, device::cpu, 2, 0.0, 1.0, {} } };
            CHECK(!execute(bad_stream, invalid, stats, &error)); // stream out of range
        }

        // ---- executor on real HIP streams/events when a GPU is present ----
        run_hip_wiring();

        std::printf("PASS pipeline checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL pipeline checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
