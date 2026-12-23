// 1232 two-stream CPU/GPU pipelining - overlap measurement on real HIP
// streams/events against a Q8 9B GGUF.
//
// The pure scheduler is the plan: for every selected weight matrix the op list
// is copy-in (host/copy stream), matmul (compute stream), copy-out (copy
// stream). A serial plan chains every op to the previous one, a pipelined plan
// keeps only the per-matrix edges, so the copy of matrix i+1 overlaps the
// compute of matrix i. Both plans are scheduled first (predicted makespan and
// overlap), then replayed through server_pipeline::execute on two real HIP
// streams with real ggml events, and the wall time is recorded.
//
// Skips (exit 0) without a GPU backend or a model path - the ctest entry runs
// on CPU-only hosts too.
#include "server-pipeline.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace server_pipeline;

static double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct matrix_source {
    int64_t tensor_id = -1;
    std::string name;
    size_t offset = 0; // absolute file offset of the tensor data
    size_t nbytes = 0;
};

struct plan_view {
    timeline tl;
    std::vector<int> kind;   // 0 copy-in, 1 compute, 2 copy-out
    std::vector<int> matrix; // source matrix per op id
};

// One replay of a plan on the two stream endpoints.
static bool run_plan(const plan_view & plan, exec_stream streams[2], exec_stats & stats) {
    std::string error;
    if (!execute(plan.tl, streams, stats, &error)) {
        std::fprintf(stderr, "FAIL pipeline-overlap: %s\n", error.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path;
    int n_matrices = 8;
    int n_tokens = 256;
    int rounds = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--matrices" && i + 1 < argc) n_matrices = std::atoi(argv[++i]);
        else if (arg == "--tokens" && i + 1 < argc) n_tokens = std::atoi(argv[++i]);
        else if (arg == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
    }
    if (model_path.empty()) {
        const char * from_env = std::getenv("RDNA2_PIPELINE_MODEL");
        if (from_env) model_path = from_env;
    }
    if (model_path.empty()) {
        std::printf("SKIP pipeline-overlap: no model path (use --model PATH or RDNA2_PIPELINE_MODEL)\n");
        return 0;
    }
    {
        std::ifstream probe(model_path, std::ios::binary);
        if (!probe) {
            std::printf("SKIP pipeline-overlap: model file %s does not exist\n", model_path.c_str());
            return 0;
        }
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        std::printf("SKIP pipeline-overlap: no GPU backend registered\n");
        return 0;
    }
    std::printf("device: %s\n", ggml_backend_dev_description(dev));

    // ---- model metadata: pick same-shape Q8_0 weight matrices ----
    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, &meta_ctx };
    gguf_context * gf = gguf_init_from_file(model_path.c_str(), gp);
    if (gf == nullptr || meta_ctx == nullptr) {
        std::printf("SKIP pipeline-overlap: cannot read GGUF metadata from %s\n", model_path.c_str());
        return 0;
    }
    const size_t data_offset = gguf_get_data_offset(gf);
    // Pick the shape group with the most same-shape Q8_0 matrices that is
    // large enough, so the harness has one input shape for every op.
    std::vector<std::pair<std::pair<int64_t, int64_t>, int>> shape_counts;
    for (int64_t t = 0; t < gguf_get_n_tensors(gf); ++t) {
        const ggml_tensor * info = ggml_get_tensor(meta_ctx, gguf_get_tensor_name(gf, t));
        if (info == nullptr || info->type != GGML_TYPE_Q8_0 || ggml_n_dims(info) != 2) continue;
        if (info->ne[0] < 2048 || info->ne[1] < 2048) continue;
        const auto key = std::make_pair(info->ne[0], info->ne[1]);
        auto it = std::find_if(shape_counts.begin(), shape_counts.end(), [&](const auto & entry) { return entry.first == key; });
        if (it == shape_counts.end()) shape_counts.push_back({ key, 1 });
        else ++it->second;
    }
    int64_t ne0 = -1, ne1 = -1;
    int best_count = 0;
    int64_t best_area = 0;
    for (const auto & entry : shape_counts) {
        if (entry.second < n_matrices) continue;
        const int64_t area = entry.first.first * entry.first.second;
        if (entry.second > best_count || (entry.second == best_count && area > best_area)) {
            best_count = entry.second;
            best_area = area;
            ne0 = entry.first.first;
            ne1 = entry.first.second;
        }
    }
    std::vector<matrix_source> selected;
    for (int64_t t = 0; t < gguf_get_n_tensors(gf) && (int) selected.size() < n_matrices && ne0 >= 0; ++t) {
        const ggml_tensor * info = ggml_get_tensor(meta_ctx, gguf_get_tensor_name(gf, t));
        if (info == nullptr || info->type != GGML_TYPE_Q8_0 || ggml_n_dims(info) != 2) continue;
        if (info->ne[0] != ne0 || info->ne[1] != ne1) continue;
        matrix_source src;
        src.tensor_id = t;
        src.name = gguf_get_tensor_name(gf, t);
        src.offset = data_offset + gguf_get_tensor_offset(gf, t);
        src.nbytes = gguf_get_tensor_size(gf, t);
        selected.push_back(std::move(src));
    }
    gguf_free(gf);
    ggml_free(meta_ctx);
    if ((int) selected.size() < n_matrices || n_matrices < 2) {
        std::printf("SKIP pipeline-overlap: only %zu same-shape Q8_0 matrices found (need %d)\n", selected.size(), n_matrices);
        return 0;
    }
    const int K = n_matrices;
    std::printf("model: %s\nmatrices: %d of [%lld, %lld] Q8_0, tokens: %d, rounds: %d\n",
            model_path.c_str(), K, (long long) ne0, (long long) ne1, n_tokens, rounds);

    // ---- two HIP streams: copy stream and compute stream ----
    ggml_backend_t copy_backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t compute_backend = ggml_backend_dev_init(dev, nullptr);
    if (!copy_backend || !compute_backend) {
        std::printf("SKIP pipeline-overlap: GPU backend did not initialize\n");
        if (copy_backend) ggml_backend_free(copy_backend);
        if (compute_backend) ggml_backend_free(compute_backend);
        return 0;
    }

    // ---- device tensors: K weights, one input, K outputs ----
    ggml_init_params ip = {
        ggml_tensor_overhead() * size_t(2 * K + 2) + ggml_graph_overhead() * size_t(K + 1), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    std::vector<ggml_tensor *> weights(K), outputs(K);
    ggml_tensor * input = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, n_tokens);
    for (int i = 0; i < K; ++i) {
        weights[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_Q8_0, ne0, ne1);
        outputs[i] = ggml_mul_mat(gctx, weights[i], input);
    }
    std::vector<ggml_cgraph *> graphs(K);
    for (int i = 0; i < K; ++i) {
        graphs[i] = ggml_new_graph(gctx);
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors(gctx, compute_backend);
    if (gbuf == nullptr) {
        std::printf("SKIP pipeline-overlap: cannot allocate %.1f MiB on the GPU\n",
                double(ggml_tensor_overhead() * (2 * K + 2) + size_t(K) * ne0 * ne1 * 1.1) / (1024.0 * 1024.0));
        ggml_free(gctx);
        ggml_backend_free(copy_backend);
        ggml_backend_free(compute_backend);
        return 0;
    }
    std::vector<float> input_data(size_t(ne0) * n_tokens);
    for (size_t i = 0; i < input_data.size(); ++i) input_data[i] = float(int(i % 17) - 8) / 32.0f;
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_synchronize(compute_backend);

    // ---- pinned host staging buffers (one per matrix: a shared one would be
    // overwritten while the previous async copy is still reading it) ----
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    const size_t in_bytes = selected[0].nbytes;
    const size_t out_bytes = size_t(ne1) * n_tokens * sizeof(float);
    std::vector<ggml_backend_buffer_t> pin_in(K, nullptr);
    std::vector<std::vector<uint8_t>> fallback_in(K, std::vector<uint8_t>(in_bytes));
    std::vector<void *> in_stage(K, nullptr);
    for (int i = 0; i < K; ++i) {
        if (host_buft) pin_in[i] = ggml_backend_buft_alloc_buffer(host_buft, in_bytes);
        in_stage[i] = pin_in[i] ? ggml_backend_buffer_get_base(pin_in[i]) : fallback_in[i].data();
    }
    ggml_backend_buffer_t pin_out = host_buft ? ggml_backend_buft_alloc_buffer(host_buft, out_bytes * K) : nullptr;
    std::vector<uint8_t> fallback_out(out_bytes * K);
    void * out_stage = pin_out ? ggml_backend_buffer_get_base(pin_out) : fallback_out.data();

    // Preload the selected weight blobs once so copy-in measures staging plus
    // the H2D transfer, not SSD noise.
    std::vector<std::vector<uint8_t>> host_weights(K);
    {
        std::ifstream model(model_path, std::ios::binary);
        if (!model) {
            std::printf("SKIP pipeline-overlap: model file cannot be opened\n");
            return 0;
        }
        for (int i = 0; i < K; ++i) {
            host_weights[i].resize(in_bytes);
            model.seekg(std::streamoff(selected[i].offset));
            model.read(reinterpret_cast<char *>(host_weights[i].data()), std::streamsize(in_bytes));
            if (!model) {
                std::printf("SKIP pipeline-overlap: short read for %s\n", selected[i].name.c_str());
                return 0;
            }
        }
    }

    // ---- op bodies ----
    std::vector<double> calibration;
    const char * kind_name[3] = { "copy-in", "compute", "copy-out" };

    auto op_body = [&](int kind, int matrix) {
        if (kind == 0) {
            std::memcpy(in_stage[matrix], host_weights[matrix].data(), in_bytes);
            ggml_backend_tensor_set_async(copy_backend, weights[matrix], in_stage[matrix], 0, in_bytes);
        } else if (kind == 1) {
            // async: graph_compute() would synchronize the stream after enqueue
            ggml_backend_graph_compute_async(compute_backend, graphs[matrix]);
        } else {
            ggml_backend_tensor_get_async(copy_backend, outputs[matrix],
                    static_cast<uint8_t *>(out_stage) + size_t(matrix) * out_bytes, 0, out_bytes);
        }
    };

    // ---- calibration: one op alone on its stream, body and drain timed apart ----
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<double> bodies, drains;
        for (int r = 0; r < 5; ++r) {
            const double t0 = now_seconds();
            op_body(kind, 0);
            const double t1 = now_seconds();
            ggml_backend_synchronize(copy_backend);
            ggml_backend_synchronize(compute_backend);
            const double t2 = now_seconds();
            bodies.push_back(t1 - t0);
            drains.push_back(t2 - t1);
        }
        const double body = median(bodies);
        const double drain = median(drains);
        calibration.push_back(body + drain);
        std::printf("calibrated %-8s = %8.3f ms (body %8.3f + drain %8.3f)\n",
                kind_name[kind], (body + drain) * 1000.0, body * 1000.0, drain * 1000.0);
    }
    const double c_in = calibration[0], c_comp = calibration[1], c_out = calibration[2];

    // ---- concurrency probe: can the two HIP streams run at the same time? ----
    // Two independent async matmuls on the two streams, then a D2H copy next to
    // a matmul. Concurrent execution gives ~one op time; serialized execution
    // gives ~the sum.
    {
        const double t0 = now_seconds();
        ggml_backend_graph_compute_async(compute_backend, graphs[0]);
        ggml_backend_graph_compute_async(copy_backend, graphs[1]);
        ggml_backend_synchronize(copy_backend);
        ggml_backend_synchronize(compute_backend);
        const double two_kernels = now_seconds() - t0;
        std::printf("probe: two matmuls on two streams = %8.3f ms (one alone %.3f, serial sum %.3f)\n",
                two_kernels * 1000.0, c_comp * 1000.0, 2.0 * c_comp * 1000.0);
    }
    {
        const double t0 = now_seconds();
        ggml_backend_graph_compute_async(compute_backend, graphs[0]);
        ggml_backend_tensor_get_async(copy_backend, outputs[0], out_stage, 0, out_bytes);
        ggml_backend_synchronize(copy_backend);
        ggml_backend_synchronize(compute_backend);
        const double both = now_seconds() - t0;
        std::printf("probe: matmul + D2H copy on two streams = %8.3f ms (compute alone %.3f, copy alone %.3f, serial sum %.3f)\n",
                both * 1000.0, c_comp * 1000.0, c_out * 1000.0, (c_comp + c_out) * 1000.0);
    }

    // ---- the two plans (the scheduler is the plan) ----
    plan_view serial;
    {
        std::vector<op> ops;
        for (int i = 0; i < K; ++i) {
            for (int kind = 0; kind < 3; ++kind) {
                op o;
                o.id = int(ops.size());
                o.dev = kind == 1 ? device::gpu : device::cpu;
                o.duration = kind == 0 ? c_in : kind == 1 ? c_comp : c_out;
                if (o.id > 0) o.deps.push_back(o.id - 1); // a total chain: no overlap
                ops.push_back(o);
                serial.kind.push_back(kind);
                serial.matrix.push_back(i);
            }
        }
        std::string error;
        if (!schedule(ops, config{}, serial.tl, &error)) {
            std::fprintf(stderr, "FAIL pipeline-overlap: serial schedule: %s\n", error.c_str());
            return 1;
        }
    }

    plan_view pipelined;
    {
        std::vector<op> ops;
        std::vector<int> in_id(K), comp_id(K);
        auto add = [&](int kind, int i, std::vector<int> deps) {
            op o;
            o.id = int(ops.size());
            o.dev = kind == 1 ? device::gpu : device::cpu;
            o.duration = kind == 0 ? c_in : kind == 1 ? c_comp : c_out;
            o.deps = std::move(deps);
            ops.push_back(o);
            pipelined.kind.push_back(kind);
            pipelined.matrix.push_back(i);
            return o.id;
        };
        in_id[0] = add(0, 0, {});
        for (int i = 0; i < K; ++i) {
            comp_id[i] = add(1, i, { in_id[i] });
            if (i + 1 < K) in_id[i + 1] = add(0, i + 1, {});
        }
        // Copy-outs last: the copy stream is ordered, so queueing them earlier
        // would put a wait-for-compute in front of the next copy-in.
        for (int i = 0; i < K; ++i) add(2, i, { comp_id[i] });
        std::string error;
        if (!schedule(ops, config{}, pipelined.tl, &error)) {
            std::fprintf(stderr, "FAIL pipeline-overlap: pipelined schedule: %s\n", error.c_str());
            return 1;
        }
    }

    std::printf("predicted serial:    makespan=%8.3f ms overlap=%8.3f ms\n", serial.tl.makespan * 1000.0, serial.tl.overlap * 1000.0);
    std::printf("predicted pipelined: makespan=%8.3f ms overlap=%8.3f ms (%.1f%%)\n",
            pipelined.tl.makespan * 1000.0, pipelined.tl.overlap * 1000.0, pipelined.tl.overlap_fraction * 100.0);

    // ---- replay both plans on the two HIP streams ----
    auto measure = [&](const plan_view & plan, std::vector<uint8_t> * captured) {
        std::vector<ggml_backend_event_t> plan_events;
        exec_stream s[2];
        s[0].host = false;
        s[0].run = [&](const scheduled_op & entry) { op_body(plan.kind[entry.id], plan.matrix[entry.id]); };
        s[0].record = [&](int) {
            ggml_backend_event_t ev = ggml_backend_event_new(dev);
            ggml_backend_event_record(ev, copy_backend);
            plan_events.push_back(ev);
            return static_cast<void *>(ev);
        };
        s[0].wait = [&](void * ev) { ggml_backend_event_wait(copy_backend, static_cast<ggml_backend_event_t>(ev)); };
        s[0].drain = [&]() { ggml_backend_synchronize(copy_backend); };
        s[1] = s[0];
        s[1].record = [&](int) {
            ggml_backend_event_t ev = ggml_backend_event_new(dev);
            ggml_backend_event_record(ev, compute_backend);
            plan_events.push_back(ev);
            return static_cast<void *>(ev);
        };
        s[1].wait = [&](void * ev) { ggml_backend_event_wait(compute_backend, static_cast<ggml_backend_event_t>(ev)); };
        s[1].drain = [&]() { ggml_backend_synchronize(compute_backend); };

        // warmup, then timed rounds
        exec_stats stats;
        bool ok = run_plan(plan, s, stats);
        double best = 1e30;
        exec_stats best_stats;
        for (int r = 0; ok && r < rounds; ++r) {
            ok = run_plan(plan, s, stats);
            if (stats.wall < best) {
                best = stats.wall;
                best_stats = stats;
            }
        }
        if (ok) {
            std::printf("  replay: wall=%8.3f ms busy[copy]=%8.3f busy[compute]=%8.3f events=%zu waits=%zu host_waits=%zu\n",
                    best_stats.wall * 1000.0, best_stats.stream_busy[0] * 1000.0, best_stats.stream_busy[1] * 1000.0,
                    best_stats.events, best_stats.waits, best_stats.host_waits);
        }
        if (ok && captured) {
            captured->resize(size_t(out_bytes) * K);
            std::memcpy(captured->data(), out_stage, captured->size());
        }
        for (ggml_backend_event_t ev : plan_events) ggml_backend_event_free(ev);
        return ok ? best : -1.0;
    };

    std::vector<uint8_t> serial_out, pipelined_out;
    const double wall_serial = measure(serial, &serial_out);
    const double wall_pipelined = measure(pipelined, &pipelined_out);
    if (wall_serial < 0.0 || wall_pipelined < 0.0) return 1;

    const bool same = serial_out.size() == pipelined_out.size() && serial_out == pipelined_out;
    const double measured_overlap = wall_serial - wall_pipelined;
    std::printf("measured serial:    wall=%8.3f ms\n", wall_serial * 1000.0);
    std::printf("measured pipelined: wall=%8.3f ms\n", wall_pipelined * 1000.0);
    std::printf("measured overlap (serial - pipelined) = %8.3f ms (%.1f%% of pipelined)\n",
            measured_overlap * 1000.0, wall_pipelined > 0.0 ? measured_overlap / wall_pipelined * 100.0 : 0.0);
    std::printf("outputs identical serial vs pipelined: %s\n", same ? "yes" : "NO");

    // ---- cleanup ----
    for (ggml_backend_buffer_t buf : pin_in) if (buf) ggml_backend_buffer_free(buf);
    if (pin_out) ggml_backend_buffer_free(pin_out);
    ggml_backend_buffer_free(gbuf);
    ggml_free(gctx);
    ggml_backend_free(copy_backend);
    ggml_backend_free(compute_backend);
    return same ? 0 : 1;
}
