// 1220 Per-shape kernel autotuner: sample-gated, hysteretic variant choice,
// the backend dispatch hook, and a per-shape GPU measurement of the real
// mmvq/mmq kernels. No model is loaded.
#include "server-shape-autotune.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace server_shape_autotune;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static void record_n(table & t, const std::string & shape, int variant, double us, int n) {
    for (int i = 0; i < n; ++i) t.record(shape, variant, us);
}

// One Q8_0 mul_mat graph on the GPU backend; the first graph of a shape feeds
// the registered autotune table, the second one is dispatched by it.
static void run_gpu_mul_mat(ggml_backend_t backend, int64_t rows, int64_t cols, int64_t ncols) {
    ggml_init_params init_params{ 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(init_params);
    CHECK(ctx != nullptr);

    ggml_tensor * wt = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ncols);
    ggml_tensor * rt = ggml_mul_mat(ctx, wt, xt);
    CHECK(rt != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, rt);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buffer != nullptr);

    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> w(rows * cols), x(cols * ncols);
    for (auto & value : w) value = normal(rng);
    for (auto & value : x) value = normal(rng);

    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, cols) * rows);
    CHECK(ggml_quantize_chunk(GGML_TYPE_Q8_0, w.data(), wq.data(), 0, rows, cols, nullptr) == wq.size());
    ggml_backend_tensor_set(wt, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));

    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    std::vector<float> out(rows * ncols);
    ggml_backend_tensor_get(rt, out.data(), 0, out.size() * sizeof(float));
    for (float value : out) CHECK(std::isfinite(value));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    try {
        table t;
        CHECK(t.best("unknown") == -1);
        CHECK(t.entries() == 0);

        // Not enough samples: no decision yet.
        record_n(t, "attn-8x128", 0, 10.0, 2);
        record_n(t, "attn-8x128", 1, 5.0, 2);
        CHECK(t.best("attn-8x128") == -1);
        record_n(t, "attn-8x128", 0, 10.0, 1);
        record_n(t, "attn-8x128", 1, 5.0, 1);
        CHECK(t.best("attn-8x128") == 1); // clearly faster
        CHECK(t.mean_us("attn-8x128", 1) == 5.0);
        CHECK(t.samples("attn-8x128", 1) == 3);

        // Hysteresis: a 4% improvement is inside the 5% margin, keep variant 1.
        record_n(t, "attn-8x128", 2, 4.8, 3);
        CHECK(t.best("attn-8x128") == 1);
        // A 20% improvement does switch.
        record_n(t, "attn-8x128", 2, 4.0, 3);
        CHECK(t.best("attn-8x128") == 2);

        // A new contender without enough samples freezes the decision.
        t.record("attn-8x128", 3, 1.0);
        CHECK(t.best("attn-8x128") == -1);

        // Bounds: entries stay under the (shape, variant) cap.
        config small;
        small.max_entries = 2;
        small.min_samples = 1;
        table bounded(small);
        bounded.record("a", 0, 1.0);
        bounded.record("b", 0, 1.0);
        bounded.record("c", 0, 1.0); // evicts "a"
        CHECK(bounded.best("a") == -1);
        CHECK(bounded.best("b") == 0);
        CHECK(bounded.best("c") == 0);

        // Invalid measurements are refused.
        bool threw = false;
        try { t.record("s", 0, 0.0); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { t.record("", 0, 1.0); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // ---- internal locking: concurrent record/select stays consistent ----
        {
            config lock_cfg;
            lock_cfg.max_entries  = 8;
            lock_cfg.max_variants = 4;
            table locked(lock_cfg);
            constexpr int n_threads = 8;
            constexpr int per_thread = 500;
            std::atomic<int> decisions{0};
            std::vector<std::thread> workers;
            for (int th = 0; th < n_threads; ++th) {
                workers.emplace_back([&locked, th, &decisions]() {
                    for (int i = 0; i < per_thread; ++i) {
                        locked.record("shared", 0, 10.0);
                        locked.record("shared", 1, 5.0);
                        locked.record("private-" + std::to_string(th % 4), i % 2, 1.0 + (i % 3));
                        (void) locked.best("shared");
                        (void) locked.best("private-" + std::to_string(i % 4));
                        (void) locked.entries();
                        (void) locked.mean_us("shared", 1);
                        (void) locked.samples("shared", 0);
                        ++decisions;
                    }
                });
            }
            for (auto & worker : workers) worker.join();
            CHECK(locked.samples("shared", 0) == size_t(n_threads * per_thread));
            CHECK(locked.samples("shared", 1) == size_t(n_threads * per_thread));
            CHECK(locked.mean_us("shared", 0) == 10.0);
            CHECK(locked.mean_us("shared", 1) == 5.0);
            CHECK(locked.best("shared") == 1); // 50% faster, past the margin
            CHECK(locked.entries() == 2 + 4 * 2);
            std::printf("[ok] concurrent record/select stayed consistent (%d decisions)\n", decisions.load());
        }

        // ---- [TAG_SHAPE_AUTOTUNE] the backend dispatch consults the registered table ----
        struct mock {
            int select_calls = 0;
            int last_variants = 0;
            int last_default = -1;
            std::string last_shape;
            int answer = -1;
            int record_calls = 0;
            std::string record_shape;
            int record_variant = -1;
            double record_us = 0.0;
        } m;
        ggml_shape_autotune_hook hook{};
        hook.select = [](const char * shape, int n_variants, int default_variant, void * user) -> int {
            auto * mm = static_cast<mock *>(user);
            mm->select_calls += 1;
            mm->last_shape = shape;
            mm->last_variants = n_variants;
            mm->last_default = default_variant;
            return mm->answer;
        };
        hook.record = [](const char * shape, int variant, double us, void * user) {
            auto * mm = static_cast<mock *>(user);
            mm->record_calls += 1;
            mm->record_shape = shape;
            mm->record_variant = variant;
            mm->record_us = us;
        };
        hook.user = &m;
        ggml_shape_autotune_set_hook(&hook);

        // No decision from the table: the backend keeps its default variant.
        CHECK(ggml_shape_autotune_select("shape-a", 3, 1) == 1);
        CHECK(m.select_calls == 1 && m.last_shape == "shape-a" && m.last_variants == 3 && m.last_default == 1);
        // A decided table overrides the default.
        m.answer = 2;
        CHECK(ggml_shape_autotune_select("shape-a", 3, 1) == 2);
        // An out-of-range answer is clamped back to the default.
        m.answer = 7;
        CHECK(ggml_shape_autotune_select("shape-a", 3, 0) == 0);
        // Timings are forwarded to the table.
        ggml_shape_autotune_record("shape-a", 2, 42.5);
        CHECK(m.record_calls == 1 && m.record_shape == "shape-a" && m.record_variant == 2 && m.record_us == 42.5);
        // Without a hook everything is the unchanged default path.
        ggml_shape_autotune_set_hook(nullptr);
        CHECK(ggml_shape_autotune_get_hook().select == nullptr);
        CHECK(ggml_shape_autotune_select("shape-a", 3, 2) == 2);
        ggml_shape_autotune_record("shape-a", 0, 1.0); // no hook: no-op
        CHECK(m.record_calls == 1);

        // ---- per-shape GPU measurement of the real mmvq/mmq kernels ----
        bool gpu_checked = false;
        int real_shapes = 0;
        ggml_backend_load_all();
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu != nullptr) {
            ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
            CHECK(backend != nullptr);

            table measured;
            ggml_shape_autotune_hook live{};
            live.select = [](const char * shape, int n_variants, int default_variant, void * user) -> int {
                (void) n_variants;
                (void) default_variant;
                return static_cast<table *>(user)->best(shape);
            };
            live.record = [](const char * shape, int variant, double us, void * user) {
                static_cast<table *>(user)->record(shape, variant, us);
            };
            live.user = &measured;
            ggml_shape_autotune_set_hook(&live);

            for (int64_t ncols : { 1, 2, 4 }) {
                run_gpu_mul_mat(backend, 4096, 4096, ncols); // measures both families, decides
                run_gpu_mul_mat(backend, 4096, 4096, ncols); // dispatched by the table

                char shape[160];
                std::snprintf(shape, sizeof(shape), "mm:%s:K4096:M4096:n%lld",
                        ggml_type_name(GGML_TYPE_Q8_0), (long long) ncols);
                CHECK(measured.samples(shape, 0) >= 3);
                CHECK(measured.samples(shape, 1) >= 3);
                const int chosen = measured.best(shape);
                CHECK(chosen >= 0);
                const double chosen_us = measured.mean_us(shape, chosen);
                const double default_us = measured.mean_us(shape, 0); // mmvq is the static default
                std::printf("shape %s: mmvq %.1f us, mmq %.1f us -> chosen %d\n",
                        shape, measured.mean_us(shape, 0), measured.mean_us(shape, 1), chosen);
                // The chosen variant must not lose to the static default.
                if (chosen_us > default_us) {
                    std::printf("  LOSES: chosen %.1f us > default %.1f us\n", chosen_us, default_us);
                    CHECK(false);
                }
                real_shapes += 1;
            }

            ggml_shape_autotune_set_hook(nullptr);
            ggml_backend_free(backend);
            gpu_checked = true;
        }

        std::printf("PASS shape_autotune checks=%u entries=%zu gpu_shapes=%d gpu=%s\n",
                checks, t.entries(), real_shapes, gpu_checked ? "hip" : "none");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL shape_autotune checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
