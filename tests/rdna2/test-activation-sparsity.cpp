// 1231 Activation sparsity: threshold-skip reference matvec and the real ggml
// mul_mat kernel (CPU always, ROCm/HIP when a GPU backend is present).
#include "server-sparsity.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_sparsity;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double norm(const std::vector<float> & v) {
    double sum = 0.0;
    for (float x : v) sum += double(x) * x;
    return std::sqrt(sum);
}

static double relative_error(const std::vector<float> & reference, const std::vector<float> & candidate) {
    double err = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double d = double(reference[i]) - candidate[i];
        err += d * d;
    }
    const double den = norm(reference);
    return den > 0.0 ? std::sqrt(err) / den : std::sqrt(err);
}

static std::vector<uint8_t> quantize_weights(ggml_type type, const std::vector<float> & w, int64_t rows, int64_t cols) {
    std::vector<uint8_t> out(ggml_row_size(type, cols) * rows);
    if (type == GGML_TYPE_F32) {
        std::memcpy(out.data(), w.data(), w.size() * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t *) out.data(), (int) (rows * cols));
    } else {
        const size_t written = ggml_quantize_chunk(type, w.data(), out.data(), 0, rows, cols, nullptr);
        CHECK(written == out.size());
    }
    return out;
}

// One mul_mat graph on `backend`, optionally carrying the sparsity threshold.
static void run_ggml_mul_mat(
        ggml_backend_t backend, ggml_type wtype, bool sparse, float threshold,
        const std::vector<float> & w, const std::vector<float> & x,
        int64_t rows, int64_t cols, int64_t ncols,
        std::vector<float> & out, ggml_sparsity_stats & stats) {
    ggml_init_params init_params{ 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(init_params);
    CHECK(ctx != nullptr);

    ggml_tensor * wt = ggml_new_tensor_2d(ctx, wtype, cols, rows);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, ncols);
    ggml_tensor * rt = ggml_mul_mat(ctx, wt, xt);
    CHECK(rt != nullptr);

    if (sparse) {
        ggml_mul_mat_set_sparsity(rt, threshold);
        CHECK(ggml_mul_mat_get_sparsity(rt) == threshold);
    } else {
        CHECK(ggml_mul_mat_get_sparsity(rt) == 0.0f);
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, rt);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buffer != nullptr);

    const std::vector<uint8_t> wq = quantize_weights(wtype, w, rows, cols);
    ggml_backend_tensor_set(wt, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));

    ggml_sparsity_reset_stats();
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_sparsity_get_stats(&stats);

    out.resize(rows * ncols);
    ggml_backend_tensor_get(rt, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
#if defined(_WIN32)
    _putenv_s("GGML_SPARSITY_STATS", "1");
#else
    setenv("GGML_SPARSITY_STATS", "1", 1);
#endif
    try {
        // ---- the reference threshold-skip matvec (first slice) ----
        const size_t rows = 64, cols = 256;
        std::mt19937 rng(5);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::uniform_real_distribution<float> small(-0.01f, 0.01f);
        std::vector<float> w(rows * cols), x(cols);
        for (auto & value : w) value = normal(rng);
        // Most activations are tiny, a few carry the signal.
        for (size_t c = 0; c < cols; ++c) x[c] = (c % 16 == 0) ? normal(rng) : small(rng);

        std::vector<float> dense(rows), sparse(rows);

        // Disabled: exactly the ordinary dense matvec, nothing skipped.
        stats st;
        matvec(w.data(), x.data(), dense.data(), rows, cols, config{}, &st);
        CHECK(st.skipped == 0 && st.total == cols);

        // Threshold 0 with the filter enabled skips nothing (|x| < 0 is false).
        config zero{ true, 0.0f };
        matvec(w.data(), x.data(), sparse.data(), rows, cols, zero, &st);
        CHECK(st.skipped == 0);
        CHECK(sparse == dense);

        // A small threshold skips the tiny activations with a bounded error.
        config thin{ true, 0.008f };
        matvec(w.data(), x.data(), sparse.data(), rows, cols, thin, &st);
        CHECK(st.skipped > cols / 2);
        const double reference_relative = relative_error(dense, sparse);
        std::printf("reference matvec: skipped %zu/%zu (%.0f%%), relative error %.6f\n",
                st.skipped, st.total, 100.0 * double(st.skipped) / double(st.total), reference_relative);
        // Measured 0.016 at this skip rate; 2% is the asserted accuracy bound.
        CHECK(reference_relative < 0.02);

        // A huge threshold skips everything: the output is exactly zero and the
        // error is the dense norm (the honest worst case, not hidden).
        config all{ true, 1e9f };
        matvec(w.data(), x.data(), sparse.data(), rows, cols, all, &st);
        CHECK(st.skipped == cols);
        CHECK(norm(sparse) == 0.0);

        // Invalid threshold is refused.
        bool threw = false;
        try { matvec(w.data(), x.data(), dense.data(), rows, cols, config{ true, -1.0f }); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // ---- the real ggml mul_mat kernel on the CPU backend ----
        ggml_backend_t cpu = ggml_backend_cpu_init();
        CHECK(cpu != nullptr);
        {
            const int64_t krows = 64, kcols = 256, kncols = 4;
            std::mt19937 krng(11);
            std::uniform_real_distribution<float> tiny(-0.002f, 0.002f);
            std::vector<float> kw(krows * kcols), kx(kcols * kncols);
            for (auto & value : kw) value = normal(krng);
            // Signal every fourth 32-wide block, tiny values elsewhere: three
            // quarters of the activation blocks are below the threshold.
            for (int64_t c = 0; c < kcols; ++c) {
                for (int64_t col = 0; col < kncols; ++col) {
                    kx[col * kcols + c] = ((c / 32) % 4 == 0) ? normal(krng) : tiny(krng);
                }
            }

            std::vector<float> kdense, ksparse, kall, kzero_th, kf16_dense, kf16_sparse;
            ggml_sparsity_stats st_dense{}, st_sparse{}, st_all{}, st_zero{}, st_f16_dense{}, st_f16_sparse{};

            run_ggml_mul_mat(cpu, GGML_TYPE_Q8_0, false, 0.0f, kw, kx, krows, kcols, kncols, kdense, st_dense);
            CHECK(st_dense.ops_sparse == 0 && st_dense.ops_dense_fallback == 0);

            run_ggml_mul_mat(cpu, GGML_TYPE_Q8_0, true, 0.008f, kw, kx, krows, kcols, kncols, ksparse, st_sparse);
            CHECK(st_sparse.ops_sparse == 1);
            CHECK(st_sparse.blocks_total == kncols * (kcols / 32) * krows);
            CHECK(st_sparse.blocks_skipped > st_sparse.blocks_total / 2);
            const double kernel_relative = relative_error(kdense, ksparse);
            std::printf("ggml cpu kernel: skipped %lld/%lld blocks (%.0f%%), relative error %.6f\n",
                    (long long) st_sparse.blocks_skipped, (long long) st_sparse.blocks_total,
                    100.0 * double(st_sparse.blocks_skipped) / double(st_sparse.blocks_total), kernel_relative);
            // Measured < 0.001 at this skip rate; 2% is the asserted bound.
            CHECK(kernel_relative < 0.02);

            // An explicit zero threshold keeps the dense path selected.
            run_ggml_mul_mat(cpu, GGML_TYPE_Q8_0, true, 0.0f, kw, kx, krows, kcols, kncols, kzero_th, st_zero);
            CHECK(st_zero.ops_sparse == 0);

            // A threshold above every activation skips all blocks: exactly zero.
            run_ggml_mul_mat(cpu, GGML_TYPE_Q8_0, true, 1e9f, kw, kx, krows, kcols, kncols, kall, st_all);
            CHECK(st_all.blocks_skipped == st_all.blocks_total);
            CHECK(norm(kall) == 0.0);

            // An unsupported weight type falls back to the dense kernel unchanged.
            run_ggml_mul_mat(cpu, GGML_TYPE_F16, false, 0.0f, kw, kx, krows, kcols, kncols, kf16_dense, st_f16_dense);
            run_ggml_mul_mat(cpu, GGML_TYPE_F16, true, 0.008f, kw, kx, krows, kcols, kncols, kf16_sparse, st_f16_sparse);
            CHECK(st_f16_sparse.ops_sparse == 0);
            CHECK(st_f16_sparse.ops_dense_fallback == 1);
            CHECK(kf16_sparse == kf16_dense);

            // The attribute is only meaningful on a mul_mat.
            ggml_init_params probe_params{ 1024 * 1024, nullptr, true };
            ggml_context * probe = ggml_init(probe_params);
            ggml_tensor * plain = ggml_new_tensor_1d(probe, GGML_TYPE_F32, 8);
            CHECK(ggml_mul_mat_get_sparsity(plain) == 0.0f);
            ggml_free(probe);
        }

        // ---- the same kernel on the ROCm/HIP backend when one is present ----
        bool gpu_checked = false;
        {
            ggml_backend_load_all();
            ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (gpu != nullptr) {
                ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
                CHECK(backend != nullptr);
                const int64_t krows = 64, kcols = 256, kncols = 1;
                std::mt19937 krng(17);
                std::uniform_real_distribution<float> tiny(-0.002f, 0.002f);
                std::vector<float> kw(krows * kcols), kx(kcols * kncols);
                for (auto & value : kw) value = normal(krng);
                for (int64_t c = 0; c < kcols; ++c) {
                    kx[c] = ((c / 32) % 4 == 0) ? normal(krng) : tiny(krng);
                }
                std::vector<float> c_dense, g_dense, g_sparse, g_dense2;
                ggml_sparsity_stats st_c{}, st_gd{}, st_gs{}, st_gd2{};
                run_ggml_mul_mat(cpu,     GGML_TYPE_Q8_0, false, 0.0f,  kw, kx, krows, kcols, kncols, c_dense,  st_c);
                run_ggml_mul_mat(backend, GGML_TYPE_Q8_0, false, 0.0f,  kw, kx, krows, kcols, kncols, g_dense,  st_gd);
                run_ggml_mul_mat(backend, GGML_TYPE_Q8_0, false, 0.0f,  kw, kx, krows, kcols, kncols, g_dense2, st_gd2);
                run_ggml_mul_mat(backend, GGML_TYPE_Q8_0, true,  0.008f, kw, kx, krows, kcols, kncols, g_sparse, st_gs);
                CHECK(st_gd.ops_sparse == 0);
                CHECK(st_gs.ops_sparse == 1);
                const double gpu_vs_cpu = relative_error(c_dense, g_sparse);
                const double gpu_vs_gpu = relative_error(g_dense, g_sparse);
                const double gpu_repeat = relative_error(g_dense, g_dense2);
                std::printf("ggml hip kernel: skipped %lld/%lld blocks, rel err vs cpu dense %.6f, vs gpu dense %.6f, gpu repeat %.6f\n",
                        (long long) st_gs.blocks_skipped, (long long) st_gs.blocks_total, gpu_vs_cpu, gpu_vs_gpu, gpu_repeat);
                CHECK(st_gs.blocks_total > 0);
                CHECK(st_gs.blocks_skipped > 0);
                CHECK(gpu_vs_gpu < 0.02);
                CHECK(gpu_vs_cpu < 0.02);
                gpu_checked = true;
                ggml_backend_free(backend);
            }
        }

        ggml_backend_free(cpu);

        std::printf("PASS activation_sparsity checks=%u gpu=%s\n", checks, gpu_checked ? "hip" : "none");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL activation_sparsity checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
