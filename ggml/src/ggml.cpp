#include "ggml-impl.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();

// [TAG_ACTIVATION_SPARSITY] counters of the sparse matmul kernels. They live in
// ggml-base so the CPU and CUDA/HIP backends share one store.
static std::atomic<int64_t> g_sparsity_ops_sparse{0};
static std::atomic<int64_t> g_sparsity_ops_dense_fallback{0};
static std::atomic<int64_t> g_sparsity_blocks_skipped{0};
static std::atomic<int64_t> g_sparsity_blocks_total{0};

extern "C" void ggml_sparsity_note_op(bool sparse_kernel) {
    if (sparse_kernel) {
        g_sparsity_ops_sparse.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_sparsity_ops_dense_fallback.fetch_add(1, std::memory_order_relaxed);
    }
}

extern "C" void ggml_sparsity_note_blocks(int64_t blocks_skipped, int64_t blocks_total) {
    if (blocks_total <= 0) {
        return;
    }
    g_sparsity_blocks_skipped.fetch_add(blocks_skipped, std::memory_order_relaxed);
    g_sparsity_blocks_total.fetch_add(blocks_total, std::memory_order_relaxed);
}

extern "C" void ggml_sparsity_get_stats(struct ggml_sparsity_stats * stats) {
    if (stats == nullptr) {
        return;
    }
    stats->ops_sparse         = g_sparsity_ops_sparse.load(std::memory_order_relaxed);
    stats->ops_dense_fallback = g_sparsity_ops_dense_fallback.load(std::memory_order_relaxed);
    stats->blocks_skipped     = g_sparsity_blocks_skipped.load(std::memory_order_relaxed);
    stats->blocks_total       = g_sparsity_blocks_total.load(std::memory_order_relaxed);
}

extern "C" void ggml_sparsity_reset_stats(void) {
    g_sparsity_ops_sparse.store(0, std::memory_order_relaxed);
    g_sparsity_ops_dense_fallback.store(0, std::memory_order_relaxed);
    g_sparsity_blocks_skipped.store(0, std::memory_order_relaxed);
    g_sparsity_blocks_total.store(0, std::memory_order_relaxed);
}

// [TAG_SHAPE_AUTOTUNE] the optional per-shape kernel autotune hook (roadmap 1220).
// The backend asks this table which kernel variant to launch for a shape; with
// no hook registered the backend keeps its static default.
static std::mutex g_shape_autotune_mutex;
static struct ggml_shape_autotune_hook g_shape_autotune_hook = { nullptr, nullptr, nullptr };

extern "C" void ggml_shape_autotune_set_hook(const struct ggml_shape_autotune_hook * hook) {
    std::lock_guard<std::mutex> lock(g_shape_autotune_mutex);
    if (hook == nullptr) {
        g_shape_autotune_hook = { nullptr, nullptr, nullptr };
    } else {
        g_shape_autotune_hook = *hook;
    }
}

extern "C" struct ggml_shape_autotune_hook ggml_shape_autotune_get_hook(void) {
    std::lock_guard<std::mutex> lock(g_shape_autotune_mutex);
    return g_shape_autotune_hook;
}

extern "C" int ggml_shape_autotune_select(const char * shape, int n_variants, int default_variant) {
    const struct ggml_shape_autotune_hook hook = ggml_shape_autotune_get_hook();
    if (hook.select == nullptr || shape == nullptr || n_variants <= 0) {
        return default_variant;
    }
    const int variant = hook.select(shape, n_variants, default_variant, hook.user);
    return variant >= 0 && variant < n_variants ? variant : default_variant;
}

extern "C" void ggml_shape_autotune_record(const char * shape, int variant, double us) {
    const struct ggml_shape_autotune_hook hook = ggml_shape_autotune_get_hook();
    if (hook.record == nullptr || shape == nullptr || variant < 0) {
        return;
    }
    hook.record(shape, variant, us, hook.user);
}

