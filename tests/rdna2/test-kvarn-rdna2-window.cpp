// Isolated, non-model GPU parity fixture. Reuse the pinned upstream test's
// deterministic STORE/VIEW/FLASH_ATTN graph and reference record decoder.
// This file is prepared separately; it does not alter the runtime source tree.
#define main msty_pinned_kvarn_test_main_unused
#include "../test-kvarn.cpp"
#undef main

struct window_case {
    int nq;
    int nkv;
    int tail;
    bool all_masked;
    int q_heads = 32;
    int bits_k = 2;
    int bits_v = 2;
    int kv_heads = 4;
};

static std::vector<float> run_window_fixture(
        ggml_backend_t backend, const window_case & c, bool native, bool window,
        double * attn_ms = nullptr) {
    scoped_test_env enabled("GGML_KVARN_RDNA2_WINDOW", window ? "1" : "0");
    scoped_test_env bounded("GGML_KVARN_WINDOW", "1");
    scoped_test_env decode_enabled("GGML_KVARN_RDNA2_WINDOW_DECODE", c.nq == 1 && window ? "1" : "0");
    // The same K/V inputs are deterministically GPU-quantized on every call.
    // For native=false, the existing helper downloads those actual records,
    // decodes them to full F16 K/V, and computes ordinary full F16 attention.
    return test_native_flash_attention_output(
            backend, native, native,
            128, c.bits_k, c.bits_v, c.nq, c.q_heads, c.kv_heads, c.nkv, 3,
            false, nullptr, false, c.tail, false, GGML_TYPE_F16,
            0, false, true, -1, true, c.all_masked,
            false, 0, c.nkv <= 257 ? 256 : 4096,
            false, c.all_masked ? c.nkv : 0, 1, false, attn_ms);
}

static void compare_window_outputs(
        const std::vector<float> & actual, const std::vector<float> & reference,
        const char * label, double rmse_limit, double max_limit) {
    require(!actual.empty() && actual.size() == reference.size(), "window parity: output size mismatch");
    double squared = 0.0;
    double maximum = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(reference[i])) {
            std::fprintf(stderr, "%s: nonfinite at %zu actual=%g reference=%g\n",
                    label, i, double(actual[i]), double(reference[i]));
            require(false, "window parity: nonfinite attention result");
        }
        const double error = double(actual[i]) - double(reference[i]);
        squared += error * error;
        maximum = std::max(maximum, std::fabs(error));
    }
    const double rmse = std::sqrt(squared / double(actual.size()));
    std::printf("  compare=%s rmse=%.9g max_abs=%.9g limits=%.9g/%.9g\n",
            label, rmse, maximum, rmse_limit, max_limit);
    std::fflush(stdout);
    require(rmse <= rmse_limit && maximum <= max_limit,
            "window parity: numerical tolerance exceeded");
}

static void require_zero_masked_output(const std::vector<float> & output, const char * route) {
    for (size_t i = 0; i < output.size(); ++i) {
        if (!std::isfinite(output[i]) || std::fabs(output[i]) > 1e-6f) {
            std::fprintf(stderr, "all-masked %s: index=%zu value=%g\n", route, i, double(output[i]));
            require(false, "window parity: all-masked output must be finite zero");
        }
    }
}

int main(int argc, char ** argv) {
    bool full = false;
    bool qwen = false;
    bool decode = false;
    bool nemo = false;
    bool reverse_kv = false;
    int custom_tail = 0, custom_keys = 0;
    const char * only = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--full") == 0) {
            full = true;
        } else if (std::strcmp(argv[i], "--qwen") == 0) {
            qwen = true;
        } else if (std::strcmp(argv[i], "--decode") == 0) {
            decode = true;
        } else if (std::strcmp(argv[i], "--nemo") == 0) {
            nemo = true;
        } else if (std::strcmp(argv[i], "--reverse-kv") == 0) {
            reverse_kv = true;
        } else if (std::strcmp(argv[i], "--tail") == 0 && i + 1 < argc) {
            custom_tail = std::atoi(argv[++i]);
            require(custom_tail > 0 && custom_tail <= 32768, "fixture tail out of bounds");
        } else if (std::strcmp(argv[i], "--keys") == 0 && i + 1 < argc) {
            custom_keys = std::atoi(argv[++i]);
            require(custom_keys > 0 && custom_keys <= 65536, "fixture keys out of bounds");
        } else if (std::strcmp(argv[i], "--smoke") == 0) {
            full = false;
        } else if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            only = argv[++i];
            if (std::strcmp(only, "tail128") && std::strcmp(only, "causal") && std::strcmp(only, "all-masked")) {
                std::fprintf(stderr, "unknown --case: %s\n", only);
                return 2;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--smoke|--full] [--qwen] [--decode] [--case tail128|causal|all-masked]\n", argv[0]);
            return 2;
        }
    }

    // Explicitly select the AMD GPU; never silently accept a CPU backend.
    scoped_test_env device("GGML_KVARN_TEST_BACKEND", "ROCm0");
    scoped_test_env outliers("GGML_KVARN_TEST_LADDER_OUTLIER", nullptr);
    scoped_test_env force_portable("GGML_KVARN_TEST_FORCE_PORTABLE_FATTN", nullptr);
    scoped_test_env force_capability("GGML_KVARN_TEST_FORCE_PORTABLE_CAPABILITY", nullptr);
    ggml_backend_load_all();
    ggml_backend_t gpu = init_test_backend(GGML_BACKEND_DEVICE_TYPE_GPU, true);
    const auto route_fns = get_kvarn_route_stats_fns(gpu);
    require(route_fns.first != nullptr && route_fns.second != nullptr,
            "window parity: route counters unavailable; cannot prove patched route execution");

    int completed = 0;
    for (int nkv : (custom_keys ? std::vector<int>{custom_keys} : (decode ? (full ? std::vector<int>{4097, 32768} : std::vector<int>{4097}) :
            (full ? std::vector<int>{257, 4097} : std::vector<int>{257})))) {
        for (int nq : (decode ? std::vector<int>{1} : (full ? std::vector<int>{32, 64} : std::vector<int>{32}))) {
            // Qualify the production-like explicit F16 tail before tail-free cases.
            for (int mode : {0, 1, 2}) {
                const char * name = mode == 0 ? "tail128" : mode == 1 ? "causal" : "all-masked";
                if (only != nullptr && std::strcmp(only, name) != 0) {
                    continue;
                }
                const window_case c{nq, nkv, mode == 0 ? (custom_tail ? custom_tail : 128) : 0, mode == 2,
                    qwen ? 28 : 32, qwen ? (reverse_kv ? 3 : 4) : 2,
                    qwen ? (reverse_kv ? 4 : 3) : 2, nemo ? 8 : 4};
                std::printf("CASE D=128 GQA=%d kv_heads=%d K=%d V=%d nq=%d nkv=%d mode=%s tail_tokens=%d\n",
                    c.q_heads / c.kv_heads, c.kv_heads, c.bits_k, c.bits_v, nq, nkv, name, c.tail);
                std::fflush(stdout);

                const std::vector<float> reference = run_window_fixture(gpu, c, false, false);
                route_fns.first();
                double portable_ms = 0.0, window_ms = 0.0;
                const std::vector<float> portable = run_window_fixture(gpu, c, true, false, decode ? &portable_ms : nullptr);
                test_kvarn_route_stats portable_stats = make_test_kvarn_route_stats();
                route_fns.second(&portable_stats);
                require(portable_stats.prompt_prefill == 0,
                        "window parity: disabled new route unexpectedly executed");
                require(portable_stats.portable_native > 0,
                        "window parity: reference did not exercise native portable KVarN attention");

                route_fns.first();
                const std::vector<float> windowed = run_window_fixture(gpu, c, true, true, decode ? &window_ms : nullptr);
                test_kvarn_route_stats window_stats = make_test_kvarn_route_stats();
                route_fns.second(&window_stats);
                std::printf("  route portable_native=%llu window_prompt_prefill=%llu window_materialize=%llu\n",
                        (unsigned long long) portable_stats.portable_native,
                        (unsigned long long) window_stats.prompt_prefill,
                        (unsigned long long) window_stats.materialize_fallback);
                std::fflush(stdout);
                if (decode) {
                    require(window_stats.prompt_prefill > 0,
                            "decode parity: opted-in window decode route did not execute");
                    std::printf("  DECODE attention_plus_output_WHT_median_ms portable=%.6f enabled=%.6f repetitions=5 (excludes STORE/Qrotation/model weights)\n",
                            portable_ms, window_ms);
                } else {
                    require(window_stats.prompt_prefill > 0,
                            "window parity: new window path did not execute (unsupported shape or stale DLL)");
                }
                require(window_stats.materialize_fallback == 0,
                        "window parity: unexpected full-context materialization fallback");

                // Full F16 references include normal rotation/F16 rounding, so
                // retain the upstream fixture's 1e-2 RMSE ceiling. The two
                // native implementations have a tighter 1e-3 RMSE ceiling.
                compare_window_outputs(portable, reference, "portable-vs-full-F16", 1e-2, 3e-2);
                compare_window_outputs(windowed, reference, "window-vs-full-F16", 1e-2, 3e-2);
                compare_window_outputs(windowed, portable, "window-vs-portable", 1e-3, 1e-2);
                if (c.all_masked) {
                    require_zero_masked_output(reference, "full-F16");
                    require_zero_masked_output(portable, "portable");
                    require_zero_masked_output(windowed, "window");
                }
                ++completed;
                std::printf("PASS case=%d\n", completed);
                std::fflush(stdout);
            }
        }
    }
    ggml_backend_free(gpu);
    std::printf("PASS complete cases=%d attention_graphs=%d (not a model-quality test)\n", completed, 3 * completed);
    return 0;
}
