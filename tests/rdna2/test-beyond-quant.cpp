// 1245 - Beyond: anisotropic non-uniform 4-bit quantization.
//
// CPU reconstruction-error comparison on a synthetic anisotropic matrix
// (per-column energy spanning ~3 orders of magnitude), calibrated on one half
// and scored on the other. Baselines: standard Q4_0 (ggml's own reference
// quantizer) and a same-format uniformly-spaced-level variant, so the gain of
// the learned non-uniform table is separated from the extra offset bit.
#include "../../common/beyond-quant.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace common_beyond_quant;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

// Deterministic pseudo-random value in [-1, 1].
static float pseudo(int64_t i) {
    uint64_t x = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull + 0x1234567890ABCDEFull;
    x ^= x >> 31;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 33;
    return static_cast<float>((x >> 40) / static_cast<double>(1u << 24)) * 2.0f - 1.0f;
}

// Anisotropic matrix: column c has sigma(c) spanning 0.02 .. 4.0.
static std::vector<float> make_matrix(int64_t rows, int64_t cols) {
    std::vector<float> out(static_cast<size_t>(rows * cols));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            const double t = cols > 1 ? static_cast<double>(j) / static_cast<double>(cols - 1) : 0.0;
            const float sigma = static_cast<float>(0.02 * std::pow(200.0, t));
            const int64_t seed = i * cols + j;
            const float v = (pseudo(seed) + 0.5f * pseudo(seed * 7 + 1) + 0.25f * pseudo(seed * 13 + 2)) / 1.75f;
            out[static_cast<size_t>(i * cols + j)] = sigma * v;
        }
    }
    return out;
}

// Standard Q4_0 round trip through ggml's reference quantizer.
static std::vector<float> q4_0_roundtrip(const std::vector<float> & src, int64_t rows, int64_t cols) {
    const size_t bs = static_cast<size_t>(ggml_blck_size(GGML_TYPE_Q4_0));
    const size_t ts = ggml_type_size(GGML_TYPE_Q4_0);
    std::vector<uint8_t> packed(src.size() / bs * ts);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, src.data(), packed.data(), 0, rows, cols, nullptr);
    std::vector<float> out(src.size());
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    CHECK(traits != nullptr && traits->to_float != nullptr);
    traits->to_float(packed.data(), out.data(), static_cast<int64_t>(src.size()));
    return out;
}

static codebook uniform_codebook() {
    codebook cb;
    for (int i = 0; i < n_levels; ++i) {
        cb.levels[static_cast<size_t>(i)] = -1.0f + 2.0f * static_cast<float>(i) / (n_levels - 1);
    }
    return cb;
}

int main() {
    try {
        // Format facts: exactly 5.0 stored bits per weight.
        CHECK(effective_bits_per_weight() == 5.0);
        CHECK(sizeof(block) == 20);
        CHECK(describe().find("bits=5.0") != std::string::npos);

        // Block-level packing and round trip.
        {
            const codebook cb = uniform_codebook();
            std::vector<float> values(block_size);
            for (int i = 0; i < block_size; ++i) {
                values[static_cast<size_t>(i)] = -0.9f + 1.8f * static_cast<float>(i) / (block_size - 1);
            }
            const block b = quantize_block(values.data(), cb);
            // Nibble order: element 0 is the low nibble of qs[0], element 1 the
            // high nibble. A monotone ramp maps to monotone non-decreasing
            // codes spanning the full table.
            auto code_at = [&](int i) -> int {
                const uint8_t packed = b.qs[static_cast<size_t>(i >> 1)];
                return (i & 1) == 0 ? (packed & 0x0F) : (packed >> 4);
            };
            CHECK(code_at(0) == 0);       // most negative level
            CHECK(code_at(block_size - 1) == n_levels - 1); // most positive level
            for (int i = 1; i < block_size; ++i) {
                CHECK(code_at(i) >= code_at(i - 1));
            }

            std::vector<float> back(block_size);
            dequantize_block(b, cb, back.data());
            for (int i = 0; i < block_size; ++i) {
                // Uniform levels span the block range: max error is half a gap.
                CHECK(std::fabs(back[static_cast<size_t>(i)] - values[static_cast<size_t>(i)]) <= 0.06f);
            }

            // A constant block is reproduced exactly (d = 0, m = value).
            std::vector<float> constant(block_size, 0.375f);
            const block cb_block = quantize_block(constant.data(), cb);
            dequantize_block(cb_block, cb, back.data());
            for (float v : back) CHECK(std::fabs(v - 0.375f) < 1e-6f);

            // Deterministic: encoding twice yields identical bytes.
            const block again = quantize_block(values.data(), cb);
            CHECK(again.d == b.d && again.m == b.m && again.qs == b.qs);
        }

        // Codebook fitting: ordered, separated, zero mean, unit variance.
        {
            std::vector<float> samples;
            for (int i = 0; i < 4000; ++i) {
                const float v = pseudo(i) > 0.3f ? 2.0f + 0.05f * pseudo(i + 1)
                                                : -0.5f + 0.2f * pseudo(i + 2);
                samples.push_back(v);
            }
            const codebook cb = fit_codebook(samples.data(), samples.size(), 10, 0.02f);
            for (int i = 1; i < n_levels; ++i) {
                CHECK(cb.levels[static_cast<size_t>(i)] - cb.levels[static_cast<size_t>(i - 1)] >= 0.0199f);
            }
            double mean = 0.0, var = 0.0;
            for (float v : cb.levels) mean += v;
            mean /= n_levels;
            for (float v : cb.levels) var += (v - mean) * (v - mean);
            var /= n_levels;
            CHECK(std::fabs(mean) < 1e-5);
            CHECK(std::fabs(var - 1.0) < 0.5); // near unit variance after separation

            // The fitted table is non-uniform: gaps are not all equal.
            float min_gap = 1e9f, max_gap = 0.0f;
            for (int i = 1; i < n_levels; ++i) {
                const float gap = cb.levels[static_cast<size_t>(i)] - cb.levels[static_cast<size_t>(i - 1)];
                min_gap = std::min(min_gap, gap);
                max_gap = std::max(max_gap, gap);
            }
            CHECK(max_gap > min_gap * 1.2f);

            // Too few samples: the documented uniform fallback.
            const codebook fallback = fit_codebook(samples.data(), 3);
            CHECK(fallback.levels.front() == -1.0f && fallback.levels.back() == 1.0f);
        }

        // Channel scales: equal columns -> exactly 1; anisotropic columns keep
        // their ratio with geometric mean 1.
        {
            std::vector<float> flat(64 * 8, 0.5f);
            for (float s : fit_channel_scales(flat.data(), 64, 8)) CHECK(s == 1.0f);

            auto data = make_matrix(64, 16);
            const auto scales = fit_channel_scales(data.data(), 64, 16);
            CHECK(scales.size() == 16);
            double log_sum = 0.0;
            for (float s : scales) log_sum += std::log(static_cast<double>(s));
            CHECK(std::fabs(std::exp(log_sum / 16.0) - 1.0) < 0.05);
            CHECK(scales.back() > scales.front() * 10.0f);
        }

        // Main comparison.
        constexpr int64_t rows = 512;
        constexpr int64_t cols = 128;
        constexpr int64_t calib_rows = rows / 2;
        const auto data = make_matrix(rows, cols);
        const size_t eval_offset = static_cast<size_t>(calib_rows * cols);
        const size_t eval_n = static_cast<size_t>((rows - calib_rows) * cols);
        const float * eval = data.data() + eval_offset;

        const auto scales = fit_channel_scales(data.data(), calib_rows, cols);
        const codebook learned = fit_codebook_from_blocks(data.data(), calib_rows, cols, scales, 12, 0.02f);
        const codebook uniform = uniform_codebook();

        auto measure = [&](const codebook & cb, const std::vector<float> & channel_scales) {
            quantized_tensor q;
            quantize(data.data(), rows, cols, cb, channel_scales, q);
            CHECK(q.blocks.size() == static_cast<size_t>(rows * cols / block_size));
            std::vector<float> out(data.size());
            dequantize(q, out.data());
            return std::make_pair(
                    reconstruction_mse(eval, out.data() + eval_offset, eval_n),
                    cosine_similarity(eval, out.data() + eval_offset, eval_n));
        };

        const auto q4 = q4_0_roundtrip(data, rows, cols);
        const double q4_mse = reconstruction_mse(eval, q4.data() + eval_offset, eval_n);
        const double q4_cos = cosine_similarity(eval, q4.data() + eval_offset, eval_n);

        const auto [uniform_plain_mse, uniform_plain_cos] = measure(uniform, {});
        const auto [learned_plain_mse, learned_plain_cos] = measure(learned, {});
        const auto [uniform_aniso_mse, uniform_aniso_cos] = measure(uniform, scales);
        const auto [learned_aniso_mse, learned_aniso_cos] = measure(learned, scales);

        std::printf("beyond4 reconstruction (eval %zu values, anisotropic columns):\n", eval_n);
        std::printf("  Q4_0 (4.5 bpw)                  mse=%.8f cos=%.6f\n", q4_mse, q4_cos);
        std::printf("  beyond uniform levels, no aniso  mse=%.8f cos=%.6f\n", uniform_plain_mse, uniform_plain_cos);
        std::printf("  beyond learned levels, no aniso  mse=%.8f cos=%.6f\n", learned_plain_mse, learned_plain_cos);
        std::printf("  beyond uniform levels + aniso    mse=%.8f cos=%.6f\n", uniform_aniso_mse, uniform_aniso_cos);
        std::printf("  beyond learned levels + aniso    mse=%.8f cos=%.6f\n", learned_aniso_mse, learned_aniso_cos);

        // Non-uniform levels beat uniform levels in the same 5.0-bit format.
        CHECK(learned_plain_mse < uniform_plain_mse);
        // Anisotropic preconditioning beats no preconditioning.
        CHECK(learned_aniso_mse < learned_plain_mse);
        CHECK(uniform_aniso_mse < uniform_plain_mse);
        // The full scheme beats standard Q4_0 with a better cosine as well.
        CHECK(learned_aniso_mse < q4_mse);
        CHECK(learned_aniso_cos >= q4_cos);

        // The channel scales are not baked into the reconstruction: disabling
        // them on the same quantized tensor changes the output.
        quantized_tensor aniso;
        quantize(data.data(), rows, cols, learned, scales, aniso);
        quantized_tensor plain = aniso;
        plain.channel_scales.clear();
        std::vector<float> a(data.size()), b(data.size());
        dequantize(aniso, a.data());
        dequantize(plain, b.data());
        CHECK(a != b);
        // And dequantize honors the recorded scales exactly.
        for (size_t j = 0; j < static_cast<size_t>(cols); ++j) {
            CHECK(std::fabs(b[j] * scales[j] - a[j]) < 1e-5f);
        }

        std::cout << "PASS beyond-quant checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL beyond-quant checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
