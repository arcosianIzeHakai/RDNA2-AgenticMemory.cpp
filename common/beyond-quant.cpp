#include "beyond-quant.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace common_beyond_quant {

namespace {

float half_round(float value) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
}

float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

// Sorted, strictly separated by min_spacing, zero mean, near unit variance.
void normalize_levels(std::array<float, n_levels> & levels, float min_spacing) {
    std::sort(levels.begin(), levels.end());
    auto center = [&]() {
        double mean = 0.0;
        for (float v : levels) mean += v;
        mean /= n_levels;
        for (float & v : levels) v -= static_cast<float>(mean);
    };
    center();
    double var = 0.0;
    for (float v : levels) var += static_cast<double>(v) * v;
    var /= n_levels;
    if (var > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(var));
        for (float & v : levels) v *= inv;
    }
    // Separation is enforced last (in normalized units) so it is a real
    // guarantee of the returned table; recentering does not change gaps.
    for (int i = 1; i < n_levels; ++i) {
        if (levels[i] - levels[i - 1] < min_spacing) {
            levels[i] = levels[i - 1] + min_spacing;
        }
    }
    center();
}

} // namespace

double effective_bits_per_weight() {
    return static_cast<double>(sizeof(block)) * 8.0 / block_size;
}

codebook fit_codebook(const float * data, size_t n, int iterations, float min_spacing) {
    codebook cb;
    // Uniform fallback over [-1, 1].
    for (int i = 0; i < n_levels; ++i) {
        cb.levels[static_cast<size_t>(i)] = -1.0f + 2.0f * static_cast<float>(i) / (n_levels - 1);
    }
    if (!data || n < static_cast<size_t>(n_levels)) {
        return cb;
    }
    std::vector<float> samples(data, data + n);
    std::sort(samples.begin(), samples.end());
    // Initialize at quantiles: robust to outliers and already anisotropic.
    for (int i = 0; i < n_levels; ++i) {
        const size_t idx = std::min(samples.size() - 1,
                static_cast<size_t>((static_cast<double>(i) + 0.5) * samples.size() / n_levels));
        cb.levels[static_cast<size_t>(i)] = samples[idx];
    }
    normalize_levels(cb.levels, min_spacing);

    std::array<double, n_levels> sum{};
    std::array<size_t, n_levels> count{};
    for (int it = 0; it < iterations; ++it) {
        sum.fill(0.0);
        count.fill(0);
        for (float v : samples) {
            size_t best = 0;
            float best_err = std::numeric_limits<float>::max();
            for (int k = 0; k < n_levels; ++k) {
                const float err = std::fabs(v - cb.levels[static_cast<size_t>(k)]);
                if (err < best_err) {
                    best_err = err;
                    best = static_cast<size_t>(k);
                }
            }
            sum[best] += v;
            ++count[best];
        }
        bool changed = false;
        for (int k = 0; k < n_levels; ++k) {
            if (count[static_cast<size_t>(k)] == 0) {
                continue;
            }
            const float next = static_cast<float>(sum[static_cast<size_t>(k)] / count[static_cast<size_t>(k)]);
            if (std::fabs(next - cb.levels[static_cast<size_t>(k)]) > 1e-6f) {
                changed = true;
            }
            cb.levels[static_cast<size_t>(k)] = next;
        }
        normalize_levels(cb.levels, min_spacing);
        if (!changed) {
            break;
        }
    }
    return cb;
}

codebook fit_codebook_from_blocks(const float * data, int64_t rows, int64_t cols,
        const std::vector<float> & channel_scales, int iterations, float min_spacing) {
    codebook cb;
    for (int i = 0; i < n_levels; ++i) {
        cb.levels[static_cast<size_t>(i)] = static_cast<float>(i) / (n_levels - 1);
    }
    if (!data || rows <= 0 || cols <= 0 || (rows * cols) % block_size != 0) {
        return cb;
    }
    // Exactly what the encoder normalizes away: per-block [0,1] residuals.
    std::vector<float> residuals;
    residuals.reserve(static_cast<size_t>(rows * cols));
    std::array<float, block_size> values{};
    const int64_t total = rows * cols;
    for (int64_t base = 0; base < total; base += block_size) {
        float lo = std::numeric_limits<float>::max();
        float hi = std::numeric_limits<float>::lowest();
        for (int i = 0; i < block_size; ++i) {
            const int64_t index = base + i;
            const int64_t j = index % cols;
            const float s = channel_scales.empty() ? 1.0f : channel_scales[static_cast<size_t>(j)];
            values[static_cast<size_t>(i)] = data[index] / s;
            lo = std::min(lo, values[static_cast<size_t>(i)]);
            hi = std::max(hi, values[static_cast<size_t>(i)]);
        }
        const float span = hi - lo;
        if (span <= 1e-12f) {
            continue;
        }
        for (int i = 0; i < block_size; ++i) {
            residuals.push_back((values[static_cast<size_t>(i)] - lo) / span);
        }
    }
    if (residuals.size() < static_cast<size_t>(n_levels)) {
        return cb;
    }
    std::sort(residuals.begin(), residuals.end());
    for (int i = 0; i < n_levels; ++i) {
        const size_t idx = std::min(residuals.size() - 1,
                static_cast<size_t>((static_cast<double>(i) + 0.5) * residuals.size() / n_levels));
        cb.levels[static_cast<size_t>(i)] = residuals[idx];
    }
    auto enforce = [&]() {
        std::sort(cb.levels.begin(), cb.levels.end());
        for (int i = 1; i < n_levels; ++i) {
            if (cb.levels[static_cast<size_t>(i)] - cb.levels[static_cast<size_t>(i - 1)] < min_spacing) {
                cb.levels[static_cast<size_t>(i)] = cb.levels[static_cast<size_t>(i - 1)] + min_spacing;
            }
        }
    };
    enforce();
    std::array<double, n_levels> sum{};
    std::array<size_t, n_levels> count{};
    for (int it = 0; it < iterations; ++it) {
        sum.fill(0.0);
        count.fill(0);
        for (float v : residuals) {
            size_t best = 0;
            float best_err = std::numeric_limits<float>::max();
            for (int k = 0; k < n_levels; ++k) {
                const float err = std::fabs(v - cb.levels[static_cast<size_t>(k)]);
                if (err < best_err) {
                    best_err = err;
                    best = static_cast<size_t>(k);
                }
            }
            sum[best] += v;
            ++count[best];
        }
        bool changed = false;
        for (int k = 0; k < n_levels; ++k) {
            if (count[static_cast<size_t>(k)] == 0) {
                continue;
            }
            const float next = static_cast<float>(sum[static_cast<size_t>(k)] / count[static_cast<size_t>(k)]);
            if (std::fabs(next - cb.levels[static_cast<size_t>(k)]) > 1e-6f) {
                changed = true;
            }
            cb.levels[static_cast<size_t>(k)] = next;
        }
        enforce();
        if (!changed) {
            break;
        }
    }
    return cb;
}

std::vector<float> fit_channel_scales(const float * data, int64_t rows, int64_t cols) {
    std::vector<float> scales;
    if (!data || rows <= 0 || cols <= 0) {
        return scales;
    }
    scales.assign(static_cast<size_t>(cols), 1.0f);
    double log_sum = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        double energy = 0.0;
        for (int64_t i = 0; i < rows; ++i) {
            const double v = data[i * cols + j];
            energy += v * v;
        }
        const float rms = static_cast<float>(std::sqrt(energy / static_cast<double>(rows)));
        const float s = std::max(rms, 1e-8f);
        scales[static_cast<size_t>(j)] = s;
        log_sum += std::log(static_cast<double>(s));
    }
    const float geo = std::exp(static_cast<float>(log_sum / static_cast<double>(cols)));
    for (float & s : scales) {
        s = clampf(s / std::max(geo, 1e-12f), 1.0f / 32.0f, 32.0f);
    }
    return scales;
}

block quantize_block(const float * values, const codebook & cb) {
    block b;
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (int i = 0; i < block_size; ++i) {
        lo = std::min(lo, values[i]);
        hi = std::max(hi, values[i]);
    }
    const float lmin = cb.levels.front();
    const float lmax = cb.levels.back();
    const float span = lmax - lmin;
    float d = span > 1e-12f ? (hi - lo) / span : 0.0f;
    float m = lo - d * lmin;
    // The decoder reads fp16; the encoder must score the same values.
    d = half_round(d);
    m = half_round(m);

    for (int i = 0; i < block_size; ++i) {
        float best_err = std::numeric_limits<float>::max();
        uint8_t best = 0;
        for (int k = 0; k < n_levels; ++k) {
            const float recon = m + d * cb.levels[static_cast<size_t>(k)];
            const float err = std::fabs(values[i] - recon);
            if (err < best_err) {
                best_err = err;
                best = static_cast<uint8_t>(k);
            }
        }
        if ((i & 1) == 0) {
            b.qs[static_cast<size_t>(i >> 1)] = static_cast<uint8_t>(b.qs[static_cast<size_t>(i >> 1)] & 0xF0u) | best;
        } else {
            b.qs[static_cast<size_t>(i >> 1)] = static_cast<uint8_t>(b.qs[static_cast<size_t>(i >> 1)] & 0x0Fu) | static_cast<uint8_t>(best << 4);
        }
    }
    b.d = ggml_fp32_to_fp16(d);
    b.m = ggml_fp32_to_fp16(m);
    return b;
}

void dequantize_block(const block & b, const codebook & cb, float * out) {
    const float d = ggml_fp16_to_fp32(b.d);
    const float m = ggml_fp16_to_fp32(b.m);
    for (int i = 0; i < block_size; ++i) {
        const uint8_t packed = b.qs[static_cast<size_t>(i >> 1)];
        const uint8_t code = (i & 1) == 0 ? (packed & 0x0Fu) : (packed >> 4);
        out[i] = m + d * cb.levels[code];
    }
}

void quantize(const float * data, int64_t rows, int64_t cols,
        const codebook & cb, const std::vector<float> & channel_scales,
        quantized_tensor & out) {
    out = quantized_tensor{};
    out.rows = rows;
    out.cols = cols;
    out.cb = cb;
    out.channel_scales = channel_scales;
    if (!data || rows <= 0 || cols <= 0 || (rows * cols) % block_size != 0) {
        return;
    }
    const int64_t total = rows * cols;
    out.blocks.resize(static_cast<size_t>(total / block_size));

    std::vector<float> scaled(static_cast<size_t>(total));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            const float s = channel_scales.empty() ? 1.0f : channel_scales[static_cast<size_t>(j)];
            scaled[static_cast<size_t>(i * cols + j)] = data[i * cols + j] / s;
        }
    }
    std::vector<float> values(block_size);
    for (size_t blk = 0; blk < out.blocks.size(); ++blk) {
        std::copy_n(scaled.begin() + static_cast<std::ptrdiff_t>(blk * block_size), block_size, values.begin());
        out.blocks[blk] = quantize_block(values.data(), cb);
    }
}

void dequantize(const quantized_tensor & q, float * out) {
    if (!out || q.rows <= 0 || q.cols <= 0) {
        return;
    }
    const int64_t total = q.rows * q.cols;
    std::vector<float> values(block_size);
    for (size_t blk = 0; blk < q.blocks.size(); ++blk) {
        dequantize_block(q.blocks[blk], q.cb, values.data());
        for (int i = 0; i < block_size; ++i) {
            const int64_t index = static_cast<int64_t>(blk * block_size) + i;
            if (index >= total) {
                return;
            }
            const int64_t j = index % q.cols;
            const float s = q.channel_scales.empty() ? 1.0f : q.channel_scales[static_cast<size_t>(j)];
            out[index] = values[static_cast<size_t>(i)] * s;
        }
    }
}

double reconstruction_mse(const float * a, const float * b, size_t n) {
    if (!a || !b || n == 0) {
        return 0.0;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += diff * diff;
    }
    return sum / static_cast<double>(n);
}

double cosine_similarity(const float * a, const float * b, size_t n) {
    if (!a || !b || n == 0) {
        return 0.0;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

std::string describe() {
    return "beyond4 block=" + std::to_string(block_size) +
           " levels=" + std::to_string(n_levels) +
           " bits=" + std::to_string(effective_bits_per_weight()).substr(0, 3);
}

} // namespace common_beyond_quant
