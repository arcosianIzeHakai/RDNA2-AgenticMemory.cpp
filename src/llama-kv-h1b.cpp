#include "llama-kv-h1b.h"

#include "llama-kv-bitdecoding.h" // shared f16 primitives

#include <algorithm>
#include <cmath>
#include <limits>

namespace server_h1b {

namespace {

size_t row_blocks_for(size_t head_dim) {
    return (head_dim + size_t(kBlockValues) - 1) / size_t(kBlockValues);
}

float max_abs(const float * values, size_t n) {
    float scale = 0.0f;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(values[i]));
    return scale;
}

// One-bit block scale for the selected estimator.
float block_scale(const float * values, size_t n, scale_estimator estimator) {
    if (n == 0) return 0.0f;
    switch (estimator) {
        case scale_estimator::max:
            return max_abs(values, n);
        case scale_estimator::rms: {
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) sum += double(values[i]) * values[i];
            return float(std::sqrt(sum / double(n)));
        }
        case scale_estimator::mean_abs: {
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i) sum += std::fabs(double(values[i]));
            return float(sum / double(n));
        }
    }
    return 0.0f;
}

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

uint16_t expected_flags(uint32_t rows, uint32_t high_rows) {
    uint16_t flags = 0;
    if (high_rows > 0) flags |= kBlockHasHigh;
    if (high_rows < rows) flags |= kBlockHasOneBit;
    return flags;
}

} // namespace

tier_plan plan_tiers(size_t rows, const config & cfg, const std::vector<tier> * previous) {
    tier_plan plan;
    plan.levels.assign(rows, tier::one_bit);
    const size_t high = std::min(std::max(cfg.recent_window, cfg.high_budget), rows);
    for (size_t i = rows - high; i < rows; ++i) plan.levels[i] = tier::high;
    plan.high_rows = high;
    plan.one_bit_rows = rows - high;
    if (previous != nullptr && previous->size() == rows) {
        for (size_t i = 0; i < rows; ++i) {
            if ((*previous)[i] == tier::one_bit && plan.levels[i] == tier::high) ++plan.promoted;
            if ((*previous)[i] == tier::high && plan.levels[i] == tier::one_bit) ++plan.demoted;
        }
    }
    return plan;
}

bool validate(const block & in, std::string * error) {
    const block_header & h = in.header;
    if (h.magic != kBlockMagic) return fail(error, "bad magic");
    if (h.version != kBlockVersion) return fail(error, "unsupported version");
    if (h.rows == 0) return fail(error, "no rows");
    if (h.head_dim == 0) return fail(error, "no head_dim");
    if (h.high_rows > h.rows) return fail(error, "high rows exceed rows");
    if (h.high_type != uint8_t(value_type::f16) && h.high_type != uint8_t(value_type::q8_0)) {
        return fail(error, "unknown high type");
    }
    if (h.scale_estimator != uint8_t(scale_estimator::max) &&
            h.scale_estimator != uint8_t(scale_estimator::rms) &&
            h.scale_estimator != uint8_t(scale_estimator::mean_abs)) {
        return fail(error, "unknown scale estimator");
    }
    if (h.flags != expected_flags(h.rows, h.high_rows)) return fail(error, "flags do not match the tiers");
    if (in.positions.size() != h.rows || in.levels.size() != h.rows) {
        return fail(error, "row metadata size mismatch");
    }
    for (size_t i = 0; i < h.rows; ++i) {
        if (in.positions[i] < 0) return fail(error, "negative position");
        if (i > 0 && in.positions[i] <= in.positions[i - 1]) {
            return fail(error, "positions must strictly increase");
        }
        const tier expected = i >= size_t(h.rows) - h.high_rows ? tier::high : tier::one_bit;
        if (in.levels[i] != expected) return fail(error, "tier assignment does not match the header");
    }
    const size_t n_high = size_t(h.high_rows) * h.head_dim;
    const size_t n_low = size_t(h.rows - h.high_rows) * h.head_dim;
    const size_t rb = row_blocks_for(h.head_dim);
    if (h.high_type == uint8_t(value_type::f16)) {
        if (in.high_f16.size() != n_high || !in.high_q8.empty() || !in.high_scales.empty()) {
            return fail(error, "high payload size mismatch");
        }
    } else {
        if (in.high_q8.size() != n_high || in.high_scales.size() != size_t(h.high_rows) * rb ||
                !in.high_f16.empty()) {
            return fail(error, "high payload size mismatch");
        }
    }
    if (in.low_signs.size() != (n_low + 7) / 8 || in.low_scales.size() != size_t(h.rows - h.high_rows) * rb) {
        return fail(error, "one-bit payload size mismatch");
    }
    return true;
}

bool encode(const std::vector<std::vector<float>> & rows, const std::vector<int64_t> & positions,
        const config & cfg, block & out, std::string * error) {
    out = {};
    if (rows.empty()) return fail(error, "no rows");
    if (positions.size() != rows.size()) return fail(error, "position count mismatch");
    const size_t head_dim = rows.front().size();
    if (head_dim == 0) return fail(error, "rows must be non-empty");
    for (size_t r = 0; r < rows.size(); ++r) {
        if (rows[r].size() != head_dim) return fail(error, "row dimension mismatch");
        if (positions[r] < 0) return fail(error, "negative position");
        if (r > 0 && positions[r] <= positions[r - 1]) {
            return fail(error, "positions must strictly increase");
        }
    }
    if (cfg.high_type != value_type::f16 && cfg.high_type != value_type::q8_0) {
        return fail(error, "unknown high type");
    }
    if (cfg.estimator != scale_estimator::max && cfg.estimator != scale_estimator::rms &&
            cfg.estimator != scale_estimator::mean_abs) {
        return fail(error, "unknown scale estimator");
    }
    const tier_plan plan = plan_tiers(rows.size(), cfg);
    const size_t rb = row_blocks_for(head_dim);
    const size_t first_high = rows.size() - plan.high_rows;

    out.header.magic = kBlockMagic;
    out.header.version = kBlockVersion;
    out.header.rows = uint32_t(rows.size());
    out.header.head_dim = uint32_t(head_dim);
    out.header.recent_window = uint32_t(cfg.recent_window);
    out.header.high_budget = uint32_t(cfg.high_budget);
    out.header.high_rows = uint32_t(plan.high_rows);
    out.header.high_type = uint8_t(cfg.high_type);
    out.header.scale_estimator = uint8_t(cfg.estimator);
    out.header.flags = expected_flags(out.header.rows, out.header.high_rows);
    out.positions = positions;
    out.levels = plan.levels;

    // High-precision tier: f16 bit patterns or q8_0 (int8 + f32 block scale).
    if (cfg.high_type == value_type::f16) {
        out.high_f16.resize(plan.high_rows * head_dim);
        for (size_t r = first_high; r < rows.size(); ++r) {
            for (size_t d = 0; d < head_dim; ++d) {
                out.high_f16[(r - first_high) * head_dim + d] =
                        server_bitdecoding::f32_to_f16_bits(rows[r][d]);
            }
        }
    } else {
        out.high_q8.resize(plan.high_rows * head_dim);
        out.high_scales.resize(plan.high_rows * rb, 0.0f);
        for (size_t r = first_high; r < rows.size(); ++r) {
            const size_t hr = r - first_high;
            for (size_t b = 0; b < rb; ++b) {
                const size_t begin = b * kBlockValues;
                const size_t len = std::min<size_t>(kBlockValues, head_dim - begin);
                const float scale = max_abs(rows[r].data() + begin, len) / 127.0f;
                out.high_scales[hr * rb + b] = scale;
                if (scale <= 0.0f) continue;
                for (size_t i = 0; i < len; ++i) {
                    const float q = std::clamp(rows[r][begin + i] / scale, -127.0f, 127.0f);
                    out.high_q8[hr * head_dim + begin + i] = int8_t(std::lround(q));
                }
            }
        }
    }

    // One-bit tier: sign bit per value plus one f32 scale per 32-value group.
    const size_t n_low = plan.one_bit_rows * head_dim;
    out.low_signs.assign((n_low + 7) / 8, 0);
    out.low_scales.assign(plan.one_bit_rows * rb, 0.0f);
    size_t bit = 0;
    for (size_t r = 0; r < first_high; ++r) {
        for (size_t b = 0; b < rb; ++b) {
            const size_t begin = b * kBlockValues;
            const size_t len = std::min<size_t>(kBlockValues, head_dim - begin);
            out.low_scales[r * rb + b] = block_scale(rows[r].data() + begin, len, cfg.estimator);
        }
        for (size_t d = 0; d < head_dim; ++d) {
            if (rows[r][d] < 0.0f) out.low_signs[bit >> 3] |= uint8_t(0x80u >> (bit & 7));
            ++bit;
        }
    }
    return true;
}

bool decode(const block & in, std::vector<std::vector<float>> & out, std::string * error) {
    out.clear();
    if (!validate(in, error)) return false;
    const size_t rows = in.header.rows;
    const size_t head_dim = in.header.head_dim;
    const size_t rb = row_blocks_for(head_dim);
    const size_t first_high = rows - in.header.high_rows;
    out.assign(rows, std::vector<float>(head_dim, 0.0f));
    for (size_t r = 0; r < rows; ++r) {
        if (in.levels[r] == tier::high) {
            const size_t hr = r - first_high;
            for (size_t d = 0; d < head_dim; ++d) {
                if (in.header.high_type == uint8_t(value_type::f16)) {
                    out[r][d] = server_bitdecoding::f16_bits_to_f32(in.high_f16[hr * head_dim + d]);
                } else {
                    out[r][d] = float(in.high_q8[hr * head_dim + d]) * in.high_scales[hr * rb + d / kBlockValues];
                }
            }
        } else {
            for (size_t d = 0; d < head_dim; ++d) {
                const size_t bit = r * head_dim + d;
                const bool negative = ((in.low_signs[bit >> 3] >> (7 - (bit & 7))) & 1u) != 0;
                const float scale = in.low_scales[r * rb + d / kBlockValues];
                out[r][d] = negative ? -scale : scale;
            }
        }
    }
    return true;
}

bool attention(const block & k_block, const block & v_block, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights, std::string * error) {
    out.clear();
    if (weights) weights->clear();
    std::vector<std::vector<float>> k_rows, v_rows;
    if (!decode(k_block, k_rows, error)) return false;
    if (!decode(v_block, v_rows, error)) return false;
    if (k_rows.size() != v_rows.size() || k_block.header.head_dim != v_block.header.head_dim) {
        return fail(error, "K/V block shape mismatch");
    }
    if (query.empty()) return fail(error, "empty query");
    if (query.size() != k_block.header.head_dim) return fail(error, "query width mismatch");
    const size_t rows = k_rows.size();
    const size_t head_dim = query.size();
    out.assign(head_dim, 0.0f);
    // Exact softmax weighting over the hybrid rows.
    std::vector<double> scores(rows, 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        double dot = 0.0;
        for (size_t d = 0; d < head_dim; ++d) dot += double(k_rows[r][d]) * double(query[d]);
        scores[r] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = std::exp(score - max_score);
        sum += score;
    }
    if (weights) weights->assign(rows, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        const double weight = sum > 0.0 ? scores[r] / sum : 0.0;
        if (weights) (*weights)[r] = float(weight);
        for (size_t d = 0; d < head_dim; ++d) out[d] += float(weight * double(v_rows[r][d]));
    }
    return true;
}

} // namespace server_h1b


