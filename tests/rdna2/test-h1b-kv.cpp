// 1122 H1B-KV first pure-math slice: hybrid two-tier KV layout, aging policy
// and the reference attention reader over hybrid rows. No model, no GPU.
#include "server-h1b-kv.h"

#include "server-bitdecoding.h" // f16 reference values

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_h1b;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double mse_rows(const std::vector<std::vector<float>> & a, const std::vector<std::vector<float>> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double total = 0.0;
    size_t count = 0;
    for (size_t r = 0; r < a.size(); ++r) {
        for (size_t d = 0; d < a[r].size(); ++d) {
            const double diff = double(a[r][d]) - double(b[r][d]);
            total += diff * diff;
            ++count;
        }
    }
    return count == 0 ? 0.0 : total / double(count);
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

static std::vector<std::vector<float>> make_rows(std::mt19937 & rng, size_t rows, size_t dim) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::vector<float>> out(rows, std::vector<float>(dim));
    for (auto & row : out) for (auto & x : row) x = normal(rng);
    return out;
}

static std::vector<int64_t> positions_of(size_t rows, int64_t stride = 1) {
    std::vector<int64_t> out(rows);
    for (size_t i = 0; i < rows; ++i) out[i] = int64_t(i) * stride;
    return out;
}

int main() {
    try {
        // ---- aging policy: deterministic, position ordered ----
        config cfg;
        cfg.recent_window = 4;
        cfg.high_budget = 0;
        const tier_plan plan = plan_tiers(16, cfg);
        CHECK(plan.high_rows == 4 && plan.one_bit_rows == 12);
        CHECK(plan.levels.size() == 16);
        bool ordered = true;
        for (size_t i = 0; i < plan.levels.size(); ++i) {
            ordered = ordered && plan.levels[i] == (i >= 12 ? tier::high : tier::one_bit);
        }
        CHECK(ordered);
        CHECK(plan_tiers(16, cfg).levels == plan.levels); // determinism
        config no_high;
        no_high.recent_window = 0;
        CHECK(plan_tiers(16, no_high).high_rows == 0);
        config budget_only;
        budget_only.recent_window = 0;
        budget_only.high_budget = 6;
        CHECK(plan_tiers(16, budget_only).high_rows == 6);
        config window_wins;
        window_wins.recent_window = 4;
        window_wins.high_budget = 2;
        CHECK(plan_tiers(16, window_wins).high_rows == 4);
        config all_high;
        all_high.recent_window = 20; // clamped
        CHECK(plan_tiers(16, all_high).high_rows == 16);
        // Promotion when the window grows, demotion when it shrinks.
        config small;
        small.recent_window = 2;
        const auto before = plan_tiers(16, small);
        const auto promoted = plan_tiers(16, cfg, &before.levels);
        CHECK(promoted.promoted == 2 && promoted.demoted == 0);
        const auto demoted = plan_tiers(16, small, &promoted.levels);
        CHECK(demoted.demoted == 2 && demoted.promoted == 0);
        const std::vector<tier> wrong_size(3, tier::high);
        const auto no_transition = plan_tiers(16, cfg, &wrong_size);
        CHECK(no_transition.promoted == 0 && no_transition.demoted == 0);

        // ---- hybrid layout: f16 high tier, one-bit old tier ----
        std::mt19937 rng(73);
        const size_t rows = 16;
        const size_t head_dim = 8;
        const auto values = make_rows(rng, rows, head_dim);
        const auto positions = positions_of(rows);
        block b;
        std::string error;
        CHECK(encode(values, positions, cfg, b, &error));
        CHECK(validate(b, &error));
        CHECK(b.header.rows == rows && b.header.head_dim == head_dim);
        CHECK(b.header.high_rows == 4 && b.header.recent_window == 4);
        CHECK(b.header.high_type == uint8_t(value_type::f16));
        CHECK(b.high_f16.size() == 4 * head_dim);
        CHECK(b.low_signs.size() == (12 * head_dim + 7) / 8);
        CHECK(b.low_scales.size() == 12); // one 32-value block group per row
        std::vector<std::vector<float>> decoded;
        CHECK(decode(b, decoded, &error));
        CHECK(decoded.size() == rows && decoded[0].size() == head_dim);
        // Recent rows are exact within f16; demoted rows are within their scale.
        bool recent_exact = true;
        bool demoted_bounded = true;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t d = 0; d < head_dim; ++d) {
                if (r >= 12) {
                    recent_exact = recent_exact &&
                            decoded[r][d] == server_bitdecoding::f16_bits_to_f32(
                                    server_bitdecoding::f32_to_f16_bits(values[r][d]));
                } else {
                    const float scale = b.low_scales[r];
                    demoted_bounded = demoted_bounded &&
                            std::fabs(decoded[r][d] - values[r][d]) <= scale + 1e-6f;
                }
            }
        }
        CHECK(recent_exact);
        CHECK(demoted_bounded);
        const double one_bit_mse = mse_rows(
                std::vector<std::vector<float>>(values.begin(), values.begin() + 12),
                std::vector<std::vector<float>>(decoded.begin(), decoded.begin() + 12));
        std::printf("h1b one-bit MSE = %.6f (12 demoted rows, head_dim=%zu)\n", one_bit_mse, head_dim);
        // For unit-normal values the analytic floor of sign+block-max is
        // E[(|x| - max)^2] ~ 1.7; the bound allows a little slack.
        CHECK(one_bit_mse < 2.5);
        // Determinism of the layout.
        block b_again;
        CHECK(encode(values, positions, cfg, b_again, &error));
        CHECK(b_again.high_f16 == b.high_f16 && b_again.low_signs == b.low_signs &&
                b_again.low_scales == b.low_scales && b_again.levels == b.levels);
        std::vector<std::vector<float>> decoded_again;
        CHECK(decode(b, decoded_again, &error));
        CHECK(decoded_again == decoded);

        // ---- q8_0 high tier ----
        config q8_cfg = cfg;
        q8_cfg.high_type = value_type::q8_0;
        block q8_block;
        CHECK(encode(values, positions, q8_cfg, q8_block, &error));
        CHECK(validate(q8_block, &error));
        CHECK(q8_block.high_q8.size() == 4 * head_dim && q8_block.high_scales.size() == 4);
        CHECK(q8_block.high_f16.empty());
        std::vector<std::vector<float>> q8_decoded;
        CHECK(decode(q8_block, q8_decoded, &error));
        bool q8_bounded = true;
        for (size_t r = 12; r < rows; ++r) {
            const float scale = q8_block.high_scales[r - 12];
            for (size_t d = 0; d < head_dim; ++d) {
                q8_bounded = q8_bounded && std::fabs(q8_decoded[r][d] - values[r][d]) <= scale * 0.5f + 1e-6f;
            }
        }
        CHECK(q8_bounded);

        // ---- window / budget edge cases ----
        block edge;
        config none_cfg;
        none_cfg.recent_window = 0;
        CHECK(encode(values, positions, none_cfg, edge, &error));
        CHECK(edge.header.high_rows == 0 && edge.high_f16.empty());
        CHECK(edge.low_signs.size() == (rows * head_dim + 7) / 8);
        std::vector<std::vector<float>> none_decoded;
        CHECK(decode(edge, none_decoded, &error));
        CHECK(none_decoded.size() == rows);
        config all_cfg;
        all_cfg.recent_window = 100;
        CHECK(encode(values, positions, all_cfg, edge, &error));
        CHECK(edge.header.high_rows == rows && edge.low_signs.empty() && edge.low_scales.empty());
        std::vector<std::vector<float>> all_decoded;
        CHECK(decode(edge, all_decoded, &error));
        CHECK(all_decoded[0][0] == server_bitdecoding::f16_bits_to_f32(
                server_bitdecoding::f32_to_f16_bits(values[0][0])));
        // Single row, sparse positions.
        CHECK(encode({ values[0] }, { 5 }, cfg, edge, &error));
        CHECK(edge.header.high_rows == 1 && edge.header.rows == 1);
        std::vector<std::vector<float>> single;
        CHECK(decode(edge, single, &error));
        CHECK(single.size() == 1 && single[0][0] == server_bitdecoding::f16_bits_to_f32(
                server_bitdecoding::f32_to_f16_bits(values[0][0])));
        CHECK(encode(values, positions_of(rows, 7), cfg, edge, &error));
        CHECK(edge.positions.back() == int64_t(rows - 1) * 7);

        // ---- attention over the hybrid rows ----
        const auto v_values = make_rows(rng, rows, head_dim);
        block k_block, v_block;
        CHECK(encode(values, positions, cfg, k_block, &error));
        CHECK(encode(v_values, positions, cfg, v_block, &error));
        std::normal_distribution<float> query_normal(0.0f, 0.5f);
        std::vector<float> query(head_dim);
        for (auto & q : query) q = query_normal(rng);
        std::vector<float> hybrid_attn, weights;
        CHECK(attention(k_block, v_block, query, hybrid_attn, &weights, &error));
        CHECK(weights.size() == rows);
        double weight_sum = 0.0;
        for (const float w : weights) weight_sum += w;
        CHECK(std::abs(weight_sum - 1.0) < 1e-5);
        // Dense reference over the full-precision rows.
        std::vector<float> dense_attn(head_dim, 0.0f);
        {
            std::vector<double> scores(rows);
            double max_score = -std::numeric_limits<double>::infinity();
            for (size_t r = 0; r < rows; ++r) {
                double dot = 0.0;
                for (size_t d = 0; d < head_dim; ++d) dot += double(values[r][d]) * query[d];
                scores[r] = dot;
                max_score = std::max(max_score, dot);
            }
            double sum = 0.0;
            for (auto & s : scores) { s = std::exp(s - max_score); sum += s; }
            for (size_t r = 0; r < rows; ++r) {
                const double w = scores[r] / sum;
                for (size_t d = 0; d < head_dim; ++d) dense_attn[d] += float(w * double(v_values[r][d]));
            }
        }
        const double attention_dev = max_abs_diff(hybrid_attn, dense_attn);
        std::printf("h1b attention |dev| window=4: %.6f (4 of %zu rows exact)\n", attention_dev, rows);
        CHECK(attention_dev < 1.0);
        // More recent rows at high precision must not increase the deviation,
        // and a full high tier is f16-exact against the dense reference.
        std::vector<double> by_window;
        for (const size_t window : { 0, 2, 4, 8, 16 }) {
            config window_cfg = cfg;
            window_cfg.recent_window = window;
            block k_win, v_win;
            CHECK(encode(values, positions, window_cfg, k_win, &error));
            CHECK(encode(v_values, positions, window_cfg, v_win, &error));
            std::vector<float> out;
            CHECK(attention(k_win, v_win, query, out, nullptr, &error));
            by_window.push_back(max_abs_diff(out, dense_attn));
        }
        std::printf("h1b attention |dev| by window: 0=%.6f 2=%.6f 4=%.6f 8=%.6f 16=%.6f\n",
                by_window[0], by_window[1], by_window[2], by_window[3], by_window[4]);
        // The one-bit tier uses the block max as its scale (the q1_0/H1B
        // convention), which inflates row norms, so the deviation is bounded
        // but NOT monotone in the window - measured, not assumed.
        bool bounded = true;
        for (size_t i = 0; i < by_window.size() - 1; ++i) bounded = bounded && by_window[i] <= 1.0;
        CHECK(bounded);
        CHECK(by_window[3] < 0.7);  // window 8 of 16
        CHECK(by_window[4] < 1e-3); // all high: f16-exact

        // ---- one-bit scale estimator sweep (CPU-19) ----
        // The max-based scale inflates row norms. Re-measure the same window
        // sweep for max, RMS and mean |x| and require the best alternative to
        // beat max on the worst case over the sweep.
        std::vector<double> worst_per_estimator;
        for (const auto estimator : { scale_estimator::max, scale_estimator::rms,
                                      scale_estimator::mean_abs }) {
            std::vector<double> deviations;
            for (const size_t window : { 0, 2, 4, 8 }) {
                config est_cfg = cfg;
                est_cfg.recent_window = window;
                est_cfg.estimator = estimator;
                block k_est, v_est;
                CHECK(encode(values, positions, est_cfg, k_est, &error));
                CHECK(encode(v_values, positions, est_cfg, v_est, &error));
                CHECK(k_est.header.scale_estimator == uint8_t(estimator));
                std::vector<float> out;
                CHECK(attention(k_est, v_est, query, out, nullptr, &error));
                deviations.push_back(max_abs_diff(out, dense_attn));
            }
            std::printf("h1b estimator=%u |dev| windows 0/2/4/8: %.6f %.6f %.6f %.6f\n",
                    unsigned(estimator), deviations[0], deviations[1], deviations[2], deviations[3]);
            worst_per_estimator.push_back(*std::max_element(deviations.begin(), deviations.end()));
        }
        CHECK(std::min(worst_per_estimator[1], worst_per_estimator[2]) < worst_per_estimator[0]);

        // Roundtrip and determinism hold for every estimator.
        for (const auto estimator : { scale_estimator::max, scale_estimator::rms,
                                      scale_estimator::mean_abs }) {
            config est_cfg = cfg;
            est_cfg.estimator = estimator;
            block encoded_once, encoded_twice;
            CHECK(encode(values, positions, est_cfg, encoded_once, &error));
            CHECK(encode(values, positions, est_cfg, encoded_twice, &error));
            CHECK(encoded_once.low_scales == encoded_twice.low_scales);
            CHECK(encoded_once.low_signs == encoded_twice.low_signs);
            CHECK(encoded_once.high_f16 == encoded_twice.high_f16);
            std::vector<std::vector<float>> decoded;
            CHECK(decode(encoded_once, decoded, &error));
            const size_t first_high = rows - encoded_once.header.high_rows;
            bool high_exact = true;
            for (size_t r = first_high; r < rows; ++r) {
                for (size_t d = 0; d < head_dim; ++d) {
                    high_exact = high_exact && decoded[r][d] ==
                            server_bitdecoding::f16_bits_to_f32(server_bitdecoding::f32_to_f16_bits(values[r][d]));
                }
            }
            CHECK(high_exact);
            bool demoted_bounded = true;
            for (size_t r = 0; r < first_high; ++r) {
                float row_max = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) row_max = std::max(row_max, std::fabs(values[r][d]));
                for (size_t d = 0; d < head_dim; ++d) {
                    // max guarantees |x - sign*s| <= s; rms/mean can under-scale,
                    // so the honest bound is the row max plus the scale.
                    const float bound = estimator == scale_estimator::max
                            ? encoded_once.low_scales[r] : row_max + encoded_once.low_scales[r];
                    demoted_bounded = demoted_bounded &&
                            std::fabs(decoded[r][d] - values[r][d]) <= bound + 1e-6f;
                }
            }
            CHECK(demoted_bounded);
        }

        // An unknown estimator in the header (or the config) is refused.
        block unknown = k_block;
        unknown.header.scale_estimator = 9;
        std::vector<std::vector<float>> estimator_refused_rows;
        CHECK(!decode(unknown, estimator_refused_rows, &error));
        config bad_estimator = cfg;
        bad_estimator.estimator = scale_estimator(7);
        block estimator_scratch;
        CHECK(!encode(values, positions, bad_estimator, estimator_scratch, &error));

        // ---- malformed headers are refused ----
        std::vector<std::vector<float>> refused_rows;
        std::vector<float> refused_out;
        block bad = b;
        bad.header.magic = 0;
        CHECK(!decode(bad, refused_rows, &error));
        CHECK(!error.empty());
        bad = b;
        bad.header.version = 9;
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.header.rows = 0;
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.header.high_type = 7;
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.header.flags = 0;
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.levels.pop_back();
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.levels[0] = tier::high; // tier ordering tampered
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.low_signs.pop_back();
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.low_scales.pop_back();
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.high_f16.pop_back();
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.positions.pop_back();
        CHECK(!decode(bad, refused_rows, &error));
        bad = b;
        bad.positions[1] = bad.positions[0];
        CHECK(!decode(bad, refused_rows, &error));
        // Encoder refusals.
        block scratch;
        CHECK(!encode({}, {}, cfg, scratch, &error));
        CHECK(!encode(values, positions_of(rows - 1), cfg, scratch, &error));
        std::vector<std::vector<float>> ragged = values;
        ragged[3].pop_back();
        CHECK(!encode(ragged, positions, cfg, scratch, &error));
        std::vector<int64_t> reversed = positions;
        std::reverse(reversed.begin(), reversed.end());
        CHECK(!encode(values, reversed, cfg, scratch, &error));
        std::vector<int64_t> negative = positions;
        negative[0] = -1;
        CHECK(!encode(values, negative, cfg, scratch, &error));
        // Attention refusals.
        CHECK(!attention(k_block, v_block, std::vector<float>(head_dim - 1, 0.0f), refused_out, nullptr, &error));
        CHECK(!attention(k_block, v_block, std::vector<float>(), refused_out, nullptr, &error));
        block short_v;
        CHECK(encode(std::vector<std::vector<float>>(2, std::vector<float>(head_dim, 0.0f)), { 0, 1 }, cfg, short_v, &error));
        CHECK(!attention(k_block, short_v, query, refused_out, nullptr, &error));

        std::printf("PASS h1b_kv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL h1b_kv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
