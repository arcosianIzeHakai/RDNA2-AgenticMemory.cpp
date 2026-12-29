#include "bitplane.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace server_bitplane {

namespace {
int8_t top_bits(int8_t value, int bits) {
    if (bits >= 8) return value;
    // Symmetric magnitude truncation with rounding: the sign is preserved and
    // small values become exactly zero (the ones the draft can skip).
    const int magnitude = value < 0 ? -int(value) : int(value);
    const int rounded = (magnitude + (1 << (7 - bits))) >> (8 - bits);
    return int8_t(value < 0 ? -rounded : rounded);
}
} // namespace

std::vector<int8_t> high_plane(const int8_t * values, size_t n, int bits) {
    if (values == nullptr || bits < 1 || bits > 8) {
        throw std::invalid_argument("high_plane needs values and 1..8 bits");
    }
    std::vector<int8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = top_bits(values[i], bits);
    return out;
}

double exact_dot(const int8_t * a, const int8_t * b, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += double(a[i]) * double(b[i]);
    return sum;
}

double draft_dot(const int8_t * a, const int8_t * b, size_t n, int bits, size_t * skipped) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8) {
        throw std::invalid_argument("draft_dot needs values and 1..8 bits");
    }
    double sum = 0.0;
    size_t skip = 0;
    for (size_t i = 0; i < n; ++i) {
        const int8_t pa = top_bits(a[i], bits);
        const int8_t pb = top_bits(b[i], bits);
        if (pa == 0 || pb == 0) {
            ++skip;
            continue;
        }
        sum += double(pa) * double(pb);
    }
    // The plane values are the high bits of the originals: rescale the product
    // sum back to the original magnitude (2 bits lost per omitted plane).
    if (bits < 8) sum *= double(uint64_t(1) << (2 * (8 - bits)));
    if (skipped) *skipped = skip;
    return sum;
}

std::vector<float> block_scales(const int8_t * values, size_t n, int bits, size_t block) {
    if (values == nullptr || bits < 1 || bits > 8 || block == 0) {
        throw std::invalid_argument("block_scales needs values, 1..8 bits and a block size");
    }
    const size_t blocks = (n + block - 1) / block;
    std::vector<float> out(blocks, 0.0f);
    for (size_t b = 0; b < blocks; ++b) {
        const size_t begin = b * block;
        const size_t end = std::min(n, begin + block);
        double numerator = 0.0;
        double denominator = 0.0;
        for (size_t i = begin; i < end; ++i) {
            const int8_t plane = top_bits(values[i], bits);
            numerator += double(values[i]) * double(plane);
            denominator += double(plane) * double(plane);
        }
        out[b] = denominator > 0.0 ? float(numerator / denominator) : 0.0f;
    }
    return out;
}

double draft_dot_scaled(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        const std::vector<float> & scale_a, const std::vector<float> & scale_b, size_t * skipped) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0 ||
            scale_a.size() != (n + block - 1) / block || scale_b.size() != (n + block - 1) / block) {
        throw std::invalid_argument("draft_dot_scaled needs matching values, scales and block size");
    }
    double sum = 0.0;
    size_t skip = 0;
    const size_t blocks = scale_a.size();
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        double partial = 0.0;
        for (size_t i = begin; i < end; ++i) {
            const int8_t pa = top_bits(a[i], bits);
            const int8_t pb = top_bits(b[i], bits);
            if (pa == 0 || pb == 0) {
                ++skip;
                continue;
            }
            partial += double(pa) * double(pb);
        }
        sum += partial * double(scale_a[blk]) * double(scale_b[blk]);
    }
    if (skipped) *skipped = skip;
    return sum;
}

double draft_dot_mixed(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        size_t exact_blocks, const std::vector<float> & scale_a, const std::vector<float> & scale_b,
        size_t * skipped) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0 ||
            scale_a.size() != (n + block - 1) / block || scale_b.size() != scale_a.size()) {
        throw std::invalid_argument("draft_dot_mixed needs matching values, scales and block size");
    }
    const size_t blocks = scale_a.size();
    exact_blocks = std::min(exact_blocks, blocks);
    // Pass 1: per-block plane product and estimated contribution. (Ranking by
    // residual energy was measured and was worse and still non-monotone - see
    // the subagent report - so the contribution proxy stays.)
    std::vector<double> partial(blocks, 0.0);
    std::vector<double> contribution(blocks, 0.0);
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        for (size_t i = begin; i < end; ++i) {
            const int8_t pa = top_bits(a[i], bits);
            const int8_t pb = top_bits(b[i], bits);
            if (pa == 0 || pb == 0) continue;
            partial[blk] += double(pa) * double(pb);
        }
        contribution[blk] = std::fabs(partial[blk] * double(scale_a[blk]) * double(scale_b[blk]));
    }
    std::vector<size_t> order(blocks);
    for (size_t i = 0; i < blocks; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + exact_blocks, order.end(),
            [&](size_t l, size_t r) { return contribution[l] > contribution[r]; });
    std::vector<uint8_t> exact(blocks, 0);
    for (size_t i = 0; i < exact_blocks; ++i) exact[order[i]] = 1;
    // Pass 2: exact for the chosen blocks, scaled planes elsewhere.
    double sum = 0.0;
    size_t skip = 0;
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        if (exact[blk]) {
            for (size_t i = begin; i < end; ++i) sum += double(a[i]) * double(b[i]);
        } else {
            sum += partial[blk] * double(scale_a[blk]) * double(scale_b[blk]);
            for (size_t i = begin; i < end; ++i) {
                if (top_bits(a[i], bits) == 0 || top_bits(b[i], bits) == 0) ++skip;
            }
        }
    }
    if (skipped) *skipped = skip;
    return sum;
}

std::vector<double> calibrate_block_errors(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0) {
        throw std::invalid_argument("calibrate_block_errors needs values, 1..8 bits and a block size");
    }
    const size_t blocks = (n + block - 1) / block;
    std::vector<double> out(blocks, 0.0);
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        double exact = 0.0;
        double scaled = 0.0;
        double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0;
        for (size_t i = begin; i < end; ++i) {
            const int8_t pa = top_bits(a[i], bits);
            const int8_t pb = top_bits(b[i], bits);
            exact += double(a[i]) * double(b[i]);
            scaled += double(pa) * double(pb);
            sum_a += double(a[i]) * double(pa);
            sum_aa += double(pa) * double(pa);
            sum_b += double(b[i]) * double(pb);
            sum_bb += double(pb) * double(pb);
        }
        const double sa = sum_aa > 0.0 ? sum_a / sum_aa : 0.0;
        const double sb = sum_bb > 0.0 ? sum_b / sum_bb : 0.0;
        out[blk] = std::fabs(exact - scaled * sa * sb);
    }
    return out;
}

calibration_reuser::calibration_reuser(config cfg) : cfg_(cfg) {
    if (cfg_.period == 0 || !(cfg_.drift_bound >= 0.0)) {
        throw std::invalid_argument("invalid calibration reuse configuration");
    }
}

double calibration_reuser::drift(const std::vector<double> & previous, const std::vector<double> & fresh) {
    if (previous.empty() || previous.size() != fresh.size()) return 0.0;
    double changed = 0.0;
    double base = 0.0;
    for (size_t i = 0; i < previous.size(); ++i) {
        changed += std::fabs(fresh[i] - previous[i]);
        base += std::fabs(previous[i]);
    }
    return base > 0.0 ? changed / base : 0.0;
}

bool calibration_reuser::needs_recalibration(size_t position, const std::vector<double> & fresh_error) const {
    if (!has_ranking_) return true;
    if (position % cfg_.period == 0) return true;
    return drift(ranking_, fresh_error) > cfg_.drift_bound;
}

void calibration_reuser::commit(const std::vector<double> & fresh_error) {
    ranking_ = fresh_error;
    has_ranking_ = true;
    ++reranks_;
}

namespace {
float half_to_float(uint16_t half) {
    const uint32_t sign = uint32_t(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x3ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x3ffu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float out = 0.0f;
    static_assert(sizeof(out) == sizeof(bits), "float must be 32 bits");
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
} // namespace

bool q8_binding::bind(const void * data, size_t n_elements, std::string * error) {
    if (data == nullptr || n_elements == 0 || n_elements % block != 0) {
        if (error) *error = "Q8_0 binding needs a non-empty multiple of 32 values";
        return false; // the previous binding stays valid
    }
    const auto * bytes = static_cast<const uint8_t *>(data);
    const size_t blocks = n_elements / block;
    std::vector<int8_t> values(n_elements);
    std::vector<float> scales(blocks);
    for (size_t blk = 0; blk < blocks; ++blk) {
        const uint8_t * source = bytes + blk * block_bytes;
        uint16_t half = 0;
        std::memcpy(&half, source, sizeof(half));
        scales[blk] = half_to_float(half);
        std::memcpy(values.data() + blk * block, source + 2, block);
    }
    values_ = std::move(values);
    scales_ = std::move(scales);
    return true;
}

acceptance_stats verify_draft(const std::vector<int32_t> & draft, const std::vector<int32_t> & target) {
    acceptance_stats stats;
    stats.proposed = draft.size();
    stats.steps = draft.empty() ? 0 : 1;
    for (size_t i = 0; i < draft.size(); ++i) {
        // The target's continuation must contain the drafted token at the same
        // offset; a shorter target rejects the rest.
        if (i >= target.size() || target[i] != draft[i]) break;
        ++stats.accepted;
    }
    return stats;
}

void acceptance_tracker::record(const std::vector<int32_t> & draft, const std::vector<int32_t> & target) {
    const acceptance_stats step = verify_draft(draft, target);
    total_.proposed += step.proposed;
    total_.accepted += step.accepted;
    total_.steps += step.steps;
}

double draft_receipt::tok_per_sec_without() const {
    if (target_ms <= 0.0) return 0.0;
    // Without a draft each verification forward yields exactly one token.
    return double(acceptance.steps) * 1000.0 / target_ms;
}

double draft_receipt::tok_per_sec_with() const {
    const double elapsed = draft_ms + target_ms;
    if (elapsed <= 0.0) return 0.0;
    return (double(acceptance.accepted) + double(acceptance.steps)) * 1000.0 / elapsed;
}

std::string draft_receipt::to_json() const {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer),
            "{\"proposed\":%zu,\"accepted\":%zu,\"steps\":%zu,\"acceptance_rate\":%.6f,"
            "\"mean_accepted_length\":%.6f,\"draft_ms\":%.3f,\"target_ms\":%.3f,"
            "\"tok_per_sec_without\":%.3f,\"tok_per_sec_with\":%.3f}",
            acceptance.proposed, acceptance.accepted, acceptance.steps,
            acceptance.acceptance_rate(), acceptance.mean_accepted_length(),
            draft_ms, target_ms, tok_per_sec_without(), tok_per_sec_with());
    return std::string(buffer);
}

std::vector<int32_t> bitplane_top_candidates(const float * logits, size_t n_vocab, size_t k) {
    std::vector<int32_t> out;
    if (logits == nullptr || n_vocab == 0 || k == 0) {
        return out;
    }
    k = std::min(k, n_vocab);
    std::vector<int32_t> ids(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) ids[i] = int32_t(i);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
            [&](int32_t l, int32_t r) {
                return logits[l] != logits[r] ? logits[l] > logits[r] : l < r;
            });
    out.assign(ids.begin(), ids.begin() + k);
    return out;
}

std::vector<uint32_t> bitplane_propose_chain(
        const std::vector<float> & hidden, const void * rows, size_t n_rows,
        size_t n_embd, size_t max_tokens, size_t block, int bits,
        size_t exact_blocks, bool normalize) {
    std::vector<uint32_t> out;
    if (rows == nullptr || hidden.size() != n_embd || n_rows == 0 || max_tokens == 0 ||
            n_embd == 0 || n_embd % 32 != 0) {
        return out;
    }
    std::vector<int32_t> candidates(n_rows);
    for (size_t i = 0; i < n_rows; ++i) candidates[i] = int32_t(i);
    const size_t row_bytes = (n_embd / 32) * 34;
    const auto * bytes = static_cast<const uint8_t *>(rows);
    std::vector<float> activation = hidden;
    for (size_t step = 0; step < max_tokens; ++step) {
        const auto choice = bitplane_select_candidate(activation, rows, n_rows, n_embd,
                candidates, block, bits, exact_blocks, normalize);
        if (choice.token < 0) break;
        const uint32_t picked = uint32_t(choice.token);
        if (std::find(out.begin(), out.end(), picked) != out.end()) break; // loop guard
        out.push_back(picked);
        // Chain: the chosen row becomes the next activation.
        const uint8_t * row = bytes + size_t(picked) * row_bytes;
        activation.assign(n_embd, 0.0f);
        for (size_t blk = 0; blk < n_embd / 32; ++blk) {
            const int8_t * values = reinterpret_cast<const int8_t *>(row + blk * 34 + 2);
            for (size_t i = 0; i < 32; ++i) activation[blk * 32 + i] = float(values[i]);
        }
    }
    return out;
}

double draft_dot_normalized(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0) {
        throw std::invalid_argument("draft_dot_normalized needs values, 1..8 bits and a block size");
    }
    double total = 0.0;
    for (size_t begin = 0; begin < n; begin += block) {
        const size_t end = std::min(n, begin + block);
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = begin; i < end; ++i) {
            const double pa = double(top_bits(a[i], bits));
            const double pb = double(top_bits(b[i], bits));
            ab += pa * pb;
            aa += pa * pa;
            bb += pb * pb;
        }
        if (aa > 0.0 && bb > 0.0) total += ab / std::sqrt(aa * bb);
    }
    return total;
}

candidate_choice bitplane_select_candidate(
        const std::vector<float> & hidden,
        const void * output_rows, size_t n_vocab, size_t n_embd,
        const std::vector<int32_t> & candidates,
        size_t block, int bits, size_t exact_blocks, bool normalize) {
    candidate_choice best;
    // Refused, never copied past: a hidden vector of another width cannot be
    // projected onto these rows.
    if (output_rows == nullptr || hidden.size() != n_embd || n_embd == 0 || n_embd % 32 != 0 ||
            candidates.empty() || n_vocab == 0) {
        return best;
    }
    // Quantize the activation to int8 (symmetric, bounded).
    float max_abs = 0.0f;
    for (float value : hidden) max_abs = std::max(max_abs, std::fabs(value));
    const float scale = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
    std::vector<int8_t> activation(n_embd);
    for (size_t i = 0; i < n_embd; ++i) {
        activation[i] = int8_t(std::max(-127.0f, std::min(127.0f, hidden[i] * scale)));
    }
    const size_t row_bytes = (n_embd / 32) * 34;
    const auto * bytes = static_cast<const uint8_t *>(output_rows);
    for (const int32_t token : candidates) {
        if (token < 0 || size_t(token) >= n_vocab) continue;
        q8_binding binding;
        if (!binding.bind(bytes + size_t(token) * row_bytes, n_embd, nullptr)) continue;
        double score = 0.0;
        if (normalize) {
            // Calibrated per block: a raw dot favors rows with large scales.
            score = draft_dot_normalized(activation.data(), binding.values(), n_embd, bits, block);
        } else {
            draft_context context(block, bits, exact_blocks);
            context.bind_weights(binding.values(), n_embd);
            score = context.draft(activation.data(), n_embd, nullptr, nullptr);
        }
        if (best.token < 0 || score > best.score) {
            best.token = token;
            best.score = score;
        }
    }
    return best;
}

draft_context::draft_context(size_t block, int bits, size_t exact_blocks, calibration_reuse_config reuse)
    : block_(block), bits_(bits), exact_blocks_(exact_blocks), reuser_(reuse) {
    if (block_ == 0 || bits_ < 1 || bits_ > 8) {
        throw std::invalid_argument("invalid draft context configuration");
    }
}

void draft_context::bind_weights(const int8_t * weight, size_t n) {
    if (weight == nullptr || n == 0 || n % block_ != 0) {
        throw std::invalid_argument("draft context needs a weight row aligned to the block size");
    }
    weight_ = weight;
    n_ = n;
    scale_weight_ = block_scales(weight, n, bits_, block_);
    positions_ = 0;
}

double draft_context::draft(const int8_t * activation, size_t n, size_t * skipped, bool * recalibrated) {
    if (weight_ == nullptr || n != n_) {
        throw std::invalid_argument("draft context is not bound to a weight row of this size");
    }
    if (activation == nullptr) {
        throw std::invalid_argument("draft context needs an activation");
    }
    const auto fresh = calibrate_block_errors_subsampled(weight_, activation, n, bits_, block_, 4);
    const bool refresh = reuser_.needs_recalibration(positions_, fresh);
    if (refresh) reuser_.commit(fresh);
    const auto scale_activation = block_scales(activation, n, bits_, block_);
    const double result = draft_dot_calibrated(weight_, activation, n, bits_, block_, exact_blocks_,
            scale_weight_, scale_activation, reuser_.ranking(), skipped);
    ++positions_;
    if (recalibrated) *recalibrated = refresh;
    return result;
}

std::vector<double> calibrate_block_errors_subsampled(const int8_t * a, const int8_t * b, size_t n,
        int bits, size_t block, size_t stride) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0 || stride == 0) {
        throw std::invalid_argument("subsampled calibration needs values, 1..8 bits, a block and a stride");
    }
    const size_t blocks = (n + block - 1) / block;
    std::vector<double> out(blocks, 0.0);
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        double exact = 0.0, scaled = 0.0, sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0;
        size_t used = 0;
        for (size_t i = begin; i < end; i += stride) {
            const int8_t pa = top_bits(a[i], bits);
            const int8_t pb = top_bits(b[i], bits);
            exact += double(a[i]) * double(b[i]);
            scaled += double(pa) * double(pb);
            sum_a += double(a[i]) * double(pa);
            sum_aa += double(pa) * double(pa);
            sum_b += double(b[i]) * double(pb);
            sum_bb += double(pb) * double(pb);
            ++used;
        }
        const double sa = sum_aa > 0.0 ? sum_a / sum_aa : 0.0;
        const double sb = sum_bb > 0.0 ? sum_b / sum_bb : 0.0;
        // Scale the sampled error back to the full block.
        out[blk] = used == 0 ? 0.0 : std::fabs(exact - scaled * sa * sb) * double(block) / double(used);
    }
    return out;
}

double draft_dot_calibrated(const int8_t * a, const int8_t * b, size_t n, int bits, size_t block,
        size_t exact_blocks, const std::vector<float> & scale_a, const std::vector<float> & scale_b,
        const std::vector<double> & block_error, size_t * skipped) {
    if (a == nullptr || b == nullptr || bits < 1 || bits > 8 || block == 0 ||
            scale_a.size() != (n + block - 1) / block || scale_b.size() != scale_a.size() ||
            block_error.size() != scale_a.size()) {
        throw std::invalid_argument("draft_dot_calibrated needs matching values, scales, errors and block size");
    }
    const size_t blocks = scale_a.size();
    exact_blocks = std::min(exact_blocks, blocks);
    std::vector<double> partial(blocks, 0.0);
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        for (size_t i = begin; i < end; ++i) {
            const int8_t pa = top_bits(a[i], bits);
            const int8_t pb = top_bits(b[i], bits);
            if (pa == 0 || pb == 0) continue;
            partial[blk] += double(pa) * double(pb);
        }
    }
    std::vector<size_t> order(blocks);
    for (size_t i = 0; i < blocks; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + exact_blocks, order.end(),
            [&](size_t l, size_t r) { return block_error[l] > block_error[r]; });
    std::vector<uint8_t> exact(blocks, 0);
    for (size_t i = 0; i < exact_blocks; ++i) exact[order[i]] = 1;
    double sum = 0.0;
    size_t skip = 0;
    for (size_t blk = 0; blk < blocks; ++blk) {
        const size_t begin = blk * block;
        const size_t end = std::min(n, begin + block);
        if (exact[blk]) {
            for (size_t i = begin; i < end; ++i) sum += double(a[i]) * double(b[i]);
        } else {
            sum += partial[blk] * double(scale_a[blk]) * double(scale_b[blk]);
            for (size_t i = begin; i < end; ++i) {
                if (top_bits(a[i], bits) == 0 || top_bits(b[i], bits) == 0) ++skip;
            }
        }
    }
    if (skipped) *skipped = skip;
    return sum;
}

} // namespace server_bitplane
