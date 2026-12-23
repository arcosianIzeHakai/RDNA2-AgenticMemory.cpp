#include "server-retrieval-heads.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace server_retrieval_heads {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

bool valid_shape(const attention_shape & shape, std::string * error) {
    if (shape.n_head == 0) return fail(error, "no query heads");
    if (shape.n_head_kv == 0) return fail(error, "no KV heads");
    if (shape.n_head % shape.n_head_kv != 0) return fail(error, "query heads must be a multiple of KV heads");
    if (shape.head_dim == 0) return fail(error, "no head_dim");
    if (shape.n_kv == 0) return fail(error, "no KV tokens");
    if (shape.n_tokens == 0) return fail(error, "no query tokens");
    return true;
}

} // namespace

bool attention(const float * q, const float * k, const float * v, const attention_shape & shape,
        float * out, float * weights, std::string * error) {
    if (!valid_shape(shape, error)) return false;
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        return fail(error, "null tensor");
    }
    const size_t head_dim = shape.head_dim;
    const size_t n_head = shape.n_head;
    const size_t n_head_kv = shape.n_head_kv;
    const size_t n_kv = shape.n_kv;
    const size_t n_tokens = shape.n_tokens;
    std::vector<double> scores(n_kv, 0.0);
    for (size_t h = 0; h < n_head; ++h) {
        const size_t kh = h % n_head_kv;
        for (size_t t = 0; t < n_tokens; ++t) {
            const float * q_row = q + head_dim * (h + n_head * t);
            double max_score = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < n_kv; ++c) {
                const float * k_row = k + head_dim * (c + n_kv * kh);
                double dot = 0.0;
                for (size_t d = 0; d < head_dim; ++d) dot += double(q_row[d]) * double(k_row[d]);
                scores[c] = dot;
                max_score = std::max(max_score, dot);
            }
            double sum = 0.0;
            for (auto & score : scores) {
                score = std::exp(score - max_score);
                sum += score;
            }
            float * out_row = out + head_dim * (h + n_head * t);
            for (size_t d = 0; d < head_dim; ++d) out_row[d] = 0.0f;
            for (size_t c = 0; c < n_kv; ++c) {
                const double p = sum > 0.0 ? scores[c] / sum : 0.0;
                if (weights) weights[(h * n_tokens + t) * n_kv + c] = float(p);
                const float * v_row = v + head_dim * (c + n_kv * kh);
                for (size_t d = 0; d < head_dim; ++d) out_row[d] += float(p * double(v_row[d]));
            }
        }
    }
    return true;
}

bool score_heads(const std::vector<float> & weights, const attention_shape & shape,
        const scorer_config & cfg, std::vector<head_score> & out, std::string * error) {
    out.clear();
    if (!valid_shape(shape, error)) return false;
    if (cfg.needle_token >= shape.n_kv) return fail(error, "needle token out of range");
    if (cfg.query_token >= shape.n_tokens) return fail(error, "query token out of range");
    if (!(cfg.needle_threshold >= 0.0 && cfg.needle_threshold <= 1.0)) {
        return fail(error, "threshold must be in [0, 1]");
    }
    if (weights.size() != size_t(shape.n_head) * shape.n_tokens * shape.n_kv) {
        return fail(error, "weights size mismatch");
    }
    const double log_kv = shape.n_kv > 1 ? std::log(double(shape.n_kv)) : 0.0;
    for (uint32_t h = 0; h < shape.n_head; ++h) {
        const float * row = weights.data() + (size_t(h) * shape.n_tokens + cfg.query_token) * shape.n_kv;
        head_score score;
        score.head = h;
        score.kv_head = h % shape.n_head_kv;
        score.needle_weight = double(row[cfg.needle_token]);
        score.distractor_mass = 1.0 - score.needle_weight;
        double entropy = 0.0;
        for (uint32_t c = 0; c < shape.n_kv; ++c) {
            const double p = row[c];
            if (p > 0.0) entropy -= p * std::log(p);
        }
        score.entropy = log_kv > 0.0 ? entropy / log_kv : 0.0;
        uint32_t rank = 0;
        for (uint32_t c = 0; c < shape.n_kv; ++c) {
            if (row[c] > row[cfg.needle_token]) ++rank;
        }
        score.needle_rank = rank;
        score.retrieval_like = score.needle_weight >= cfg.needle_threshold;
        out.push_back(score);
    }
    return true;
}

std::vector<uint32_t> rank_heads(const std::vector<head_score> & scores) {
    std::vector<uint32_t> order(scores.size());
    for (uint32_t i = 0; i < scores.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const head_score & sa = scores[a];
        const head_score & sb = scores[b];
        if (sa.retrieval_like != sb.retrieval_like) return sa.retrieval_like;
        if (sa.needle_weight != sb.needle_weight) return sa.needle_weight > sb.needle_weight;
        if (sa.entropy != sb.entropy) return sa.entropy < sb.entropy;
        return sa.head < sb.head;
    });
    return order;
}

} // namespace server_retrieval_heads
