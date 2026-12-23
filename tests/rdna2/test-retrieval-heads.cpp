// 1265 Retrieval heads first pure-math slice: per-head attention reference and
// the retrieval-head scorer. No model, no GPU.
#include "server-retrieval-heads.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_retrieval_heads;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static size_t q_index(size_t h, size_t t, size_t d, size_t hd, size_t nh) { return d + hd * (h + nh * t); }
static size_t kv_index(size_t c, size_t d, size_t hkv, size_t hd, size_t nkv) { return d + hd * (c + nkv * hkv); }
static size_t w_index(size_t h, size_t t, size_t c, size_t nkv, size_t nt) { return (h * nt + t) * nkv + c; }

int main() {
    try {
        std::string error;

        // ---- hand-computed reference: 1 head, head_dim 2, 2 KV rows ----
        {
            attention_shape shape;
            shape.n_head = shape.n_head_kv = 1;
            shape.head_dim = 2;
            shape.n_kv = 2;
            shape.n_tokens = 1;
            const std::vector<float> q = { 1, 0 };
            const std::vector<float> k = { 1, 0, 0, 1 }; // [d + hd*c]: row0 [1,0], row1 [0,1]
            const std::vector<float> v = { 1, 0, 0, 1 };
            std::vector<float> out(2, 0.0f), weights(2, 0.0f);
            CHECK(attention(q.data(), k.data(), v.data(), shape, out.data(), weights.data(), &error));
            // scores 1 and 0 -> softmax e/(1+e), 1/(1+e)
            const double p0 = std::exp(1.0) / (1.0 + std::exp(1.0));
            CHECK(std::abs(weights[0] - p0) < 1e-6);
            CHECK(std::abs(weights[1] - (1.0 - p0)) < 1e-6);
            CHECK(std::abs(out[0] - p0) < 1e-6);
            CHECK(std::abs(out[1] - (1.0 - p0)) < 1e-6);
        }

        // ---- GQA: query heads map to KV head h % n_head_kv ----
        {
            attention_shape shape;
            shape.n_head = 4;
            shape.n_head_kv = 2;
            shape.head_dim = 2;
            shape.n_kv = 2;
            shape.n_tokens = 1;
            std::vector<float> q(4 * 1 * 2), k(2 * 2 * 2), v(2 * 2 * 2);
            for (size_t h = 0; h < 4; ++h) { q[q_index(h, 0, 0, 2, 4)] = 1.0f; q[q_index(h, 0, 1, 2, 4)] = 0.0f; }
            // KV head 0: rows [1,0] and [0,1]; KV head 1: rows [0,2] and [2,0].
            k[kv_index(0, 0, 0, 2, 2)] = 1; k[kv_index(0, 1, 0, 2, 2)] = 0;
            k[kv_index(1, 0, 0, 2, 2)] = 0; k[kv_index(1, 1, 0, 2, 2)] = 1;
            k[kv_index(0, 0, 1, 2, 2)] = 0; k[kv_index(0, 1, 1, 2, 2)] = 2;
            k[kv_index(1, 0, 1, 2, 2)] = 2; k[kv_index(1, 1, 1, 2, 2)] = 0;
            for (size_t i = 0; i < v.size(); ++i) v[i] = float(i + 1);
            std::vector<float> out(4 * 1 * 2, 0.0f), weights(4 * 1 * 2, 0.0f);
            CHECK(attention(q.data(), k.data(), v.data(), shape, out.data(), weights.data(), &error));
            bool pairs_share = true;
            for (size_t c = 0; c < 2; ++c) {
                pairs_share = pairs_share && weights[w_index(0, 0, c, 2, 1)] == weights[w_index(2, 0, c, 2, 1)];
                pairs_share = pairs_share && weights[w_index(1, 0, c, 2, 1)] == weights[w_index(3, 0, c, 2, 1)];
            }
            CHECK(pairs_share);
            CHECK(weights[w_index(0, 0, 0, 2, 1)] != weights[w_index(1, 0, 0, 2, 1)]);
            // Hand-computed GQA: 2 query heads, 1 KV head, head_dim 1.
            attention_shape narrow;
            narrow.n_head = 2;
            narrow.n_head_kv = 1;
            narrow.head_dim = 1;
            narrow.n_kv = 2;
            narrow.n_tokens = 1;
            const std::vector<float> nq = { 1, 2 };
            const std::vector<float> nk = { 1, 0 };
            const std::vector<float> nv = { 3, 4 };
            std::vector<float> nout(2, 0.0f);
            CHECK(attention(nq.data(), nk.data(), nv.data(), narrow, nout.data(), nullptr, &error));
            const double p_h0 = std::exp(1.0) / (std::exp(1.0) + 1.0);
            const double p_h1 = std::exp(2.0) / (std::exp(2.0) + 1.0);
            CHECK(std::abs(nout[0] - (p_h0 * 3.0 + (1.0 - p_h0) * 4.0)) < 1e-5);
            CHECK(std::abs(nout[1] - (p_h1 * 3.0 + (1.0 - p_h1) * 4.0)) < 1e-5);
        }

        // ---- scorer ranks the sharp head first and classifies exactly it ----
        attention_shape shape;
        shape.n_head = 4;
        shape.n_head_kv = 4;
        shape.head_dim = 4;
        shape.n_kv = 8;
        shape.n_tokens = 1;
        std::vector<float> q(4 * 1 * 4, 0.0f), k(8 * 4 * 4, 0.0f), v(8 * 4 * 4, 0.0f);
        for (size_t h = 0; h < 4; ++h) q[q_index(h, 0, 0, 4, 4)] = 1.0f;
        for (size_t c = 0; c < 8; ++c) {
            for (size_t d = 0; d < 4; ++d) v[kv_index(c, d, 0, 4, 8)] = float(c) + float(d);
            k[kv_index(c, 0, 0, 4, 8)] = c == 3 ? 4.0f : 0.1f; // head 0: sharp on the needle
            k[kv_index(c, 0, 1, 4, 8)] = 1.0f;                 // head 1: uniform
            k[kv_index(c, 0, 2, 4, 8)] = c == 3 ? 1.5f : 1.0f; // head 2: moderate
            k[kv_index(c, 0, 3, 4, 8)] = 0.0f;                 // head 3: q orthogonal
            k[kv_index(c, 1, 3, 4, 8)] = 1.0f;
        }
        k[kv_index(3, 0, 3, 4, 8)] = -3.0f; // head 3: the needle is anti-aligned
        std::vector<float> out(4 * 1 * 4, 0.0f), weights(4 * 1 * 8, 0.0f);
        CHECK(attention(q.data(), k.data(), v.data(), shape, out.data(), weights.data(), &error));
        scorer_config scorer;
        scorer.needle_token = 3;
        scorer.query_token = 0;
        scorer.needle_threshold = 0.5;
        std::vector<head_score> scores;
        CHECK(score_heads(weights, shape, scorer, scores, &error));
        CHECK(scores.size() == 4);
        const auto order = rank_heads(scores);
        CHECK(order.size() == 4 && order[0] == 0); // the sharp head is first
        size_t classified = 0;
        for (const auto & score : scores) if (score.retrieval_like) ++classified;
        CHECK(classified == 1 && scores[0].retrieval_like);
        CHECK(scores[0].needle_weight > 0.8);
        CHECK(scores[0].entropy < scores[1].entropy); // sharper than the uniform head
        CHECK(std::abs(scores[1].entropy - 1.0) < 1e-6); // uniform is maximal entropy
        CHECK(scores[1].needle_rank == 0 || scores[1].needle_weight < 0.2);
        CHECK(scores[0].needle_rank == 0);
        CHECK(scores[0].kv_head == 0);
        CHECK(std::abs(scores[0].needle_weight + scores[0].distractor_mass - 1.0) < 1e-12);

        // ---- determinism ----
        std::vector<float> out_again(4 * 1 * 4, 0.0f), weights_again(4 * 1 * 8, 0.0f);
        CHECK(attention(q.data(), k.data(), v.data(), shape, out_again.data(), weights_again.data(), &error));
        CHECK(out_again == out && weights_again == weights);
        std::vector<head_score> scores_again;
        CHECK(score_heads(weights, shape, scorer, scores_again, &error));
        CHECK(rank_heads(scores_again) == order);

        // ---- edge cases ----
        {
            // One head and a single KV row: entropy is 0 by definition.
            attention_shape one;
            one.n_head = one.n_head_kv = 1;
            one.head_dim = 2;
            one.n_kv = 1;
            one.n_tokens = 1;
            const std::vector<float> oq = { 1, 1 }, ok = { 1, 1 }, ov = { 2, 2 };
            std::vector<float> oout(2), oweights(1);
            CHECK(attention(oq.data(), ok.data(), ov.data(), one, oout.data(), oweights.data(), &error));
            CHECK(oweights[0] == 1.0f);
            scorer_config one_scorer;
            std::vector<head_score> one_scores;
            CHECK(score_heads(oweights, one, one_scorer, one_scores, &error));
            CHECK(one_scores.size() == 1 && one_scores[0].entropy == 0.0);
            CHECK(one_scores[0].retrieval_like); // the only token takes all the mass
            // Zero needle mass: the needle is never attended.
            scorer_config missed;
            missed.needle_token = 3;
            missed.needle_threshold = 0.5;
            std::vector<head_score> missed_scores;
            CHECK(score_heads(weights, shape, missed, missed_scores, &error));
            CHECK(!missed_scores[3].retrieval_like);
            CHECK(missed_scores[3].needle_weight < 0.05);
        }

        // ---- invalid inputs are refused ----
        {
            attention_shape bad = shape;
            bad.n_head = 0;
            std::vector<float> refused_out(4 * 1 * 4);
            CHECK(!attention(q.data(), k.data(), v.data(), bad, refused_out.data(), nullptr, &error));
            CHECK(!error.empty());
            bad = shape;
            bad.head_dim = 0;
            CHECK(!attention(q.data(), k.data(), v.data(), bad, refused_out.data(), nullptr, &error));
            bad = shape;
            bad.n_kv = 0;
            CHECK(!attention(q.data(), k.data(), v.data(), bad, refused_out.data(), nullptr, &error));
            bad = shape;
            bad.n_head = 3; // not a multiple of 2... set kv 2
            bad.n_head_kv = 2;
            CHECK(!attention(q.data(), k.data(), v.data(), bad, refused_out.data(), nullptr, &error));
            CHECK(!attention(nullptr, k.data(), v.data(), shape, refused_out.data(), nullptr, &error));
            std::vector<head_score> refused_scores;
            scorer_config bad_scorer = scorer;
            bad_scorer.needle_token = 99;
            CHECK(!score_heads(weights, shape, bad_scorer, refused_scores, &error));
            bad_scorer = scorer;
            bad_scorer.query_token = 5;
            CHECK(!score_heads(weights, shape, bad_scorer, refused_scores, &error));
            bad_scorer = scorer;
            bad_scorer.needle_threshold = 1.5;
            CHECK(!score_heads(weights, shape, bad_scorer, refused_scores, &error));
            std::vector<float> short_weights(weights.begin(), weights.end() - 1);
            CHECK(!score_heads(short_weights, shape, scorer, refused_scores, &error));
        }

        std::printf("PASS retrieval_heads checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL retrieval_heads checks=%u: %s\n", checks, e.what());
        return 1;
    }
}

