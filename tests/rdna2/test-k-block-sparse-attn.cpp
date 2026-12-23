// 1112 - block-sparse attention read path: the reference masked attention kernel
// reads only the selected blocks, stays causal, matches an independent dense
// reference when every causal block is selected, and shows the kernel-level
// crossover (neutral at short depth, wins at long depth). No model, no GPU.

#include "llama-block-sparse.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct layout {
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_kv;
    uint32_t n_tokens;
};

size_t q_size(const layout & L) { return (size_t) L.head_dim * L.n_head * L.n_tokens; }
size_t kv_size(const layout & L) { return (size_t) L.head_dim * L.n_kv * L.n_head_kv; }

std::vector<float> random_data(size_t n, std::mt19937 & rng, float scale = 1.0f) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (auto & x : out) {
        x = dist(rng);
    }
    return out;
}

// Independent dense causal attention reference: two-pass softmax in double.
std::vector<float> dense_reference(const layout & L, const std::vector<float> & q,
                                   const std::vector<float> & k, const std::vector<float> & v,
                                   const std::vector<llama_pos> & pos) {
    std::vector<float> out(q_size(L), 0.0f);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        const uint32_t n_causal = std::min<uint32_t>(L.n_kv, (uint32_t) std::max<llama_pos>(pos[t], 0) + 1);
        for (uint32_t h = 0; h < L.n_head; ++h) {
            const uint32_t kh = h % L.n_head_kv;
            const float * qh = q.data() + (size_t(h) * L.n_tokens + t) * L.head_dim;
            std::vector<double> logits(L.n_kv, -std::numeric_limits<double>::infinity());
            double m = -std::numeric_limits<double>::infinity();
            for (uint32_t c = 0; c < n_causal; ++c) {
                const float * kc = k.data() + (size_t(kh) * L.n_kv + c) * L.head_dim;
                double dot = 0.0;
                for (uint32_t d = 0; d < L.head_dim; ++d) {
                    dot += (double) qh[d] * (double) kc[d];
                }
                logits[c] = dot;
                m = std::max(m, dot);
            }
            double l = 0.0;
            for (uint32_t c = 0; c < n_causal; ++c) {
                l += std::exp(logits[c] - m);
            }
            float * oh = out.data() + (size_t(h) * L.n_tokens + t) * L.head_dim;
            for (uint32_t c = 0; c < n_causal; ++c) {
                const double w = std::exp(logits[c] - m) / l;
                const float * vc = v.data() + (size_t(kh) * L.n_kv + c) * L.head_dim;
                for (uint32_t d = 0; d < L.head_dim; ++d) {
                    oh[d] += (float) (w * (double) vc[d]);
                }
            }
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "size mismatch");
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

// Every causal block selected is the dense causal read.
void test_all_blocks_matches_dense() {
    const layout L = { 4, 2, 32, 96, 7 };
    std::mt19937 rng(1234);
    const auto q = random_data(q_size(L), rng);
    const auto k = random_data(kv_size(L), rng);
    const auto v = random_data(kv_size(L), rng);
    std::vector<llama_pos> pos(L.n_tokens);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        pos[t] = (llama_pos) (13 * t + 5); // non-contiguous positions
    }
    llama_block_sparse_config cfg;
    cfg.block_size = 16;
    cfg.top_k_blocks = 0; // no score limit: every causal block
    std::vector<float> out(q_size(L));
    std::vector<uint64_t> rows(L.n_tokens, 0);
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), nullptr, cfg, out.data(), rows.data());

    const auto ref = dense_reference(L, q, k, v, pos);
    const float diff = max_abs_diff(out, ref);
    require(diff < 1e-5f, "all-blocks selection differs from the dense reference: " + std::to_string(diff));
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        require(rows[t] == pos[t] + 1, "all-blocks selection reads exactly the causal cells");
    }

    // 1112 - the env-gated dispatch: off by default, and when enabled with
    // every causal block selected it is the same read as dense attention on
    // this short sequence.
    set_env("GGML_BLOCK_SPARSE", "");
    require(!llama_block_sparse_dispatch_enabled(), "block-sparse dispatch is on by default");
    std::vector<float> dispatched(q_size(L));
    llama_block_sparse_attn_dispatch(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
            L.n_kv, L.n_tokens, pos.data(), nullptr, cfg, dispatched.data(), nullptr);
    require(max_abs_diff(dispatched, ref) < 1e-5f, "gate-off dispatch is not the dense read");
    set_env("GGML_BLOCK_SPARSE", "1");
    require(llama_block_sparse_dispatch_enabled(), "GGML_BLOCK_SPARSE=1 did not enable the dispatch");
    llama_block_sparse_attn_dispatch(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
            L.n_kv, L.n_tokens, pos.data(), nullptr, cfg, dispatched.data(), nullptr);
    require(max_abs_diff(dispatched, ref) < 1e-5f,
            "gated block-sparse dispatch differs from dense on a short sequence");
    // A tight budget actually reads fewer cells through the same dispatch.
    llama_block_sparse_config tight = cfg;
    tight.top_k_blocks = 1;
    tight.local_blocks = 0;
    std::vector<uint64_t> tight_rows(L.n_tokens, 0);
    llama_block_sparse_attn_dispatch(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
            L.n_kv, L.n_tokens, pos.data(), nullptr, tight, dispatched.data(), tight_rows.data());
    uint64_t dense_rows = 0, sparse_rows = 0;
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        dense_rows += rows[t];
        sparse_rows += tight_rows[t];
    }
    require(sparse_rows < dense_rows, "a tight block budget did not reduce the cells read");
    set_env("GGML_BLOCK_SPARSE", "0");
    require(!llama_block_sparse_dispatch_enabled(), "GGML_BLOCK_SPARSE=0 did not disable the dispatch");
}

// An unselected block is never read: poisoning it with NaN changes nothing.
void test_unselected_blocks_are_never_read() {
    const layout L = { 2, 1, 16, 128, 3 };
    std::mt19937 rng(99);
    auto q = random_data(q_size(L), rng);
    auto k = random_data(kv_size(L), rng);
    auto v = random_data(kv_size(L), rng);
    std::vector<llama_pos> pos = { 100, 120, 127 };

    llama_block_sparse_config cfg;
    cfg.block_size   = 16;
    cfg.top_k_blocks = 2;
    cfg.local_blocks = 1;

    const uint32_t n_blocks = llama_block_sparse_n_blocks(L.n_kv, cfg.block_size);
    std::vector<float> scores((size_t) n_blocks * L.n_tokens, 0.0f);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t t = 0; t < L.n_tokens; ++t) {
            scores[(size_t) b * L.n_tokens + t] = (float) ((b * 7 + t * 3) % 5);
        }
    }
    std::vector<float> base(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), scores.data(), cfg, base.data(), nullptr);

    // poison every cell the selection does not cover for at least one token
    std::vector<uint8_t> touched(L.n_kv, 0);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        std::vector<float> ts(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            ts[b] = scores[(size_t) b * L.n_tokens + t];
        }
        const auto sel = llama_block_sparse_select(ts.data(), n_blocks, (uint32_t) pos[t], cfg);
        for (const int32_t b : sel.blocks) {
            for (uint32_t c = (uint32_t) b * cfg.block_size; c < std::min(L.n_kv, ((uint32_t) b + 1) * cfg.block_size); ++c) {
                touched[c] = 1;
            }
        }
    }
    uint32_t n_poisoned = 0;
    for (uint32_t c = 0; c < L.n_kv; ++c) {
        if (!touched[c]) {
            ++n_poisoned;
            for (uint32_t h = 0; h < L.n_head_kv; ++h) {
                for (uint32_t d = 0; d < L.head_dim; ++d) {
                    k[(size_t(h) * L.n_kv + c) * L.head_dim + d] = std::numeric_limits<float>::quiet_NaN();
                    v[(size_t(h) * L.n_kv + c) * L.head_dim + d] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
    }
    require(n_poisoned > 0, "the sparse selection must leave some cells unread for this test to mean anything");

    std::vector<float> poisoned(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), scores.data(), cfg, poisoned.data(), nullptr);
    require(bit_equal(base, poisoned), "poisoning unselected cells changed the output: the kernel read them");
}

// Causality also holds inside the query's own block.
void test_causal_inside_current_block() {
    const layout L = { 1, 1, 8, 64, 1 };
    std::mt19937 rng(7);
    auto q = random_data(q_size(L), rng);
    auto k = random_data(kv_size(L), rng);
    auto v = random_data(kv_size(L), rng);
    const llama_pos pos = 37; // block 2 of 4 (cells 32..47), only 32..37 are causal
    llama_block_sparse_config cfg;
    cfg.block_size = 16;
    cfg.top_k_blocks = 0;
    std::vector<float> base(q_size(L));
    std::vector<uint64_t> rows(1);
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, &pos, nullptr, cfg, base.data(), rows.data());
    require(rows[0] == (uint64_t) pos + 1, "the read stops at the query position");
    for (uint32_t c = (uint32_t) pos + 1; c < L.n_kv; ++c) {
        for (uint32_t d = 0; d < L.head_dim; ++d) {
            k[(size_t) c * L.head_dim + d] = std::numeric_limits<float>::quiet_NaN();
            v[(size_t) c * L.head_dim + d] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    std::vector<float> after(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, &pos, nullptr, cfg, after.data(), nullptr);
    require(bit_equal(base, after), "cells past the query position were read");
}

// block_size 0 is the disabled filter: one whole-cache read, still causal.
void test_dense_config() {
    const layout L = { 2, 1, 16, 50, 3 };
    std::mt19937 rng(11);
    const auto q = random_data(q_size(L), rng);
    const auto k = random_data(kv_size(L), rng);
    const auto v = random_data(kv_size(L), rng);
    const std::vector<llama_pos> pos = { 10, 20, 49 };
    llama_block_sparse_config cfg; // block_size 0
    std::vector<float> out(q_size(L));
    std::vector<uint64_t> rows(L.n_tokens, 0);
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), nullptr, cfg, out.data(), rows.data());
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        require(rows[t] == (uint64_t) pos[t] + 1, "the dense read is exactly the causal cells");
    }
    require(max_abs_diff(out, dense_reference(L, q, k, v, pos)) < 1e-5f, "the dense read matches the reference");
}

// V = 1 makes every output exactly the normalized softmax denominator.
void test_normalization() {
    const layout L = { 2, 1, 16, 80, 2 };
    std::mt19937 rng(3);
    const auto q = random_data(q_size(L), rng);
    const auto k = random_data(kv_size(L), rng);
    std::vector<float> v(kv_size(L), 1.0f);
    std::vector<llama_pos> pos = { 40, 79 };
    llama_block_sparse_config cfg;
    cfg.block_size = 16;
    cfg.top_k_blocks = 3;
    cfg.local_blocks = 1;
    std::vector<float> scores((size_t) llama_block_sparse_n_blocks(L.n_kv, 16) * L.n_tokens, 0.0f);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        for (uint32_t b = 0; b < llama_block_sparse_n_blocks(L.n_kv, 16); ++b) {
            scores[(size_t) b * L.n_tokens + t] = (float) b;
        }
    }
    std::vector<float> out(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), scores.data(), cfg, out.data(), nullptr);
    for (const float x : out) {
        require(std::fabs(x - 1.0f) < 1e-6f, "the softmax weights do not sum to one");
    }
}

// Recorded error of the sparse read against dense on Gaussian data. No hard
// quality gate here: it documents how much mass the proxy selection misses.
float measure_sparse_error() {
    const layout L = { 4, 1, 64, 2048, 4 };
    std::mt19937 rng(42);
    const auto q = random_data(q_size(L), rng, 1.0f);
    const auto k = random_data(kv_size(L), rng, 0.5f);
    const auto v = random_data(kv_size(L), rng);
    std::vector<llama_pos> pos(L.n_tokens);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        pos[t] = (llama_pos) (L.n_kv - L.n_tokens + t); // deep context: the selection is a real subset
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(L.n_kv, 64);
    std::vector<float> scores((size_t) n_blocks * L.n_tokens, 0.0f);
    llama_block_sparse_config score_cfg;
    score_cfg.block_size = 64;
    llama_block_sparse_score_blocks(q.data(), k.data(), L.n_head, L.n_head_kv, L.head_dim,
                                    L.n_kv, L.n_tokens, score_cfg, scores.data());
    llama_block_sparse_config cfg;
    cfg.block_size = 64;
    cfg.top_k_blocks = 8;
    cfg.local_blocks = 2;
    std::vector<float> sparse(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), scores.data(), cfg, sparse.data(), nullptr);
    llama_block_sparse_config dense;
    std::vector<float> ref(q_size(L));
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                            L.n_kv, L.n_tokens, pos.data(), nullptr, dense, ref.data(), nullptr);
    return max_abs_diff(sparse, ref);
}

struct bench_row {
    uint32_t n_kv;
    double dense_ms;
    double sparse_ms;
    double score_ms;
    uint64_t dense_rows;
    uint64_t sparse_rows;
};

using clock_type = std::chrono::steady_clock;

template <typename Fn>
double time_ms(Fn && fn) {
    const auto t0 = clock_type::now();
    fn();
    const auto t1 = clock_type::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Kernel-level crossover: dense vs sparse read with precomputed scores, plus
// the reference indexer cost measured separately.
std::vector<bench_row> run_crossover() {
    std::vector<bench_row> rows;
    const uint32_t n_head = 4, n_head_kv = 1, head_dim = 64, n_tokens = 8;
    const llama_pos base_pos = 0;
    for (const uint32_t n_kv : { 1024u, 8192u, 32768u }) {
        const layout L = { n_head, n_head_kv, head_dim, n_kv, n_tokens };
        std::mt19937 rng(5);
        const auto q = random_data(q_size(L), rng);
        const auto k = random_data(kv_size(L), rng);
        const auto v = random_data(kv_size(L), rng);
        std::vector<llama_pos> pos(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            pos[t] = base_pos + (llama_pos) (n_kv - n_tokens + t);
        }
        const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv, 64);
        std::vector<float> scores((size_t) n_blocks * n_tokens, 0.0f);
        llama_block_sparse_config score_cfg;
        score_cfg.block_size = 64;
        llama_block_sparse_score_blocks(q.data(), k.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                        score_cfg, scores.data());
        llama_block_sparse_config sparse_cfg;
        sparse_cfg.block_size = 64;
        sparse_cfg.top_k_blocks = 8;
        sparse_cfg.local_blocks = 2;
        llama_block_sparse_config dense_cfg; // block_size 0
        std::vector<float> out(q_size(L));
        std::vector<uint64_t> read_rows(n_tokens, 0);

        // warm up once, then time one pass each (the kernel is a scalar
        // reference; a single pass at these sizes is already stable)
        llama_block_sparse_attn(q.data(), k.data(), v.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                pos.data(), scores.data(), sparse_cfg, out.data(), read_rows.data());
        uint64_t sparse_rows = 0;
        for (const uint64_t r : read_rows) {
            sparse_rows += r;
        }
        std::vector<uint64_t> dense_read(n_tokens, 0);
        llama_block_sparse_attn(q.data(), k.data(), v.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                pos.data(), nullptr, dense_cfg, out.data(), dense_read.data());
        uint64_t dense_rows = 0;
        for (const uint64_t r : dense_read) {
            dense_rows += r;
        }

        const double dense_ms = time_ms([&] {
            llama_block_sparse_attn(q.data(), k.data(), v.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                    pos.data(), nullptr, dense_cfg, out.data(), nullptr);
        });
        const double sparse_ms = time_ms([&] {
            llama_block_sparse_attn(q.data(), k.data(), v.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                    pos.data(), scores.data(), sparse_cfg, out.data(), nullptr);
        });
        const double score_ms = time_ms([&] {
            llama_block_sparse_score_blocks(q.data(), k.data(), n_head, n_head_kv, head_dim, n_kv, n_tokens,
                                            score_cfg, scores.data());
        });
        rows.push_back({ n_kv, dense_ms, sparse_ms, score_ms, dense_rows, sparse_rows });
    }
    return rows;
}

} // namespace

// 1112 - the kernel's per-token rows_read equals the exact public accounting
// (causal cut included), and the position-free accounting is its upper bound.
void test_rows_accounting_matches_kernel() {
    const layout L = { 2, 1, 16, 256, 5 };
    std::mt19937 rng(7);
    const auto q = random_data(q_size(L), rng);
    const auto k = random_data(kv_size(L), rng);
    const auto v = random_data(kv_size(L), rng);
    std::vector<llama_pos> pos(L.n_tokens);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        pos[t] = 40 + (llama_pos) t; // non-contiguous, inside a partial block
    }
    for (uint32_t local : {0u, 1u, 2u, 4u}) {
        for (uint32_t block_size : {8u, 16u, 32u}) {
            llama_block_sparse_config cfg;
            cfg.block_size = block_size;
            cfg.local_blocks = local;
            std::vector<float> out(q_size(L));
            std::vector<uint64_t> rows(L.n_tokens, 0);
            llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
                    L.n_kv, L.n_tokens, pos.data(), nullptr, cfg, out.data(), rows.data());
            for (uint32_t t = 0; t < L.n_tokens; ++t) {
                const auto selection = llama_block_sparse_select(nullptr,
                        llama_block_sparse_n_blocks(L.n_kv, cfg.block_size), (uint32_t) pos[t], cfg);
                const uint64_t exact = llama_block_sparse_kv_rows(L.n_kv, (uint32_t) pos[t], cfg, selection);
                const uint64_t bound = llama_block_sparse_kv_rows(L.n_kv, cfg, selection);
                require(bound >= exact, "the position-free accounting is not an upper bound");
                require(rows[t] == exact, "kernel rows_read disagrees with the exact row accounting");
            }
        }
    }
}

// 1112 - the environment config round-trips and the gate-off config is dense,
// so every consumer keeps today's behavior when the gate is off.
void test_config_from_env() {
    set_env("GGML_BLOCK_SPARSE", "");
    require(!llama_block_sparse_dispatch_enabled(), "the gate must be off by default");
    require(llama_block_sparse_config_from_env().block_size == 0, "gate off must be a dense config");

    set_env("GGML_BLOCK_SPARSE", "1");
    set_env("GGML_BLOCK_SPARSE_BLOCK", "16");
    set_env("GGML_BLOCK_SPARSE_TOP_K", "3");
    set_env("GGML_BLOCK_SPARSE_LOCAL", "2");
    const auto cfg = llama_block_sparse_config_from_env();
    require(cfg.block_size == 16 && cfg.top_k_blocks == 3 && cfg.local_blocks == 2,
            "the block-sparse config did not round-trip");

    // Invalid and missing overrides keep the documented defaults.
    set_env("GGML_BLOCK_SPARSE_BLOCK", "not-a-number");
    set_env("GGML_BLOCK_SPARSE_TOP_K", "");
    set_env("GGML_BLOCK_SPARSE_LOCAL", "");
    const auto defaults = llama_block_sparse_config_from_env();
    require(defaults.block_size == 32 && defaults.top_k_blocks == 0 && defaults.local_blocks == 1,
            "invalid overrides did not fall back to the defaults");

    set_env("GGML_BLOCK_SPARSE", "0");
    require(!llama_block_sparse_dispatch_enabled(), "GGML_BLOCK_SPARSE=0 did not disable the gate");
    require(llama_block_sparse_config_from_env().block_size == 0, "disabled gate must be dense");
}

// 1112 - the graph mask post-pass: gate off and all-blocks selection leave the
// causal mask byte-identical, a tight budget masks exactly the unselected
// cells (finite cells == the exact row accounting).
void test_mask_rows_post_pass() {
    const uint32_t n_kv = 128, n_tokens = 4;
    const std::vector<llama_pos> qpos = { 40, 41, 60, 100 };
    std::vector<llama_pos> cpos(n_kv);
    for (uint32_t c = 0; c < n_kv; ++c) {
        cpos[c] = (llama_pos) c;
    }
    std::vector<float> base(size_t(n_kv) * n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            base[size_t(t) * n_kv + c] = c <= (uint32_t) qpos[t] ? 0.0f : -INFINITY;
        }
    }
    llama_block_sparse_config off; // block_size 0: gate off
    llama_block_sparse_config all;
    all.block_size = 16;
    all.top_k_blocks = 0;
    all.local_blocks = 0;
    llama_block_sparse_config tight;
    tight.block_size = 16;
    tight.top_k_blocks = 1;
    tight.local_blocks = 0;

    {
        auto copy = base;
        llama_block_sparse_mask_rows(copy.data(), false, n_kv, n_tokens, qpos.data(), cpos.data(), off, nullptr);
        require(std::memcmp(copy.data(), base.data(), base.size() * sizeof(float)) == 0,
                "gate off changed the mask bytes");
    }
    {
        auto copy = base;
        llama_block_sparse_mask_rows(copy.data(), false, n_kv, n_tokens, qpos.data(), cpos.data(), all, nullptr);
        require(std::memcmp(copy.data(), base.data(), base.size() * sizeof(float)) == 0,
                "all-blocks selection changed the mask bytes");
    }
    {
        auto copy = base;
        std::vector<uint64_t> kept(n_tokens, 0);
        llama_block_sparse_mask_rows(copy.data(), false, n_kv, n_tokens, qpos.data(), cpos.data(), tight, kept.data());
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const auto selection = llama_block_sparse_select(nullptr,
                    llama_block_sparse_n_blocks(n_kv, 16), (uint32_t) qpos[t], tight);
            require(kept[t] == llama_block_sparse_kv_rows(n_kv, (uint32_t) qpos[t], tight, selection),
                    "masked row disagrees with the exact row accounting");
            require(kept[t] < (uint64_t) qpos[t] + 1, "the tight budget masked nothing");
        }
    }
}

// 1112 - row-list routing: the filtered row list keeps exactly the selected
// cells, so a row-list read would touch exactly the exact row accounting.
void test_filter_rows_read_count() {
    const uint32_t n_kv = 96, n_tokens = 3, n_sel_max = 96;
    const std::vector<llama_pos> qpos = { 30, 31, 70 };
    std::vector<llama_pos> cpos(n_kv);
    for (uint32_t c = 0; c < n_kv; ++c) {
        cpos[c] = (llama_pos) c;
    }
    std::vector<int32_t> base(size_t(n_tokens) * n_sel_max, -1);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < n_kv; ++c) {
            base[size_t(t) * n_sel_max + c] = (int32_t) c; // dense: every cell listed
        }
    }
    llama_block_sparse_config off;
    llama_block_sparse_config all;
    all.block_size = 16;
    llama_block_sparse_config tight;
    tight.block_size = 16;
    tight.top_k_blocks = 1;

    {
        auto copy = base;
        const auto kept = llama_block_sparse_filter_rows(copy.data(), n_sel_max, n_tokens, n_kv,
                qpos.data(), cpos.data(), off);
        require(kept == uint64_t(n_kv) * n_tokens, "dense filtering dropped rows");
        require(copy == base, "dense filtering changed the row list");
    }
    {
        auto copy = base;
        const auto kept = llama_block_sparse_filter_rows(copy.data(), n_sel_max, n_tokens, n_kv,
                qpos.data(), cpos.data(), all);
        uint64_t causal = 0;
        for (auto pos : qpos) {
            causal += uint64_t(pos) + 1;
        }
        require(kept == causal, "all-blocks filtering did not keep exactly the causal cells");
        // With every causal block selected the list is exactly the causal
        // prefix of each row, compacted, then padding.
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t j = 0; j < n_sel_max; ++j) {
                const int32_t cell = copy[size_t(t) * n_sel_max + j];
                if (j <= (uint32_t) qpos[t]) {
                    require(cell == (int32_t) j, "all-blocks list is not the causal prefix");
                } else {
                    require(cell == -1, "all-blocks list kept a non-causal cell");
                }
            }
        }
    }
    {
        auto copy = base;
        const auto kept = llama_block_sparse_filter_rows(copy.data(), n_sel_max, n_tokens, n_kv,
                qpos.data(), cpos.data(), tight);
        uint64_t expected = 0;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const auto selection = llama_block_sparse_select(nullptr,
                    llama_block_sparse_n_blocks(n_kv, 16), (uint32_t) qpos[t], tight);
            expected += llama_block_sparse_kv_rows(n_kv, (uint32_t) qpos[t], tight, selection);
            bool padding = false;
            for (uint32_t j = 0; j < n_sel_max; ++j) {
                const int32_t cell = copy[size_t(t) * n_sel_max + j];
                if (cell < 0) { padding = true; continue; }
                require(!padding, "kept cells are not compacted before the padding");
                const uint32_t block = uint32_t(cpos[cell]) / 16;
                require(selection.mask[block] != 0, "a kept cell is outside the selected blocks");
            }
        }
        require(kept == expected, "filtered row count disagrees with the exact accounting");
    }
}

// 1112 - shared row-list routing: the kept rows are the union of what the
// slice's tokens may read, and every dropped row's mask column is -inf.
void test_filter_rows_union_mask_columns() {
    const uint32_t n_rows = 32, n_tps = 2, n_tokens = 2, n_kv = 32;
    const std::vector<llama_pos> qpos = { 20, 21 };
    std::vector<llama_pos> cpos(n_kv);
    for (uint32_t c = 0; c < n_kv; ++c) {
        cpos[c] = (llama_pos) c;
    }
    std::vector<int32_t> rows(n_rows);
    for (uint32_t c = 0; c < n_rows; ++c) {
        rows[c] = (int32_t) c;
    }
    std::vector<float> mask(size_t(n_rows) * n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < n_rows; ++c) {
            mask[size_t(t) * n_rows + c] = c <= (uint32_t) qpos[t] ? 0.0f : -INFINITY;
        }
    }
    llama_block_sparse_config tight;
    tight.block_size = 8;
    tight.top_k_blocks = 1;
    tight.local_blocks = 0;
    auto rows_copy = rows;
    auto mask_copy = mask;
    const auto kept = llama_block_sparse_filter_rows_union(rows_copy.data(), mask_copy.data(), false,
            n_rows, n_tokens, n_tps, n_kv, qpos.data(), cpos.data(), tight);
    // Union of both tokens' causal and selected cells, ascending, then -1.
    std::set<uint32_t> expected;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const auto selection = llama_block_sparse_select(nullptr, llama_block_sparse_n_blocks(n_kv, 8),
                (uint32_t) qpos[t], tight);
        for (uint32_t c = 0; c <= (uint32_t) qpos[t]; ++c) {
            if (selection.mask[c / 8] != 0) expected.insert(c);
        }
    }
    require(kept == expected.size(), "union filter count is wrong");
    uint32_t at = 0;
    for (; at < n_rows && rows_copy[at] >= 0; ++at) {
        require(expected.count((uint32_t) rows_copy[at]) != 0, "a kept row is outside the union");
    }
    for (uint32_t c = at; c < n_rows; ++c) {
        require(rows_copy[c] == -1, "dropped rows are not -1 padding");
        for (uint32_t t = 0; t < n_tokens; ++t) {
            require(mask_copy[size_t(t) * n_rows + c] == -INFINITY, "a dropped row's mask column was not neutralized");
        }
    }
    // All blocks selected: the row list and the mask are unchanged.
    llama_block_sparse_config all;
    all.block_size = 8;
    auto rows_all = rows;
    auto mask_all = mask;
    llama_block_sparse_filter_rows_union(rows_all.data(), mask_all.data(), false,
            n_rows, n_tokens, n_tps, n_kv, qpos.data(), cpos.data(), all);
    // The causal cut still applies with every block selected: the union is the
    // causal prefix 0..max(qpos), and the mask is unchanged because the dropped
    // columns were already -inf for every token.
    const uint32_t causal_max = (uint32_t) std::max(qpos[0], qpos[1]);
    for (uint32_t c = 0; c < n_rows; ++c) {
        require(rows_all[c] == (c <= causal_max ? (int32_t) c : -1), "all-blocks filtering is not the causal prefix");
    }
    require(std::memcmp(mask_all.data(), mask.data(), mask.size() * sizeof(float)) == 0,
            "all-blocks filtering changed the mask");
}

// 1112 - union row-list recall loss, the path HIP cannot engage: the score
// proxy ranks block 0 first while nearly all of the softmax mass sits in the
// needle block 5, so the shared row list drops the rows that full attention
// reads. Everything is measured on the reference kernel.
void test_union_row_list_recall_loss() {
    const layout L = { 4, 2, 32, 256, 2 };
    std::mt19937 rng(4321);
    auto q = random_data(q_size(L), rng, 0.5f);
    auto k = random_data(kv_size(L), rng, 0.5f);
    auto v = random_data(kv_size(L), rng, 0.5f);
    const std::vector<llama_pos> pos = { 255, 191 };

    // Needle in block 5 (cells 160..191): three K rows aligned with the queries
    // of every head, large enough to take almost all of the softmax mass. The
    // mean-pooled proxy of the block barely moves because only 3 of 32 rows
    // carry it.
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        for (uint32_t h = 0; h < L.n_head_kv; ++h) {
            for (uint32_t c = 160; c < 163; ++c) {
                float * kc = k.data() + (size_t(h) * L.n_kv + c) * L.head_dim;
                const float * qh = q.data() + (size_t(h % L.n_head) * L.n_tokens + t) * L.head_dim;
                for (uint32_t d = 0; d < L.head_dim; ++d) {
                    kc[d] = 4.0f * qh[d];
                }
            }
        }
    }

    llama_block_sparse_config cfg;
    cfg.block_size = 32;
    cfg.top_k_blocks = 1;
    cfg.local_blocks = 0;
    cfg.always_current = true;
    const uint32_t n_blocks = llama_block_sparse_n_blocks(L.n_kv, cfg.block_size);

    // The proxy the graph would supply: block 0 ranks first for both tokens.
    std::vector<float> scores(size_t(n_blocks) * L.n_tokens, 0.0f);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        scores[0 * L.n_tokens + t] = 1.0f;
    }

    // Dense softmax weights of one (token, head), 0 outside the causal range.
    const auto weights = [&](uint32_t t, uint32_t h) {
        const uint32_t kh = h % L.n_head_kv;
        const uint32_t n_causal = std::min<uint32_t>(L.n_kv, uint32_t(std::max<llama_pos>(pos[t], 0)) + 1);
        const float * qh = q.data() + (size_t(h) * L.n_tokens + t) * L.head_dim;
        std::vector<double> logits(L.n_kv, 0.0);
        double m = -std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < n_causal; ++c) {
            const float * kc = k.data() + (size_t(kh) * L.n_kv + c) * L.head_dim;
            double dot = 0.0;
            for (uint32_t d = 0; d < L.head_dim; ++d) dot += (double) qh[d] * (double) kc[d];
            logits[c] = dot;
            m = std::max(m, dot);
        }
        std::vector<double> w(L.n_kv, 0.0);
        double sum = 0.0;
        for (uint32_t c = 0; c < n_causal; ++c) { w[c] = std::exp(logits[c] - m); sum += w[c]; }
        for (uint32_t c = 0; c < n_causal; ++c) w[c] /= sum;
        return w;
    };

    // Shared row list of the slice, as the graph builds it: the union of both
    // tokens' selected cells, plus 32 cells (block 3) that neither token
    // selected so the filter has something to drop.
    std::vector<int32_t> rows;
    {
        std::vector<uint8_t> in_union(L.n_kv, 0);
        for (uint32_t t = 0; t < L.n_tokens; ++t) {
            const auto sel = llama_block_sparse_select(scores.data() + t, n_blocks, uint32_t(pos[t]), cfg);
            for (uint32_t c = 0; c <= uint32_t(pos[t]); ++c) {
                if (sel.mask[c / cfg.block_size]) in_union[c] = 1;
            }
        }
        for (uint32_t c = 0; c < L.n_kv; ++c) {
            if (in_union[c] || (c >= 96 && c < 128)) rows.push_back((int32_t) c);
        }
    }
    const uint32_t n_rows = rows.size();

    std::vector<float> mask(size_t(n_rows) * L.n_tokens, -INFINITY);
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        const auto sel = llama_block_sparse_select(scores.data() + t, n_blocks, uint32_t(pos[t]), cfg);
        for (uint32_t j = 0; j < n_rows; ++j) {
            const uint32_t c = uint32_t(rows[j]);
            if (c <= uint32_t(pos[t]) && sel.mask[c / cfg.block_size]) mask[size_t(t) * n_rows + j] = 0.0f;
        }
    }
    // The filter re-derives the selection without scores, so only the current
    // blocks survive: it keeps 64 of the 128 listed rows and drops even block 0,
    // which both tokens selected by score.
    const uint64_t union_rows = llama_block_sparse_filter_rows_union(rows.data(), mask.data(), false,
            n_rows, L.n_tokens, L.n_tokens, L.n_kv, pos.data(), nullptr, cfg);
    require(union_rows == 64, "the score-less union re-selection must keep only the two current blocks");

    // Recall loss: softmax mass on causal cells the block-sparse mask drops.
    double worst_dropped = 0.0;
    uint32_t worst_token = 0;
    for (uint32_t t = 0; t < L.n_tokens; ++t) {
        const auto sel = llama_block_sparse_select(
                scores.data() + t, n_blocks, uint32_t(pos[t]), cfg);
        for (uint32_t h = 0; h < L.n_head; ++h) {
            const auto w = weights(t, h);
            double dropped = 0.0;
            for (uint32_t c = 0; c <= uint32_t(pos[t]); ++c) {
                if (sel.mask[c / cfg.block_size] == 0) dropped += w[c];
            }
            if (dropped > worst_dropped) { worst_dropped = dropped; worst_token = t; }
        }
    }

    // Attention output error of the same sparse read against the dense one.
    std::vector<float> sparse_out(q_size(L), 0.0f);
    std::vector<uint64_t> rows_read(L.n_tokens, 0);
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
            L.n_kv, L.n_tokens, pos.data(), scores.data(), cfg, sparse_out.data(), rows_read.data());
    const auto dense_out = dense_reference(L, q, k, v, pos);
    const float out_err = max_abs_diff(sparse_out, dense_out);

    std::printf("union row-list recall loss: n_kv=%u tokens=%u block=%u top_k=%u local=%u\n",
            L.n_kv, L.n_tokens, cfg.block_size, cfg.top_k_blocks, cfg.local_blocks);
    std::printf("  shared list=%u rows, union kept=%llu, dropped=%llu; per-token rows read=%llu/%llu of %u causal\n",
            n_rows, (unsigned long long) union_rows, (unsigned long long) (n_rows - union_rows),
            (unsigned long long) rows_read[0], (unsigned long long) rows_read[1], L.n_kv);
    std::printf("  worst dropped softmax weight=%.4f (token %u), max|sparse-dense|=%.4f\n",
            worst_dropped, worst_token, out_err);

    // The needle block holds nearly all of the mass for token 0 and is dropped.
    require(worst_dropped > 0.5, "expected a large recall loss on the dropped needle block");
    require(worst_token == 0, "the loss should hit the token whose selection drops the needle");
    require(out_err > 0.05, "expected the sparse read to differ from dense attention");
    require(rows_read[0] < uint64_t(L.n_kv), "sparse read must read fewer rows than dense");

    // With every causal block selected the loss is exactly zero.
    llama_block_sparse_config all = cfg;
    all.top_k_blocks = 0;
    std::vector<float> full_out(q_size(L), 0.0f);
    llama_block_sparse_attn(q.data(), k.data(), v.data(), L.n_head, L.n_head_kv, L.head_dim,
            L.n_kv, L.n_tokens, pos.data(), scores.data(), all, full_out.data(), nullptr);
    // The needle's huge logits amplify float rounding, so this is a tight
    // numeric bound instead of the bit-exact check of the random-data test.
    require(max_abs_diff(full_out, dense_out) < 1e-3, "selecting every causal block must match the dense read");
}

int main() {
    try {
        test_all_blocks_matches_dense();
        test_unselected_blocks_are_never_read();
        test_causal_inside_current_block();
        test_dense_config();
        test_normalization();
        test_config_from_env();
        test_mask_rows_post_pass();
        test_filter_rows_read_count();
        test_filter_rows_union_mask_columns();
        test_union_row_list_recall_loss();
        test_rows_accounting_matches_kernel();
        const float sparse_err = measure_sparse_error();
        const auto cross = run_crossover();

        std::cout << "[PASS] block-sparse attention read: dense equivalence, no read of unselected cells, "
                     "causality, normalization\n";
        std::cout << "  sparse-vs-dense max |diff| at 2K KV, top_k 8 + local 2 (Gaussian): " << sparse_err << '\n';
        std::cout << "  kernel crossover (block 64, top_k 8, local 2, 8 tokens, 4 heads, dim 64):\n";
        std::cout << "    n_kv   dense_ms  sparse_ms  score_ms  dense_rows  sparse_rows  speedup\n";
        for (const auto & r : cross) {
            std::printf("    %5u  %8.2f  %9.2f  %8.2f  %10llu  %11llu  %6.2fx\n",
                        r.n_kv, r.dense_ms, r.sparse_ms, r.score_ms,
                        (unsigned long long) r.dense_rows, (unsigned long long) r.sparse_rows,
                        r.sparse_ms > 0.0 ? r.dense_ms / r.sparse_ms : 0.0);
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
