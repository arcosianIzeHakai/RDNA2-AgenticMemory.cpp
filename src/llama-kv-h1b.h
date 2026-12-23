#pragma once
// 1122 H1B-KV (Hybrid One-Bit Caches) - first pure-math slice in the server layer.
//
// Related source: src/llama-kv-codecs.{h,cpp} already defines the 1122
// foundation codec (blocks of 32 values: f16 scale, sign, high magnitude bits
// and a sparse residual) and ggml has the Q1_0 weight type (sign + per-block
// scale). This slice is the hybrid KV-cache layout: a recent window stays at
// higher precision (f16 or q8_0) while older rows age into a one-bit
// representation (sign + per-block scale), driven by a deterministic,
// position-ordered promotion/demotion policy with window and budget
// parameters. Both tiers decode back to dense rows and a reference attention
// reader runs over the hybrid rows.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_h1b {

constexpr uint32_t kBlockMagic = 0x564B3148; // "H1KV"
constexpr uint16_t kBlockVersion = 2;
constexpr int kBlockValues = 32; // one-bit/quant scale block, same as the foundation
constexpr uint16_t kBlockHasHigh = 1u << 0;
constexpr uint16_t kBlockHasOneBit = 1u << 1;

enum class tier : uint8_t { high = 0, one_bit = 1 };
enum class value_type : uint8_t { f16 = 0, q8_0 = 1 };
// One-bit block scale estimator: the max inflates the row norm, the RMS and
// the mean of |x| are the alternatives measured in the CPU-19 round.
enum class scale_estimator : uint8_t { max = 0, rms = 1, mean_abs = 2 };

struct config {
    size_t recent_window = 8; // newest rows always at high precision
    size_t high_budget = 0;    // max high-precision rows (0 = window only; window wins)
    value_type high_type = value_type::f16;
    scale_estimator estimator = scale_estimator::max;
};

// Per-row tier decision: the newest max(recent_window, high_budget) rows are
// high precision (clamped to the row count), everything older is one-bit.
// Deterministic and position ordered (rows are oldest first). When `previous`
// is given and covers the same rows, promotions (one-bit -> high) and
// demotions (high -> one-bit) are counted.
struct tier_plan {
    std::vector<tier> levels; // per row, oldest first
    size_t high_rows = 0;
    size_t one_bit_rows = 0;
    size_t promoted = 0;
    size_t demoted = 0;
};

tier_plan plan_tiers(size_t rows, const config & cfg, const std::vector<tier> * previous = nullptr);

// Self-describing, versioned block header.
struct block_header {
    uint32_t magic = kBlockMagic;
    uint16_t version = kBlockVersion;
    uint16_t flags = kBlockHasHigh | kBlockHasOneBit;
    uint32_t rows = 0;
    uint32_t head_dim = 0;
    uint32_t recent_window = 0;
    uint32_t high_budget = 0;
    uint32_t high_rows = 0;
    uint8_t  high_type = 0; // value_type
    uint8_t  scale_estimator = 0; // scale_estimator of the one-bit tier
    uint8_t  reserved[2] = {};
};

// The hybrid rows: the newest `high_rows` at high precision, the rest one-bit.
// High tier f16: one uint16 per value. High tier q8_0: one int8 per value plus
// one f32 scale per 32-value group. One-bit tier: one sign bit per value plus
// one f32 scale per 32-value group from the selected scale estimator (the
// scale is f32 in this slice; the ggml Q1_0 wire layout narrows it to f16).
struct block {
    block_header header;
    std::vector<int64_t> positions; // per row
    std::vector<tier> levels;       // per row
    std::vector<uint16_t> high_f16; // high_rows * head_dim (f16 bit patterns)
    std::vector<int8_t> high_q8;    // high_rows * head_dim (q8_0)
    std::vector<float> high_scales; // high_rows * row_blocks (q8_0)
    std::vector<uint8_t> low_signs; // one bit per one-bit value, row major
    std::vector<float> low_scales; // one_bit_rows * row_blocks
};

// Validates the header, the tier ordering and every payload size. Refuses bad
// magic/version, an unknown high type, zero dimensions, mismatched tiers,
// non-increasing positions and truncated payloads.
bool validate(const block & in, std::string * error = nullptr);

// Encodes rows (oldest first, strictly increasing positions) under the policy.
bool encode(const std::vector<std::vector<float>> & rows, const std::vector<int64_t> & positions,
        const config & cfg, block & out, std::string * error = nullptr);

// Decodes both tiers back to dense rows.
bool decode(const block & in, std::vector<std::vector<float>> & out, std::string * error = nullptr);

// Exact softmax attention over the hybrid K and V blocks (the reader decodes
// both tiers; the softmax weighting is not approximated).
bool attention(const block & k_block, const block & v_block, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights = nullptr,
        std::string * error = nullptr);

} // namespace server_h1b
