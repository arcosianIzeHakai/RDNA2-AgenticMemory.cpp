#pragma once
// 1117 - PalQuant (per-block KV format), pure format math.
//
// A block of KV values is stored as a small palette plus one index per
// element. The palette is the exact 1-D k-means optimum (dynamic programming
// over the sorted values) for rows within a bounded work limit, and a
// deterministic 1-D Lloyd iteration from quantile seeds beyond it. Both are
// reproducible, the palette is canonically sorted, and the reconstruction
// error is bounded by the largest distance to the nearest centroid.
//
// The second half of this header defines the byte layout that is stored in a
// real KV cache row: a self-describing block header, the palette entries and
// the bit-packed indices. The layout is written over the row's existing bytes
// (one block per row), so no parallel cache is needed. Decoding is driven by
// the header alone: a row that was never written, was overwritten with plain
// values, or was copied/moved as opaque bytes keeps working, because a row
// without a valid header is simply left untouched.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace server_kv_palette {

struct palette_block {
    std::vector<float>   palette; // sorted ascending, unique
    std::vector<uint8_t> indices; // one per element, always < palette.size()
};

inline size_t nearest_index(const std::vector<float> & palette, float value) {
    size_t best = 0;
    float best_distance = std::fabs(palette[0] - value);
    for (size_t i = 1; i < palette.size(); ++i) {
        const float distance = std::fabs(palette[i] - value);
        if (distance < best_distance) {
            best_distance = distance;
            best = i;
        }
    }
    return best;
}

// Exact 1-D k-means by dynamic programming over the sorted values: for a
// sorted row the optimal clusters are contiguous segments, so
//   dp[c][j] = min over i < j of dp[c-1][i] + sse(i, j)
// finds the global optimum in O(k n^2) time. Deterministic: a tie keeps the
// earliest split. Returns false when the work bound is exceeded (the caller
// keeps the bounded Lloyd iteration); the device store kernel uses the same
// guard and the same arithmetic so host and device stay bit-exact.
inline bool exact_centroid_work_supported(size_t n, size_t k) {
    return k > 0 && n > 0 && k <= n &&
            uint64_t(k) * uint64_t(n) <= 8192ull &&
            uint64_t(k) * uint64_t(n) * uint64_t(n) <= (4ull << 20);
}

inline bool exact_1d_centroids(const float * sorted, size_t n, size_t k, std::vector<float> & centroids) {
    if (sorted == nullptr || !exact_centroid_work_supported(n, k)) {
        return false;
    }
    std::vector<double> prefix(n + 1, 0.0);
    std::vector<double> prefix_sq(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double value = double(sorted[i]);
        const double square = value * value;
        prefix[i + 1]    = prefix[i] + value;
        prefix_sq[i + 1] = prefix_sq[i] + square;
    }
    const auto cost = [&](size_t i, size_t j) {
        const double count = double(j - i);
        const double sum = prefix[j] - prefix[i];
        const double sum_sq = prefix_sq[j] - prefix_sq[i];
        return sum_sq - sum * sum / count;
    };
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> previous(n + 1, infinity);
    std::vector<double> current(n + 1, infinity);
    std::vector<uint32_t> back(k * (n + 1), 0);
    for (size_t j = 1; j <= n; ++j) {
        previous[j] = cost(0, j);
    }
    for (size_t c = 1; c < k; ++c) {
        std::fill(current.begin(), current.end(), infinity);
        for (size_t j = c + 1; j <= n; ++j) {
            double best = infinity;
            size_t best_i = c;
            for (size_t i = c; i < j; ++i) {
                const double candidate = previous[i] + cost(i, j);
                if (candidate < best) {
                    best = candidate;
                    best_i = i;
                }
            }
            current[j] = best;
            back[c * (n + 1) + j] = uint32_t(best_i);
        }
        previous.swap(current);
    }
    centroids.clear();
    size_t j = n;
    for (size_t c = k; c > 1; --c) {
        const size_t i = back[(c - 1) * (n + 1) + j];
        centroids.push_back(float((prefix[j] - prefix[i]) / double(j - i)));
        j = i;
    }
    centroids.push_back(float(prefix[j] / double(j)));
    return true;
}

// Deterministic quantile initialization plus fixed Lloyd iterations. An empty
// palette (no values or no palette slots) yields an empty block. Small rows use
// the exact 1-D k-means above; the Lloyd iteration remains for rows beyond its
// bounded work.
inline palette_block quantize(const float * values, size_t n, size_t palette_size, int iterations = 8) {
    palette_block block;
    if (values == nullptr || n == 0 || palette_size == 0) {
        return block;
    }
    if (palette_size > n) {
        palette_size = n;
    }
    // Indices are one byte each in this representation.
    palette_size = std::min<size_t>(palette_size, 256);
    std::vector<float> sorted(values, values + n);
    std::sort(sorted.begin(), sorted.end());
    if (exact_1d_centroids(sorted.data(), n, palette_size, block.palette)) {
        std::sort(block.palette.begin(), block.palette.end());
        block.palette.erase(std::unique(block.palette.begin(), block.palette.end()), block.palette.end());
        block.indices.resize(n);
        for (size_t i = 0; i < n; ++i) {
            block.indices[i] = static_cast<uint8_t>(nearest_index(block.palette, values[i]));
        }
        return block;
    }
    block.palette.reserve(palette_size);
    for (size_t i = 0; i < palette_size; ++i) {
        const size_t at = palette_size == 1 ? 0 : (i * (n - 1)) / (palette_size - 1);
        block.palette.push_back(sorted[at]);
    }
    std::sort(block.palette.begin(), block.palette.end());
    block.palette.erase(std::unique(block.palette.begin(), block.palette.end()), block.palette.end());

    std::vector<double> sums(block.palette.size());
    std::vector<size_t> counts(block.palette.size());
    for (int iteration = 0; iteration < iterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            const size_t nearest = nearest_index(block.palette, values[i]);
            sums[nearest] += values[i];
            ++counts[nearest];
        }
        bool moved = false;
        for (size_t c = 0; c < block.palette.size(); ++c) {
            if (counts[c] == 0) {
                continue;
            }
            const float next = static_cast<float>(sums[c] / static_cast<double>(counts[c]));
            if (next != block.palette[c]) {
                block.palette[c] = next;
                moved = true;
            }
        }
        std::sort(block.palette.begin(), block.palette.end());
        if (!moved) {
            break;
        }
    }
    block.indices.resize(n);
    for (size_t i = 0; i < n; ++i) {
        block.indices[i] = static_cast<uint8_t>(nearest_index(block.palette, values[i]));
    }
    return block;
}

inline void dequantize(const palette_block & block, float * out) {
    if (out == nullptr) {
        return;
    }
    for (size_t i = 0; i < block.indices.size(); ++i) {
        out[i] = block.palette[block.indices[i]];
    }
}

inline double max_error(const float * values, const palette_block & block) {
    double worst = 0.0;
    for (size_t i = 0; i < block.indices.size(); ++i) {
        worst = std::max(worst, std::fabs(double(values[i]) - double(block.palette[block.indices[i]])));
    }
    return worst;
}

// Stored bytes for the format: the palette as f32 plus bit-packed indices.
inline size_t packed_bytes(size_t n, size_t palette_size) {
    if (n == 0 || palette_size == 0) {
        return 0;
    }
    size_t bits = 1;
    while ((size_t(1) << bits) < palette_size) {
        ++bits;
    }
    return palette_size * sizeof(float) + (n * bits + 7) / 8;
}

// ---------------------------------------------------------------------------
// Row storage layout (1117 PalQuant KV cache integration).
//
// One cache row holds one block, laid out at the start of the row:
//
//   offset  size                      field
//   0       4                         magic "PKV1" (little endian 0x31564B50)
//   4       2                         palette_size (1..256)
//   6       2                         n_values (1..65535)
//   8       4                         header checksum (FNV-1a of the fields
//                                     above and the palette bytes, never 0)
//   12      4*palette_size            palette entries, f32, sorted ascending
//   12+4P   ceil(n_values*b/8)        indices, b = index_bits(P), LSB first
//
// The checksum makes a false positive on plain (unwritten or overwritten) row
// data practically impossible, so a row can be decoded by inspecting it.
// ---------------------------------------------------------------------------

inline constexpr uint32_t block_magic = 0x31564B50u; // "PKV1"
inline constexpr size_t   block_header_bytes = 4 + 2 + 2 + 4;

struct block_meta {
    uint16_t palette_size = 0;
    uint16_t n_values     = 0;
};

inline size_t index_bits(size_t palette_size) {
    size_t bits = 1;
    while ((size_t(1) << bits) < palette_size) {
        ++bits;
    }
    return bits;
}

inline size_t block_bytes(size_t n_values, size_t palette_size) {
    if (n_values == 0 || palette_size == 0 || n_values > 0xFFFF) {
        return 0;
    }
    palette_size = std::min<size_t>(palette_size, 256);
    return block_header_bytes + palette_size * sizeof(float) +
            (n_values * index_bits(palette_size) + 7) / 8;
}

// FNV-1a over the block identity and the stored palette. The low bit is always
// set so that a zeroed row can never be mistaken for a block.
inline uint32_t block_checksum(uint16_t palette_size, uint16_t n_values, const uint8_t * palette_bytes) {
    uint32_t hash = 2166136261u;
    const auto mix = [&hash](const uint8_t * data, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            hash ^= data[i];
            hash *= 16777619u;
        }
    };
    mix(reinterpret_cast<const uint8_t *>(&palette_size), sizeof(palette_size));
    mix(reinterpret_cast<const uint8_t *>(&n_values), sizeof(n_values));
    mix(palette_bytes, size_t(palette_size) * sizeof(float));
    return hash | 1u;
}

// Store `n_values` values as one palette block at dst. Returns the number of
// bytes written, or 0 when the block does not fit in dst_size (nothing is
// written in that case).
inline size_t store_block(
        uint8_t * dst, size_t dst_size,
        const float * values, size_t n_values,
        size_t palette_size, int iterations = 8) {
    if (dst == nullptr || values == nullptr || n_values == 0 || palette_size == 0 || n_values > 0xFFFF) {
        return 0;
    }
    palette_size = std::min<size_t>(palette_size, 256);
    const palette_block block = quantize(values, n_values, palette_size, iterations);
    if (block.palette.empty()) {
        return 0;
    }
    const size_t need = block_bytes(n_values, block.palette.size());
    if (need == 0 || need > dst_size) {
        return 0;
    }

    std::memset(dst, 0, need);

    const uint32_t magic = block_magic;
    const uint16_t count = static_cast<uint16_t>(block.palette.size());
    const uint16_t width = static_cast<uint16_t>(n_values);
    std::memcpy(dst + 0, &magic, sizeof(magic));
    std::memcpy(dst + 4, &count, sizeof(count));
    std::memcpy(dst + 6, &width, sizeof(width));

    uint8_t * palette_dst = dst + block_header_bytes;
    std::memcpy(palette_dst, block.palette.data(), block.palette.size() * sizeof(float));

    const uint32_t checksum = block_checksum(count, width, palette_dst);
    std::memcpy(dst + 8, &checksum, sizeof(checksum));

    uint8_t * index_dst = palette_dst + block.palette.size() * sizeof(float);
    const size_t bits = index_bits(block.palette.size());
    size_t bit = 0;
    for (size_t i = 0; i < n_values; ++i) {
        const uint32_t index = block.indices[i];
        for (size_t b = 0; b < bits; ++b, ++bit) {
            if ((index >> b) & 1u) {
                index_dst[bit / 8] |= static_cast<uint8_t>(1u << (bit % 8));
            }
        }
    }
    return need;
}

// Validate the header of a stored block. Plain row data fails this check.
inline bool read_block_meta(const uint8_t * src, size_t src_size, block_meta & out) {
    if (src == nullptr || src_size < block_header_bytes) {
        return false;
    }
    uint32_t magic = 0;
    uint16_t count = 0;
    uint16_t width = 0;
    uint32_t checksum = 0;
    std::memcpy(&magic, src + 0, sizeof(magic));
    std::memcpy(&count, src + 4, sizeof(count));
    std::memcpy(&width, src + 6, sizeof(width));
    std::memcpy(&checksum, src + 8, sizeof(checksum));
    if (magic != block_magic || count == 0 || count > 256 || width == 0) {
        return false;
    }
    if (block_bytes(width, count) > src_size) {
        return false;
    }
    if (block_checksum(count, width, src + block_header_bytes) != checksum) {
        return false;
    }
    out.palette_size = count;
    out.n_values     = width;
    return true;
}

inline bool is_block(const uint8_t * src, size_t src_size) {
    block_meta meta;
    return read_block_meta(src, src_size, meta);
}

// Decode a stored block into out. Returns false (and writes nothing) when the
// source is not a valid block or out is too small.
inline bool load_block(const uint8_t * src, size_t src_size, float * out, size_t out_count) {
    block_meta meta;
    if (!read_block_meta(src, src_size, meta) || out == nullptr || out_count < meta.n_values) {
        return false;
    }
    const uint8_t * palette_bytes = src + block_header_bytes;
    const uint8_t * index_bytes   = palette_bytes + size_t(meta.palette_size) * sizeof(float);
    const size_t bits = index_bits(meta.palette_size);
    size_t bit = 0;
    for (size_t i = 0; i < meta.n_values; ++i) {
        uint32_t index = 0;
        for (size_t b = 0; b < bits; ++b, ++bit) {
            if ((index_bytes[bit / 8] >> (bit % 8)) & 1u) {
                index |= 1u << b;
            }
        }
        if (index >= meta.palette_size) {
            return false;
        }
        float entry = 0.0f;
        std::memcpy(&entry, palette_bytes + index * sizeof(float), sizeof(float));
        out[i] = entry;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Q8_0 row bodies.
//
// A Q8_0 row of n values is n/32 blocks of 34 bytes: an f16 scale d followed
// by 32 int8 values q, dequantized as d*q. The palette block is written over
// the row's existing bytes exactly like on an F16 row, but a decode cannot
// restore plain F16 values - the row only has 34 bytes per 32 values. Instead
// every 32-value block is rebuilt as a valid Q8_0 block: one f16 scale per
// block plus int8 values, so the attention kernels keep consuming a
// well-formed Q8_0 row (no bytes are ever reinterpreted as another type).
//
// Round-trip bound: the encoded values are the Q8_0 row dequantized, so with
// E_pal = max |value - nearest centroid| over the row and d_max the largest
// rebuilt block scale,
//     |original - rebuilt| <= E_pal + (1/2 + 127*2^-11) * d_max
//                         ~ E_pal + 0.5625 * d_max
// (half a Q8_0 step for nearest rounding, plus the f16 scale rounding).
// ---------------------------------------------------------------------------

constexpr size_t q8_0_block_values = 32;
constexpr size_t q8_0_block_bytes  = 2 + q8_0_block_values;

// IEEE half conversions, round to nearest even, kept local so this header
// stays independent of ggml.
inline uint16_t fp32_to_fp16_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign    = uint16_t((bits >> 16) & 0x8000u);
    const uint32_t exp32   = (bits >> 23) & 0xFFu;
    const uint32_t mant32  = bits & 0x7FFFFFu;
    if (exp32 == 0xFFu) {
        return uint16_t(sign | 0x7C00u | (mant32 != 0 ? 0x200u : 0u));
    }
    const int32_t rebased = int32_t(exp32) - 112; // f16 exponent, <= 0 is subnormal
    if (rebased >= 31) {
        return uint16_t(sign | 0x7C00u); // overflow to infinity
    }
    if (rebased <= 0) {
        if (rebased < -10) {
            return sign; // underflows to zero
        }
        const uint32_t shift = uint32_t(14 - rebased);
        const uint32_t full  = mant32 | 0x800000u;
        uint32_t half = full >> shift;
        const uint32_t rest     = full & ((uint32_t(1) << shift) - 1);
        const uint32_t halfway  = uint32_t(1) << (shift - 1);
        if (rest > halfway || (rest == halfway && (half & 1u))) {
            ++half;
        }
        return uint16_t(sign | half);
    }
    uint16_t half = uint16_t(sign | (uint32_t(rebased) << 10) | (mant32 >> 13));
    const uint32_t rest = mant32 & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) {
        ++half;
    }
    return half;
}

inline float fp16_bits_to_fp32(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1Fu;
    uint32_t mantissa = bits & 0x3FFu;
    uint32_t out;
    if (exponent == 0) {
        if (mantissa == 0) {
            out = sign;
        } else {
            exponent = 113; // 127 - 15 + 1
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x3FFu;
            out = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        out = sign | 0x7F800000u | (mantissa << 13);
    } else {
        out = sign | ((exponent + 112) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &out, sizeof(result));
    return result;
}

inline bool q8_0_row_ok(size_t n_values) {
    return n_values > 0 && n_values <= 0xFFFF && n_values % q8_0_block_values == 0;
}

inline size_t q8_0_row_bytes(size_t n_values) {
    return q8_0_row_ok(n_values) ? n_values / q8_0_block_values * q8_0_block_bytes : 0;
}

// Dequantize a Q8_0 row (n_values/32 blocks of scale + int8) to f32.
inline void q8_0_row_to_f32(const uint8_t * row, float * out, size_t n_values) {
    if (row == nullptr || out == nullptr) {
        return;
    }
    for (size_t block = 0; block < n_values / q8_0_block_values; ++block) {
        const uint8_t * src = row + block * q8_0_block_bytes;
        uint16_t scale_bits = 0;
        std::memcpy(&scale_bits, src, sizeof(scale_bits));
        const float scale = fp16_bits_to_fp32(scale_bits);
        const int8_t * values = reinterpret_cast<const int8_t *>(src + 2);
        for (size_t i = 0; i < q8_0_block_values; ++i) {
            out[block * q8_0_block_values + i] = scale * float(values[i]);
        }
    }
}

// Quantize f32 values to a Q8_0 row: per 32-value block one f16 scale
// (amax/127) and int8 values rounded to nearest and clamped to [-127, 127].
inline void f32_to_q8_0_row(const float * values, uint8_t * row, size_t n_values) {
    if (values == nullptr || row == nullptr) {
        return;
    }
    for (size_t block = 0; block < n_values / q8_0_block_values; ++block) {
        const float * src = values + block * q8_0_block_values;
        uint8_t * dst = row + block * q8_0_block_bytes;
        float amax = 0.0f;
        for (size_t i = 0; i < q8_0_block_values; ++i) {
            amax = std::max(amax, std::fabs(src[i]));
        }
        const uint16_t scale_bits = fp32_to_fp16_bits(amax / 127.0f);
        std::memcpy(dst, &scale_bits, sizeof(scale_bits));
        const float scale = fp16_bits_to_fp32(scale_bits);
        int8_t * out = reinterpret_cast<int8_t *>(dst + 2);
        for (size_t i = 0; i < q8_0_block_values; ++i) {
            float q = 0.0f;
            if (scale > 0.0f && std::isfinite(scale)) {
                q = std::round(src[i] / scale);
                q = std::max(-127.0f, std::min(127.0f, q));
            }
            out[i] = static_cast<int8_t>(q);
        }
    }
}

// Whether a row of `row_bytes` can hold one palette block for `n_values`.
// Q8_0 rows additionally need whole 32-value blocks (and enough bytes for the
// Q8_0 row itself, because a decode rewrites every block).
inline bool row_body_supported(size_t n_values, size_t palette_size, size_t row_bytes, bool q8_0) {
    if (q8_0) {
        if (!q8_0_row_ok(n_values) || q8_0_row_bytes(n_values) > row_bytes) {
            return false;
        }
    } else if (n_values == 0) {
        return false;
    }
    const size_t need = block_bytes(n_values, palette_size);
    return need != 0 && need <= row_bytes;
}

} // namespace server_kv_palette
