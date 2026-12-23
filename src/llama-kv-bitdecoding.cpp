#include "llama-kv-bitdecoding.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define BITDECODING_X86 1
#endif

namespace server_bitdecoding {

namespace {

enum class isa_level {
    scalar,
    avx2, // avx2 implies f16c on every x86 CPU that has it
};

#if defined(BITDECODING_X86) && (defined(_MSC_VER) || (defined(__clang__) && defined(_WIN32)))
#include <intrin.h>
bool cpu_features_available() {
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    const bool avx2 = (regs[1] & (1 << 5)) != 0;
    __cpuid(regs, 1);
    const bool f16c = (regs[2] & (1 << 29)) != 0;
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    if (!(avx2 && f16c && osxsave && avx)) {
        return false;
    }
    return (_xgetbv(0) & 0x6) == 0x6; // the OS saves XMM and YMM state
}
#elif defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
bool cpu_features_available() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
}
#else
bool cpu_features_available() {
    return false;
}
#endif

// Hardware-aware is a runtime property: the kernels are selected from the CPU
// features actually present, never from a build flag.
isa_level detect_isa() {
    return cpu_features_available() ? isa_level::avx2 : isa_level::scalar;
}

isa_level active_isa() {
    static const isa_level level = detect_isa();
    return level;
}

#if defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
#define BITDECODING_TARGET(x) __attribute__((target(x)))

BITDECODING_TARGET("f16c")
uint16_t f32_to_f16_bits_hw(float value) {
    return _cvtss_sh(value, 0); // round to nearest even, like the scalar path
}

BITDECODING_TARGET("f16c")
float f16_bits_to_f32_hw(uint16_t bits) {
    return _cvtsh_ss(bits);
}
#endif

size_t plane_bytes_for(size_t n) { return (n + 7) / 8; }

// Lane masks for one plane byte: entries[plane][byte][j] holds the bit of
// element j of that byte at the plane's f16 bit position.
struct plane_masks {
    alignas(32) uint16_t entries[16][256][8];

    plane_masks() {
        for (int p = 0; p < 16; ++p) {
            const uint32_t shift = uint32_t(15 - p);
            for (int byte = 0; byte < 256; ++byte) {
                for (int j = 0; j < 8; ++j) {
                    entries[p][byte][j] = ((byte >> (7 - j)) & 1u) ? uint16_t(1u << shift) : uint16_t(0);
                }
            }
        }
    }
};

const plane_masks & masks() {
    static const plane_masks table;
    return table;
}

#if defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
BITDECODING_TARGET("avx2")
void decode_planes_avx2(const uint8_t * packed, size_t n, int planes, uint16_t * bits) {
    const size_t plane_bytes = plane_bytes_for(n);
    const plane_masks & table = masks();
    for (int p = 0; p < planes; ++p) {
        const uint8_t * plane = packed + size_t(p) * plane_bytes;
        const uint16_t (*rows)[8] = table.entries[p];
        size_t i = 0;
        // Two plane bytes (16 elements) per 256-bit OR.
        for (; i + 16 <= n; i += 16) {
            const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i *>(rows[plane[i >> 3]]));
            const __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i *>(rows[plane[(i >> 3) + 1]]));
            const __m256i both = _mm256_set_m128i(hi, lo);
            const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bits + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(bits + i), _mm256_or_si256(cur, both));
        }
        for (; i < n; ++i) {
            if ((plane[i >> 3] >> (7 - (i & 7))) & 1u) bits[i] |= uint16_t(1u << (15 - p));
        }
    }
}
#endif

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

void pack_planes_bits(const uint16_t * values, size_t n, int planes, uint8_t * out) {
    const size_t plane_bytes = plane_bytes_for(n);
    std::memset(out, 0, plane_bytes * size_t(planes));
    for (int p = 0; p < planes; ++p) {
        const uint32_t shift = uint32_t(kMaxPlanes - 1 - p); // plane 0 = sign, then magnitude MSB..
        uint8_t * plane = out + size_t(p) * plane_bytes;
        for (size_t i = 0; i < n; ++i) {
            if ((values[i] >> shift) & 1u) {
                plane[i >> 3] |= uint8_t(0x80u >> (i & 7));
            }
        }
    }
}

void pack_planes(const std::vector<float> & values, size_t n, int planes, std::vector<uint8_t> & out) {
    std::vector<uint16_t> bits(n);
    for (size_t i = 0; i < n; ++i) {
        bits[i] = f32_to_f16_bits(values[i]);
    }
    out.resize(plane_bytes_for(n) * size_t(planes));
    pack_planes_bits(bits.data(), n, planes, out.data());
}

void unpack_planes(const uint8_t * packed, size_t n, int planes, uint16_t * bits) {
    std::memset(bits, 0, n * sizeof(uint16_t));
#if defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
    if (active_isa() == isa_level::avx2) {
        decode_planes_avx2(packed, n, planes, bits);
        return;
    }
#endif
    const size_t plane_bytes = plane_bytes_for(n);
    for (int p = 0; p < planes; ++p) {
        const uint32_t shift = uint32_t(kMaxPlanes - 1 - p);
        const uint8_t * plane = packed + size_t(p) * plane_bytes;
        for (size_t i = 0; i < n; ++i) {
            if ((plane[i >> 3] >> (7 - (i & 7))) & 1u) {
                bits[i] |= uint16_t(1u << shift);
            }
        }
    }
}

void decode_planes(const std::vector<uint8_t> & packed, size_t n, int planes,
        std::vector<float> & out) {
    std::vector<uint16_t> bits(n, 0);
    unpack_planes(packed.data(), n, planes, bits.data());
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = f16_bits_to_f32(bits[i]);
}

} // namespace

uint16_t f32_to_f16_bits(float value) {
#if defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
    if (active_isa() != isa_level::scalar) {
        return f32_to_f16_bits_hw(value);
    }
#endif
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exponent = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent <= 0) {
        if (exponent < -10) return uint16_t(sign);
        mantissa |= 0x800000u;
        const uint32_t shift = uint32_t(14 - exponent);
        uint32_t half = mantissa >> shift;
        const uint32_t rest = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rest > halfway || (rest == halfway && (half & 1u))) ++half;
        return uint16_t(sign | half);
    }
    if (exponent >= 31) return uint16_t(sign | 0x7C00u); // saturate to inf
    uint32_t half = sign | (uint32_t(exponent) << 10) | (mantissa >> 13);
    const uint32_t rest = mantissa & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;
    return uint16_t(half);
}

float f16_bits_to_f32(uint16_t bits) {
#if defined(BITDECODING_X86) && (defined(__clang__) || defined(__GNUC__))
    if (active_isa() != isa_level::scalar) {
        return f16_bits_to_f32_hw(bits);
    }
#endif
    const uint32_t sign = uint32_t(bits & 0x8000u) << 16;
    uint32_t exponent = (bits >> 10) & 0x1Fu;
    uint32_t mantissa = bits & 0x3FFu;
    uint32_t out = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            out = sign;
        } else {
            exponent = 127 - 15 + 1;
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
        out = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &out, sizeof(value));
    return value;
}

std::string kernel_name() {
    switch (active_isa()) {
        case isa_level::avx2: return "avx2";
        case isa_level::scalar: break;
    }
    return "scalar";
}

bool validate(const block & in, std::string * error) {
    const block_header & h = in.header;
    if (h.magic != kBlockMagic) return fail(error, "bad magic");
    if (h.version != kBlockVersion) return fail(error, "unsupported version");
    if ((h.flags & (kBlockHasK | kBlockHasV)) != (kBlockHasK | kBlockHasV)) {
        return fail(error, "block is missing a K or V plane set");
    }
    if (h.rows == 0) return fail(error, "no rows");
    if (h.head_dim == 0) return fail(error, "no head_dim");
    if (h.k_planes == 0 || h.k_planes > kMaxPlanes || h.v_planes == 0 || h.v_planes > kMaxPlanes) {
        return fail(error, "stored planes must be 1..16");
    }
    const size_t plane_bytes = plane_bytes_for(size_t(h.rows) * size_t(h.head_dim));
    if (in.k_planes.size() != plane_bytes * size_t(h.k_planes) ||
            in.v_planes.size() != plane_bytes * size_t(h.v_planes)) {
        return fail(error, "payload size mismatch");
    }
    return true;
}

bool encode(const std::vector<float> & k, const std::vector<float> & v, int rows, int head_dim,
        int planes, block & out, std::string * error) {
    out = {};
    if (rows <= 0) return fail(error, "no rows");
    if (head_dim <= 0) return fail(error, "no head_dim");
    if (planes < 1 || planes > kMaxPlanes) return fail(error, "planes must be 1..16");
    const size_t n = size_t(rows) * size_t(head_dim);
    if (k.size() != n || v.size() != n) return fail(error, "K/V row size mismatch");
    out.header.magic = kBlockMagic;
    out.header.version = kBlockVersion;
    out.header.flags = kBlockHasK | kBlockHasV;
    out.header.rows = uint32_t(rows);
    out.header.head_dim = uint32_t(head_dim);
    out.header.k_planes = uint16_t(planes);
    out.header.v_planes = uint16_t(planes);
    pack_planes(k, n, planes, out.k_planes);
    pack_planes(v, n, planes, out.v_planes);
    return true;
}

bool decode(const block & in, int planes, std::vector<float> & k_out, std::vector<float> & v_out,
        std::string * error) {
    k_out.clear();
    v_out.clear();
    if (!validate(in, error)) return false;
    if (planes < 0 || planes > kMaxPlanes) return fail(error, "planes must be 0..16");
    const size_t n = size_t(in.header.rows) * size_t(in.header.head_dim);
    decode_planes(in.k_planes, n, std::min(planes, int(in.header.k_planes)), k_out);
    decode_planes(in.v_planes, n, std::min(planes, int(in.header.v_planes)), v_out);
    return true;
}

bool estimate(const block & in, int planes, compute_estimate & out, std::string * error) {
    out = {};
    if (!validate(in, error)) return false;
    if (planes < 0 || planes > kMaxPlanes) return fail(error, "planes must be 0..16");
    const size_t plane_bytes = plane_bytes_for(size_t(in.header.rows) * size_t(in.header.head_dim));
    const int k_used = std::min(planes, int(in.header.k_planes));
    const int v_used = std::min(planes, int(in.header.v_planes));
    out.header_bytes = kSerializedHeaderBytes;
    out.k_bytes = uint64_t(k_used) * plane_bytes;
    out.v_bytes = uint64_t(v_used) * plane_bytes;
    out.total_bytes = out.header_bytes + out.k_bytes + out.v_bytes;
    out.full_bytes = out.header_bytes + uint64_t(in.header.k_planes) * plane_bytes +
            uint64_t(in.header.v_planes) * plane_bytes;
    out.fraction = out.full_bytes > 0 ? double(out.total_bytes) / double(out.full_bytes) : 0.0;
    return true;
}

bool attention(const std::vector<float> & k_rows, const std::vector<float> & v_rows,
        int rows, int head_dim, const std::vector<float> & query, std::vector<float> & out,
        std::vector<float> * weights, std::string * error) {
    out.assign(query.size(), 0.0f);
    if (weights) weights->clear();
    if (rows <= 0 || head_dim <= 0) return fail(error, "no rows");
    if (query.empty()) return fail(error, "empty query");
    if (k_rows.size() != size_t(rows) * size_t(head_dim) ||
            v_rows.size() != size_t(rows) * size_t(head_dim)) {
        return fail(error, "row size mismatch");
    }
    if (query.size() != size_t(head_dim)) return fail(error, "query width mismatch");
    // Exact softmax weighting over the (partially) decoded rows.
    std::vector<double> scores(size_t(rows), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (int r = 0; r < rows; ++r) {
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            dot += double(k_rows[size_t(r) * head_dim + d]) * double(query[size_t(d)]);
        }
        scores[size_t(r)] = dot;
        max_score = std::max(max_score, dot);
    }
    double sum = 0.0;
    for (auto & score : scores) {
        score = std::exp(score - max_score);
        sum += score;
    }
    if (weights) weights->assign(size_t(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const double weight = sum > 0.0 ? scores[size_t(r)] / sum : 0.0;
        if (weights) (*weights)[size_t(r)] = float(weight);
        for (int d = 0; d < head_dim; ++d) {
            out[size_t(d)] += float(weight * double(v_rows[size_t(r) * head_dim + d]));
        }
    }
    return true;
}

bool attention_block(const block & in, int planes, const std::vector<float> & query,
        std::vector<float> & out, std::vector<float> * weights, std::string * error) {
    out.clear();
    if (weights) weights->clear();
    std::vector<float> k, v;
    if (!decode(in, planes, k, v, error)) return false;
    return attention(k, v, int(in.header.rows), int(in.header.head_dim), query, out, weights, error);
}

namespace {

void row_put_u16(uint8_t * row, uint16_t value) {
    row[0] = uint8_t(value);
    row[1] = uint8_t(value >> 8);
}

void row_put_u32(uint8_t * row, uint32_t value) {
    for (int i = 0; i < 4; ++i) row[i] = uint8_t(value >> (8 * i));
}

uint16_t row_get_u16(const uint8_t * row) {
    return uint16_t(row[0] | (uint16_t(row[1]) << 8));
}

uint32_t row_get_u32(const uint8_t * row) {
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= uint32_t(row[i]) << (8 * i);
    return value;
}

} // namespace

size_t row_bytes(size_t n, int planes) {
    if (n == 0 || n > 0xFFFF || planes <= 0 || planes > kMaxPlanes) {
        return 0;
    }
    return kRowHeaderBytes + plane_bytes_for(n) * size_t(planes);
}

bool is_row(const uint8_t * row, size_t row_size, size_t n, int planes) {
    if (row == nullptr || planes <= 0 || planes > kMaxPlanes || row_size < row_bytes(n, planes)) {
        return false;
    }
    return row_get_u32(row) == kRowMagic && row[4] == kRowVersion &&
            row[5] == uint8_t(planes) && row_get_u16(row + 6) == uint16_t(n);
}

bool encode_row(uint8_t * row, size_t row_size, const uint16_t * values, size_t n, int planes,
        std::string * error) {
    if (row == nullptr || values == nullptr) return fail(error, "no row or values");
    if (planes <= 0 || planes > kMaxPlanes) return fail(error, "planes must be 1..16");
    if (n == 0 || n > 0xFFFF) return fail(error, "unsupported row width");
    if (row_size < row_bytes(n, planes)) return fail(error, "row is too small for the block");
    row_put_u32(row, kRowMagic);
    row[4] = uint8_t(kRowVersion);
    row[5] = uint8_t(planes);
    row_put_u16(row + 6, uint16_t(n));
    pack_planes_bits(values, n, planes, row + kRowHeaderBytes);
    return true;
}

bool decode_row(const uint8_t * row, size_t row_size, uint16_t * values, size_t n,
        std::string * error) {
    if (row == nullptr || values == nullptr) return fail(error, "no row or values");
    if (row_get_u32(row) != kRowMagic || row[4] != kRowVersion) return fail(error, "not a bit-plane row");
    const int planes = row[5];
    if (planes <= 0 || planes > kMaxPlanes) return fail(error, "invalid plane count");
    if (row_get_u16(row + 6) != uint16_t(n)) return fail(error, "row width mismatch");
    if (row_size < row_bytes(n, planes)) return fail(error, "row is truncated");
    unpack_planes(row + kRowHeaderBytes, n, planes, values);
    return true;
}

} // namespace server_bitdecoding

