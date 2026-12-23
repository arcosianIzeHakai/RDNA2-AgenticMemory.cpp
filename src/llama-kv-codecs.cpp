#include "llama-kv-codecs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr uint32_t CODEC_MAGIC = 0x4B564331; // "KVC1"

// LSB-first bit writer/reader over a byte span.
struct bit_writer {
    uint8_t * out;
    size_t    bit = 0;
    explicit bit_writer(uint8_t * out) : out(out) {}
    void put(uint32_t v, uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            if ((v >> i) & 1u) {
                out[bit >> 3] |= uint8_t(1u << (bit & 7));
            }
            ++bit;
        }
    }
    size_t bytes() const { return (bit + 7) / 8; }
};

struct bit_reader {
    const uint8_t * in;
    size_t          bit = 0;
    explicit bit_reader(const uint8_t * in) : in(in) {}
    uint32_t get(uint32_t n) {
        uint32_t v = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if ((in[bit >> 3] >> (bit & 7)) & 1u) {
                v |= 1u << i;
            }
            ++bit;
        }
        return v;
    }
};

void write_u32(uint8_t * out, uint32_t v) { std::memcpy(out, &v, 4); }
uint32_t read_u32(const uint8_t * in) { uint32_t v; std::memcpy(&v, in, 4); return v; }

} // namespace

// ---- 1120 BitDecoding -------------------------------------------------------

size_t llama_bitdecoding_size(uint32_t n, uint32_t planes) {
    const uint64_t bits = uint64_t(n) * std::min(planes, LLAMA_BITDECODING_PLANES);
    return 12 + (bits + 7) / 8;
}

void llama_bitdecoding_pack(const uint16_t * values, uint32_t n, uint32_t planes, uint8_t * out) {
    planes = std::min(planes, LLAMA_BITDECODING_PLANES);
    write_u32(out, CODEC_MAGIC);
    write_u32(out + 4, n);
    write_u32(out + 8, planes);
    bit_writer w(out + 12);
    for (uint32_t p = 0; p < planes; ++p) {
        const uint32_t shift = LLAMA_BITDECODING_PLANES - 1 - p; // MSB plane first
        for (uint32_t i = 0; i < n; ++i) {
            w.put((values[i] >> shift) & 1u, 1);
        }
    }
}

bool llama_bitdecoding_unpack(const uint8_t * in, uint32_t planes, uint32_t * n_out, uint16_t * out) {
    if (read_u32(in) != CODEC_MAGIC) {
        return false;
    }
    const uint32_t n = read_u32(in + 4);
    const uint32_t stored = std::min(read_u32(in + 8), LLAMA_BITDECODING_PLANES);
    planes = std::min(planes, stored);
    bit_reader r(in + 12);
    std::fill(out, out + n, uint16_t(0));
    for (uint32_t p = 0; p < planes; ++p) {
        const uint32_t shift = LLAMA_BITDECODING_PLANES - 1 - p;
        for (uint32_t i = 0; i < n; ++i) {
            out[i] |= uint16_t(r.get(1) << shift);
        }
    }
    *n_out = n;
    return true;
}

// ---- 1121 PrismKV -----------------------------------------------------------

namespace {

constexpr uint32_t PRISM_BLOCK = 32;

int32_t float_exp(float v) {
    int e = 0;
    std::frexp(std::fabs(v), &e); // v = m * 2^e, m in [0.5, 1)
    return e - 1;                // floor(log2|v|): the band's lower edge
}

} // namespace

size_t llama_prismkv_size(uint32_t n, const llama_prismkv_config & cfg) {
    const uint64_t per_block = 32 /*base exp*/ + 1 /*zero plane*/ +
        uint64_t(PRISM_BLOCK) * (1 + cfg.exp_bits + cfg.mantissa_bits);
    const uint64_t blocks = (n + PRISM_BLOCK - 1) / PRISM_BLOCK;
    return 12 + (per_block * blocks + 7) / 8;
}

void llama_prismkv_pack(const float * values, uint32_t n, const llama_prismkv_config & cfg, uint8_t * out) {
    write_u32(out, CODEC_MAGIC);
    write_u32(out + 4, n);
    write_u32(out + 8, (cfg.mantissa_bits & 0xFF) | (cfg.exp_bits << 8));
    bit_writer w(out + 12);
    const uint32_t max_delta = (1u << cfg.exp_bits) - 1;
    const uint32_t max_mant  = (1u << cfg.mantissa_bits) - 1;

    for (uint32_t b0 = 0; b0 < n; b0 += PRISM_BLOCK) {
        const uint32_t len = std::min(PRISM_BLOCK, n - b0);
        // base exponent: the smallest magnitude band of the block
        int32_t base = std::numeric_limits<int32_t>::max();
        for (uint32_t i = 0; i < len; ++i) {
            if (values[b0 + i] != 0.0f && std::isfinite(values[b0 + i])) {
                base = std::min(base, float_exp(values[b0 + i]));
            }
        }
        if (base == std::numeric_limits<int32_t>::max()) {
            base = 0;
        }
        w.put(uint32_t(base) & 0xFFu, 8);
        for (uint32_t i = 0; i < len; ++i) {
            const float v = values[b0 + i];
            const bool zero = v == 0.0f || !std::isfinite(v);
            w.put(zero ? 1u : 0u, 1);
            if (zero) {
                continue;
            }
            w.put(v < 0.0f ? 1u : 0u, 1);
            const int32_t e = float_exp(v);
            const uint32_t delta = (uint32_t) std::clamp<int32_t>(e - base, 0, (int32_t) max_delta);
            w.put(delta, cfg.exp_bits);
            // mantissa of the normalized fraction in [1, 2)
            const float frac = std::fabs(v) / std::ldexp(1.0f, base + (int32_t) delta) - 1.0f;
            const uint32_t mant = (uint32_t) std::lround(std::clamp(frac, 0.0f, 1.0f) * max_mant);
            w.put(mant, cfg.mantissa_bits);
        }
    }
}

bool llama_prismkv_unpack(const uint8_t * in, const llama_prismkv_config & cfg, uint32_t * n_out, float * out) {
    if (read_u32(in) != CODEC_MAGIC) {
        return false;
    }
    const uint32_t n = read_u32(in + 4);
    const uint32_t packed_cfg = read_u32(in + 8);
    const uint32_t mant_bits = packed_cfg & 0xFF;
    const uint32_t exp_bits  = (packed_cfg >> 8) & 0xFF;
    (void) cfg; // the header carries the parameters the block was packed with
    bit_reader r(in + 12);
    const float inv_mant = 1.0f / float((1u << mant_bits) - 1);

    for (uint32_t b0 = 0; b0 < n; b0 += PRISM_BLOCK) {
        const uint32_t len = std::min(PRISM_BLOCK, n - b0);
        int32_t base = (int32_t) (r.get(8) << 24) >> 24; // sign-extend
        for (uint32_t i = 0; i < len; ++i) {
            const bool zero = r.get(1) != 0;
            if (zero) {
                out[b0 + i] = 0.0f;
                continue;
            }
            const float sign = r.get(1) ? -1.0f : 1.0f;
            const int32_t delta = (int32_t) r.get(exp_bits);
            const uint32_t mant = r.get(mant_bits);
            const float mag = std::ldexp(1.0f + inv_mant * (float) mant, base + delta);
            out[b0 + i] = sign * mag;
        }
    }
    *n_out = n;
    return true;
}

// ---- 1122 H1B-KV ------------------------------------------------------------

namespace {

constexpr uint32_t H1B_BLOCK = 32;

} // namespace

size_t llama_h1b_size(uint32_t n, const llama_h1b_config & cfg) {
    const uint64_t per_block = 16 /*f16 scale*/ + uint64_t(H1B_BLOCK) * (1 + cfg.high_bits) +
        uint64_t(cfg.n_residual) * 6 /*5-bit index + 1-bit direction*/;
    const uint64_t blocks = (n + H1B_BLOCK - 1) / H1B_BLOCK;
    return 12 + (per_block * blocks + 7) / 8;
}

void llama_h1b_pack(const float * values, uint32_t n, const llama_h1b_config & cfg, uint8_t * out) {
    write_u32(out, CODEC_MAGIC);
    write_u32(out + 4, n);
    write_u32(out + 8, (cfg.high_bits & 0xFF) | (cfg.n_residual << 8));
    bit_writer w(out + 12);
    const uint32_t max_high = (1u << cfg.high_bits) - 1;

    for (uint32_t b0 = 0; b0 < n; b0 += H1B_BLOCK) {
        const uint32_t len = std::min(H1B_BLOCK, n - b0);
        float scale = 0.0f;
        for (uint32_t i = 0; i < len; ++i) {
            scale = std::max(scale, std::fabs(values[b0 + i]));
        }
        const uint16_t scale_h = ggml_fp32_to_fp16(scale);
        scale = ggml_fp16_to_fp32(scale_h);
        w.put(scale_h, 16);
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;

        // high magnitude bits and the rounding residual of each element
        std::vector<uint32_t> high(len, 0);
        std::vector<float>    resid(len, 0.0f);
        for (uint32_t i = 0; i < len; ++i) {
            const float u = std::fabs(values[b0 + i]) * inv * (float) max_high;
            high[i] = (uint32_t) std::lround(std::clamp(u, 0.0f, (float) max_high));
            resid[i] = u - (float) high[i]; // + means the high value is too low
        }
        for (uint32_t i = 0; i < len; ++i) {
            w.put(values[b0 + i] < 0.0f ? 1u : 0u, 1);
            w.put(high[i], cfg.high_bits);
        }
        // the entries with the worst rounding get one correction bit
        std::vector<uint32_t> order(len);
        for (uint32_t i = 0; i < len; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (resid[a] != resid[b]) {
                return std::fabs(resid[a]) > std::fabs(resid[b]);
            }
            return a < b;
        });
        for (uint32_t r = 0; r < cfg.n_residual && r < len; ++r) {
            const uint32_t i = order[r];
            w.put(i, 5);
            w.put(resid[i] >= 0.0f ? 1u : 0u, 1);
        }
    }
}

bool llama_h1b_unpack(const uint8_t * in, const llama_h1b_config & cfg, uint32_t * n_out, float * out) {
    if (read_u32(in) != CODEC_MAGIC) {
        return false;
    }
    const uint32_t n = read_u32(in + 4);
    const uint32_t packed_cfg = read_u32(in + 8);
    const uint32_t high_bits  = packed_cfg & 0xFF;
    const uint32_t n_residual = (packed_cfg >> 8) & 0xFFFF;
    (void) cfg;
    bit_reader r(in + 12);
    const uint32_t max_high = (1u << high_bits) - 1;

    for (uint32_t b0 = 0; b0 < n; b0 += H1B_BLOCK) {
        const uint32_t len = std::min(H1B_BLOCK, n - b0);
        const float scale = ggml_fp16_to_fp32((ggml_fp16_t) r.get(16));
        std::vector<uint32_t> sign(len), high(len);
        for (uint32_t i = 0; i < len; ++i) {
            sign[i] = r.get(1);
            high[i] = r.get(high_bits);
        }
        std::vector<int32_t> corr(len, 0);
        for (uint32_t k = 0; k < n_residual && k < len; ++k) {
            const uint32_t i = r.get(5);
            const int32_t dir = r.get(1) ? 1 : -1;
            if (i < len) {
                corr[i] = dir;
            }
        }
        for (uint32_t i = 0; i < len; ++i) {
            const float mag = scale * ((float) high[i] + 0.5f * (float) corr[i]) / (float) max_high;
            out[b0 + i] = sign[i] ? -mag : mag;
        }
    }
    *n_out = n;
    return true;
}
