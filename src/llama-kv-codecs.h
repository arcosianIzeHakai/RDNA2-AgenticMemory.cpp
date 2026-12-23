#pragma once

// 1120 BitDecoding, 1121 PrismKV, 1122 H1B-KV: KV layout/quantization codecs.
//
// Each codec is a self-contained encoder plus a reference decoder. The
// decoder is the specification: a layout kernel must reproduce it bit-exactly.
// These are host codecs over f32/f16 arrays; the HIP-side readers are not part
// of this slice.
//
// BitDecoding (1120): the 16 bits of each f16 KV value are transposed into bit
//   planes, most significant plane first, so a reader can decode a prefix of
//   the planes and stop (progressive decode). Full planes round-trip exactly;
//   a truncated decode keeps the high bits and zeroes the rest.
//
// PrismKV (1121): a block of 32 values is split into magnitude bands: one base
//   exponent per block, then per element a sign, an exponent delta and a
//   mantissa. The mantissa width is the per-block budget, so blocks of
//   large-dynamic-range values spend their bits where they matter. Error is
//   relative: |decoded - v| <= 2^(exp(v) - mantissa_bits) for representable v.
//
// H1B-KV (1122): 1-bit sign plus high magnitude bits per element and a sparse
//   residual: the `n_residual` entries whose high-bit rounding is worst get one
//   extra half-bit of magnitude. Non-listed entries have
//   |error| <= scale/2^(high_bits+1), listed entries at most half of that.

#include <cstddef>
#include <cstdint>

#include "llama.h"

// ---- 1120 BitDecoding -------------------------------------------------------

// number of f16 bit planes
constexpr uint32_t LLAMA_BITDECODING_PLANES = 16;

// bytes for n values at `planes` planes (header included)
LLAMA_API size_t llama_bitdecoding_size(uint32_t n, uint32_t planes);

// values: [n] f16 bit patterns. out must hold llama_bitdecoding_size.
LLAMA_API void llama_bitdecoding_pack(const uint16_t * values, uint32_t n, uint32_t planes, uint8_t * out);

// decodes the stored planes; the planes that were not stored read as 0.
// n_out receives the stored element count. Returns false on a bad header.
LLAMA_API bool llama_bitdecoding_unpack(const uint8_t * in, uint32_t planes, uint32_t * n_out, uint16_t * out);

// ---- 1121 PrismKV -----------------------------------------------------------

struct llama_prismkv_config {
    uint32_t mantissa_bits = 4; // per-element mantissa budget
    uint32_t exp_bits      = 3; // exponent delta field width (bands per block)
};

LLAMA_API size_t llama_prismkv_size(uint32_t n, const llama_prismkv_config & cfg);
LLAMA_API void   llama_prismkv_pack(const float * values, uint32_t n, const llama_prismkv_config & cfg, uint8_t * out);
LLAMA_API bool   llama_prismkv_unpack(const uint8_t * in, const llama_prismkv_config & cfg, uint32_t * n_out, float * out);

// ---- 1122 H1B-KV ------------------------------------------------------------

struct llama_h1b_config {
    uint32_t high_bits  = 4; // magnitude bits after the sign
    uint32_t n_residual = 8; // sparse correction bits per block of 32
};

LLAMA_API size_t llama_h1b_size(uint32_t n, const llama_h1b_config & cfg);
LLAMA_API void   llama_h1b_pack(const float * values, uint32_t n, const llama_h1b_config & cfg, uint8_t * out);
LLAMA_API bool   llama_h1b_unpack(const uint8_t * in, const llama_h1b_config & cfg, uint32_t * n_out, float * out);
