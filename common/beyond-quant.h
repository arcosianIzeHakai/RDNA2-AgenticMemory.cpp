#pragma once
// 1245 - Beyond: anisotropic, non-uniform 4-bit quantization with implicit
// regularization.
//
// Format: 32 weights per block, 4-bit indices into one shared 16-entry level
// table per tensor, plus an fp16 affine scale and offset per block:
//
//     w_hat = m + d * level[code]          (per block)
//     x_hat = w_hat * channel_scale[j]     (anisotropic preconditioning)
//
// Stored bits per weight: 4 (code) + 16/32 (scale) + 16/32 (offset) = 5.0,
// plus one 16-float level table per tensor. Standard Q4_0 stores 4.5
// bits/weight (code + fp16 scale, no offset), so the comparison against Q4_0
// is reported alongside a same-format uniform-level baseline that isolates
// the gain of the non-uniform table from the extra offset bit.
//
// The level table is fitted on calibration data with Lloyd-Max iterations
// plus explicit spacing/shape constraints (implicit regularization: levels
// stay ordered, separated, zero-mean and unit-variance). Channel scales are
// fitted from per-column energy and normalized so their geometric mean is 1.
// This is offline calibration, not training: no gradients, no model update.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace common_beyond_quant {

constexpr int block_size = 32;
constexpr int n_levels   = 16;

// 20 bytes per 32 weights.
struct block {
    uint16_t d = 0;                // fp16 affine scale
    uint16_t m = 0;                // fp16 affine offset
    std::array<uint8_t, 16> qs{};   // 32 4-bit codes, low nibble first
};

struct codebook {
    std::array<float, n_levels> levels{};
};

struct quantized_tensor {
    int64_t rows = 0;
    int64_t cols = 0;
    codebook cb;
    std::vector<float> channel_scales; // one per column; empty means all 1
    std::vector<block> blocks;         // row-major, (rows*cols)/block_size
};

// Stored bits per weight of the block encoding itself (5.0).
double effective_bits_per_weight();

// Fits the shared level table on samples with Lloyd-Max iterations. After
// every iteration levels are sorted, recentered to mean 0, rescaled to near
// unit variance and then pushed apart by min_spacing (the separation is a
// guarantee in normalized units). Returns a uniform table when there are too
// few usable samples.
codebook fit_codebook(const float * data, size_t n, int iterations = 8, float min_spacing = 0.02f);

// Fits the level table on what the encoder actually sees: every calibration
// block is affine-normalized to its own [0,1] range (exactly like the block
// encoder) and the levels are fitted to those residuals. This is the table
// that can beat uniformly spaced levels; the plain distribution fit above
// cannot, because per-block affine normalization flattens the marginals.
codebook fit_codebook_from_blocks(const float * data, int64_t rows, int64_t cols,
        const std::vector<float> & channel_scales, int iterations = 10, float min_spacing = 0.02f);

// Per-column RMS scales normalized to geometric mean 1 and clamped to
// [1/32, 32]. Columns of equal energy all get 1.0.
std::vector<float> fit_channel_scales(const float * data, int64_t rows, int64_t cols);

// Encodes the matrix. `channel_scales` may be empty (all ones). The codes are
// chosen against the fp16-rounded scale/offset, so dequantize() reproduces
// exactly the values the encoder scored.
void quantize(const float * data, int64_t rows, int64_t cols,
        const codebook & cb, const std::vector<float> & channel_scales,
        quantized_tensor & out);

// Encodes one 32-value block (no channel scaling). Exposed for unit checks.
block quantize_block(const float * values, const codebook & cb);
void dequantize_block(const block & b, const codebook & cb, float * out);

void dequantize(const quantized_tensor & q, float * out);

// Mean squared error and cosine similarity between equal-length buffers.
double reconstruction_mse(const float * a, const float * b, size_t n);
double cosine_similarity(const float * a, const float * b, size_t n);

// One-line format summary for receipts, e.g.
// "beyond4 block=32 levels=16 bits=5.0".
std::string describe();

} // namespace common_beyond_quant
