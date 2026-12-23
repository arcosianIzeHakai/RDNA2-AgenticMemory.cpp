#pragma once
// 1117 PalQuant first slice - per-block format selection by measured
// reconstruction error, with no calibration data.
//
// For each block the selector measures the symmetric-quantization error of
// every candidate bit width and picks the cheapest format whose error is no
// worse than the q8_0 reference on that block. Easy blocks shrink; a hard
// block is never given less precision than the reference.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_palquant {

struct config {
    std::vector<int> formats = { 2, 3, 4, 8 }; // candidate bit widths
    int    reference_bits = 8;   // the q8_0 baseline
    double tolerance      = 0.0; // absolute MSE allowance over the reference error
};

struct block_choice {
    int    bits  = -1;  // -1 when no format qualifies
    double error = 0.0; // measured mean squared error of the chosen format
};

// Symmetric per-block quantization MSE at `bits` (scale = max|v|/(2^(bits-1)-1)).
double quantize_error(const float * values, size_t n, int bits);

// Cheapest qualifying format for one block, or bits = -1 with the reference
// error when none qualifies.
block_choice select_block(const float * values, size_t n, const config & cfg = {});

// One header word packs the format of `blocks_per_word` consecutive KV blocks,
// `bits_per_format` bits each. Format 0 is the unset sentinel.
struct block_header {
    static constexpr size_t  blocks_per_word = 8;
    static constexpr size_t  bits_per_format = 4;
    static constexpr uint8_t unset           = 0;

    uint32_t word = 0;

    bool set(size_t index, uint8_t format);
    uint8_t get(size_t index) const;
    static size_t words_for(size_t blocks) {
        return blocks == 0 ? 0 : (blocks + blocks_per_word - 1) / blocks_per_word;
    }
};

struct format_set; // defined below

// Bit-packs signed codes at `bits` per value (two's-complement field, LSB
// first). The payload is ceil(count * bits / 8) bytes.
std::vector<uint8_t> pack_codes(const std::vector<int8_t> & codes, int bits);
bool unpack_codes(const uint8_t * data, size_t nbytes, size_t count, int bits,
        std::vector<int8_t> & out, std::string * error = nullptr);

// One packed block: its scale and bit-packed signed codes.
struct packed_block {
    float                scale = 0.0f;
    std::vector<uint8_t> bytes;
};

// Dequantizes one block at `format` bits: value = code * scale.
bool dequantize_block(uint8_t format, const packed_block & block, size_t count,
        std::vector<float> & out, std::string * error = nullptr);

// Dequantizes a mixed set: the header carries each block's format.
bool dequantize_set(const format_set & header, const std::vector<packed_block> & blocks,
        size_t count_per_block, std::vector<float> & out, std::string * error = nullptr);

// Reference KQ scores for one query over a mixed-format KV set: every K token
// is dequantized at its own format and dotted with the query. `query` has
// count_per_block entries (the KV head width).
bool attention_scores(const std::vector<float> & query,
        const format_set & key_header, const std::vector<packed_block> & key_blocks,
        size_t count_per_block, std::vector<float> & scores, std::string * error = nullptr);

// Reference softmax-weighted V accumulation with one scalar per KV token:
// out = sum_t softmax(scores)[t] * v[t], V read through its own header.
bool attention_output(const std::vector<float> & query,
        const format_set & key_header, const std::vector<packed_block> & key_blocks,
        const format_set & value_header, const std::vector<packed_block> & value_blocks,
        size_t count_per_block, float & out, std::string * error = nullptr);

// A mixed block set: the format of every block and its packed header words.
struct format_set {
    std::vector<uint8_t>  formats;
    std::vector<uint32_t> words;

    std::vector<uint32_t> pack() const;
    static bool unpack(const std::vector<uint32_t> & words, size_t n_blocks,
            format_set & out, std::string * error = nullptr);
};

// A block produced by the write path: its format (also recorded in the header)
// plus the packed payload.
struct written_block {
    uint8_t      format = 0;
    packed_block block;
};

// Write path: selects the cheapest qualifying format for a float block, packs
// its codes and appends the format to `header`. On failure nothing is appended.
bool write_block(const float * values, size_t n, const config & cfg,
        format_set & header, written_block & out, std::string * error = nullptr);

} // namespace server_palquant
