#pragma once

// 1117 - PalQuant: per-(layer, head, chunk) KV format selection from a
// codebook by measured reconstruction error.
//
// Every block of KV values is quantized with each codebook format and
// dequantized again; the block keeps the cheapest format (fewest bits per
// weight) whose reconstruction error is no worse than q8_0's error on that
// block. Hard blocks - outliers, heavy tails - therefore never drop below
// q8_0 precision, while easy blocks fall to 2-4 bits.
//
// The codebook is the set of ggml block formats the backend can store and read
// natively; the selection only needs their quantize/dequantize reference
// functions.

#include <cstdint>
#include <vector>

#include "ggml.h"
#include "llama.h"

struct llama_palquant_format {
    ggml_type type;
    uint32_t  bits;    // nominal bits per weight, the cost
    const char * name;
};

struct llama_palquant_config {
    // formats in any order; the selector sorts by cost. The q8_0 entry is the
    // quality floor and must be present.
    std::vector<llama_palquant_format> codebook = {
        { GGML_TYPE_Q2_0S, 2, "q2_0" },
        { GGML_TYPE_Q3_0,  3, "q3_0" },
        { GGML_TYPE_Q4_0,  4, "q4_0" },
        { GGML_TYPE_Q5_0,  5, "q5_0" },
        { GGML_TYPE_Q8_0,  8, "q8_0" },
    };
    ggml_type floor_type = GGML_TYPE_Q8_0; // never worse than this format
};

struct llama_palquant_choice {
    uint32_t format = 0;      // index into the sorted codebook
    ggml_type type  = GGML_TYPE_Q8_0;
    float error     = 0.0f;   // measured reconstruction MSE of the choice
    float floor_error = 0.0f; // measured MSE of the floor format
    uint32_t bits   = 8;
};

// Chooses the format for one block of `n` f32 values (n must be a multiple of
// every candidate block size; other formats are skipped). The returned
// `format` indexes the cost-sorted codebook of the config.
LLAMA_API llama_palquant_choice llama_palquant_select(
        const float * values, uint32_t n, const llama_palquant_config & cfg);

// Convenience: run the selector over a whole tensor viewed as chunks of
// `chunk` values; returns one choice per chunk. chunks that do not fit a
// format's block size are skipped by that format.
LLAMA_API std::vector<llama_palquant_choice> llama_palquant_select_chunks(
        const float * values, uint32_t n, uint32_t chunk,
        const llama_palquant_config & cfg);

// Mean squared reconstruction error of one format on one block; inf when the
// format cannot represent the block (block size does not divide n).
LLAMA_API float llama_palquant_error(
        const float * values, uint32_t n, ggml_type type);
