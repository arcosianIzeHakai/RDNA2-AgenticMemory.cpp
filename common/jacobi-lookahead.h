#pragma once

// Jacobi / Lookahead decoding: fixed-point iteration over the model's own
// predictions, with an n-gram pool collected from every iteration.
//
// The lookahead branch decodes a short window of positions on the live
// context, updates the window with the Jacobi rule
//
//     y_{i+1} = argmax P( . | y_{<=i} )
//
// until the window stops changing (a fixed point) or the iteration budget is
// spent, and records the n-grams seen at every iteration. The scratch KV
// entries of the window are removed before returning, so the caller's context
// is left exactly at the prompt boundary.
//
// This is the iteration half of the method. The n-gram pool is the lookahead
// half: it is what a draft source proposes and what the target verifies.

#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace jacobi_lookahead {

struct config {
    uint32_t window    = 8;   // lookahead window length (positions decoded per iteration)
    uint32_t max_iters = 8;   // iteration budget
    size_t   ngram_len = 4;   // n-gram key length stored in the pool
    size_t   max_pool  = 4096;
};

struct result {
    bool        ran        = false;
    uint32_t    iterations = 0;
    bool        converged  = false;
    std::string error;

    // The window at the fixed point, anchored by the last prompt token.
    std::vector<int32_t> fixed_point;

    // n-gram pool: key (ngram_len tokens) -> continuation observed after it.
    std::map<std::vector<int32_t>, std::vector<int32_t>> pool;

    // Draft statistics measured against the model's own later output.
    uint32_t ngrams_collected = 0;
};

// Runs the lookahead branch on `ctx` for the sequence `seq_id`, starting at
// position `start_pos` (which must equal the number of tokens already in the
// sequence). `anchor` is the last token of the prompt; it seeds the window.
//
// The scratch KV entries written at [start_pos, start_pos + window) are
// removed before the function returns.
result run(llama_context * ctx,
           llama_seq_id  seq_id,
           llama_pos     start_pos,
           int32_t       anchor,
           const config & cfg = {});

} // namespace jacobi_lookahead
