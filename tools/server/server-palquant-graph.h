#pragma once
// 1117 PalQuant graph producer - the node contract the HIP launcher consumes.
//
// Builds the mixed-format attention node: a query tensor, a K payload tensor
// ([scale][bit-packed codes] per block), a header tensor (4 bits of format per
// block) and a custom op carrying the PalQuant magic in op_params. The CPU
// backend runs the supplied reference callback; the HIP backend recognizes the
// same magic.

#include "ggml.h"

#include <cstddef>
#include <cstdint>

namespace server_palquant {

// Must match PALQUANT_ATTN_MAGIC in ggml/src/ggml-cuda/palquant-attn.cuh.
constexpr int32_t PALQUANT_NODE_MAGIC = 0x50414C51; // "PALQ"

struct graph_node {
    ggml_tensor * query   = nullptr;
    ggml_tensor * payload = nullptr;
    ggml_tensor * header  = nullptr;
    ggml_tensor * scores  = nullptr;
};

// Creates the tensors in `ctx` and the custom op. The returned tensors have no
// data until the backend buffer is allocated; `scores` carries the magic.
graph_node build_attention_node(ggml_context * ctx, size_t count, size_t n_blocks,
        size_t payload_bytes, size_t header_words, ggml_custom_op_t op, void * userdata);

} // namespace server_palquant
