#include "server-palquant-graph.h"

namespace server_palquant {

graph_node build_attention_node(ggml_context * ctx, size_t count, size_t n_blocks,
        size_t payload_bytes, size_t header_words, ggml_custom_op_t op, void * userdata) {
    graph_node node;
    if (ctx == nullptr || op == nullptr || count == 0 || n_blocks == 0 ||
            payload_bytes == 0 || header_words == 0) {
        return node;
    }
    node.query   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, int64_t(count));
    node.payload = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, int64_t(payload_bytes));
    node.header  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(header_words));
    ggml_tensor * args[3] = { node.query, node.payload, node.header };
    node.scores = ggml_custom_4d(ctx, GGML_TYPE_F32, int64_t(n_blocks), 1, 1, 1, args, 3, op, 1, userdata);
    if (node.scores != nullptr) {
        // The magic is the node contract: a backend must not interpret an
        // ordinary attention node as PalQuant.
        node.scores->op_params[0] = PALQUANT_NODE_MAGIC;
    }
    return node;
}

} // namespace server_palquant
