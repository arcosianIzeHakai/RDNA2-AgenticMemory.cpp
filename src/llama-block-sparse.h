#pragma once

// 1112 - block-sparse attention selection and masked read path.
//
// For one query token the KV positions are grouped into physical blocks of
// `block_size` tokens. A block is causal when it starts at or before the query
// position. The selector keeps:
//   - the query's own (current) block,
//   - the newest `local_blocks` causal blocks,
//   - the `top_k_blocks` highest-scoring remaining causal blocks.
// Ties break on the lower block id so a selection is deterministic. A
// `block_size` of 0 disables the filter: every block is selected and the
// ordinary causal mask applies.
//
// The host side of the read path is implemented here:
//   - a reference indexer that scores KV blocks per query,
//   - the mask transform (finite entries outside the selected blocks become
//     -inf), which is what a masked attention kernel reads,
//   - per-token selected-cell lists for the row-list attention layout.
// The dense path is preserved bit-exactly: selecting every causal block leaves
// the mask untouched.

#include <cstdint>
#include <vector>

#include "llama.h"

struct llama_block_sparse_config {
    uint32_t block_size    = 0;  // tokens per KV block; 0 = dense
    uint32_t top_k_blocks  = 0;  // scored blocks to keep; 0 = no score limit
    uint32_t local_blocks  = 0;  // newest causal blocks always kept
    bool     always_current = true; // keep the query's own block
};

struct llama_block_sparse_selection {
    uint32_t             n_causal_blocks = 0;
    std::vector<int32_t> blocks; // selected block ids, ascending, unique
    std::vector<uint8_t> mask;   // size n_blocks, 1 = selected
};

// `scores` is [n_blocks] (higher = more relevant) and may be null; with a null
// score array a top-k limit cannot rank and only the local/current blocks are
// selected. `query_pos` is the absolute position of the query token.
LLAMA_API llama_block_sparse_selection llama_block_sparse_select(
        const float * scores, uint32_t n_blocks, uint32_t query_pos,
        const llama_block_sparse_config & cfg);

// Upper bound of KV rows one query token can read through this selection:
// every existing cell of a selected block, without the causal cut inside the
// query's own block. Dense attention reads all n_kv_tokens rows.
LLAMA_API uint64_t llama_block_sparse_kv_rows(
        uint32_t n_kv_tokens,
        const llama_block_sparse_config & cfg,
        const llama_block_sparse_selection & selection);

// Exact KV rows one query token at `query_pos` reads: the same blocks with the
// causal cut (cells past the query never enter, even in its own block). This is
// the value the reference kernel reports in rows_read.
LLAMA_API uint64_t llama_block_sparse_kv_rows(
        uint32_t n_kv_tokens, uint32_t query_pos,
        const llama_block_sparse_config & cfg,
        const llama_block_sparse_selection & selection);

// Blocks covering n_kv_tokens: ceil(n_kv_tokens / block_size); 0 for a dense
// or empty configuration.
LLAMA_API uint32_t llama_block_sparse_n_blocks(uint32_t n_kv_tokens, uint32_t block_size);

// Upper bound of selected KV rows one query token reads, i.e. the size a
// row-list or a compacted-mask attention kernel must reserve. Dense = 0 (the
// caller reads n_kv_tokens).
LLAMA_API uint32_t llama_block_sparse_sel_max(const llama_block_sparse_config & cfg);

// Reference indexer. For every block and query token the score is
//   sum_h relu( q[h] . mean(k[h % n_head_kv] over the block members) )
// which is the mean-pooled-key proxy of the design doc (lightning indexer with
// unit head weights). The pooled key is normed and rotated in the real graph;
// this reference keeps the geometry. kv cells past n_kv_tokens never enter.
//   q:      [head_dim, n_head, n_tokens]     f32
//   keys:   [head_dim, n_kv_tokens, n_head_kv] f32
//   scores: [n_blocks, n_tokens]             f32 out, reset by this call
LLAMA_API void llama_block_sparse_score_blocks(
        const float * q, const float * keys,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_block_sparse_config & cfg, float * scores);

// The masked read path: for every token column t the entries of `mask`
// [n_kv_tokens, n_tokens] (f32, row-major, row t = t*n_kv_tokens) that are
// already finite and lie outside the selected blocks become -inf; entries
// inside selected blocks and already-masked entries are left untouched.
// `positions[t]` is the absolute position of query t; `scores` is
// [n_blocks, n_tokens] from llama_block_sparse_score_blocks or null.
LLAMA_API void llama_block_sparse_apply_mask(
        float * mask, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg);

// Selected-cell lists for ggml_flash_attn_ext_rows / the row-list layout.
// rows is [n_sel_max, n_tokens] i32: for every token the ascending cell ids of
// the selected blocks, then -1 padding up to n_sel_max (= llama_block_sparse_sel_max).
LLAMA_API void llama_block_sparse_row_lists(
        int32_t * rows, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg);

// Reference masked attention read over the selected blocks: for every token and
// head the softmax over the KV cells of the selected blocks, causal (cells past
// the query position never enter even inside the current block). Online softmax
// in ascending cell order, so selecting every causal block reproduces the dense
// causal attention of the same algorithm bit-exactly. Only selected cells are
// read - the kernel never touches a cell of an unselected block.
//   q:        [head_dim, n_head, n_tokens]    f32
//   k, v:     [head_dim, n_kv_tokens, n_head_kv] f32
//   out:      [head_dim, n_head, n_tokens]    f32
//   rows_read: optional [n_tokens] out, KV cells read per token.
LLAMA_API void llama_block_sparse_attn(
        const float * q, const float * k, const float * v,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg,
        float * out, uint64_t * rows_read);

// 1112 - opt-in dispatch gate. Off by default; GGML_BLOCK_SPARSE=1 (or any
// value other than empty/"0") enables block-sparse attention in the dispatched
// read path. The gate is read per call so tests and operators can toggle it.
LLAMA_API bool llama_block_sparse_dispatch_enabled();

// 1112 - the configuration resolved from the environment:
// GGML_BLOCK_SPARSE (gate), GGML_BLOCK_SPARSE_BLOCK (default 32),
// GGML_BLOCK_SPARSE_TOP_K (default 0 = every causal block),
// GGML_BLOCK_SPARSE_LOCAL (default 1). With the gate off the returned config is
// dense (block_size 0), so every consumer keeps today's behavior bit-exactly.
LLAMA_API llama_block_sparse_config llama_block_sparse_config_from_env();

// 1112 - masks, in place, the cells outside the selected blocks of each query
// row of a [n_kv_tokens, n_tokens] KQ mask whose causal/sequence masking is
// already applied. Only finite cells are touched, so an already-masked cell
// stays masked and a dense mask is unchanged when every causal block is
// selected. `data` holds f32 values unless is_f16. `cell_positions` is the KV
// position of each mask column (null = column index). `kept` (optional,
// n_tokens) receives the finite cells left per row, which equals
// llama_block_sparse_kv_rows(n_kv, query_pos, cfg, selection).
LLAMA_API void llama_block_sparse_mask_rows(
        void * data, bool is_f16, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg, uint64_t * kept);

// 1112 - filters a per-token KV row list (ascending cell ids, -1 padded, the
// layout llama_block_sparse_row_lists produces) down to the cells of the
// selected blocks at or before the query position. The kept entries stay ascending and compacted, the rest of
// the row is -1 padding. Returns the number of rows kept in total. A dense
// config (block_size 0) filters nothing and returns the input row count.
LLAMA_API uint64_t llama_block_sparse_filter_rows(
        int32_t * rows, uint32_t n_sel_max, uint32_t n_tokens, uint32_t n_kv_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg);

// 1112 - filters a shared KV row list and its KQ mask columns. One row list is
// shared by ``n_tps`` query tokens of a slice, so a row is kept when ANY token
// of the slice may read it (causal and block-selected); the per-token mask
// still decides what each token actually attends to. Dropped rows are
// compacted away and their mask columns are set to -inf for every token, so no
// token can read a row it was not meant to read. ``mask`` is [n_rows, n_tps]
// per slice (f32 unless mask_f16). Returns the rows kept.
LLAMA_API uint64_t llama_block_sparse_filter_rows_union(
        int32_t * rows, void * mask, bool mask_f16,
        uint32_t n_rows, uint32_t n_tokens, uint32_t n_tps, uint32_t n_kv_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg);

// The attention dispatch: routes through llama_block_sparse_attn only when the
// gate is enabled and the configuration is actually sparse (block_size > 0);
// otherwise it is the ordinary dense causal read. With every causal block
// selected the two routes are identical by construction of the kernel.
LLAMA_API void llama_block_sparse_attn_dispatch(
        const float * q, const float * k, const float * v,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg,
        float * out, uint64_t * rows_read);
