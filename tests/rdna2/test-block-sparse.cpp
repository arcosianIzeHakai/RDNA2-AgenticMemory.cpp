// 1112 - block-sparse attention selector: causal clamp, local window, top-k
// with deterministic ties, dedup and the KV-row accounting. No model and no
// GPU are required.

#include "llama-block-sparse.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool contains(const llama_block_sparse_selection & sel, int32_t block) {
    return block >= 0 && block < (int32_t) sel.mask.size() && sel.mask[(size_t) block] != 0;
}

void test_dense_when_disabled() {
    llama_block_sparse_config cfg; // block_size 0
    const uint32_t n_blocks = 10;
    const std::vector<float> scores(n_blocks, 0.0f);
    const auto sel = llama_block_sparse_select(scores.data(), n_blocks, 37, cfg);
    require(sel.n_causal_blocks == n_blocks, "a disabled filter has every block causal");
    require(sel.blocks.size() == n_blocks, "a disabled filter selects every block");
    require(llama_block_sparse_kv_rows(1000, cfg, sel) == 1000, "dense rows are all KV rows");
}

void test_causal_clamp() {
    llama_block_sparse_config cfg;
    cfg.block_size   = 16;
    cfg.top_k_blocks = 100; // ask for more than exist
    std::vector<float> scores(64, 0.0f);
    scores[20] = 1e9f; // a future block with a huge score must stay excluded
    // query at position 33 -> block 2, causal blocks 0..2
    const auto sel = llama_block_sparse_select(scores.data(), 64, 33, cfg);
    require(sel.n_causal_blocks == 3, "causal block count is query_block + 1");
    require(!contains(sel, 20), "a future block is selected by its score");
    for (int32_t b = 0; b < 3; ++b) {
        require(contains(sel, b), "every causal block is selected when top_k is unbounded");
    }
    for (size_t i = 1; i < sel.blocks.size(); ++i) {
        require(sel.blocks[i - 1] < sel.blocks[i], "selected blocks are ascending and unique");
    }
}

void test_local_and_current() {
    llama_block_sparse_config cfg;
    cfg.block_size    = 8;
    cfg.top_k_blocks  = 1;
    cfg.local_blocks  = 2;
    std::vector<float> scores(100, 0.0f);
    scores[3] = 100.0f; // highest score overall
    scores[4] = 50.0f;
    // query at position 79 -> block 9, causal 0..9; local = 9,8; current = 9
    const auto sel = llama_block_sparse_select(scores.data(), 100, 79, cfg);
    require(contains(sel, 9), "the current block is always kept");
    require(contains(sel, 8), "the local window is always kept");
    require(contains(sel, 3), "the best remaining block is kept by top-k");
    require(!contains(sel, 4), "only top_k remaining blocks are kept");
    require(sel.blocks.size() == 3, "local, current and top-k do not duplicate");

    cfg.always_current = false;
    cfg.local_blocks   = 0;
    const auto no_local = llama_block_sparse_select(scores.data(), 100, 79, cfg);
    require(contains(no_local, 3), "without local blocks the best score wins");
    require(!contains(no_local, 9) || no_local.blocks.size() == 2,
            "the current block only enters through top-k when not always_current");
}

void test_ties_and_short_blocks() {
    llama_block_sparse_config cfg;
    cfg.block_size   = 4;
    cfg.top_k_blocks = 3;
    std::vector<float> scores = { 1.0f, 1.0f, 1.0f, 0.0f, 0.0f };
    const auto sel = llama_block_sparse_select(scores.data(), 5, 12, cfg); // block 3, causal 0..3
    require(sel.blocks.size() == 4, "top_k bounds the scored selection, the current block adds one");
    require(contains(sel, 0) && contains(sel, 1) && contains(sel, 2),
            "equal scores break on the lower block id");
    require(contains(sel, 3), "the current block is kept");

    // fewer causal blocks than the requested top_k
    llama_block_sparse_config small;
    small.block_size   = 4;
    small.top_k_blocks = 100;
    const auto few = llama_block_sparse_select(scores.data(), 2, 3, small); // block 0
    require(few.n_causal_blocks == 1 && few.blocks.size() == 1, "short causal sets select what exists");

    // no scores: top-k cannot rank, only local/current stand
    llama_block_sparse_config no_scores;
    no_scores.block_size   = 4;
    no_scores.top_k_blocks = 8;
    no_scores.local_blocks = 2; // the newest two blocks: 10 (current) and 9
    const auto unranked = llama_block_sparse_select(nullptr, 16, 40, no_scores);
    require(unranked.blocks.size() == 2, "without scores only current and local are kept (got " +
            std::to_string(unranked.blocks.size()) + ")");
    require(contains(unranked, 10) && contains(unranked, 9), "current and local blocks are kept without scores");
}

void test_kv_rows() {
    llama_block_sparse_config cfg;
    cfg.block_size   = 16;
    cfg.top_k_blocks = 2;
    cfg.local_blocks = 1;
    std::vector<float> scores(64, 0.0f);
    scores[0] = 10.0f;
    scores[1] = 5.0f;
    // query at 24 -> block 1, causal 0..1, local 1, current 1, top-k picks 0
    const auto sel = llama_block_sparse_select(scores.data(), 64, 24, cfg);
    require(sel.blocks.size() == 2, "two blocks selected");
    require(llama_block_sparse_kv_rows(25, cfg, sel) == 25, "rows clamp to the populated KV");

    cfg.top_k_blocks = 0;
    cfg.local_blocks = 0;
    const auto all = llama_block_sparse_select(scores.data(), 64, 24, cfg);
    require(llama_block_sparse_kv_rows(25, cfg, all) == 25, "selecting all causal blocks reads every row");

    llama_block_sparse_config sparse;
    sparse.block_size   = 16;
    sparse.top_k_blocks = 1;
    sparse.local_blocks = 0;
    sparse.always_current = false;
    const auto one = llama_block_sparse_select(scores.data(), 64, 24, sparse);
    require(one.blocks.size() == 1, "one scored block selected");
    require(llama_block_sparse_kv_rows(25, sparse, one) == 16, "one full block reads block_size rows");
}

void test_empty() {
    llama_block_sparse_config cfg;
    cfg.block_size = 4;
    const auto sel = llama_block_sparse_select(nullptr, 0, 0, cfg);
    require(sel.blocks.empty() && sel.mask.empty() && sel.n_causal_blocks == 0, "no blocks, no selection");
    require(llama_block_sparse_kv_rows(0, cfg, sel) == 0, "no KV rows");
}

void test_n_blocks() {
    require(llama_block_sparse_n_blocks(0, 16) == 0, "empty KV has no blocks");
    require(llama_block_sparse_n_blocks(10, 0) == 0, "dense has no block structure");
    require(llama_block_sparse_n_blocks(32, 16) == 2, "an exact multiple has no partial block");
    require(llama_block_sparse_n_blocks(33, 16) == 3, "a partial tail rounds up");

    llama_block_sparse_config cfg;
    cfg.block_size = 16;
    cfg.top_k_blocks = 2;
    cfg.local_blocks = 1;
    require(llama_block_sparse_sel_max(cfg) == 4*16, "current + local + top-k bound the rows");
    cfg.always_current = false;
    require(llama_block_sparse_sel_max(cfg) == 3*16, "without the current block one less");
    llama_block_sparse_config dense;
    require(llama_block_sparse_sel_max(dense) == 0, "dense has no bound, the caller reads n_kv");
}

void test_indexer_scores() {
    llama_block_sparse_config cfg;
    cfg.block_size = 2;
    // head_dim 2, 2 query heads sharing 1 KV head, 4 KV tokens
    const std::vector<float> keys = {
        1.0f, 0.0f,   // cell 0
        3.0f, 0.0f,   // cell 1  -> block 0 mean (2, 0)
        0.0f, 2.0f,   // cell 2
        0.0f, 4.0f,   // cell 3  -> block 1 mean (0, 3)
    };
    const std::vector<float> q = {
        1.0f, 1.0f,   // head 0, token 0
        1.0f, 0.0f,   // head 1, token 0
    };
    std::vector<float> scores(2, -1.0f);
    llama_block_sparse_score_blocks(q.data(), keys.data(), 2, 1, 2, 4, 1, cfg, scores.data());
    require(std::abs(scores[0] - 4.0f) < 1e-6f, "block 0 scores the sum of the rectified head dots");
    require(std::abs(scores[1] - 3.0f) < 1e-6f, "block 1 scores the mean-pooled key");

    // a negative head dot is rectified to zero, not subtracted
    const std::vector<float> q_neg = { -1.0f, 0.0f };
    llama_block_sparse_score_blocks(q_neg.data(), keys.data(), 1, 1, 2, 4, 1, cfg, scores.data());
    require(scores[0] == 0.0f && scores[1] == 0.0f, "negative head dots are rectified");

    // KV cells past n_kv_tokens never enter the pool
    std::vector<float> padded = keys;
    padded.push_back(1000.0f);
    padded.push_back(1000.0f);
    llama_block_sparse_score_blocks(q.data(), padded.data(), 2, 1, 2, 3, 1, cfg, scores.data());
    require(std::abs(scores[1] - 2.0f) < 1e-6f, "the partial block pools only the populated cells");
}

void test_apply_mask_dense_is_identity() {
    llama_block_sparse_config cfg; // block_size 0 -> dense
    const uint32_t n_kv = 8;
    const uint32_t n_tok = 2;
    std::vector<float> mask = {
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY,
    };
    const std::vector<float> ref = mask;
    const llama_pos positions[2] = { 7, 3 };
    llama_block_sparse_apply_mask(mask.data(), n_kv, n_tok, positions, nullptr, cfg);
    require(mask == ref, "the dense path leaves the mask bit-identical");
}

void test_apply_mask() {
    llama_block_sparse_config cfg;
    cfg.block_size = 4;
    cfg.top_k_blocks = 1;
    cfg.local_blocks = 0; // current block only, block 3 for pos 15
    const uint32_t n_kv = 16;
    const uint32_t n_tok = 2;
    std::vector<float> mask((size_t) n_kv*n_tok, 0.0f);
    mask[n_kv + 5] = -INFINITY; // an already masked cell in the second row
    const llama_pos positions[2] = { 15, 15 };
    llama_block_sparse_apply_mask(mask.data(), n_kv, n_tok, positions, nullptr, cfg);
    for (uint32_t c = 0; c < n_kv; ++c) {
        const bool in_block = c >= 12;
        require((mask[c] == 0.0f) == in_block, "the first row keeps only the current block");
        if (in_block && c != 5) {
            require(mask[n_kv + c] == 0.0f, "selected entries keep the causal value");
        }
    }
    require(!std::isfinite(mask[n_kv + 5]), "an already masked entry stays masked");

    // a scored block is the only one opened
    std::vector<float> scores(4*2, 0.0f);
    scores[0] = 1e9f; // block 0
    std::fill(mask.begin(), mask.end(), 0.0f);
    cfg.always_current = false;
    cfg.top_k_blocks = 1;
    llama_block_sparse_apply_mask(mask.data(), n_kv, n_tok, positions, scores.data(), cfg);
    require(mask[0] == 0.0f, "the top scored block stays open");
    require(!std::isfinite(mask[4]), "the sparse mask closes every non-selected block");

    // selecting every causal block restores the causal mask exactly
    std::vector<float> causal((size_t) n_kv*n_tok, -INFINITY);
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (int32_t c = 0; c <= positions[t]; ++c) {
            causal[t*n_kv + (uint32_t) c] = 0.0f;
        }
    }
    std::vector<float> masked = causal;
    llama_block_sparse_config all;
    all.block_size = 4;
    llama_block_sparse_apply_mask(masked.data(), n_kv, n_tok, positions, nullptr, all);
    require(masked == causal, "an unbounded selection is the causal mask");
}

void test_row_lists() {
    llama_block_sparse_config cfg;
    cfg.block_size = 4;
    cfg.top_k_blocks = 1;
    cfg.always_current = false;
    cfg.local_blocks = 0;
    const uint32_t n_kv = 10; // blocks 0..2, the last one partial
    const uint32_t n_sel = llama_block_sparse_sel_max(cfg);
    require(n_sel == 4, "one top-k block of 4 rows");
    std::vector<int32_t> rows((size_t) n_sel*1, 7);
    std::vector<float> scores = { 0.0f, 5.0f, 1.0f };
    const llama_pos pos = 9;
    llama_block_sparse_row_lists(rows.data(), n_kv, 1, &pos, scores.data(), cfg);
    require(rows[0] == 4 && rows[1] == 5 && rows[2] == 6 && rows[3] == 7, "the selected block's cells, ascending");

    // the partial last block lists only the populated cells, then padding
    scores = { 0.0f, 0.0f, 9.0f };
    llama_block_sparse_row_lists(rows.data(), n_kv, 1, &pos, scores.data(), cfg);
    require(rows[0] == 8 && rows[1] == 9 && rows[2] == -1 && rows[3] == -1, "the partial block pads with -1");
}

} // namespace

int main() {
    try {
        test_dense_when_disabled();
        test_causal_clamp();
        test_local_and_current();
        test_ties_and_short_blocks();
        test_kv_rows();
        test_empty();
        test_n_blocks();
        test_indexer_scores();
        test_apply_mask_dense_is_identity();
        test_apply_mask();
        test_row_lists();
        std::cout << "[PASS] block-sparse selector: causal clamp, local/current window, top-k ties, KV rows, "
                     "indexer, masked read path, row lists\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
