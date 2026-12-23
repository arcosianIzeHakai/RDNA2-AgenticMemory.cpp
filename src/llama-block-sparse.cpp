#include "llama-block-sparse.h"

#include <cmath>
#include <cstdlib>
#include <string>

bool llama_block_sparse_dispatch_enabled() {
    const char * value = std::getenv("GGML_BLOCK_SPARSE");
    if (value == nullptr) return false;
    const std::string text(value);
    return !text.empty() && text != "0";
}

static uint32_t block_sparse_env_uint(const char * name, uint32_t fallback) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || parsed > UINT32_MAX) return fallback;
    return static_cast<uint32_t>(parsed);
}

llama_block_sparse_config llama_block_sparse_config_from_env() {
    llama_block_sparse_config cfg;
    if (!llama_block_sparse_dispatch_enabled()) return cfg; // gate off: dense
    cfg.block_size   = block_sparse_env_uint("GGML_BLOCK_SPARSE_BLOCK", 32);
    cfg.top_k_blocks = block_sparse_env_uint("GGML_BLOCK_SPARSE_TOP_K", 0);
    cfg.local_blocks = block_sparse_env_uint("GGML_BLOCK_SPARSE_LOCAL", 1);
    return cfg;
}

void llama_block_sparse_mask_rows(
        void * data, bool is_f16, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg, uint64_t * kept) {
    if (data == nullptr || cfg.block_size == 0 || n_kv_tokens == 0 || n_tokens == 0) {
        return;
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    float       * f32 = is_f16 ? nullptr : static_cast<float *>(data);
    ggml_fp16_t * f16 = is_f16 ? static_cast<ggml_fp16_t *>(data) : nullptr;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const llama_pos raw_pos = query_positions ? query_positions[t] : (llama_pos) t;
        const uint32_t pos = uint32_t(std::max<llama_pos>(raw_pos, 0));
        const auto selection = llama_block_sparse_select(nullptr, n_blocks, pos, cfg);
        uint64_t row_kept = 0;
        for (uint32_t c = 0; c < n_kv_tokens; ++c) {
            const llama_pos raw_cell = cell_positions ? cell_positions[c] : (llama_pos) c;
            const uint32_t cell_pos = uint32_t(std::max<llama_pos>(raw_cell, 0));
            const uint32_t block = cell_pos / cfg.block_size;
            const bool selected = block < selection.mask.size() && selection.mask[block] != 0;
            const size_t at = size_t(t) * n_kv_tokens + c;
            if (is_f16) {
                const float value = ggml_fp16_to_fp32(f16[at]);
                if (!std::isfinite(value)) continue;
                if (selected) { ++row_kept; } else { f16[at] = ggml_fp32_to_fp16(-INFINITY); }
            } else {
                if (!std::isfinite(f32[at])) continue;
                if (selected) { ++row_kept; } else { f32[at] = -INFINITY; }
            }
        }
        if (kept) kept[t] = row_kept;
    }
}

uint64_t llama_block_sparse_filter_rows(
        int32_t * rows, uint32_t n_sel_max, uint32_t n_tokens, uint32_t n_kv_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg) {
    if (rows == nullptr || n_sel_max == 0 || n_tokens == 0) {
        return 0;
    }
    if (cfg.block_size == 0) {
        uint64_t count = 0;
        for (size_t i = 0; i < size_t(n_sel_max) * n_tokens; ++i) {
            if (rows[i] >= 0) ++count;
        }
        return count; // dense: nothing is filtered
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    uint64_t total = 0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const llama_pos raw_pos = query_positions ? query_positions[t] : (llama_pos) t;
        const auto selection = llama_block_sparse_select(nullptr, n_blocks,
                uint32_t(std::max<llama_pos>(raw_pos, 0)), cfg);
        int32_t * row = rows + size_t(t) * n_sel_max;
        uint32_t kept = 0;
        for (uint32_t j = 0; j < n_sel_max; ++j) {
            const int32_t cell = row[j];
            if (cell < 0 || uint32_t(cell) >= n_kv_tokens) break; // ascending, then padding
            const llama_pos raw_cell = cell_positions ? cell_positions[cell] : (llama_pos) cell;
            const uint32_t cell_pos = uint32_t(std::max<llama_pos>(raw_cell, 0));
            const uint32_t block = cell_pos / cfg.block_size;
            // Causal cut: a listed cell past the query is never read, even
            // when its block is selected.
            if (cell_pos <= uint32_t(std::max<llama_pos>(raw_pos, 0)) &&
                    block < selection.mask.size() && selection.mask[block] != 0) {
                row[kept++] = cell;
            }
        }
        for (uint32_t j = kept; j < n_sel_max; ++j) row[j] = -1;
        total += kept;
    }
    return total;
}

uint64_t llama_block_sparse_filter_rows_union(
        int32_t * rows, void * mask, bool mask_f16,
        uint32_t n_rows, uint32_t n_tokens, uint32_t n_tps, uint32_t n_kv_tokens,
        const llama_pos * query_positions, const llama_pos * cell_positions,
        const llama_block_sparse_config & cfg) {
    if (rows == nullptr || n_rows == 0 || n_tokens == 0 || n_tps == 0 || n_tokens % n_tps != 0) {
        return 0;
    }
    const uint32_t n_slices = n_tokens / n_tps;
    float       * f32 = mask != nullptr && !mask_f16 ? static_cast<float *>(mask) : nullptr;
    ggml_fp16_t * f16 = mask != nullptr &&  mask_f16 ? static_cast<ggml_fp16_t *>(mask) : nullptr;
    const auto drop = [&](size_t at) {
        if (f32) f32[at] = -INFINITY;
        if (f16) f16[at] = ggml_fp32_to_fp16(-INFINITY);
    };
    if (cfg.block_size == 0) {
        uint64_t count = 0;
        for (size_t i = 0; i < size_t(n_rows) * n_slices; ++i) {
            if (rows[i] >= 0) ++count;
        }
        return count;
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    std::vector<llama_block_sparse_selection> selections(n_tokens);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const llama_pos raw_pos = query_positions ? query_positions[t] : (llama_pos) t;
        selections[t] = llama_block_sparse_select(nullptr, n_blocks,
                uint32_t(std::max<llama_pos>(raw_pos, 0)), cfg);
    }
    uint64_t total = 0;
    std::vector<uint8_t> keep(n_rows);
    for (uint32_t s = 0; s < n_slices; ++s) {
        for (uint32_t c = 0; c < n_rows; ++c) {
            const int32_t cell = rows[size_t(s) * n_rows + c];
            bool any = false;
            if (cell >= 0 && uint32_t(cell) < n_kv_tokens) {
                const llama_pos raw_cell = cell_positions ? cell_positions[cell] : (llama_pos) cell;
                const uint32_t cell_pos = uint32_t(std::max<llama_pos>(raw_cell, 0));
                const uint32_t block = cell_pos / cfg.block_size;
                for (uint32_t ii = 0; ii < n_tps && !any; ++ii) {
                    const uint32_t t = s * n_tps + ii;
                    const llama_pos raw_pos = query_positions ? query_positions[t] : (llama_pos) t;
                    const uint32_t query_pos = uint32_t(std::max<llama_pos>(raw_pos, 0));
                    any = cell_pos <= query_pos && block < selections[t].mask.size() &&
                            selections[t].mask[block] != 0;
                }
            }
            keep[c] = any ? 1 : 0;
        }
        uint32_t dst = 0;
        for (uint32_t c = 0; c < n_rows; ++c) {
            if (!keep[c]) continue;
            rows[size_t(s) * n_rows + dst] = rows[size_t(s) * n_rows + c];
            for (uint32_t ii = 0; ii < n_tps; ++ii) {
                const size_t from = (size_t(s) * n_tps + ii) * n_rows + c;
                const size_t to   = (size_t(s) * n_tps + ii) * n_rows + dst;
                if (f32) f32[to] = f32[from];
                if (f16) f16[to] = f16[from];
            }
            ++dst;
        }
        const uint32_t kept_rows = dst;
        for (; dst < n_rows; ++dst) {
            rows[size_t(s) * n_rows + dst] = -1;
            for (uint32_t ii = 0; ii < n_tps; ++ii) {
                drop((size_t(s) * n_tps + ii) * n_rows + dst);
            }
        }
        total += kept_rows;
    }
    return total;
}

void llama_block_sparse_attn_dispatch(
        const float * q, const float * k, const float * v,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg,
        float * out, uint64_t * rows_read) {
    // Gate off or a dense configuration: the ordinary causal read. The kernel
    // is the same one in both routes, so an all-blocks selection is identical.
    const llama_block_sparse_config effective =
            llama_block_sparse_dispatch_enabled() ? cfg : llama_block_sparse_config{};
    llama_block_sparse_attn(q, k, v, n_head, n_head_kv, head_dim, n_kv_tokens, n_tokens,
            positions, scores, effective, out, rows_read);
}

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

// scores is [n_blocks, n_tokens]; the selector consumes one token column as a
// contiguous [n_blocks] array. Gather it so tokens after the first are not
// read with the wrong stride. Returns an empty vector when scores is null.
std::vector<float> token_scores(const float * scores, uint32_t n_blocks, uint32_t n_tokens, uint32_t t) {
    std::vector<float> out;
    if (scores == nullptr) {
        return out;
    }
    out.resize(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        out[b] = scores[size_t(b) * n_tokens + t];
    }
    return out;
}

} // namespace

llama_block_sparse_selection llama_block_sparse_select(
        const float * scores, uint32_t n_blocks, uint32_t query_pos,
        const llama_block_sparse_config & cfg) {
    llama_block_sparse_selection out;
    out.mask.assign(n_blocks, 0);
    if (n_blocks == 0) {
        return out;
    }

    if (cfg.block_size == 0) {
        // Dense: the filter is disabled and the ordinary causal mask applies.
        out.n_causal_blocks = n_blocks;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            out.mask[b] = 1;
            out.blocks.push_back((int32_t) b);
        }
        return out;
    }

    const uint32_t query_block = query_pos / cfg.block_size;
    out.n_causal_blocks = std::min(n_blocks, query_block + 1);

    const auto add = [&](uint32_t block) {
        if (block < out.n_causal_blocks && out.mask[block] == 0) {
            out.mask[block] = 1;
            out.blocks.push_back((int32_t) block);
        }
    };

    if (cfg.always_current) {
        add(query_block);
    }
    for (uint32_t i = 0; i < cfg.local_blocks && i < out.n_causal_blocks; ++i) {
        add(out.n_causal_blocks - 1 - i);
    }

    if (cfg.top_k_blocks == 0) {
        for (uint32_t b = 0; b < out.n_causal_blocks; ++b) {
            add(b);
        }
    } else if (scores != nullptr) {
        std::vector<uint32_t> rest;
        rest.reserve(out.n_causal_blocks);
        for (uint32_t b = 0; b < out.n_causal_blocks; ++b) {
            if (out.mask[b] == 0) {
                rest.push_back(b);
            }
        }
        std::sort(rest.begin(), rest.end(), [&](uint32_t a, uint32_t b) {
            if (scores[a] != scores[b]) {
                return scores[a] > scores[b];
            }
            return a < b; // deterministic tie break
        });
        const uint32_t keep = std::min<uint32_t>(cfg.top_k_blocks, (uint32_t) rest.size());
        for (uint32_t i = 0; i < keep; ++i) {
            add(rest[i]);
        }
    }
    // With no scores the top-k limit cannot rank: the local/current set stands.

    std::sort(out.blocks.begin(), out.blocks.end());
    return out;
}

uint64_t llama_block_sparse_kv_rows(
        uint32_t n_kv_tokens,
        const llama_block_sparse_config & cfg,
        const llama_block_sparse_selection & selection) {
    if (cfg.block_size == 0) {
        return n_kv_tokens;
    }
    uint64_t rows = 0;
    for (const int32_t block : selection.blocks) {
        if (block < 0) {
            continue;
        }
        const uint64_t begin = uint64_t(block) * cfg.block_size;
        const uint64_t end   = std::min<uint64_t>(n_kv_tokens, begin + cfg.block_size);
        if (end > begin) {
            rows += end - begin;
        }
    }
    return std::min<uint64_t>(rows, n_kv_tokens);
}

uint64_t llama_block_sparse_kv_rows(
        uint32_t n_kv_tokens, uint32_t query_pos,
        const llama_block_sparse_config & cfg,
        const llama_block_sparse_selection & selection) {
    const uint64_t causal = uint64_t(query_pos) + 1;
    if (cfg.block_size == 0) {
        return std::min<uint64_t>(n_kv_tokens, causal);
    }
    uint64_t rows = 0;
    for (const int32_t block : selection.blocks) {
        if (block < 0) {
            continue;
        }
        const uint64_t begin = uint64_t(block) * cfg.block_size;
        const uint64_t end   = std::min<uint64_t>(std::min<uint64_t>(n_kv_tokens, begin + cfg.block_size), causal);
        if (end > begin) {
            rows += end - begin;
        }
    }
    return rows;
}

uint32_t llama_block_sparse_n_blocks(uint32_t n_kv_tokens, uint32_t block_size) {
    if (block_size == 0 || n_kv_tokens == 0) {
        return 0;
    }
    return (n_kv_tokens + block_size - 1) / block_size;
}

uint32_t llama_block_sparse_sel_max(const llama_block_sparse_config & cfg) {
    if (cfg.block_size == 0) {
        return 0;
    }
    // current + local + scored blocks, clamped by the causal set at use time
    uint64_t blocks = uint64_t(cfg.local_blocks) + cfg.top_k_blocks +
        (cfg.always_current ? 1 : 0);
    if (cfg.top_k_blocks == 0) {
        // no score limit: every causal block can be selected
        blocks = UINT32_MAX / uint64_t(cfg.block_size);
    }
    const uint64_t rows = blocks * cfg.block_size;
    return rows >= UINT32_MAX ? UINT32_MAX : (uint32_t) rows;
}

void llama_block_sparse_score_blocks(
        const float * q, const float * keys,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_block_sparse_config & cfg, float * scores) {
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    if (n_blocks == 0 || n_head == 0 || n_head_kv == 0 || head_dim == 0 || n_tokens == 0) {
        return;
    }
    if (scores == nullptr || q == nullptr || keys == nullptr) {
        return;
    }

    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t begin = b * cfg.block_size;
            const uint32_t end   = std::min(n_kv_tokens, begin + cfg.block_size);
            float sum = 0.0f;
            for (uint32_t h = 0; h < n_head; ++h) {
                const float * qh = q + (size_t(h) * n_tokens + t) * head_dim;
                const uint32_t kh = h % n_head_kv;
                // mean-pooled key of the block for this KV head
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    float pooled = 0.0f;
                    for (uint32_t c = begin; c < end; ++c) {
                        pooled += keys[(size_t(kh) * n_kv_tokens + c) * head_dim + d];
                    }
                    pooled /= float(end - begin);
                    dot += qh[d] * pooled;
                }
                sum += dot > 0.0f ? dot : 0.0f; // rectified like the lightning indexer
            }
            scores[(size_t(b) * n_tokens) + t] = sum;
        }
    }
}

void llama_block_sparse_apply_mask(
        float * mask, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg) {
    if (mask == nullptr || cfg.block_size == 0 || n_kv_tokens == 0 || n_tokens == 0) {
        return;
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t pos = positions ? uint32_t(std::max<llama_pos>(positions[t], 0)) : t;
        const auto ts = token_scores(scores, n_blocks, n_tokens, t);
        const auto sel = llama_block_sparse_select(ts.empty() ? nullptr : ts.data(), n_blocks, pos, cfg);
        float * row = mask + size_t(t) * n_kv_tokens;
        for (uint32_t c = 0; c < n_kv_tokens; ++c) {
            if (!std::isfinite(row[c])) {
                continue; // already masked by the causal/sequence mask
            }
            const uint32_t block = c / cfg.block_size;
            if (block >= sel.mask.size() || sel.mask[block] == 0) {
                row[c] = -INFINITY;
            }
        }
    }
}

void llama_block_sparse_row_lists(
        int32_t * rows, uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg) {
    if (rows == nullptr || cfg.block_size == 0 || n_kv_tokens == 0 || n_tokens == 0) {
        return;
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    const uint32_t n_sel_max = llama_block_sparse_sel_max(cfg);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t pos = positions ? uint32_t(std::max<llama_pos>(positions[t], 0)) : t;
        const auto ts = token_scores(scores, n_blocks, n_tokens, t);
        const auto sel = llama_block_sparse_select(ts.empty() ? nullptr : ts.data(), n_blocks, pos, cfg);
        int32_t * row = rows + size_t(t) * n_sel_max;
        uint32_t n = 0;
        for (const int32_t block : sel.blocks) {
            const uint32_t begin = uint32_t(block) * cfg.block_size;
            const uint32_t end   = std::min(n_kv_tokens, begin + cfg.block_size);
            for (uint32_t c = begin; c < end && n < n_sel_max; ++c) {
                row[n++] = (int32_t) c;
            }
        }
        while (n < n_sel_max) {
            row[n++] = -1;
        }
    }
}

void llama_block_sparse_attn(
        const float * q, const float * k, const float * v,
        uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim,
        uint32_t n_kv_tokens, uint32_t n_tokens,
        const llama_pos * positions, const float * scores,
        const llama_block_sparse_config & cfg,
        float * out, uint64_t * rows_read) {
    if (out == nullptr) {
        return;
    }
    if (q == nullptr || k == nullptr || v == nullptr || n_head == 0 || n_head_kv == 0 ||
        head_dim == 0 || n_tokens == 0) {
        return;
    }
    const uint32_t n_blocks = llama_block_sparse_n_blocks(n_kv_tokens, cfg.block_size);
    std::vector<float> acc(head_dim);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t pos = positions ? uint32_t(std::max<llama_pos>(positions[t], 0)) : t;
        const auto ts = token_scores(scores, n_blocks, n_tokens, t);
        const auto sel = llama_block_sparse_select(ts.empty() ? nullptr : ts.data(), n_blocks, pos, cfg);
        // block_size 0 disables the filter: one block covers the whole cache
        const bool dense = cfg.block_size == 0;
        const uint32_t block_size = dense ? n_kv_tokens : cfg.block_size;
        std::vector<int32_t> blocks;
        if (dense) {
            if (n_kv_tokens > 0) {
                blocks.push_back(0);
            }
        } else {
            blocks = sel.blocks;
        }
        uint64_t read = 0;
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t kh = h % n_head_kv;
            const float * qh = q + (size_t(h) * n_tokens + t) * head_dim;
            float * oh = out + (size_t(h) * n_tokens + t) * head_dim;
            float m = -INFINITY;
            float l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (const int32_t block : blocks) {
                if (block < 0) {
                    continue;
                }
                const uint32_t begin = uint32_t(block) * block_size;
                const uint32_t end   = std::min(n_kv_tokens, begin + block_size);
                for (uint32_t c = begin; c < end; ++c) {
                    if (c > pos) {
                        continue; // causal: never read past the query, even in its own block
                    }
                    const float * kc = k + (size_t(kh) * n_kv_tokens + c) * head_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        dot += qh[d] * kc[d];
                    }
                    ++read;
                    // online softmax
                    const float m_new = std::max(m, dot);
                    const float scale = std::exp(m - m_new);
                    const float w     = std::exp(dot - m_new);
                    l = l * scale + w;
                    const float * vc = v + (size_t(kh) * n_kv_tokens + c) * head_dim;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        acc[d] = acc[d] * scale + w * vc[d];
                    }
                    m = m_new;
                }
            }
            if (l > 0.0f) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    oh[d] = acc[d] / l;
                }
            } else {
                std::fill(oh, oh + head_dim, 0.0f);
            }
        }
        if (rows_read) {
            rows_read[t] = read / n_head; // cell visits are per head; rows are cells
        }
    }
}
