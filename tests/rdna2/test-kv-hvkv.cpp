// 1241 HVKV at the KV-cache level: the query-aware two-level read through the
// cache equals the module-level reference, the switch off keeps the dense path
// (the read returns false and creates nothing), and an incompatible body or an
// unknown query cell is refused. CPU only, no model weights.
#include "llama-kv-cache.h"
#include "llama-kv-hvkv.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_hvkv;

static unsigned checks = 0;
static void check(bool value) {
    if (!value) { throw std::runtime_error("kv hvkv assertion failed"); }
    ++checks;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all = 1;
    model.hparams.n_embd_head_k_full = 8;
    model.hparams.n_embd_head_v_full = 8;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 8;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
}

static llama_ubatch make_batch(std::vector<llama_token> & tokens, std::vector<llama_pos> & positions,
        std::vector<int32_t> & counts, std::vector<llama_seq_id *> & ids, llama_seq_id & seq_id) {
    llama_ubatch batch = {};
    batch.n_tokens = uint32_t(tokens.size());
    batch.n_seq_tokens = uint32_t(tokens.size());
    batch.n_seqs = batch.n_seqs_unq = 1;
    batch.n_pos = 1;
    batch.token = tokens.data();
    batch.pos = positions.data();
    batch.n_seq_id = counts.data();
    batch.seq_id = ids.data();
    batch.seq_id_unq = &seq_id;
    return batch;
}

static std::vector<uint32_t> used_cells(llama_kv_cache & kv, llama_seq_id seq_id) {
    std::vector<uint32_t> cells;
    const auto & view = kv.get_cells(seq_id);
    for (uint32_t i = 0; i < view.used_max_p1(); ++i) {
        if (!view.is_empty(i)) cells.push_back(i);
    }
    return cells;
}

// Fills every booked cell with a deterministic row whose needle lives in the
// second page (cells 16..31), and a query row that points at the needle.
static void fill_rows(llama_kv_cache & kv, const std::vector<uint32_t> & cells) {
    for (size_t r = 0; r < cells.size(); ++r) {
        std::vector<float> k(8), v(8);
        for (size_t d = 0; d < 8; ++d) {
            k[d] = 0.01f * float(r + d);
            v[d] = float((r * 7 + d) % 11) - 5.0f;
        }
        if (r >= 16) k[0] = 5.0f;
        k[1] = 0.02f * float(r);
        if (r == 0) {
            k[0] = 1.0f;
            k[1] = 0.0f;
        }
        check(kv.set_kv_row(0, cells[r], -1, k.data(), k.size(), v.data(), v.size()));
    }
}

int main() {
    try {
        auto model = std::unique_ptr<llama_model>(
                llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model);

        auto make_cache = [&](ggml_type type) {
            return std::unique_ptr<llama_kv_cache>(new llama_kv_cache(*model, false, model->hparams,
                    type, type, false, false, true, 64, 1, 0, LLAMA_SWA_TYPE_NONE,
                    nullptr, {}, {}, {}));
        };
        auto run_batch = [&](llama_kv_cache & kv) {
            std::vector<llama_token> tokens(32, 1);
            std::vector<llama_pos> positions(32);
            std::vector<int32_t> counts(32, 1);
            llama_seq_id seq_id = 0;
            std::vector<llama_seq_id *> ids(32, &seq_id);
            std::iota(positions.begin(), positions.end(), 0);
            llama_ubatch batch = make_batch(tokens, positions, counts, ids, seq_id);
            std::vector<llama_ubatch> ubatches = { batch };
            auto ctx = kv.init_kv_batch(ubatches);
            check(ctx != nullptr);
            check(ctx->apply());
            return used_cells(kv, seq_id);
        };

        // ---- switch on: the cache read equals the module-level reference ----
        set_env("LLAMA_KV_HVKV", "2");
        auto coded = make_cache(GGML_TYPE_F16);
        coded->clear(true);
        const auto cells = run_batch(*coded);
        check(cells.size() == 32);
        fill_rows(*coded, cells);
        const size_t top_k = 1;
        std::string error;
        std::vector<float> via_cache;
        check(coded->hvkv_attention_row(0, cells[0], top_k, via_cache, &error));
        check(via_cache.size() == 8);

        // Module-level reference over the same rows, read back through the cache.
        std::vector<std::vector<float>> k(32, std::vector<float>(8)), v(32, std::vector<float>(8));
        for (size_t r = 0; r < 32; ++r) {
            check(coded->get_kv_row(0, cells[r], k[r].data(), 8, v[r].data(), 8));
        }
        block ref_block;
        check(encode(k, v, 16, top_k, ref_block, &error));
        arena ref_ck(ref_block.header.pages, 8);
        arena ref_cv(ref_block.header.pages, 8);
        std::vector<arena::handle> ref_k_pages, ref_v_pages;
        check(detach_coarse(ref_block, ref_ck, ref_cv, ref_k_pages, ref_v_pages, &error));
        two_level_result reference;
        check(attention_two_level_arena(ref_block, ref_ck, ref_cv, ref_k_pages, ref_v_pages,
                0, top_k, reference, &error));
        check(via_cache == reference.out);

        // The query row is the first cell, so the refined page is the needle page.
        check(reference.ranked_pages[0] == 1);

        // Refusals: unknown layer, a cell that is not in the cache, top_k 0.
        std::vector<float> refused;
        check(!coded->hvkv_attention_row(9, cells[0], top_k, refused, &error));
        check(!coded->hvkv_attention_row(0, 63, top_k, refused, &error));
        check(!coded->hvkv_attention_row(0, cells[0], 0, refused, &error));
        check(refused.empty());

        // The query-values entry point (what the graph op would pass) matches
        // the cell one; a width mismatch is refused.
        std::vector<float> query_values(8), dummy_v(8);
        check(coded->get_kv_row(0, cells[0], query_values.data(), 8, dummy_v.data(), 8));
        std::vector<float> via_query;
        check(coded->hvkv_attention(0, query_values.data(), query_values.size(), top_k, via_query, &error));
        check(via_query == via_cache);
        check(!coded->hvkv_attention(0, query_values.data(), 7, top_k, refused, &error));

        // The masked, scaled, per-head form the CPU graph callback drives: one
        // head with a fully visible mask and unit scale equals the query read;
        // two heads sharing one KV head both get it; hiding every row refuses.
        std::vector<float> visible(64, 0.0f);
        std::vector<float> via_masked;
        check(coded->hvkv_attention_masked(0, query_values.data(), 1, 1, visible.data(), visible.size(),
                1.0f, top_k, via_masked, &error));
        check(via_masked == via_query);
        std::vector<float> two_heads(16);
        std::copy(query_values.begin(), query_values.end(), two_heads.begin());
        std::copy(query_values.begin(), query_values.end(), two_heads.begin() + 8);
        check(coded->hvkv_attention_masked(0, two_heads.data(), 2, 1, visible.data(), visible.size(),
                1.0f, top_k, via_masked, &error));
        check(via_masked.size() == 16 &&
                std::equal(via_query.begin(), via_query.end(), via_masked.begin()) &&
                std::equal(via_query.begin(), via_query.end(), via_masked.begin() + 8));
        std::vector<float> hidden(64, -1e30f);
        check(!coded->hvkv_attention_masked(0, query_values.data(), 1, 1, hidden.data(), hidden.size(),
                1.0f, top_k, refused, &error));
        check(refused.empty());

        // ---- switch off: the dense path stays (the read refuses) ----
        set_env("LLAMA_KV_HVKV", "");
        auto dense = make_cache(GGML_TYPE_F16);
        dense->clear(true);
        const auto dense_cells = run_batch(*dense);
        fill_rows(*dense, dense_cells);
        check(!dense->hvkv_attention_row(0, dense_cells[0], top_k, refused, &error));
        check(error.find("off") != std::string::npos);
        check(refused.empty());

        // ---- an incompatible body is refused ----
        set_env("LLAMA_KV_HVKV", "2");
        auto q8 = make_cache(GGML_TYPE_Q8_0);
        q8->clear(true);
        const auto q8_cells = run_batch(*q8);
        check(!q8->hvkv_attention_row(0, q8_cells[0], top_k, refused, &error));
        set_env("LLAMA_KV_HVKV", "");

        std::printf("PASS kv_hvkv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL kv_hvkv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
