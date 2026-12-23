// 1120 BitDecoding at the KV-cache level: a written row is stored as a
// bit-plane block with LLAMA_KV_BIT and decoded back before reads; a cache
// without the switch (or with an incompatible body, or with another row codec
// requested at the same time) stays dense. CPU only, no model weights.
#include "llama-kv-cache.h"
#include "llama-kv-bitdecoding.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
static void check(bool value) {
    if (!value) { throw std::runtime_error("kv bitdecoding assertion failed"); }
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
    model.hparams.n_embd_head_k_full = 32;
    model.hparams.n_embd_head_v_full = 32;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 32;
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

// Books the batch's cells and returns the context that owns the codec hooks.
static llama_memory_context_ptr apply_batch(llama_kv_cache & kv, llama_ubatch & batch) {
    std::vector<llama_ubatch> ubatches = { batch };
    auto ctx = kv.init_kv_batch(ubatches);
    check(ctx != nullptr);
    check(ctx->apply());
    return ctx;
}

static std::vector<uint32_t> used_cells(llama_kv_cache & kv, llama_seq_id seq_id) {
    std::vector<uint32_t> cells;
    const auto & view = kv.get_cells(seq_id);
    for (uint32_t i = 0; i < view.used_max_p1(); ++i) {
        if (!view.is_empty(i)) cells.push_back(i);
    }
    return cells;
}

static std::vector<uint8_t> read_row(ggml_tensor * t, uint32_t cell) {
    std::vector<uint8_t> bytes(size_t(t->nb[1]));
    ggml_backend_tensor_get(t, bytes.data(), size_t(cell) * t->nb[1], bytes.size());
    return bytes;
}

static void write_row(ggml_tensor * t, uint32_t cell, const std::vector<uint16_t> & values) {
    ggml_backend_tensor_set(t, values.data(), size_t(cell) * t->nb[1], values.size() * sizeof(uint16_t));
}

int main() {
    try {
        auto model = std::unique_ptr<llama_model>(
                llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model);

        std::vector<uint16_t> k_values(32), v_values(32);
        for (size_t i = 0; i < 32; ++i) {
            k_values[i] = uint16_t(0x3C00 + i * 0x21); // f16 patterns, low bits set on purpose
            v_values[i] = uint16_t(0xB800 + i * 0x13);
        }

        auto run_one = [&](llama_kv_cache & kv) {
            std::vector<llama_token> tokens(4, 1);
            std::vector<llama_pos> positions(4);
            std::vector<int32_t> counts(4, 1);
            llama_seq_id seq_id = 0;
            std::vector<llama_seq_id *> ids(4, &seq_id);
            std::iota(positions.begin(), positions.end(), 0);
            llama_ubatch batch = make_batch(tokens, positions, counts, ids, seq_id);
            auto ctx = apply_batch(kv, batch);
            const auto cells = used_cells(kv, seq_id);
            check(cells.size() == 4);
            auto * k = kv.get_k_storage(0);
            check(k != nullptr);
            for (const uint32_t cell : cells) write_row(k, cell, k_values);
            ctx->graph_compute_start();
            ctx->graph_compute_finish(GGML_STATUS_SUCCESS);
            return cells;
        };

        // ---- switch on: the row becomes a self-describing bit-plane block ----
        set_env("LLAMA_KV_BIT", "8");
        llama_kv_cache coded(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        coded.clear(true);
        check(coded.bit_enabled());
        const auto coded_cells = run_one(coded);
        auto * coded_k = coded.get_k_storage(0);
        for (const uint32_t cell : coded_cells) {
            check(server_bitdecoding::is_row(read_row(coded_k, cell).data(), size_t(coded_k->nb[1]), 32, 8));
        }
        // The read path decodes in place: only the stored 8 planes survive.
        std::vector<uint8_t> stored = read_row(coded_k, coded_cells[0]);
        std::vector<uint16_t> decoded(32, 0);
        check(server_bitdecoding::decode_row(stored.data(), stored.size(), decoded.data(), 32));
        for (size_t i = 0; i < 32; ++i) {
            check(decoded[i] == (k_values[i] & 0xFF00u));
        }
        coded.bit_decode_all();
        const std::vector<uint8_t> restored = read_row(coded_k, coded_cells[0]);
        check(!server_bitdecoding::is_row(restored.data(), restored.size(), 32, 8));
        const uint16_t * restored_values = reinterpret_cast<const uint16_t *>(restored.data());
        for (size_t i = 0; i < 32; ++i) {
            check(restored_values[i] == (k_values[i] & 0xFF00u));
        }

        // ---- switch off: the same row stays dense ----
        set_env("LLAMA_KV_BIT", "");
        llama_kv_cache dense(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        dense.clear(true);
        check(!dense.bit_enabled());
        const auto dense_cells = run_one(dense);
        auto * dense_k = dense.get_k_storage(0);
        const std::vector<uint8_t> dense_row = read_row(dense_k, dense_cells[0]);
        check(!server_bitdecoding::is_row(dense_row.data(), dense_row.size(), 32, 8));
        const uint16_t * dense_values = reinterpret_cast<const uint16_t *>(dense_row.data());
        for (size_t i = 0; i < 32; ++i) {
            check(dense_values[i] == k_values[i]);
        }

        // ---- an incompatible body fails closed (Q8_0 stays dense) ----
        set_env("LLAMA_KV_BIT", "8");
        llama_kv_cache q8(*model, false, model->hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        q8.clear(true);
        check(!q8.bit_enabled());

        // ---- mutual exclusion with the other row codecs ----
        set_env("LLAMA_KV_PALETTE", "16");
        llama_kv_cache both(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        both.clear(true);
        check(!both.bit_enabled());
        check(!both.palette_enabled());
        set_env("LLAMA_KV_PALETTE", "");
        set_env("LLAMA_KV_BIT", "");

        std::printf("PASS kv_bitdecoding checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL kv_bitdecoding checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
