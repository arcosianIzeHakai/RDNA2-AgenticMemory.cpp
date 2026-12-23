// 1119 xKV at the cache level: a member layer reads the shared K/V buffer of
// its source layer, a private layer stays independent, and an invalid sharing
// plan is refused. Then the live install: the plan resolved from the model's
// shared-layer metadata (or the LLAMA_XKV override) is handed to the cache
// constructors - non-empty when enabled, empty when off. CPU only, no model
// weights.
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama-xkv.h"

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
    if (!value) { throw std::runtime_error("xkv shared cache assertion failed"); }
    ++checks;
}

static void init_model(llama_model & model, bool share_trailing = false) {
    model.hparams = {};
    model.hparams.n_layer_all = 2;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 4;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    if (share_trailing) {
        // The LLM_KV_ATTENTION_SHARED_KV_LAYERS metadata: the trailing layer
        // reads layer 0 and owns no K/V.
        model.hparams.n_layer_kv_from_start = 1;
        model.hparams.kv_source_impl[1] = 0;
    }
    model.layers.resize(2);
}

static void init_model3(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all = 3;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 4;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.hparams.n_layer_kv_from_start = 2;
    model.hparams.kv_source_impl[2] = 0;
    model.layers.resize(3);
}

static void set_xkv_env(const char * value) {
#ifdef _WIN32
    _putenv_s("LLAMA_XKV", value);
#else
    if (value && *value) {
        setenv("LLAMA_XKV", value, 1);
    } else {
        unsetenv("LLAMA_XKV");
    }
#endif
}

static void add(llama_kv_cache & kv, llama_seq_id seq_id, uint32_t count) {
    std::vector<llama_token> tokens(count, 1);
    std::vector<llama_pos> positions(count);
    std::vector<int32_t> counts(count, 1);
    std::vector<llama_seq_id *> ids(count, &seq_id);
    std::iota(positions.begin(), positions.end(), 0);
    llama_ubatch batch = {};
    batch.n_tokens = count; batch.n_seq_tokens = count;
    batch.n_seqs = batch.n_seqs_unq = batch.n_pos = 1;
    batch.token = tokens.data(); batch.pos = positions.data();
    batch.n_seq_id = counts.data(); batch.seq_id = ids.data(); batch.seq_id_unq = &seq_id;
    auto slots = kv.find_slot(batch, false);
    check(!slots.empty());
    kv.apply_ubatch(slots, batch);
}

int main() {
    const char * old_xkv = std::getenv("LLAMA_XKV");
    const std::string saved_xkv = old_xkv ? old_xkv : "";
    try {
        auto model = std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model);
        llama_kv_cache source(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, {}, {});
        source.clear(true);
        add(source, 0, 8);

        std::vector<int32_t> asked;
        llama_kv_cache member(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, &source, {}, {},
                [&](int32_t il) { asked.push_back(il); return il == 1 ? 0 : -1; });
        member.clear(true);
        check(asked.size() == 2); // one call per layer

        // Write through the source layer, read through the member layer.
        auto * source_k = source.get_k_storage(0);
        auto * member_k = member.get_k_storage(1);
        check(source_k != nullptr && member_k != nullptr);
        check(ggml_nbytes(source_k) == ggml_nbytes(member_k));
        std::vector<float> written(ggml_nbytes(source_k) / sizeof(float));
        for (size_t i = 0; i < written.size(); ++i) written[i] = float(i + 1) * 0.25f;
        ggml_backend_tensor_set(source_k, written.data(), 0, ggml_nbytes(source_k));
        std::vector<float> readback(written.size(), 0.0f);
        ggml_backend_tensor_get(member_k, readback.data(), 0, ggml_nbytes(member_k));
        check(std::memcmp(written.data(), readback.data(), ggml_nbytes(source_k)) == 0);

        // A private layer keeps its own buffer: the source write is not there.
        auto * private_k = member.get_k_storage(0);
        check(private_k != nullptr && private_k != source_k);
        std::vector<float> private_bytes(written.size(), 0.0f);
        ggml_backend_tensor_get(private_k, private_bytes.data(), 0, ggml_nbytes(private_k));
        check(std::memcmp(written.data(), private_bytes.data(), ggml_nbytes(private_k)) != 0);

        // An invalid plan is refused (the source layer does not exist).
        bool threw = false;
        try {
            llama_kv_cache invalid(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, &source, {}, {},
                    [](int32_t il) { return il == 1 ? 7 : -1; });
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw);

        // ---- 1119 live install: model metadata -> plan -> cache mapping ----
        auto shared_model = std::unique_ptr<llama_model>(
                llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*shared_model, true);
        auto wide_model = std::unique_ptr<llama_model>(
                llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model3(*wide_model);

        // The hparams accessor exposes the model's shared-layer metadata.
        check(shared_model->hparams.n_kv_shared_layers() == 1);
        check(shared_model->hparams.kv_shared_sources() == std::vector<int32_t>({-1, 0}));
        check(model->hparams.n_kv_shared_layers() == 0);
        check(model->hparams.kv_shared_sources().empty());

        // Default off: no override, no metadata -> empty mapping.
        set_xkv_env("");
        auto mapping = llama_xkv_layer_mapping(model->hparams, "test");
        check(!mapping);

        // Metadata alone enables the plan and the mapping.
        mapping = llama_xkv_layer_mapping(shared_model->hparams, "test");
        check(mapping && mapping(1) == 0 && mapping(0) == -1);

        // LLAMA_XKV wins over the metadata (3 layers: metadata says 2 -> 0,
        // the override says 2 -> 1).
        mapping = llama_xkv_layer_mapping(wide_model->hparams, "test");
        check(mapping && mapping(2) == 0);
        set_xkv_env("2:1");
        mapping = llama_xkv_layer_mapping(wide_model->hparams, "test");
        check(mapping && mapping(2) == 1);

        // An invalid override is refused: logged, empty mapping (fail closed).
        set_xkv_env("9:0");
        mapping = llama_xkv_layer_mapping(model->hparams, "test");
        check(!mapping);

        // The enabled mapping installed as `share` over a source cache: the
        // member layer reads the source layer's K/V buffer.
        set_xkv_env("1:0");
        mapping = llama_xkv_layer_mapping(model->hparams, "test");
        check(mapping && mapping(1) == 0);
        llama_kv_cache member_shared(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, &source, {}, {}, mapping);
        member_shared.clear(true);
        auto * shared_k = member_shared.get_k_storage(1);
        check(shared_k == source.get_k_storage(0));
        std::vector<float> shared_readback(written.size(), 0.0f);
        ggml_backend_tensor_get(shared_k, shared_readback.data(), 0, ggml_nbytes(shared_k));
        check(std::memcmp(written.data(), shared_readback.data(), ggml_nbytes(shared_k)) == 0);

        // The metadata mapping installed as `reuse` (the intra-cache layer
        // mapping): the no-KV layer reads the owner's buffer in the same cache.
        set_xkv_env("");
        mapping = llama_xkv_layer_mapping(shared_model->hparams, "test");
        check(mapping && mapping(1) == 0);
        llama_kv_cache reused(*shared_model, false, shared_model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, {}, mapping, {});
        reused.clear(true);
        check(reused.get_k_storage(1) == reused.get_k_storage(0));

        // Why `reuse` is the operative slot for the metadata plan: a layer
        // without own K/V is skipped before `share` is consulted, so `share`
        // alone leaves it unmapped.
        llama_kv_cache share_only(*shared_model, false, shared_model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, &source, {}, {}, mapping);
        share_only.clear(true);
        bool unmapped = false;
        try {
            (void) share_only.get_k_storage(1);
        } catch (const std::out_of_range &) {
            unmapped = true;
        }
        check(unmapped);

        set_xkv_env(saved_xkv.c_str());

        std::printf("PASS xkv_shared_cache checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        set_xkv_env(saved_xkv.c_str());
        std::fprintf(stderr, "FAIL xkv_shared_cache checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
