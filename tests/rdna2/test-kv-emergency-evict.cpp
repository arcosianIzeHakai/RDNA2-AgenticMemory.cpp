// 1113 emergency tiered eviction at the cache level: a small real
// llama_kv_cache under pressure, the opt-in env switch, the victims freed
// through seq_rm_cell and the fail-closed cases. CPU only, no model weights.
#include "llama-kv-cache.h"
#include "llama-kv-eviction.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
static void check(bool value) {
    if (!value) { throw std::runtime_error("kv emergency evict assertion failed"); }
    ++checks;
}

static void set_tier(const char * value) {
#if defined(_WIN32)
    _putenv_s("LLAMA_KV_EMERGENCY_EVICT", value);
#else
    if (value && *value) { setenv("LLAMA_KV_EMERGENCY_EVICT", value, 1); } else { unsetenv("LLAMA_KV_EMERGENCY_EVICT"); }
#endif
}

static void init_model(llama_model & model) {
    model.hparams = {};
    model.hparams.n_layer_all = 1;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.indexer_head_size = 4;
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(1);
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

static std::vector<llama_pos> live_positions(const llama_kv_cache & cache) {
    const auto & cells = cache.get_cells(0);
    std::vector<llama_pos> out;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.is_empty(i)) out.push_back(cells.pos_at(i));
    }
    return out;
}

int main() {
    try {
        auto model = std::unique_ptr<llama_model>(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model);
        constexpr uint32_t kCapacity = 256;

        // Unset: nothing changes.
        set_tier("");
        {
            llama_kv_cache cache(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, kCapacity, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            cache.clear(true);
            add(cache, 0, kCapacity);
            const uint32_t used = cache.get_cells(0).get_used();
            check(used == kCapacity);
            check(cache.emergency_evict() == 0);
            check(cache.get_cells(0).get_used() == used);
        }

        // Unknown tier: refused, nothing changes.
        set_tier("bogus");
        {
            llama_kv_cache cache(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, kCapacity, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            cache.clear(true);
            add(cache, 0, kCapacity);
            const uint32_t used = cache.get_cells(0).get_used();
            check(cache.emergency_evict() == 0);
            check(cache.get_cells(0).get_used() == used);
        }

        // Emergency tier: the plan's victims are freed through seq_rm_cell.
        set_tier("emergency");
        {
            llama_kv_cache cache(*model, false, model->hparams, GGML_TYPE_F32, GGML_TYPE_F32,
                    false, false, true, kCapacity, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            cache.clear(true);
            add(cache, 0, kCapacity);
            const uint32_t used = cache.get_cells(0).get_used();
            check(used == kCapacity);
            // The same request the hook builds, so the plan is independently
            // reproducible here.
            const auto & cells = cache.get_cells(0);
            std::vector<llama_pos> positions(cells.size());
            for (uint32_t i = 0; i < cells.size(); ++i) {
                positions[i] = cells.is_empty(i) ? -1 : cells.pos_at(i);
            }
            llama_kv_evict_request request;
            request.positions = positions.data();
            request.n_cells = uint32_t(cells.size());
            request.capacity = uint32_t(cells.size());
            request.batch_rows = 64;
            llama_kv_evict_tiered_plan plan;
            std::string error;
            check(llama_kv_evict_plan_tiered(request, plan, &error));
            check(plan.tier == LLAMA_KV_TIER_EMERGENCY);
            check(!plan.evict.empty());
            const uint32_t freed = cache.emergency_evict();
            check(freed == plan.evict.size());
            check(cache.get_cells(0).get_used() == used - freed);
            // Every planned victim is gone; the survivors keep causal order.
            const auto & after = cache.get_cells(0);
            for (const int32_t cell : plan.evict) {
                check(after.is_empty(uint32_t(cell)));
            }
            const auto remaining = live_positions(cache);
            check(remaining.size() + freed == used);
            for (size_t i = 1; i < remaining.size(); ++i) {
                check(remaining[i - 1] < remaining[i]);
            }
            // Sinks (oldest 4) and the recent window (newest 64) survive.
            for (llama_pos p = 0; p < 4; ++p) {
                check(std::find(remaining.begin(), remaining.end(), p) != remaining.end());
            }
            for (llama_pos p = llama_pos(kCapacity) - 64; p < llama_pos(kCapacity); ++p) {
                check(std::find(remaining.begin(), remaining.end(), p) != remaining.end());
            }
            // A second call at the same capacity frees again only if pressure
            // remains; the plan is deterministic either way.
            const uint32_t second = cache.emergency_evict();
            check(second <= freed);
        }
        set_tier("");
        std::printf("PASS kv_emergency_evict checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL kv_emergency_evict checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
