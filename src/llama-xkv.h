#pragma once
// 1119 Cross-Layer KV Sharing (xKV) - sharing plan and layer-mapping callback.
//
// The tree already maps a layer to a shared source layer
// (llama_kv_cache::map_layer_ids / shared_layer_ids in src/llama-kv-cache.h),
// so a layer can read another layer's K/V payload. This file owns the planning
// and callback math that the KV cache constructions install; it lives in src/
// because src cannot include tools/server. The reference store and attention
// reader stay in tools/server/server-xkv.{h,cpp}.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct llama_hparams;

namespace server_xkv {

// A sharing plan: group_of[layer] is the group index and layers[g] lists the
// members of a group in ascending order. Groups keep the order they were given
// in; a group of one is a private buffer.
struct plan {
    std::vector<size_t> group_of;
    std::vector<std::vector<size_t>> layers;
    size_t groups() const { return layers.size(); }
};

// Validates layer groups: every layer 0..n_layers-1 appears in exactly one
// group, no group is empty, duplicates are refused and the group count is
// bounded by max_groups (0 = unbounded).
bool build_plan(size_t n_layers, const std::vector<std::vector<size_t>> & groups,
        size_t max_groups, plan & out, std::string * error = nullptr);

// 1119 - the plan from the cache's shared-layer metadata: `source[layer]` is the
// layer whose K/V it reads (-1 = private), as llama_kv_cache::shared_layer_id
// exposes it. Layers are grouped transitively (a -> b -> c is one group) and
// validated: an out-of-range source, a self-share or a cycle is refused.
bool plan_from_shared_layers(size_t n_layers, const std::vector<int32_t> & source,
        plan & out, std::string * error = nullptr);

// 1119 - the validated LLAMA_XKV override, e.g. "2:0,3:0" (layer 2 and 3 read
// layer 0). "off", "none" or an empty value disables sharing.
struct share_spec {
    bool enabled = false;
    std::vector<std::pair<int32_t, int32_t>> pairs; // layer, source
};
bool parse_xkv_override(const std::string & value, share_spec & out,
        std::string * error = nullptr);

// 1119 - the effective plan for the live cache: the validated LLAMA_XKV
// override wins over the model's shared-layer metadata; nothing enables it by
// default. `model_source` is the cache metadata (layer -> source, -1 private).
// An invalid plan is refused (fail closed).
bool resolve_share_plan(size_t n_layers, const std::string & env_value,
        const std::vector<int32_t> & model_source, plan & out, bool & enabled,
        std::string * error = nullptr);

// The cache's layer_share_cb for a plan: empty (a no-op -1) when disabled,
// otherwise the smallest member of a group is its owner (-1) and every other
// member returns that owner.
std::function<int32_t(int32_t)> make_share_callback(const plan & sharing, bool enabled);

// 1119 - the LLAMA_XKV override from the environment (empty when unset).
std::string xkv_override_from_env();

// 1119 - the live plan for a cache, ready to install: the validated LLAMA_XKV
// override wins over the model's shared-layer metadata and nothing enables
// sharing by default. On an invalid plan the reason is kept in `error` and the
// callback stays empty (fail closed).
struct model_plan {
    bool enabled = false;
    plan sharing;
    std::string error;
    std::function<int32_t(int32_t)> callback; // empty when disabled or refused
};

model_plan resolve_model_share_plan(size_t n_layers, const std::vector<int32_t> & model_source,
        const std::string & env_value = xkv_override_from_env());

} // namespace server_xkv

// 1119 - resolve the live plan for a model and return the layer mapping the KV
// cache constructors install. LLAMA_XKV wins over the model's shared-layer
// metadata; default off. An invalid plan, or a plan whose group owner has no KV
// storage, logs its reason and yields an empty mapping (fail closed).
// Implemented in llama-kv-cache.cpp so the pure math above stays linkable with
// ggml-base alone.
std::function<int32_t(int32_t)> llama_xkv_layer_mapping(
        const llama_hparams & hparams, const char * where);
