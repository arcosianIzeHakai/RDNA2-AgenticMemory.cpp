#include "llama-xkv.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace server_xkv {

bool build_plan(size_t n_layers, const std::vector<std::vector<size_t>> & groups,
        size_t max_groups, plan & out, std::string * error) {
    out = {};
    if (n_layers == 0) {
        if (error) *error = "no layers";
        return false;
    }
    if (groups.empty()) {
        if (error) *error = "no groups";
        return false;
    }
    if (max_groups != 0 && groups.size() > max_groups) {
        if (error) *error = "too many groups";
        return false;
    }
    const size_t none = std::numeric_limits<size_t>::max();
    out.group_of.assign(n_layers, none);
    out.layers.resize(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
        if (groups[g].empty()) {
            if (error) *error = "empty group";
            return false;
        }
        out.layers[g] = groups[g];
        std::sort(out.layers[g].begin(), out.layers[g].end());
        for (size_t i = 0; i < out.layers[g].size(); ++i) {
            const size_t layer = out.layers[g][i];
            if (layer >= n_layers) {
                if (error) *error = "layer out of range";
                return false;
            }
            if (i > 0 && out.layers[g][i - 1] == layer) {
                if (error) *error = "duplicate layer in group";
                return false;
            }
            if (out.group_of[layer] != none) {
                if (error) *error = "layer in more than one group";
                return false;
            }
            out.group_of[layer] = g;
        }
    }
    for (size_t layer = 0; layer < n_layers; ++layer) {
        if (out.group_of[layer] == none) {
            if (error) *error = "layer not in any group";
            return false;
        }
    }
    return true;
}

bool plan_from_shared_layers(size_t n_layers, const std::vector<int32_t> & source,
        plan & out, std::string * error) {
    out = {};
    if (n_layers == 0) {
        if (error) *error = "no layers";
        return false;
    }
    if (source.size() != n_layers) {
        if (error) *error = "shared-layer metadata does not cover every layer";
        return false;
    }
    // Each chain is validated first: in range, no self-share, no cycle.
    for (size_t layer = 0; layer < n_layers; ++layer) {
        size_t at = layer;
        for (size_t steps = 0;; ++steps) {
            const int32_t next = source[at];
            if (next < 0) break; // private, or the root of a sharing chain
            if (size_t(next) >= n_layers) {
                if (error) *error = "shared source layer out of range";
                return false;
            }
            if (size_t(next) == at) {
                if (error) *error = "a layer cannot share its own K/V";
                return false;
            }
            if (steps >= n_layers) {
                if (error) *error = "shared-layer cycle";
                return false;
            }
            at = size_t(next);
        }
    }
    // Group transitively: a layer joins the group of its chain root.
    std::vector<std::pair<size_t, size_t>> root_group; // root, group index
    std::vector<std::vector<size_t>> groups;
    for (size_t layer = 0; layer < n_layers; ++layer) {
        size_t root = layer;
        while (source[root] >= 0) root = size_t(source[root]);
        const auto it = std::find_if(root_group.begin(), root_group.end(),
                [&](const auto & entry) { return entry.first == root; });
        if (it == root_group.end()) {
            root_group.push_back({root, groups.size()});
            groups.push_back({layer});
        } else {
            groups[it->second].push_back(layer);
        }
    }
    return build_plan(n_layers, groups, 0, out, error);
}

bool parse_xkv_override(const std::string & value, share_spec & out, std::string * error) {
    out = {};
    if (error) error->clear();
    if (value.empty() || value == "off" || value == "none") return true;
    size_t begin = 0;
    while (begin <= value.size()) {
        const size_t end = value.find(',', begin);
        const std::string item = value.substr(begin,
                end == std::string::npos ? std::string::npos : end - begin);
        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            if (error) *error = "expected layer:source";
            return false;
        }
        try {
            const long layer = std::stol(item.substr(0, colon));
            const long source = std::stol(item.substr(colon + 1));
            if (layer < 0 || source < 0 || layer > INT32_MAX || source > INT32_MAX) {
                if (error) *error = "negative or oversized layer";
                return false;
            }
            out.pairs.push_back({int32_t(layer), int32_t(source)});
        } catch (...) {
            if (error) *error = "invalid layer number";
            return false;
        }
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    std::sort(out.pairs.begin(), out.pairs.end());
    for (size_t i = 1; i < out.pairs.size(); ++i) {
        if (out.pairs[i - 1].first == out.pairs[i].first) {
            if (error) *error = "duplicate layer in the override";
            return false;
        }
    }
    out.enabled = !out.pairs.empty();
    return true;
}

bool resolve_share_plan(size_t n_layers, const std::string & env_value,
        const std::vector<int32_t> & model_source, plan & out, bool & enabled,
        std::string * error) {
    out = {};
    enabled = false;
    if (error) error->clear();
    share_spec spec;
    if (!parse_xkv_override(env_value, spec, error)) return false;
    if (spec.enabled) {
        std::vector<int32_t> source(n_layers, -1);
        for (const auto & entry : spec.pairs) {
            if (size_t(entry.first) >= n_layers) {
                if (error) *error = "LLAMA_XKV layer out of range";
                return false;
            }
            source[size_t(entry.first)] = entry.second;
        }
        if (!plan_from_shared_layers(n_layers, source, out, error)) return false;
    } else if (!model_source.empty()) {
        if (!plan_from_shared_layers(n_layers, model_source, out, error)) return false;
    } else {
        return true; // nothing enables sharing: default-off
    }
    for (const auto & members : out.layers) {
        if (members.size() > 1) enabled = true;
    }
    return true;
}

std::function<int32_t(int32_t)> make_share_callback(const plan & sharing, bool enabled) {
    if (!enabled) return [](int32_t) { return -1; };
    const auto group_of = sharing.group_of;
    const auto layers = sharing.layers;
    return [group_of, layers](int32_t il) -> int32_t {
        if (il < 0 || size_t(il) >= group_of.size()) return -1;
        const auto & members = layers[group_of[size_t(il)]];
        // The smallest member owns the buffer; the others read it.
        if (members.size() < 2 || members.front() == size_t(il)) return -1;
        return int32_t(members.front());
    };
}

std::string xkv_override_from_env() {
    const char * value = std::getenv("LLAMA_XKV");
    return value ? std::string(value) : std::string();
}

model_plan resolve_model_share_plan(size_t n_layers, const std::vector<int32_t> & model_source,
        const std::string & env_value) {
    model_plan result;
    if (!resolve_share_plan(n_layers, env_value, model_source, result.sharing, result.enabled,
            &result.error)) {
        // Fail closed: no plan, no callback, the reason stays in error.
        result.sharing = {};
        result.enabled = false;
        return result;
    }
    if (result.enabled) {
        result.callback = make_share_callback(result.sharing, true);
    }
    return result;
}

} // namespace server_xkv
