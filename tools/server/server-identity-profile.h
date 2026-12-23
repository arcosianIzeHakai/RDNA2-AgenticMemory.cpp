#pragma once
// 1183 PIA & DMA - first slice: the identity profile store.
//
// A five-layer identity memory (episodic anchors, semantic facts, identity
// profile, coherence engine, provider abstraction) that survives sessions and
// provider changes. This slice implements the layered store, the provider
// abstraction, the coherence check and durable serialization; the DMA
// dual-pulse scheduler is a later slice.

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace server_identity {

struct coherence {
    bool                     ok = true;
    std::vector<std::string> problems;
};

class profile_store {
public:
    static constexpr size_t max_entries_per_layer = 256;
    static constexpr size_t max_value_bytes       = 8192;

    // Known layers; any other layer is refused.
    static bool known_layer(const std::string & layer);

    bool set(const std::string & layer, const std::string & key, const std::string & value,
             std::string * error = nullptr);
    bool erase(const std::string & layer, const std::string & key);
    std::string get(const std::string & layer, const std::string & key) const;

    // Stable order (layer, then key).
    std::vector<std::pair<std::pair<std::string, std::string>, std::string>> snapshot() const;
    size_t size() const;

    // Provider abstraction: changing the backing provider or model never
    // touches the stored identity.
    void set_provider(const std::string & provider_id, const std::string & model_id);
    const std::string & provider_id() const { return provider_id_; }
    const std::string & model_id() const { return model_id_; }

    // The coherence engine: the identity layer must carry a name and a schema
    // version, every stored value is non-empty and bounded, and no layer
    // exceeds its entry bound.
    coherence check() const;

    std::string serialize() const;
    bool parse(const std::string & text, std::string * error = nullptr);

private:
    std::map<std::string, std::map<std::string, std::string>> layers_;
    std::string provider_id_;
    std::string model_id_;
};

} // namespace server_identity
