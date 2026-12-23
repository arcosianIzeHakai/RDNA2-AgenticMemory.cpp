#include "server-identity-profile.h"

#include "nlohmann/json.hpp"

#include <set>

namespace server_identity {

namespace {

const std::set<std::string> & layers() {
    static const std::set<std::string> names = {
        "episodic", "semantic", "identity", "coherence", "provider",
    };
    return names;
}

} // namespace

bool profile_store::known_layer(const std::string & layer) {
    return layers().count(layer) != 0;
}

bool profile_store::set(const std::string & layer, const std::string & key, const std::string & value,
        std::string * error) {
    if (!known_layer(layer)) {
        if (error) *error = "unknown identity layer: " + layer;
        return false;
    }
    if (key.empty() || key.size() > 256) {
        if (error) *error = "identity key must be 1..256 bytes";
        return false;
    }
    if (value.empty() || value.size() > max_value_bytes) {
        if (error) *error = "identity value must be 1..8192 bytes";
        return false;
    }
    auto & entries = layers_[layer];
    if (entries.count(key) == 0 && entries.size() >= max_entries_per_layer) {
        if (error) *error = "identity layer is full: " + layer;
        return false;
    }
    entries[key] = value;
    return true;
}

bool profile_store::erase(const std::string & layer, const std::string & key) {
    const auto it = layers_.find(layer);
    if (it == layers_.end()) return false;
    return it->second.erase(key) != 0;
}

std::string profile_store::get(const std::string & layer, const std::string & key) const {
    const auto it = layers_.find(layer);
    if (it == layers_.end()) return {};
    const auto entry = it->second.find(key);
    return entry == it->second.end() ? std::string() : entry->second;
}

std::vector<std::pair<std::pair<std::string, std::string>, std::string>> profile_store::snapshot() const {
    std::vector<std::pair<std::pair<std::string, std::string>, std::string>> out;
    for (const auto & layer : layers_) {
        for (const auto & entry : layer.second) {
            out.push_back({{layer.first, entry.first}, entry.second});
        }
    }
    return out;
}

size_t profile_store::size() const {
    size_t total = 0;
    for (const auto & layer : layers_) total += layer.second.size();
    return total;
}

void profile_store::set_provider(const std::string & provider_id, const std::string & model_id) {
    provider_id_ = provider_id;
    model_id_ = model_id;
}

coherence profile_store::check() const {
    coherence out;
    const auto problem = [&out](const std::string & text) {
        out.ok = false;
        out.problems.push_back(text);
    };
    if (get("identity", "name").empty()) problem("identity layer has no name");
    if (get("identity", "schema_version").empty()) problem("identity layer has no schema_version");
    for (const auto & layer : layers_) {
        if (!known_layer(layer.first)) problem("unknown layer: " + layer.first);
        if (layer.second.size() > max_entries_per_layer) problem("layer over bound: " + layer.first);
        for (const auto & entry : layer.second) {
            if (entry.first.empty() || entry.second.empty()) problem("empty identity entry in " + layer.first);
            if (entry.second.size() > max_value_bytes) problem("oversized identity value in " + layer.first);
        }
    }
    return out;
}

std::string profile_store::serialize() const {
    nlohmann::json sections = nlohmann::json::array();
    for (const auto & entry : snapshot()) {
        sections.push_back({entry.first.first, entry.first.second, entry.second});
    }
    return nlohmann::json{
        {"schema", "identity_profile_v1"},
        {"provider_id", provider_id_},
        {"model_id", model_id_},
        {"sections", sections},
    }.dump();
}

bool profile_store::parse(const std::string & text, std::string * error) {
    profile_store parsed;
    try {
        const auto doc = nlohmann::json::parse(text);
        if (doc.at("schema") != "identity_profile_v1") {
            if (error) *error = "unknown identity profile schema";
            return false;
        }
        parsed.set_provider(doc.value("provider_id", std::string()), doc.value("model_id", std::string()));
        for (const auto & section : doc.at("sections")) {
            if (!section.is_array() || section.size() != 3 || !section[0].is_string() ||
                    !section[1].is_string() || !section[2].is_string()) {
                if (error) *error = "malformed identity section";
                return false;
            }
            if (!parsed.set(section[0].get<std::string>(), section[1].get<std::string>(),
                    section[2].get<std::string>(), error)) {
                return false;
            }
        }
    } catch (const std::exception & e) {
        if (error) *error = std::string("identity profile parse failed: ") + e.what();
        return false;
    }
    *this = std::move(parsed);
    return true;
}

} // namespace server_identity
