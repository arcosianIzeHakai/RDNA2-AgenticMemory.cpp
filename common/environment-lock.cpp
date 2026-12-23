#include "environment-lock.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <set>
#include <stdexcept>

namespace {

void hash_u64(sha256_t & state, uint64_t value) {
    unsigned char bytes[8];
    for (unsigned i = 0; i < 8; ++i) {
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    sha256_update(&state, bytes, sizeof(bytes));
}

// Domain tag and explicit length for every field: field boundaries are part
// of the hashed bytes, so ("ab", "c") and ("a", "bc") cannot collide.
void hash_field(sha256_t & state, const char * tag, const std::string & value) {
    const std::string name(tag);
    hash_u64(state, name.size());
    sha256_update(&state, reinterpret_cast<const unsigned char *>(name.data()), name.size());
    hash_u64(state, value.size());
    if (!value.empty()) {
        sha256_update(&state, reinterpret_cast<const unsigned char *>(value.data()), value.size());
    }
}

std::string hex_digest(const sha256_t & state) {
    sha256_t copy = state;
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&copy, digest);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_SIZE * 2, '0');
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        out[2 * i]     = hex[digest[i] >> 4];
        out[2 * i + 1] = hex[digest[i] & 15];
    }
    return out;
}

bool is_hex64(const std::string & value) {
    if (value.size() != 64) {
        return false;
    }
    for (const char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string require_string(const common_json & object, const char * key) {
    if (!object.contains(key) || !object.at(key).is_string()) {
        throw common_json_error(std::string("environment lock: missing string '") + key + "'");
    }
    return object.at(key).get<std::string>();
}

} // namespace

std::string common_environment_identity(const std::string & domain, const std::string & content) {
    sha256_t state;
    sha256_init(&state);
    hash_field(state, "domain", domain);
    hash_field(state, "content", content);
    return hex_digest(state);
}

std::string common_environment_lock_key(const common_environment_manifest & manifest) {
    sha256_t state;
    sha256_init(&state);

    hash_field(state, "schema", "rdna2.environment-lock.v1");
    hash_field(state, "model", manifest.model);
    hash_field(state, "template", manifest.chat_template);
    hash_field(state, "tools", manifest.tool_manifest);

    // Adapter count keeps "no adapters" distinct from "one empty adapter";
    // order is significant because stacked adapters are order-dependent.
    hash_u64(state, manifest.adapters.size());
    for (const auto & adapter : manifest.adapters) {
        hash_field(state, "adapter", adapter);
    }

    hash_field(state, "runtime", manifest.runtime);

    // std::map iterates in key order, so equal maps hash equally regardless
    // of insertion order.
    hash_u64(state, manifest.extras.size());
    for (const auto & [name, identity] : manifest.extras) {
        hash_field(state, "extra-name", name);
        hash_field(state, "extra-identity", identity);
    }

    return hex_digest(state);
}

bool common_environment_lock::valid() const {
    return is_hex64(key) && key == common_environment_lock_key(manifest);
}

bool common_environment_lock::compatible_with(const common_environment_lock & other) const {
    return valid() && other.valid() && key == other.key;
}

common_json common_environment_lock::to_json() const {
    common_json extras = common_json::array();
    for (const auto & [name, identity] : manifest.extras) {
        extras.push_back({{"name", name}, {"identity", identity}});
    }
    common_json components = common_json::object();
    components["model"]         = manifest.model;
    components["chat_template"] = manifest.chat_template;
    components["tool_manifest"] = manifest.tool_manifest;
    components["adapters"]      = manifest.adapters;
    components["runtime"]       = manifest.runtime;
    components["extras"]        = extras;

    common_json root = common_json::object();
    root["schema"]     = static_cast<uint64_t>(schema_version);
    root["key"]        = key;
    root["components"] = components;
    return root;
}

common_environment_lock common_environment_lock::from_json(const common_json & value) {
    if (!value.is_object()) {
        throw common_json_error("environment lock: root must be an object");
    }
    for (const auto & item : value.items()) {
        const std::string & key = item.key();
        if (key != "schema" && key != "key" && key != "components") {
            throw common_json_error("environment lock: unknown field '" + key + "'");
        }
    }
    if (!value.contains("schema") || !value.at("schema").is_number_integer() ||
            value.at("schema").get<int>() != static_cast<int>(schema_version)) {
        throw common_json_error("environment lock: unsupported schema");
    }

    common_environment_lock lock;
    lock.key = require_string(value, "key");
    if (!is_hex64(lock.key)) {
        throw common_json_error("environment lock: key must be 64 lowercase hex characters");
    }

    if (!value.contains("components") || !value.at("components").is_object()) {
        throw common_json_error("environment lock: missing components object");
    }
    const common_json & components = value.at("components");
    for (const auto & item : components.items()) {
        const std::string & key = item.key();
        if (key != "model" && key != "chat_template" && key != "tool_manifest" &&
                key != "adapters" && key != "runtime" && key != "extras") {
            throw common_json_error("environment lock: unknown component '" + key + "'");
        }
    }

    lock.manifest.model         = require_string(components, "model");
    lock.manifest.chat_template = require_string(components, "chat_template");
    lock.manifest.tool_manifest = require_string(components, "tool_manifest");
    lock.manifest.runtime       = require_string(components, "runtime");

    if (!components.contains("adapters") || !components.at("adapters").is_array()) {
        throw common_json_error("environment lock: adapters must be an array");
    }
    lock.manifest.adapters = components.at("adapters").get<std::vector<std::string>>();

    if (components.contains("extras")) {
        const common_json & extras = components.at("extras");
        if (!extras.is_array()) {
            throw common_json_error("environment lock: extras must be an array");
        }
        for (size_t i = 0; i < extras.size(); ++i) {
            const common_json & entry = extras.at(i);
            if (!entry.is_object()) {
                throw common_json_error("environment lock: extras entries must be objects");
            }
            const std::string name     = require_string(entry, "name");
            const std::string identity = require_string(entry, "identity");
            if (!lock.manifest.extras.emplace(name, identity).second) {
                throw common_json_error("environment lock: duplicate extra '" + name + "'");
            }
        }
    }

    if (common_environment_lock_key(lock.manifest) != lock.key) {
        throw common_json_error("environment lock: key does not match the components");
    }
    return lock;
}

common_environment_lock_diff common_environment_lock_compare(
        const common_environment_manifest & expected,
        const common_environment_manifest & actual) {
    common_environment_lock_diff diff;
    diff.compatible = common_environment_lock_key(expected) == common_environment_lock_key(actual);

    const auto compare = [&](const std::string & name, const std::string & a, const std::string & b) {
        if (a != b) {
            diff.changed.push_back(name);
        }
    };
    compare("model", expected.model, actual.model);
    compare("chat_template", expected.chat_template, actual.chat_template);
    compare("tool_manifest", expected.tool_manifest, actual.tool_manifest);
    compare("runtime", expected.runtime, actual.runtime);

    if (expected.adapters != actual.adapters) {
        diff.changed.push_back("adapters");
    }

    std::set<std::string> names;
    for (const auto & [name, identity] : expected.extras) {
        (void) identity;
        names.insert(name);
    }
    for (const auto & [name, identity] : actual.extras) {
        (void) identity;
        names.insert(name);
    }
    for (const auto & name : names) {
        const auto e = expected.extras.find(name);
        const auto a = actual.extras.find(name);
        if (e == expected.extras.end()) {
            diff.only_actual.push_back("extra:" + name);
        } else if (a == actual.extras.end()) {
            diff.only_expected.push_back("extra:" + name);
        } else if (e->second != a->second) {
            diff.changed.push_back("extra:" + name);
        }
    }
    return diff;
}
