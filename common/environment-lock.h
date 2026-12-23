#pragma once

#include "json.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// Environment lockfile.
//
// One content identity for everything a saved runtime snapshot depends on:
// the model, the chat template, the tool manifest, the adapters and the
// runtime itself. The resulting key is the snapshot compatibility key: a
// snapshot may only be restored into an environment with the same key.
//
// Components are opaque identity strings. They are usually SHA-256 digests of
// the corresponding bytes, but any stable value works. Every component is
// hashed with a domain tag and an explicit length, so moving bytes between
// adjacent components, changing the adapter order or dropping an adapter can
// never preserve the key.
struct common_environment_manifest {
    std::string model;
    std::string chat_template;
    std::string tool_manifest;
    std::vector<std::string> adapters;
    std::string runtime;
    // Additional named components that participate in compatibility, for
    // example the media cache directory and schema version. Sorted by name.
    std::map<std::string, std::string> extras;
};

struct common_environment_lock {
    // Bumped when the hashing scheme changes; an old key never silently
    // matches a lock produced by a different scheme.
    static constexpr uint32_t schema_version = 1;

    common_environment_manifest manifest;
    std::string key; // 64 lowercase hex characters

    bool valid() const;
    bool compatible_with(const common_environment_lock & other) const;

    // Schema, key and every component. The key is re-derived on parse.
    common_json to_json() const;
    static common_environment_lock from_json(const common_json & value);
};

// The single hash over every component of the manifest.
std::string common_environment_lock_key(const common_environment_manifest & manifest);

// Component identity for arbitrary content, e.g.
// common_environment_identity("chat-template", template_source).
std::string common_environment_identity(const std::string & domain, const std::string & content);

struct common_environment_lock_diff {
    bool compatible = false;
    std::vector<std::string> changed;      // present in both, different
    std::vector<std::string> only_expected;
    std::vector<std::string> only_actual;
};

// Field-by-field comparison used for diagnostics after a key mismatch.
// Adapters are compared as one ordered component ("adapters"); extras are
// reported as "extra:<name>".
common_environment_lock_diff common_environment_lock_compare(
    const common_environment_manifest & expected,
    const common_environment_manifest & actual);
