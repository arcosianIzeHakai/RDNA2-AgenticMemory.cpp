#pragma once
// Runtime feature registry.
//
// Every toggle-ready runtime feature (uncertainty retrieval, Round Table,
// checkpoint thinning, ...) registers its name, enabled state, validated
// typed config, status and a bounded event ring here. The UI reads status and
// patches config without touching the feature's executor; the executor lives
// behind the registry.
//
// This is the interface, not the implementation: registering a feature never
// runs it, and patching config only changes what the executor reads next.

#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_feature_registry {

using json = nlohmann::json;

struct event {
    int64_t timestamp_ms = 0;
    std::string kind;
    json detail = json::object();
};

struct definition {
    std::string name;
    std::string description;
    // Presentation icon id from feature_icons(). It is a whitelisted name,
    // never markup; an empty or unknown id renders as the neutral default.
    std::string icon;
    bool enabled = false;
    // Measured tok/s cost keyed by GGUF architecture name (qwen35, qwen4exp,
    // bailingmoe3, mellum, llama, ...). Only an architecture with a real
    // measurement is listed; the default is empty and means "unrecorded".
    std::map<std::string, std::string> cost;
    json config = json::object();
    // Returns an error string (empty = accepted) for a proposed config. It is
    // called on every patch, before anything is changed.
    std::function<std::string(const json &)> validate;
};

// Fixed icon whitelist shared by the registry and the dashboard renderer.
const std::vector<std::string> & feature_icons();
bool is_known_icon(const std::string & icon);

class registry;

// 1224 - versioned stable C ABI for feature modules.
//
// A module is a shared object that exports one plain-C descriptor (for
// example `extern "C" __declspec(dllexport) const feature_module_descriptor *
// rdna2_feature_module_v1()`). The host accepts only descriptors whose ABI
// version it implements, gives each module a bounded services table (it can
// register features only in its own namespace and emit events only for the
// features it registered), and calls shutdown exactly once on unload.
//
// Honest limit: this is capability isolation inside one process, not fault
// isolation. A module that crashes or corrupts memory takes the process with
// it; the confined-process path (server-os-ipc) is the separate mechanism for
// untrusted code.
constexpr uint32_t feature_module_abi_version = 1;
constexpr size_t   feature_module_max_features = 16;

struct feature_module_host {
    uint32_t abi_version; // set to feature_module_abi_version
    void *   context;     // host-owned, opaque to the module
    // Registers a feature in the module's own namespace. Returns 0 on
    // success, non-zero (and registers nothing) otherwise.
    int (*register_feature)(void * context, const char * name,
            const char * description, const char * icon, int enabled);
    // Emits an event for a feature this module registered. detail_json may be
    // null or a JSON object string. Returns 0 on success.
    int (*emit_event)(void * context, const char * name,
            const char * kind, const char * detail_json);
};

struct feature_module_descriptor {
    uint32_t     abi_version;
    const char * name;
    const char * version;
    int        (*init)(const feature_module_host * host);
    int        (*shutdown)(void);
};

// The two service callbacks. They enforce the module namespace and are
// exported so a test can prove the isolation without loading a DLL.
int module_register_feature(void * context, const char * name,
        const char * description, const char * icon, int enabled);
int module_emit_event(void * context, const char * name,
        const char * kind, const char * detail_json);

class module_host {
public:
    explicit module_host(registry & features) : features_(features) {}

    // Validates ABI version, name uniqueness and entry points, then calls
    // init. A refused module is never initialized. The services table is
    // valid only for the duration of init/shutdown.
    bool load(const feature_module_descriptor * module, std::string & error);
    // Calls shutdown, drops the features the module registered, and forgets
    // it. The module must not be used afterwards.
    bool unload(const std::string & name, std::string & error);
    json status() const;

private:
    struct loaded_module {
        const feature_module_descriptor * descriptor = nullptr;
        std::vector<std::string> registered_features;
        bool initialized = false;
    };
    friend int module_register_feature(void * context, const char * name,
            const char * description, const char * icon, int enabled);
    friend int module_emit_event(void * context, const char * name,
            const char * kind, const char * detail_json);
    bool register_module_feature(const std::string & module, const std::string & name,
            const std::string & description, const std::string & icon, bool enabled);
    bool emit_module_event(const std::string & module, const std::string & name,
            const std::string & kind, const std::string & detail_json);

    registry & features_;
    mutable std::mutex mutex_;
    std::map<std::string, loaded_module> modules_;
};

class registry {
public:
    static constexpr size_t max_events = 32;
    static constexpr size_t max_icon_bytes = 64;

    // Registers once; false if the name already exists.
    bool add(definition def);
    bool exists(const std::string & name) const;
    std::vector<std::string> names() const;
    // Removes one feature (module unload). False when it does not exist.
    bool remove(const std::string & name);

    // Array of {name, description, enabled, config}.
    json list() const;
    bool get(const std::string & name, json & out) const;

    // Merges the object fields of `changes` into the feature's config and
    // applies "enabled" when present. Validated first; on rejection nothing
    // changes and `error` explains why.
    bool patch(const std::string & name, const json & changes, std::string & error);
    bool is_enabled(const std::string & name) const;
    json config(const std::string & name) const;

    void set_status(const std::string & name, json status);
    void record_event(const std::string & name, const std::string & kind,
            const json & detail = json::object());
    // {name, enabled, config, status, events}.
    json status(const std::string & name) const;

private:
    struct entry {
        definition def;
        json status = json::object();
        std::deque<event> events;
    };

    mutable std::mutex mutex_;
    std::map<std::string, entry> entries_;
};

} // namespace server_feature_registry
