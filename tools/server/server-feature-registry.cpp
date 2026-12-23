#include "server-feature-registry.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace server_feature_registry {

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

// 1224 - capability isolation: a module may only touch names in its own
// namespace ("<module>", "<module>.<x>", "<module>/<x>", "<module>:<x>").
bool module_owns(const std::string & module, const std::string & feature) {
    if (module.empty() || feature.empty()) return false;
    if (feature == module) return true;
    if (feature.size() <= module.size()) return false;
    if (feature.compare(0, module.size(), module) != 0) return false;
    const char sep = feature[module.size()];
    return sep == '.' || sep == '/' || sep == ':';
}

struct module_context {
    module_host * owner = nullptr;
    std::string   module;
};

} // namespace

bool registry::remove(const std::string & name) {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.erase(name) != 0;
}

int module_register_feature(void * context, const char * name,
        const char * description, const char * icon, int enabled) {
    auto * ctx = static_cast<module_context *>(context);
    if (!ctx || !ctx->owner || !name || !*name) return 1;
    return ctx->owner->register_module_feature(ctx->module, name,
            description ? description : "", icon ? icon : "", enabled != 0) ? 0 : 2;
}

int module_emit_event(void * context, const char * name,
        const char * kind, const char * detail_json) {
    auto * ctx = static_cast<module_context *>(context);
    if (!ctx || !ctx->owner || !name || !*name) return 1;
    return ctx->owner->emit_module_event(ctx->module, name,
            kind ? kind : "module", detail_json ? detail_json : "") ? 0 : 2;
}

bool module_host::register_module_feature(const std::string & module,
        const std::string & name, const std::string & description,
        const std::string & icon, bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = modules_.find(module);
    if (it == modules_.end()) return false;
    if (!module_owns(module, name)) return false;
    if (it->second.registered_features.size() >= feature_module_max_features) return false;
    if (std::find(it->second.registered_features.begin(),
            it->second.registered_features.end(), name) != it->second.registered_features.end()) {
        return false;
    }
    definition def;
    def.name = name;
    def.description = description.substr(0, 512);
    def.icon = icon;
    def.enabled = enabled;
    if (!features_.add(def)) return false;
    it->second.registered_features.push_back(name);
    return true;
}

bool module_host::emit_module_event(const std::string & module,
        const std::string & name, const std::string & kind,
        const std::string & detail_json) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = modules_.find(module);
        if (it == modules_.end()) return false;
        if (std::find(it->second.registered_features.begin(),
                it->second.registered_features.end(), name) == it->second.registered_features.end()) {
            return false;
        }
    }
    json detail = json::object();
    if (!detail_json.empty()) {
        try {
            detail = json::parse(detail_json);
        } catch (...) {
            return false;
        }
        if (!detail.is_object()) return false;
    }
    features_.record_event(name, kind, detail);
    return true;
}

bool module_host::load(const feature_module_descriptor * module, std::string & error) {
    error.clear();
    if (!module) { error = "module descriptor is null"; return false; }
    if (module->abi_version != feature_module_abi_version) {
        error = "unsupported module ABI version " + std::to_string(module->abi_version) +
                " (host implements " + std::to_string(feature_module_abi_version) + ")";
        return false;
    }
    if (!module->name || !*module->name) { error = "module name is empty"; return false; }
    if (!module->init) { error = "module has no init entry point"; return false; }
    const std::string name = module->name;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (modules_.count(name)) { error = "module already loaded: " + name; return false; }
        loaded_module entry;
        entry.descriptor = module;
        modules_.emplace(name, std::move(entry));
    }

    // Services are valid only for this call; the module must not retain them.
    module_context ctx;
    ctx.owner = this;
    ctx.module = name;
    feature_module_host services; // C-compatible table
    services.abi_version = feature_module_abi_version;
    services.context = &ctx;
    services.register_feature = &module_register_feature;
    services.emit_event = &module_emit_event;
    const int rc = module->init(&services);

    if (rc != 0) {
        loaded_module failed;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto it = modules_.find(name);
            if (it != modules_.end()) {
                failed = it->second;
                modules_.erase(it);
            }
        }
        for (const auto & feature : failed.registered_features) features_.remove(feature);
        error = "module init failed with status " + std::to_string(rc);
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = modules_.find(name);
        if (it != modules_.end()) it->second.initialized = true;
    }
    return true;
}

bool module_host::unload(const std::string & name, std::string & error) {
    error.clear();
    loaded_module entry;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = modules_.find(name);
        if (it == modules_.end()) { error = "unknown module: " + name; return false; }
        entry = it->second;
        modules_.erase(it);
    }
    if (entry.descriptor && entry.descriptor->shutdown) {
        const int rc = entry.descriptor->shutdown();
        if (rc != 0) error = "module shutdown returned " + std::to_string(rc);
    }
    for (const auto & feature : entry.registered_features) features_.remove(feature);
    return error.empty();
}

json module_host::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    json modules = json::array();
    for (const auto & item : modules_) {
        const auto & entry = item.second;
        modules.push_back({
            {"name", item.first},
            {"version", entry.descriptor && entry.descriptor->version ? entry.descriptor->version : ""},
            {"abi_version", entry.descriptor ? entry.descriptor->abi_version : 0},
            {"initialized", entry.initialized},
            {"features", entry.registered_features},
            {"has_shutdown", entry.descriptor && entry.descriptor->shutdown != nullptr},
        });
    }
    return {{"abi_version", feature_module_abi_version}, {"modules", std::move(modules)}};
}

const std::vector<std::string> & feature_icons() {
    static const std::vector<std::string> icons = {
        "default", "memory", "table", "shield", "argus", "search", "stream", "dial",
        "clock", "rampart", "mcp", "orders", "scheduler", "checklist", "trigger", "spark",
    };
    return icons;
}

bool is_known_icon(const std::string & icon) {
    const auto & icons = feature_icons();
    return std::find(icons.begin(), icons.end(), icon) != icons.end();
}

bool registry::add(definition def) {
    if (def.name.empty()) return false;
    // Icons are a whitelisted presentation id, never arbitrary text: an
    // over-long or unknown value is dropped and the renderer shows the
    // neutral default.
    if (def.icon.size() > max_icon_bytes || (!def.icon.empty() && !is_known_icon(def.icon))) {
        def.icon.clear();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.count(def.name)) return false;
    entry e;
    e.def = std::move(def);
    entries_.emplace(e.def.name, std::move(e));
    return true;
}

bool registry::exists(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.count(name) != 0;
}

std::vector<std::string> registry::names() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto & item : entries_) out.push_back(item.first);
    return out;
}

json registry::list() const {
    std::lock_guard<std::mutex> lock(mutex_);
    json out = json::array();
    for (const auto & item : entries_) {
        const auto & e = item.second;
        out.push_back({{"name", e.def.name}, {"description", e.def.description},
                {"icon", e.def.icon}, {"enabled", e.def.enabled}, {"cost", e.def.cost},
                {"config", e.def.config}});
    }
    return out;
}

bool registry::get(const std::string & name, json & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) return false;
    out = {{"name", it->second.def.name}, {"description", it->second.def.description},
            {"icon", it->second.def.icon}, {"enabled", it->second.def.enabled},
            {"cost", it->second.def.cost},
            {"config", it->second.def.config}};
    return true;
}

bool registry::patch(const std::string & name, const json & changes, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        error = "unknown feature: " + name;
        return false;
    }
    if (!changes.is_object()) {
        error = "feature patch must be a JSON object";
        return false;
    }
    auto & e = it->second;
    json proposed = e.def.config.is_object() ? e.def.config : json::object();
    bool proposed_enabled = e.def.enabled;
    for (const auto & field : changes.items()) {
        if (field.key() == "enabled") {
            if (!field.value().is_boolean()) {
                error = "enabled must be a boolean";
                return false;
            }
            proposed_enabled = field.value().get<bool>();
        } else {
            proposed[field.key()] = field.value();
        }
    }
    if (e.def.validate) {
        error = e.def.validate(proposed);
        if (!error.empty()) return false;
    }
    e.def.config = std::move(proposed);
    e.def.enabled = proposed_enabled;
    return true;
}

bool registry::is_enabled(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    return it != entries_.end() && it->second.def.enabled;
}

json registry::config(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    return it == entries_.end() ? json::object() : it->second.def.config;
}

void registry::set_status(const std::string & name, json status) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it != entries_.end()) it->second.status = std::move(status);
}

void registry::record_event(const std::string & name, const std::string & kind, const json & detail) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) return;
    auto & events = it->second.events;
    events.push_back({now_ms(), kind, detail});
    while (events.size() > max_events) events.pop_front();
}

json registry::status(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(name);
    if (it == entries_.end()) return json::object();
    const auto & e = it->second;
    json events = json::array();
    for (const auto & item : e.events) {
        events.push_back({{"timestamp_ms", item.timestamp_ms}, {"kind", item.kind},
                {"detail", item.detail}});
    }
    return {{"name", e.def.name}, {"enabled", e.def.enabled}, {"cost", e.def.cost},
            {"config", e.def.config}, {"status", e.status}, {"events", std::move(events)}};
}

} // namespace server_feature_registry
