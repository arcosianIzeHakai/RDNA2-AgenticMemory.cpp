#include "server-persona-adapters.h"

#include "hash/hash.h"

#include <cmath>
#include <cstdio>
#include <set>

namespace server_persona_adapters {

namespace {

std::string scale_text(float scale) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(scale));
    return buf;
}

void set_error(std::string * error, const std::string & message) {
    if (error) *error = message;
}

} // namespace

const char * selection_source_name(selection_source value) {
    switch (value) {
        case selection_source::none:            return "none";
        case selection_source::request:         return "request";
        case selection_source::skill:           return "skill";
        case selection_source::default_persona: return "default";
    }
    return "none";
}

bool registry::register_persona(persona value, std::string * error) {
    if (value.name.empty()) {
        set_error(error, "persona name must be non-empty");
        return false;
    }
    if (!std::isfinite(value.control_vector_scale)) {
        set_error(error, "control vector scale must be finite");
        return false;
    }
    std::set<std::string> ids;
    for (const auto & adapter : value.adapters) {
        if (adapter.id.empty()) {
            set_error(error, "adapter id must be non-empty");
            return false;
        }
        if (!std::isfinite(adapter.scale)) {
            set_error(error, "adapter scale must be finite");
            return false;
        }
        if (!ids.insert(adapter.id).second) {
            set_error(error, "duplicate adapter id in persona: " + adapter.id);
            return false;
        }
    }
    personas_[value.name] = std::move(value);
    return true;
}

bool registry::remove_persona(const std::string & name) {
    if (personas_.erase(name) == 0) {
        return false;
    }
    if (default_persona_ == name) {
        default_persona_.clear();
    }
    for (auto it = skill_bindings_.begin(); it != skill_bindings_.end();) {
        if (it->second == name) it = skill_bindings_.erase(it);
        else ++it;
    }
    return true;
}

bool registry::bind_skill(const std::string & skill, const std::string & persona_name, std::string * error) {
    if (skill.empty()) {
        set_error(error, "skill name must be non-empty");
        return false;
    }
    if (personas_.find(persona_name) == personas_.end()) {
        set_error(error, "unknown persona: " + persona_name);
        return false;
    }
    skill_bindings_[skill] = persona_name;
    return true;
}

bool registry::unbind_skill(const std::string & skill) {
    return skill_bindings_.erase(skill) != 0;
}

bool registry::set_default_persona(const std::string & name) {
    if (name.empty()) {
        default_persona_.clear();
        return true;
    }
    if (personas_.find(name) == personas_.end()) {
        return false;
    }
    default_persona_ = name;
    return true;
}

bool registry::get_persona(const std::string & name, persona & out) const {
    const auto it = personas_.find(name);
    if (it == personas_.end()) {
        return false;
    }
    out = it->second;
    return true;
}

std::string registry::skill_persona(const std::string & skill) const {
    const auto it = skill_bindings_.find(skill);
    return it == skill_bindings_.end() ? std::string() : it->second;
}

std::string registry::default_persona() const {
    return default_persona_;
}

std::vector<std::string> registry::list_personas() const {
    std::vector<std::string> out;
    out.reserve(personas_.size());
    for (const auto & kv : personas_) out.push_back(kv.first);
    return out;
}

std::vector<std::string> registry::list_skills() const {
    std::vector<std::string> out;
    out.reserve(skill_bindings_.size());
    for (const auto & kv : skill_bindings_) out.push_back(kv.first);
    return out;
}

selection registry::select(const std::string & requested_persona,
        const std::vector<std::string> & active_skills) const {
    selection out;
    auto apply = [&](const std::string & name, selection_source source, const std::string & detail) -> bool {
        const auto it = personas_.find(name);
        if (it == personas_.end()) {
            return false;
        }
        out.persona = it->first;
        out.adapters = it->second.adapters;
        out.control_vector_id = it->second.control_vector_id;
        out.control_vector_scale = it->second.control_vector_scale;
        out.source = source;
        out.source_detail = detail;
        return true;
    };

    if (!requested_persona.empty()) {
        if (apply(requested_persona, selection_source::request, {})) {
            return out;
        }
        out.request_missed = true;
    }
    for (const auto & skill : active_skills) {
        const std::string bound = skill_persona(skill);
        if (!bound.empty() && apply(bound, selection_source::skill, skill)) {
            return out;
        }
    }
    if (!default_persona_.empty()) {
        apply(default_persona_, selection_source::default_persona, {});
    }
    return out;
}

std::string adapter_identity(const selection & value) {
    std::string material = "persona-adapter-v1|";
    for (const auto & adapter : value.adapters) {
        material += adapter.id;
        material += "@";
        material += scale_text(adapter.scale);
        if (!adapter.sha256.empty()) {
            material += "#";
            material += adapter.sha256;
        }
        material += ";";
    }
    if (!value.control_vector_id.empty()) {
        material += "cvec:";
        material += value.control_vector_id;
        material += "@";
        material += scale_text(value.control_vector_scale);
    }
    if (value.adapters.empty() && value.control_vector_id.empty()) {
        return "none";
    }
    return hash_sha256_hex(material.data(), material.size());
}

std::string snapshot_key(const std::string & base_identity, const selection & value) {
    const std::string material = "snapshot-key-v1|" + base_identity + "|persona|" + adapter_identity(value);
    return hash_sha256_hex(material.data(), material.size());
}

std::vector<std::string> environment_adapter_strings(const selection & value) {
    std::vector<std::string> out;
    out.reserve(value.adapters.size() + (value.control_vector_id.empty() ? 0 : 1));
    for (const auto & adapter : value.adapters) {
        std::string text = adapter.id + "@" + scale_text(adapter.scale);
        if (!adapter.sha256.empty()) {
            text += "#" + adapter.sha256;
        }
        out.push_back(std::move(text));
    }
    if (!value.control_vector_id.empty()) {
        out.push_back("cvec:" + value.control_vector_id + "@" + scale_text(value.control_vector_scale));
    }
    return out;
}

} // namespace server_persona_adapters
