#pragma once
// 1134 - Persona by adapter.
//
// A persona is an ordered stack of LoRA adapters (and optionally a control
// vector) applied to the base model for one request. The registry owns the
// per-persona definitions and the per-skill bindings, and resolves the
// effective stack for a request with a fixed precedence:
//
//     explicit request persona > first bound active skill > default persona
//
// The resolved stack has a stable, order-sensitive identity that is bound
// into snapshot keys (the auto-SSD environment lock and the checkpoint
// registry), so a KV snapshot written under one adapter stack is never
// restored under another one.

#include <map>
#include <string>
#include <vector>

namespace server_persona_adapters {

struct adapter_ref {
    std::string id;      // registered adapter identity (required)
    std::string path;    // optional source file
    std::string sha256;  // optional content digest
    float scale = 1.0f;  // 0 disables the adapter without dropping it
};

struct persona {
    std::string name;
    std::vector<adapter_ref> adapters; // order is significant (stacked LoRA)
    std::string control_vector_id;     // optional steering vector
    float control_vector_scale = 0.0f;
};

enum class selection_source {
    none = 0,
    request,
    skill,
    default_persona,
};

const char * selection_source_name(selection_source value);

struct selection {
    std::string persona;
    std::vector<adapter_ref> adapters;
    std::string control_vector_id;
    float control_vector_scale = 0.0f;
    selection_source source = selection_source::none;
    std::string source_detail;   // the skill name when source == skill
    bool request_missed = false;  // an explicit persona was requested but unknown

    bool empty() const { return adapters.empty() && control_vector_id.empty(); }
};

class registry {
public:
    // Refuses an empty name, duplicate adapter ids inside one persona and
    // non-finite scales. Registering an existing name replaces it.
    bool register_persona(persona value, std::string * error = nullptr);
    // Also clears the default and every skill binding that pointed at it.
    bool remove_persona(const std::string & name);
    // The persona must exist and the skill name must be non-empty.
    bool bind_skill(const std::string & skill, const std::string & persona, std::string * error = nullptr);
    bool unbind_skill(const std::string & skill);
    // Only an existing persona can become the default; "" clears it.
    bool set_default_persona(const std::string & name);

    bool get_persona(const std::string & name, persona & out) const;
    std::string skill_persona(const std::string & skill) const;
    std::string default_persona() const;
    std::vector<std::string> list_personas() const;
    std::vector<std::string> list_skills() const;

    // Resolves the effective stack. Never fails: an unknown request persona or
    // a skill bound to a removed persona falls through, flagged in the result.
    selection select(const std::string & requested_persona,
            const std::vector<std::string> & active_skills) const;

private:
    std::map<std::string, persona> personas_;
    std::map<std::string, std::string> skill_bindings_;
    std::string default_persona_;
};

// Order-sensitive identity over the effective stack: adapter id, content
// digest (when known), scale and order all change the digest.
std::string adapter_identity(const selection & value);

// Snapshot key = base identity (model / prefix / steering generation) plus
// the adapter identity. Equal stacks give equal keys; any change forks it.
std::string snapshot_key(const std::string & base_identity, const selection & value);

// Strings in the shape the auto-SSD environment lock stores per adapter
// ("id@scale" or "id@scale#sha256", plus "cvec:id@scale"). Feeding these into
// common_environment_manifest::adapters binds the persona to the lock key.
std::vector<std::string> environment_adapter_strings(const selection & value);

} // namespace server_persona_adapters
