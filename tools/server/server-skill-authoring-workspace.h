#pragma once
#include "server-skill-storage.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cctype>
#include <set>
#include <vector>

// Immutable routing metadata only: this does not claim that legacy rows
// belong to the initial workspace, move proposals or approve any content.
namespace server_skill_authoring_workspace {
namespace fs=std::filesystem;
inline std::string key(const fs::path & catalog) {
    auto text=fs::weakly_canonical(fs::absolute(catalog)).u8string();
#if defined(_WIN32)
    std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return char(std::tolower(c));});
#endif
    return server_skill_storage::sha256(text);
}
inline bool select(const std::string & runtime_dir,const std::string & catalog,bool initialize,
        std::string & staging,std::string & error) {
    namespace store=server_skill_storage;
    using json=nlohmann::json;
    const auto initial=fs::u8path(runtime_dir)/"skill-authoring";
    staging=initial.u8string();error.clear();
    try {
        const auto path=initial/"workspace-routing.json";
        const auto canonical=fs::weakly_canonical(fs::absolute(fs::u8path(catalog)));
        const auto current_key=key(canonical);
        if(initialize) {
            store::writer_lock lock(initial);
            if(!fs::exists(path)) {
                const json payload{{"kind","skill_authoring_workspace_routing_v1"},{"initial_catalog",canonical.u8string()},
                        {"initial_workspace_key",current_key},{"preexisting_legacy_rows_unassigned",fs::exists(initial/"proposals.json")}};
                const json envelope{{"schema",1},{"payload",payload},{"sha256",store::sha256(payload.dump())}};
                store::write_new(path,envelope.dump(2)+"\n");
            }
        }
        std::vector<std::set<std::string>> objects;
        const auto document=json::parse(store::read(path,16*1024),[&](int depth,json::parse_event_t event,json & value) {
            store::require(depth<=8,"workspace routing nesting exceeds limit");
            if(event==json::parse_event_t::object_start)objects.emplace_back();
            if(event==json::parse_event_t::key)store::require(!objects.empty() && objects.back().insert(value.get<std::string>()).second,
                    "duplicate workspace routing key");
            if(event==json::parse_event_t::object_end)objects.pop_back();
            return true;
        });
        const auto & payload=document.at("payload");
        store::require(document.size()==3 && document.at("schema")==1 && document.at("sha256")==store::sha256(payload.dump()) &&
                payload.size()==4 && payload.at("kind")=="skill_authoring_workspace_routing_v1" &&
                payload.at("preexisting_legacy_rows_unassigned").is_boolean() &&
                payload.at("initial_workspace_key")==key(fs::u8path(payload.at("initial_catalog").get<std::string>())),
                "workspace routing binding corrupt; original preserved");
        if(payload.at("initial_workspace_key")!=current_key)
            staging=(fs::u8path(runtime_dir)/"skill-authoring-workspaces"/current_key).u8string();
        return true;
    } catch(const std::exception & ex) {error=ex.what();return false;}
}
} // namespace server_skill_authoring_workspace
