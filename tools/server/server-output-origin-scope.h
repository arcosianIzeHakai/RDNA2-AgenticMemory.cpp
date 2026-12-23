#pragma once

#include "server-memory-archive.h"
#include "nlohmann/json.hpp"
#include <cctype>
#include <initializer_list>
#include <map>

// Scope resolution for metadata inspection only. This does not alter chat
// intake, anonymous transcript lineage, inference, or cache identities.
namespace server_output_origin_scope {
inline bool validate_request(const nlohmann::json & body, std::string & error) {
    error.clear();
    if (!body.is_object()) { error = "output-origin request must be an object"; return false; }
    const auto strings = [&](const nlohmann::json & object, const char * prefix,
            std::initializer_list<const char *> fields) {
        for (const char * field : fields) if (object.contains(field) && !object.at(field).is_string()) {
            error = std::string(prefix) + field + " must be a string";
            return false;
        }
        return true;
    };
    if (!strings(body,"",{"action","output_source_id","profile_id","conversation_id","branch_id"})) return false;
    for (const char * container : {"metadata","_llama_memory_archive"}) if (body.contains(container)) {
        if (!body.at(container).is_object()) { error = std::string(container)+" must be an object"; return false; }
    }
    if (body.contains("metadata") && !strings(body.at("metadata"),"metadata.",
            {"provider_profile_id","conversation_id","chat_id","cache_chat_id","branch_id"})) return false;
    if (body.contains("_llama_memory_archive")) {
        const auto & saved = body.at("_llama_memory_archive");
        if (!strings(saved,"_llama_memory_archive.",{"profile_id","conversation_id","branch_id"})) return false;
        if (saved.contains("transcript_scoped") && !saved.at("transcript_scoped").is_boolean()) {
            error = "_llama_memory_archive.transcript_scoped must be boolean"; return false;
        }
    }
    if (body.contains("messages")) {
        if (!body.at("messages").is_array()) { error = "messages must be an array"; return false; }
        for (const auto & message : body.at("messages")) {
            if (!message.is_object() || (message.contains("role") && !message.at("role").is_string())) {
                error = "messages must contain objects with string roles"; return false;
            }
        }
    }
    return true;
}

inline bool resolve(server_memory_archive::archive & archive,
        const std::map<std::string,std::string> & headers, const nlohmann::json & body,
        server_memory_archive::identity & result, std::string & error) {
    result = {}; error.clear();
    const auto fail = [&](const std::string & reason) { result = {}; error = reason; return false; };
    try {
        if (!validate_request(body,error)) return false;
        std::map<std::string,std::string> scope_headers;
        for (const auto & header : headers) {
            auto name = header.first;
            for (char & c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (name != "x-llama-profile-id" && name != "x-llama-conversation-id" &&
                    name != "x-conversation-id" && name != "x-llama-branch-id") continue;
            const auto inserted = scope_headers.emplace(name,header.second);
            if (!inserted.second && inserted.first->second != header.second)
                return fail("conflicting case-insensitive output-origin scope headers");
        }
        const auto value = [](const nlohmann::json & object, const char * field) {
            return object.contains(field) && !object.at(field).get_ref<const std::string &>().empty();
        };
        bool explicit_branch = !scope_headers["x-llama-branch-id"].empty() || value(body,"branch_id");
        bool explicit_conversation = !scope_headers["x-llama-conversation-id"].empty() ||
            !scope_headers["x-conversation-id"].empty() || value(body,"conversation_id");
        if (body.contains("_llama_memory_archive")) {
            const auto & saved = body.at("_llama_memory_archive");
            explicit_branch = explicit_branch || value(saved,"branch_id");
            explicit_conversation = explicit_conversation || value(saved,"conversation_id");
        }
        if (body.contains("metadata")) {
            const auto & metadata = body.at("metadata");
            explicit_branch = explicit_branch || value(metadata,"branch_id");
            explicit_conversation = explicit_conversation || value(metadata,"conversation_id") ||
                value(metadata,"chat_id") || value(metadata,"cache_chat_id");
        }
        // Keep the archive parser's established header/internal/metadata/root
        // precedence instead of reconstructing an identity independently.
        result = server_memory_archive::archive::identity_from_request(headers,server_memory_archive::json::parse(body.dump()));
        if (!result) return fail("output-origin lookup requires a valid scoped conversation");
        const bool anonymous = result.transcript_scoped || result.conversation_id == "anonymous-transcript-lineage-v1";
        if ((!explicit_conversation && !anonymous) || (anonymous && !explicit_branch))
            return fail("output-origin lookup requires a durable conversation or an explicit existing anonymous branch");
        if (!explicit_branch) {
            const auto branch = archive.active_branch(result,error);
            if (!error.empty() || branch.empty()) return fail(error.empty() ? "active archive branch is unavailable" : error);
            result.branch_id = branch;
        }
        const auto checked = server_memory_archive::archive::identity_from_request(
            {{"X-Llama-Profile-Id",result.profile_id},{"X-Llama-Conversation-Id",result.conversation_id},
             {"X-Llama-Branch-Id",result.branch_id}},server_memory_archive::json::object());
        if (!checked || checked.profile_id != result.profile_id || checked.conversation_id != result.conversation_id ||
                checked.branch_id != result.branch_id) return fail("resolved archive branch identity is invalid");
        if (anonymous && !archive.open_source_scan(result,result.branch_id,error))
            return fail(error.empty() ? "explicit anonymous archive branch is unavailable" : error);
        error.clear(); return true;
    } catch (const std::exception & ex) { return fail(ex.what()); }
    catch (...) { return fail("output-origin scope resolution failed"); }
}
} // namespace server_output_origin_scope
