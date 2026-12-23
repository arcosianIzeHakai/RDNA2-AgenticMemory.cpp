#include "server-document-note.h"

#include "hash/hash.h"

#include <chrono>
#include <exception>

namespace server_document_note {
namespace {

constexpr const char * template_keys[] = {
    "chat_template", "chat_template_kwargs", "reasoning_effort", "reasoning_format",
    "reasoning_budget_tokens", "reasoning_budget_message", "prefill_assistant", "enable_thinking",
};

std::string string_field(const json & value, const char * key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) return {};
    return value.at(key).get<std::string>();
}

bool bool_field(const json & value, const char * key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_boolean()) return false;
    return value.at(key).get<bool>();
}

bool stop_requested(const stop_check & check) {
    if (!check) return false;
    try { return check(); } catch (...) { return true; }
}

} // namespace

worker_cache_scope make_worker_cache_scope(const std::string & profile_id, const json & body) {
    if (profile_id.empty() || profile_id.size() > 512 || profile_id.find('\0') != std::string::npos) {
        throw std::invalid_argument("document worker profile ID is empty or exceeds bounds");
    }
    if (!body.is_object() || !body.contains("model") || !body.at("model").is_string() ||
            body.at("model").get<std::string>().empty()) {
        throw std::invalid_argument("document worker cache scope requires a model ID");
    }

    json leading_static_messages = json::array();
    if (body.contains("messages") && body.at("messages").is_array()) {
        for (const auto & message : body.at("messages")) {
            if (!message.is_object() || !message.contains("role") || !message.at("role").is_string()) break;
            const auto role = message.at("role").get<std::string>();
            if (role != "system" && role != "developer") break;
            leading_static_messages.push_back(message);
        }
    }

    json template_options = json::object();
    for (const auto * key : template_keys) {
        if (body.contains(key)) template_options[key] = body.at(key);
    }
    const json material = {
        {"schema", 1},
        {"model", body.at("model")},
        {"leading_static_messages", std::move(leading_static_messages)},
        {"tools", body.contains("tools") ? body.at("tools") : json(nullptr)},
        {"template_options", std::move(template_options)},
    };
    const std::string material_bytes = material.dump();
    const std::string conversation_hash = hash_sha256_hex(material_bytes.data(), material_bytes.size());
    worker_cache_scope result;
    result.profile_id = profile_id;
    result.conversation_id = "memory-document-" + conversation_hash;
    result.branch_id = "main";
    const json rolling_namespace = {{"profile_id", profile_id}, {"conversation_id", result.conversation_id}};
    const std::string rolling_bytes = rolling_namespace.dump();
    result.rolling_kind = "rolling_" + hash_sha256_hex(rolling_bytes.data(), rolling_bytes.size());
    return result;
}

outcome run_attempt_and_persist(const request & input,
        const worker_call & run_worker,
        const stop_check & should_stop,
        const note_validator & is_valid_note,
        const fallback_note & make_fallback,
        const callbacks & io) {
    outcome result;
    if (input.source_id.empty() || input.setup_sha256.empty() || input.note_dedupe_key.empty() ||
            !run_worker || !is_valid_note || !make_fallback || !io.persist_attempt || !io.persist_note) {
        result.error = "document note transaction is missing required source, callback, or dedupe metadata";
        return result;
    }

    const auto started = std::chrono::steady_clock::now();
    try {
        result.worker_outcome = run_worker();
    } catch (const std::exception & error) {
        result.worker_outcome = {{"schema",1},{"http_status",0},{"raw_response",""},{"note",""},
                {"error",error.what()},{"cancelled",stop_requested(should_stop)}};
    }
    result.worker_wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    if (!result.worker_outcome.is_object()) {
        result.worker_outcome = {{"schema",1},{"http_status",0},{"raw_response",""},{"note",""},
                {"error","document worker returned a non-object outcome"},{"cancelled",false}};
    }

    result.note_text = string_field(result.worker_outcome, "note");
    result.cancelled = bool_field(result.worker_outcome, "cancelled") || stop_requested(should_stop);
    if (!result.cancelled && string_field(result.worker_outcome, "error").empty()) {
        result.accepted = is_valid_note(result.note_text);
    }
    if (!result.accepted && !result.cancelled && string_field(result.worker_outcome, "error").empty()) {
        result.worker_outcome["error"] = "model note failed bounded text/tool-envelope validation";
    }
    result.worker_outcome["accepted"] = result.accepted;
    result.worker_outcome["cancelled"] = result.cancelled;

    result.attempt_payload = {{"schema",1},{"source_id",input.source_id},
            {"chunk_index",input.chunk_index},{"byte_start",input.byte_start},{"byte_end",input.byte_end},
            {"setup_sha256",input.setup_sha256},{"prompt_tokens",input.prompt_tokens},
            {"worker_wall_ms",result.worker_wall_ms},{"outcome",result.worker_outcome}};
    const std::string attempt_status = result.cancelled ? "cancelled" : (result.accepted ? "accepted" : "rejected");
    std::string persist_error;
    if (!io.persist_attempt(attempt_status, result.attempt_payload, result.attempt_source_id, persist_error)) {
        result.error = "document worker outcome could not be durably saved; no fallback or continuation was run: " + persist_error;
        return result;
    }
    if (result.cancelled || stop_requested(should_stop)) {
        result.cancelled = true;
        result.error = "document processing was cancelled; received worker output was durably archived as " + result.attempt_source_id;
        return result;
    }

    if (!result.accepted) {
        try { result.note_text = make_fallback(); }
        catch (const std::exception & error) {
            result.error = std::string("deterministic document fallback failed after worker attempt was archived: ") + error.what();
            return result;
        }
        result.fallback_used = true;
        if (result.note_text.empty()) {
            result.error = "deterministic document fallback produced an empty note";
            return result;
        }
        result.note_payload = {{"source_id",input.source_id},{"byte_start",input.byte_start},
                {"byte_end",input.byte_end},{"worker_version","document-note-fallback-v1"},
                {"note",result.note_text}};
    } else {
        result.note_payload = {{"source_id",input.source_id},{"byte_start",input.byte_start},
                {"byte_end",input.byte_end},{"worker_version","document-note-v1"},
                {"note",result.note_text}};
    }
    result.note_payload["worker_attempt_source_id"] = result.attempt_source_id;
    persist_error.clear();
    if (!io.persist_note(input.note_dedupe_key, result.note_payload, result.note_source_id, persist_error)) {
        result.error = "document worker could not persist a source-linked note: " + persist_error;
        return result;
    }
    result.ok = true;
    return result;
}

} // namespace server_document_note
