#include "server-working-state-v2.h"

#include "hash/hash.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {
using json = server_working_state_v2::json;
using field = server_working_state_v2::field;
using entry_ref = server_working_state_v2::entry_ref;
using head = server_working_state_v2::head;
using archive = server_memory_archive::archive;
using identity = server_memory_archive::identity;

json serialize_entry(const entry_ref & e);
bool parse_entry(const json & value, entry_ref & result, std::string & error);
const char * activity_kind_name(server_working_state_v2::activity_kind value);

constexpr const char * KIND_HEAD = "working_state_v2_head";
constexpr const char * KIND_DELTA_PAGE = "working_state_v2_page";
constexpr const char * KIND_ENTRY = "working_state_v2_entry";
constexpr const char * KIND_CHUNK = "working_state_v2_chunk";
constexpr const char * KIND_ACTIVITY_PAGE = "working_state_v2_activity_page";
constexpr size_t MAX_METADATA_BYTES = 4 * 1024 * 1024;
constexpr size_t MAX_CHUNKS_PER_VALUE =
        (server_working_state_v2::MAX_CLAIM_BYTES + server_working_state_v2::CHUNK_BYTES - 4) /
                (server_working_state_v2::CHUNK_BYTES - 3);
constexpr size_t MAX_ACTIVITY_PAGES = server_working_state_v2::MAX_ACTIVITY_PER_REVISION /
        server_working_state_v2::MAX_ENTRIES_PER_PAGE;
constexpr size_t MAX_ACTIVITY_SOURCE_IDS = 1000000;

size_t field_index(field value) { return static_cast<size_t>(value); }

bool valid_field(int value) { return value >= 0 && value < 6; }

bool valid_hex64(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool nonnegative_integer(const json & value, uint64_t & result) {
    if (!value.is_number_integer()) return false;
    const std::string serialized = value.dump();
    if (serialized.empty() || serialized.front() == '-' ||
            !std::all_of(serialized.begin(), serialized.end(), [](unsigned char c) {
                return c >= '0' && c <= '9';
            })) return false;
    try {
        result = value.get<uint64_t>();
        return true;
    } catch (...) {
        return false;
    }
}

bool bounded_string(const json & value, size_t max_bytes) {
    if (!value.is_string()) return false;
    const std::string encoded = value.dump();
    return encoded.size() >= 2 && encoded.size() - 2 <= max_bytes;
}

bool valid_source_id(const std::string & value) {
    return value.size() == 68 && (value.compare(0, 4, "aux-") == 0 || value.compare(0, 4, "evt-") == 0) &&
            valid_hex64(value.substr(4));
}

std::string sha256(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

std::string activity_record_sha256(const server_working_state_v2::activity_entry & value,
        const std::string & value_sha256) {
    json canonical = {
        {"schema", 1}, {"kind", activity_kind_name(value.kind)},
        {"tool_name", value.tool_name}, {"call_id", value.call_id},
        {"call_source_id", value.call_source_id}, {"result_source_id", value.result_source_id},
        {"status", value.status}, {"has_result_is_error", value.has_result_is_error},
        {"result_is_error", value.result_is_error}, {"value_field", value.value_field},
        {"value_sha256", value_sha256},
        {"replay_receipt_source_id", value.replay_receipt_source_id},
        {"replay_receipt_sha256", value.replay_receipt_sha256},
    };
    return sha256(canonical.dump());
}

std::string replay_receipt_sha256(const json & value) {
    if (!value.is_object() || !value.contains("request_sha256") || !value.at("request_sha256").is_string() ||
            !value.contains("file_sha256") || !value.at("file_sha256").is_string() ||
            !value.contains("result_sha256") || !value.at("result_sha256").is_string() ||
            !value.contains("replayable") || !value.at("replayable").is_boolean()) return {};
    std::string material = "read_only_tool_receipt_v1";
    auto append = [&](const std::string & part) {
        material += std::to_string(part.size());
        material.push_back(':');
        material.append(part);
    };
    append(value.at("request_sha256").get<std::string>());
    append(value.at("file_sha256").get<std::string>());
    append(value.at("result_sha256").get<std::string>());
    append(value.at("replayable").get<bool>() ? "1" : "0");
    return sha256(material);
}

bool replay_paths_match(const std::string & cwd, const std::string & raw_arg, const std::string & canonical) {
    namespace fs = std::filesystem;
    if (canonical.empty()) return false;
    const fs::path expected = fs::u8path(canonical).lexically_normal();
    fs::path candidate = fs::u8path(raw_arg);
    if (candidate.is_relative() && !cwd.empty()) candidate = fs::u8path(cwd) / candidate;
    candidate = candidate.lexically_normal();
    std::string a = candidate.generic_u8string();
    std::string b = expected.generic_u8string();
#if defined(_WIN32)
    auto ascii_lower = [](std::string & s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    };
    ascii_lower(a);
    ascii_lower(b);
#endif
    return a == b;
}

bool replay_receipt_matches_activity(archive & a, const identity & id, const std::string & branch_id,
        const server_working_state_v2::activity_entry & activity, const json & event) {
    try {
        // Only a successful immutable replay record (v1 or v2) can certify a
        // completed activity. Attempt receipts describe executions, not reusable reads.
        if (!event.is_object()) return false;
        const std::string schema = event.value("schema", std::string());
        const bool is_v2 = schema == "read_only_tool_replay_v2";
        if ((schema != "read_only_tool_replay_v1" && !is_v2) ||
                event.value("profile_id", std::string()) != id.profile_id ||
                event.value("conversation_id", std::string()) != id.conversation_id ||
                event.value("tool_name", std::string()) != activity.tool_name ||
                !event.value("result_success", false) || activity.status != "result_received" ||
                activity.result_is_error || activity.call_source_id.empty() || activity.result_source_id.empty() ||
                !event.contains("arguments_bytes") || !event.at("arguments_bytes").is_string() ||
                !event.contains("result_bytes") || !event.at("result_bytes").is_string() ||
                !event.contains("receipt") || !event.at("receipt").is_object()) return false;

        const std::string event_branch = event.value("branch_id", std::string());
        if (event_branch.empty()) return false;
        std::string branch_error;
        if (event_branch != branch_id &&
                !a.is_branch_or_ancestor(id, event_branch, branch_id, branch_error)) return false;

        const json & receipt = event.at("receipt");
        const std::string result_bytes = event.at("result_bytes").get<std::string>();
        if (receipt.value("schema", std::string()) != "read_only_tool_receipt_v1" ||
                !receipt.value("replayable", false) || receipt.value("replayed", true) ||
                receipt.value("receipt_sha256", std::string()) != replay_receipt_sha256(receipt) ||
                receipt.value("file_sha256", std::string()) != event.value("file_sha256", std::string()) ||
                receipt.value("result_sha256", std::string()) != sha256(result_bytes)) return false;

        json raw_call, raw_result;
        std::string error;
        if (!a.get_json(id, branch_id, activity.call_source_id, raw_call, error) || !raw_call.is_object() ||
                raw_call.value("role", std::string()) != "assistant" || !raw_call.contains("tool_calls") ||
                !raw_call.at("tool_calls").is_array() ||
                !a.get_json(id, branch_id, activity.result_source_id, raw_result, error) || !raw_result.is_object() ||
                (raw_result.value("role", std::string()) != "tool" && raw_result.value("role", std::string()) != "function") ||
                raw_result.value("tool_call_id", std::string()) != activity.call_id) return false;

        json call_arguments;
        bool found_call = false;
        for (const auto & call : raw_call.at("tool_calls")) {
            if (!call.is_object() || call.value("id", std::string()) != activity.call_id) continue;
            const json function = call.contains("function") && call.at("function").is_object()
                    ? call.at("function") : json::object();
            if (function.value("name", std::string()) != activity.tool_name || !function.contains("arguments")) continue;
            const json & encoded_arguments = function.at("arguments");
            if (encoded_arguments.is_string()) call_arguments = json::parse(encoded_arguments.get<std::string>());
            else call_arguments = encoded_arguments;
            if (!call_arguments.is_object()) return false;
            found_call = true;
            break;
        }
        if (!found_call) return false;

        // Verify the replay request envelope against the exact archived call
        // arguments. v1 stores native_wire_request_bytes/native_wire_params_bytes;
        // v2 stores either that legacy shape or the canonicalized server-tools
        // replay envelope (path, effective_cwd, response_type, normalized options).
        const json envelope = json::parse(event.at("arguments_bytes").get<std::string>());
        if (!envelope.is_object() || !envelope.contains("effective_cwd") ||
                !envelope.at("effective_cwd").is_string() ||
                !envelope.contains("path") || !envelope.at("path").is_string() ||
                !event.contains("canonical_path") || !event.at("canonical_path").is_string() ||
                !event.contains("workspace_root") || !event.at("workspace_root").is_string()) return false;

        const bool has_legacy_wire = envelope.contains("native_wire_request_bytes") ||
                envelope.contains("native_wire_params_bytes");
        if (has_legacy_wire || !is_v2) {
            if (!envelope.contains("native_wire_request_bytes") ||
                    !envelope.at("native_wire_request_bytes").is_string() ||
                    !envelope.contains("native_wire_params_bytes") ||
                    !envelope.at("native_wire_params_bytes").is_string()) return false;
            const json wire_request = json::parse(envelope.at("native_wire_request_bytes").get<std::string>());
            const json wire_params = json::parse(envelope.at("native_wire_params_bytes").get<std::string>());
            if (!wire_request.is_object() || wire_request.value("tool", std::string()) != activity.tool_name ||
                    !wire_request.contains("params") || wire_request.at("params") != wire_params ||
                    wire_params != call_arguments ||
                    !call_arguments.contains("path") || !call_arguments.at("path").is_string()) return false;
        } else {
            if (activity.tool_name != "get_info") {
                if (!call_arguments.contains("path") || !call_arguments.at("path").is_string()) return false;
                if (!replay_paths_match(envelope.at("effective_cwd").get<std::string>(),
                        call_arguments.at("path").get<std::string>(),
                        event.at("canonical_path").get<std::string>())) return false;
            }
            for (auto it = call_arguments.begin(); it != call_arguments.end(); ++it) {
                if (it.key() == "path") continue;
                if (!envelope.contains(it.key()) || envelope.at(it.key()) != it.value()) return false;
            }
            if (activity.tool_name == "read_file") {
                if (!call_arguments.contains("start_line") && envelope.value("start_line", 1) != 1) return false;
                if (!call_arguments.contains("end_line") && envelope.value("end_line", -1) != -1) return false;
                if (!call_arguments.contains("append_loc") && envelope.value("append_loc", false) != false) return false;
            }
        }

        // Do not re-stat the file here: this is historical evidence for a
        // completed read and must remain valid if the file is later moved or
        // deleted. The immutable request digest binds the recorded canonical
        // path, workspace and cwd; the native arguments are compared above.
        if (envelope.at("path").get<std::string>() != event.at("canonical_path").get<std::string>()) return false;

        if (raw_result.value("name", activity.tool_name) != activity.tool_name) return false;
        const std::string archived_result = raw_result.contains("content")
                ? (raw_result.at("content").is_string() ? raw_result.at("content").get<std::string>()
                        : raw_result.at("content").dump())
                : std::string();
        bool has_wrapper = false;
        json wrapper;
        if (raw_result.contains("content") && raw_result.at("content").is_object() &&
                raw_result.at("content").contains("_llama_tool_result_v1")) {
            has_wrapper = true;
            wrapper = raw_result.at("content");
        } else if (archived_result.find("\"_llama_tool_result_v1\"") != std::string::npos) {
            has_wrapper = true;
            wrapper = json::parse(archived_result);
        }
        if (has_wrapper || !is_v2) {
            if (!has_wrapper) return false;
            if (!wrapper.is_object() || wrapper.size() != 1 || !wrapper.contains("_llama_tool_result_v1") ||
                    !wrapper.at("_llama_tool_result_v1").is_object()) return false;
            const json & wrapper_metadata = wrapper.at("_llama_tool_result_v1");
            if (wrapper_metadata.size() != 3 || !wrapper_metadata.contains("result_bytes") ||
                    !wrapper_metadata.at("result_bytes").is_string() ||
                    wrapper_metadata.value("receipt_source_id", std::string()) != activity.replay_receipt_source_id ||
                    wrapper_metadata.value("receipt_sha256", std::string()) != activity.replay_receipt_sha256 ||
                    wrapper_metadata.at("result_bytes").get<std::string>() != result_bytes) return false;
        } else {
            bool result_matches = (archived_result == result_bytes);
            if (!result_matches) {
                try {
                    const json parsed_rb = json::parse(result_bytes);
                    if (parsed_rb.is_object() && parsed_rb.contains("plain_text_response") &&
                            parsed_rb.at("plain_text_response").is_string() &&
                            parsed_rb.at("plain_text_response").get<std::string>() == archived_result) {
                        result_matches = true;
                    }
                } catch (...) {}
            }
            if (!result_matches) return false;
        }

        // Recompute the replay request identity from the immutable receipt
        // payload so edited scope/path/context fields cannot be re-bound.
        std::string material = is_v2 ? "tool_replay_v2" : "tool_replay_v1";
        auto append = [&](const std::string & part) {
            material += std::to_string(part.size());
            material.push_back(':');
            material.append(part);
        };
        for (const auto & key : {"profile_id", "conversation_id", "branch_id", "tool_name", "arguments_bytes",
                    "canonical_path", "file_sha256", "workspace_root", "context_bytes"}) {
            if (!event.contains(key) || !event.at(key).is_string()) return false;
            append(event.at(key).get<std::string>());
        }
        return receipt.value("request_sha256", std::string()) == sha256(material);
    } catch (...) {
        return false;
    }
}

bool valid_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = 0;
        uint32_t cp = 0;
        if (c <= 0x7f) { ++i; continue; }
        if ((c & 0xe0) == 0xc0) { n = 2; cp = c & 0x1f; }
        else if ((c & 0xf0) == 0xe0) { n = 3; cp = c & 0x0f; }
        else if ((c & 0xf8) == 0xf0) { n = 4; cp = c & 0x07; }
        else return false;
        if (i + n > s.size()) return false;
        for (size_t j = 1; j < n; ++j) {
            const unsigned char d = static_cast<unsigned char>(s[i + j]);
            if ((d & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (d & 0x3f);
        }
        if ((n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) ||
                (n == 4 && cp < 0x10000) || cp > 0x10ffff ||
                (cp >= 0xd800 && cp <= 0xdfff)) return false;
        i += n;
    }
    return true;
}

bool safe_chunk_end(const std::string & value, size_t start, size_t maximum, size_t & end) {
    end = std::min(value.size(), start + maximum);
    while (end < value.size() && end > start &&
            (static_cast<unsigned char>(value[end]) & 0xc0) == 0x80) --end;
    return end > start || start == value.size();
}

std::string field_name(field value) {
    switch (value) {
        case field::goal: return "goal";
        case field::decision: return "decision";
        case field::constraint: return "constraint";
        case field::open_item: return "open_item";
        case field::key_value: return "key_value";
        case field::current_step: return "current_step";
    }
    throw std::invalid_argument("working-state v2 field is invalid");
}

const char * activity_kind_name(server_working_state_v2::activity_kind value) {
    using activity_kind = server_working_state_v2::activity_kind;
    switch (value) {
        case activity_kind::command: return "command";
        case activity_kind::file_operation: return "file_operation";
        case activity_kind::search: return "search";
        case activity_kind::identifier: return "identifier";
        case activity_kind::tool_call: return "tool_call";
        case activity_kind::tool_result: return "tool_result";
    }
    return "invalid";
}

bool parse_activity_kind(const json & value, server_working_state_v2::activity_kind & result) {
    if (!value.is_string()) return false;
    const std::string name = value.get<std::string>();
    using activity_kind = server_working_state_v2::activity_kind;
    if (name == "command") result = activity_kind::command;
    else if (name == "file_operation") result = activity_kind::file_operation;
    else if (name == "search") result = activity_kind::search;
    else if (name == "identifier") result = activity_kind::identifier;
    else if (name == "tool_call") result = activity_kind::tool_call;
    else if (name == "tool_result") result = activity_kind::tool_result;
    else return false;
    return true;
}

json serialize_activity_entry(const server_working_state_v2::activity_entry & value,
        const entry_ref & exact_value) {
    json result = serialize_entry(exact_value);
    result["activity"] = { {"schema", 2}, {"kind", activity_kind_name(value.kind)},
            {"tool_name", value.tool_name}, {"call_id", value.call_id},
            {"call_source_id", value.call_source_id}, {"result_source_id", value.result_source_id},
            {"status", value.status}, {"has_result_is_error", value.has_result_is_error},
            {"result_is_error", value.result_is_error}, {"value_field", value.value_field},
            {"value_sha256", exact_value.value_sha256},
            {"record_sha256", activity_record_sha256(value, exact_value.value_sha256)} };
    if (!value.replay_receipt_source_id.empty()) {
        result["activity"]["replay_receipt_source_id"] = value.replay_receipt_source_id;
        result["activity"]["replay_receipt_sha256"] = value.replay_receipt_sha256;
    }
    return result;
}

bool parse_activity_entry(const json & payload, const std::string & source_id,
        server_working_state_v2::activity_ref & result, std::string & error) {
    try {
        uint64_t ignored = 0;
        if (!payload.is_object() || !payload.contains("activity") || !payload.at("activity").is_object() ||
                !nonnegative_integer(payload.at("activity").at("schema"), ignored) || ignored != 2 ||
                !parse_activity_kind(payload.at("activity").at("kind"), result.metadata.kind) ||
                !bounded_string(payload.at("activity").at("tool_name"), 256) || !bounded_string(payload.at("activity").at("call_id"), 256) ||
                !bounded_string(payload.at("activity").at("call_source_id"), 128) || !bounded_string(payload.at("activity").at("result_source_id"), 128) ||
                !bounded_string(payload.at("activity").at("status"), 32) || !payload.at("activity").at("has_result_is_error").is_boolean() ||
                !payload.at("activity").at("result_is_error").is_boolean() || !bounded_string(payload.at("activity").at("value_field"), 64)) {
            throw std::runtime_error("working-state v2 activity entry schema is invalid");
        }
        const auto & activity = payload.at("activity");
        result.metadata.tool_name = activity.at("tool_name").get<std::string>();
        result.metadata.call_id = activity.at("call_id").get<std::string>();
        result.metadata.call_source_id = activity.at("call_source_id").get<std::string>();
        result.metadata.result_source_id = activity.at("result_source_id").get<std::string>();
        result.metadata.status = activity.at("status").get<std::string>();
        result.metadata.has_result_is_error = activity.at("has_result_is_error").get<bool>();
        result.metadata.result_is_error = activity.at("result_is_error").get<bool>();
        result.metadata.value_field = activity.at("value_field").get<std::string>();
        if (activity.contains("replay_receipt_source_id") || activity.contains("replay_receipt_sha256")) {
            if (!activity.contains("replay_receipt_source_id") || !activity.contains("replay_receipt_sha256") ||
                    !bounded_string(activity.at("replay_receipt_source_id"), 128) ||
                    !bounded_string(activity.at("replay_receipt_sha256"), 64))
                throw std::runtime_error("working-state v2 replay receipt reference is malformed");
            result.metadata.replay_receipt_source_id = activity.at("replay_receipt_source_id").get<std::string>();
            result.metadata.replay_receipt_sha256 = activity.at("replay_receipt_sha256").get<std::string>();
            if (!valid_source_id(result.metadata.replay_receipt_source_id) ||
                    !valid_hex64(result.metadata.replay_receipt_sha256))
                throw std::runtime_error("working-state v2 replay receipt identity is invalid");
        }
        result.source_id = source_id;
        if (result.metadata.status != "attempted" && result.metadata.status != "result_received" &&
                result.metadata.status != "result_received_error")
            throw std::runtime_error("working-state v2 activity status is invalid");
        if ((!result.metadata.call_source_id.empty() && !valid_source_id(result.metadata.call_source_id)) ||
                (!result.metadata.result_source_id.empty() && !valid_source_id(result.metadata.result_source_id)) ||
                (result.metadata.status == "attempted" && !result.metadata.result_source_id.empty()) ||
                (result.metadata.status == "result_received_error" &&
                        (!result.metadata.has_result_is_error || !result.metadata.result_is_error)))
            throw std::runtime_error("working-state v2 activity provenance or status is inconsistent");
        if (!parse_entry(payload, result.value, error)) return false;
        result.value.source_id = source_id;
        result.metadata.value_sha256 = result.value.value_sha256;
        if (activity.contains("value_sha256") || activity.contains("record_sha256")) {
            if (!activity.contains("value_sha256") || !activity.contains("record_sha256") ||
                    !bounded_string(activity.at("value_sha256"), 64) ||
                    !bounded_string(activity.at("record_sha256"), 64) ||
                    activity.at("value_sha256").get<std::string>() != result.value.value_sha256 ||
                    !valid_hex64(activity.at("record_sha256").get<std::string>()) ||
                    activity.at("record_sha256").get<std::string>() !=
                            activity_record_sha256(result.metadata, result.value.value_sha256))
                throw std::runtime_error("working-state v2 canonical activity identity failed validation");
        }
        result.metadata.record_sha256 = activity_record_sha256(result.metadata, result.value.value_sha256);
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

json serialize_frontier(const server_working_state_v2::frontier & f) {
    return json{{"sha256", f.sha256}, {"count", f.count}};
}

json serialize_entry(const entry_ref & e) {
    json result{{"schema", 2}, {"field", field_name(e.name)},
            {"role", e.role}, {"ordinal", e.ordinal}, {"value_bytes", e.value_bytes},
            {"value_sha256", e.value_sha256}, {"provenance_source_id", e.provenance_source_id},
            {"has_source_slice", e.has_source_slice}, {"source_byte_offset", e.source_byte_offset},
            {"chunk_source_ids", e.chunk_source_ids}};
    if (e.chunk_index_format != 0) {
        result["chunk_index_format"] = e.chunk_index_format;
        result["chunk_sha256"] = e.chunk_sha256;
        result["chunk_byte_lengths"] = e.chunk_byte_lengths;
        result["chunk_byte_offsets"] = e.chunk_byte_offsets;
    }
    return result;
}

bool parse_entry(const json & value, entry_ref & result, std::string & error) {
    try {
        uint64_t ordinal = 0, value_bytes = 0, source_byte_offset = 0;
        if (!value.is_object() || value.at("schema") != 2 || !bounded_string(value.at("field"), 32) ||
                !bounded_string(value.at("role"), 128) ||
                !bounded_string(value.at("value_sha256"), 64) || !bounded_string(value.at("provenance_source_id"), 128) ||
                !value.at("has_source_slice").is_boolean() ||
                !value.at("chunk_source_ids").is_array() || value.at("chunk_source_ids").empty() ||
                value.at("chunk_source_ids").size() >
                        MAX_CHUNKS_PER_VALUE) {
            throw std::runtime_error("working-state v2 entry schema is invalid");
        }
        if (!nonnegative_integer(value.at("ordinal"), ordinal) ||
                !nonnegative_integer(value.at("value_bytes"), value_bytes) ||
                !nonnegative_integer(value.at("source_byte_offset"), source_byte_offset)) {
            throw std::runtime_error("working-state v2 entry integer fields must be nonnegative integers");
        }
        const std::string name = value.at("field").get<std::string>();
        bool found = false;
        for (int i = 0; i < 6; ++i) {
            const auto candidate = static_cast<field>(i);
            if (field_name(candidate) == name) { result.name = candidate; found = true; break; }
        }
        if (!found) throw std::runtime_error("working-state v2 field name is invalid");
        result.role = value.at("role").get<std::string>();
        result.ordinal = ordinal;
        result.value_bytes = value_bytes;
        result.value_sha256 = value.at("value_sha256").get<std::string>();
        result.provenance_source_id = value.at("provenance_source_id").get<std::string>();
        result.has_source_slice = value.at("has_source_slice").get<bool>();
        result.source_byte_offset = source_byte_offset;
        for (const auto & id : value.at("chunk_source_ids")) {
            if (!bounded_string(id, 128) || !valid_source_id(id.get<std::string>()))
                throw std::runtime_error("working-state v2 chunk reference is invalid");
            result.chunk_source_ids.push_back(id.get<std::string>());
        }
        const bool has_index_format = value.contains("chunk_index_format");
        const bool has_chunk_hashes = value.contains("chunk_sha256");
        const bool has_chunk_lengths = value.contains("chunk_byte_lengths");
        const bool has_chunk_offsets = value.contains("chunk_byte_offsets");
        if (has_index_format != has_chunk_hashes || has_index_format != has_chunk_lengths ||
                has_index_format != has_chunk_offsets)
            throw std::runtime_error("working-state v2 chunk index metadata is incomplete");
        if (has_index_format) {
            uint64_t format = 0;
            if (!nonnegative_integer(value.at("chunk_index_format"), format) || format != 1 ||
                    !value.at("chunk_sha256").is_array() || !value.at("chunk_byte_lengths").is_array() ||
                    !value.at("chunk_byte_offsets").is_array() ||
                    value.at("chunk_sha256").size() != result.chunk_source_ids.size() ||
                    value.at("chunk_byte_lengths").size() != result.chunk_source_ids.size() ||
                    value.at("chunk_byte_offsets").size() != result.chunk_source_ids.size())
                throw std::runtime_error("working-state v2 chunk index metadata is invalid");
            result.chunk_index_format = static_cast<uint32_t>(format);
            uint64_t indexed_bytes = 0;
            for (size_t i = 0; i < result.chunk_source_ids.size(); ++i) {
                const auto & chunk_hash = value.at("chunk_sha256").at(i);
                uint64_t chunk_length = 0, chunk_offset = 0;
                if (!bounded_string(chunk_hash, 64) || !valid_hex64(chunk_hash.get<std::string>()) ||
                        !nonnegative_integer(value.at("chunk_byte_lengths").at(i), chunk_length) ||
                        !nonnegative_integer(value.at("chunk_byte_offsets").at(i), chunk_offset) ||
                        chunk_offset != indexed_bytes ||
                        chunk_length > server_working_state_v2::CHUNK_BYTES ||
                        indexed_bytes > std::numeric_limits<uint64_t>::max() - chunk_length)
                    throw std::runtime_error("working-state v2 chunk index values are invalid");
                result.chunk_sha256.push_back(chunk_hash.get<std::string>());
                result.chunk_byte_lengths.push_back(chunk_length);
                result.chunk_byte_offsets.push_back(chunk_offset);
                indexed_bytes += chunk_length;
            }
            if (indexed_bytes != value_bytes)
                throw std::runtime_error("working-state v2 chunk index byte count is inconsistent");
        }
        if (result.role.size() > 128 || !valid_source_id(result.provenance_source_id) ||
                result.value_bytes > server_working_state_v2::MAX_CLAIM_BYTES ||
                result.chunk_source_ids.empty() || result.chunk_source_ids.size() >
                        MAX_CHUNKS_PER_VALUE || !valid_hex64(result.value_sha256)) {
            throw std::runtime_error("working-state v2 entry bounds are invalid");
        }
        for (const auto & chunk_id : result.chunk_source_ids) {
            if (!valid_source_id(chunk_id)) throw std::runtime_error("working-state v2 chunk reference bounds are invalid");
        }
        const uint64_t minimum_chunks = std::max<uint64_t>(1,
                (result.value_bytes + server_working_state_v2::CHUNK_BYTES - 1) / server_working_state_v2::CHUNK_BYTES);
        const uint64_t maximum_chunks = result.value_bytes == 0 ? 1 :
                (result.value_bytes + server_working_state_v2::CHUNK_BYTES - 4) /
                        (server_working_state_v2::CHUNK_BYTES - 3);
        if (result.chunk_source_ids.size() < minimum_chunks || result.chunk_source_ids.size() > maximum_chunks ||
                (result.has_source_slice && result.source_byte_offset > std::numeric_limits<uint64_t>::max() - result.value_bytes)) {
            throw std::runtime_error("working-state v2 chunk count or source slice bounds are invalid");
        }
        if (result.chunk_index_format == 1 && result.value_bytes != 0) {
            for (size_t i = 0; i < result.chunk_byte_lengths.size(); ++i) {
                if (result.chunk_byte_lengths[i] == 0 ||
                        (i + 1 < result.chunk_byte_lengths.size() &&
                                result.chunk_byte_lengths[i] < server_working_state_v2::CHUNK_BYTES - 3))
                    throw std::runtime_error("working-state v2 indexed chunk geometry is invalid");
            }
        }
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

json serialize_head(const head & value) {
    json result{{"schema", 2},
            {"revision_sha256", value.revision_sha256},
            {"previous_source_id", value.previous_source_id},
            {"previous_revision_sha256", value.previous_revision_sha256},
            {"frontier", serialize_frontier(value.transcript_frontier)},
            {"delta_page_source_ids", value.delta_page_source_ids},
            {"latest_entry_source_ids", value.latest_entry_source_ids},
            {"field_entry_counts", value.field_entry_counts},
            {"field_omission_counts", value.field_omission_counts}};
    if (value.has_activity_metadata) {
        result["activity_entry_count"] = value.activity_entry_count;
        result["activity_delta_count"] = value.activity_delta_count;
        result["activity_page_source_ids"] = value.activity_page_source_ids;
    }
    return result;
}

bool parse_head_unchecked(const json & value, head & result, std::string & error) {
    try {
        if (!value.is_object() || value.at("schema") != 2 ||
                !bounded_string(value.at("revision_sha256"), 64) ||
                !bounded_string(value.at("previous_source_id"), 128) ||
                !bounded_string(value.at("previous_revision_sha256"), 64) || !value.at("frontier").is_object() ||
                !value.at("delta_page_source_ids").is_array() || !value.at("latest_entry_source_ids").is_array() ||
                !value.at("field_entry_counts").is_array() || !value.at("field_omission_counts").is_array()) {
            throw std::runtime_error("working-state v2 head schema is invalid");
        }
        if (value.at("delta_page_source_ids").size() >
                    server_working_state_v2::MAX_CLAIMS_PER_REVISION / server_working_state_v2::MAX_ENTRIES_PER_PAGE ||
                value.at("latest_entry_source_ids").size() != 6 || value.at("field_entry_counts").size() != 6 ||
                value.at("field_omission_counts").size() != 6) {
            throw std::runtime_error("working-state v2 head arrays exceed their fixed bounds");
        }
        result.revision_sha256 = value.at("revision_sha256").get<std::string>();
        result.previous_source_id = value.at("previous_source_id").get<std::string>();
        result.previous_revision_sha256 = value.at("previous_revision_sha256").get<std::string>();
        const auto & f = value.at("frontier");
        uint64_t frontier_count = 0;
        if (!f.contains("sha256") || !bounded_string(f.at("sha256"), 64) ||
                !valid_hex64(f.at("sha256").get<std::string>()) ||
                !f.contains("count") || !nonnegative_integer(f.at("count"), frontier_count))
            throw std::runtime_error("working-state v2 frontier is invalid");
        result.transcript_frontier.sha256 = f.at("sha256").get<std::string>();
        result.transcript_frontier.count = frontier_count;
        result.has_activity_metadata = value.contains("activity_entry_count") ||
                value.contains("activity_delta_count") || value.contains("activity_page_source_ids");
        if (result.has_activity_metadata) {
            if (!value.contains("activity_entry_count") || !nonnegative_integer(value.at("activity_entry_count"), result.activity_entry_count) ||
                    !value.contains("activity_delta_count") || !nonnegative_integer(value.at("activity_delta_count"), result.activity_delta_count) ||
                    !value.contains("activity_page_source_ids") || !value.at("activity_page_source_ids").is_array() ||
                    value.at("activity_page_source_ids").size() > MAX_ACTIVITY_PAGES) {
                throw std::runtime_error("working-state v2 activity page metadata is invalid");
            }
            for (const auto & page_id : value.at("activity_page_source_ids")) {
                if (!bounded_string(page_id, 128) || !valid_source_id(page_id.get<std::string>()))
                    throw std::runtime_error("working-state v2 activity page reference is invalid");
                result.activity_page_source_ids.push_back(page_id.get<std::string>());
            }
            if (result.activity_delta_count > server_working_state_v2::MAX_ACTIVITY_PER_REVISION ||
                    result.activity_page_source_ids.size() !=
                            (result.activity_delta_count + server_working_state_v2::MAX_ENTRIES_PER_PAGE - 1) /
                                    server_working_state_v2::MAX_ENTRIES_PER_PAGE) {
                throw std::runtime_error("working-state v2 activity count and pages disagree");
            }
        }
        for (const auto & id : value.at("delta_page_source_ids")) {
            if (!bounded_string(id, 128) || !valid_source_id(id.get<std::string>())) throw std::runtime_error("working-state v2 page reference is invalid");
            result.delta_page_source_ids.push_back(id.get<std::string>());
        }
        for (const auto & id : value.at("latest_entry_source_ids")) {
            if (!bounded_string(id, 128) || (!id.get<std::string>().empty() && !valid_source_id(id.get<std::string>())))
                throw std::runtime_error("working-state v2 latest entry reference is invalid");
            result.latest_entry_source_ids.push_back(id.get<std::string>());
        }
        for (const auto & count : value.at("field_entry_counts")) {
            uint64_t parsed = 0;
            if (!nonnegative_integer(count, parsed)) throw std::runtime_error("working-state v2 field count must be a nonnegative integer");
            result.field_entry_counts.push_back(parsed);
        }
        for (const auto & count : value.at("field_omission_counts")) {
            uint64_t parsed = 0;
            if (!nonnegative_integer(count, parsed)) throw std::runtime_error("working-state v2 omission count must be a nonnegative integer");
            result.field_omission_counts.push_back(parsed);
        }
        if (!valid_hex64(result.revision_sha256) ||
                (!result.previous_source_id.empty() && !valid_source_id(result.previous_source_id)) ||
                (result.previous_source_id.empty() != result.previous_revision_sha256.empty()) ||
                (!result.previous_revision_sha256.empty() && !valid_hex64(result.previous_revision_sha256)) ||
                result.latest_entry_source_ids.size() != 6 ||
                result.field_entry_counts.size() != 6 || result.field_omission_counts.size() != 6 ||
                result.delta_page_source_ids.size() > server_working_state_v2::MAX_CLAIMS_PER_REVISION / server_working_state_v2::MAX_ENTRIES_PER_PAGE) {
            throw std::runtime_error("working-state v2 head bounds are invalid");
        }
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool parse_head(const json & value, head & result, std::string & error) {
    // Parse into a fresh candidate so repeated reads cannot append duplicate
    // vector entries and malformed heads never partially overwrite good state.
    head candidate;
    if (!parse_head_unchecked(value, candidate, error)) return false;
    result = std::move(candidate);
    return true;
}

bool append_checked(archive & a, const identity & id, const std::string & branch,
        const char * kind, const std::string & dedupe, const json & payload,
        std::string & source_id, std::string & error) {
    if (!a.append_auxiliary_event(id, branch, "memory", kind, "derived", dedupe, payload, source_id, error)) return false;
    json observed;
    std::string read_error;
    if (!a.get_json_bounded(id, branch, source_id, MAX_METADATA_BYTES, observed, read_error) || observed != payload) {
        error = read_error.empty() ? "working-state v2 idempotent event payload mismatch" : read_error;
        return false;
    }
    return true;
}

bool load_entry(archive & a, const identity & id, const std::string & branch,
        const std::string & source_id, entry_ref & result, std::string & error) {
    if (!valid_source_id(source_id)) { error = "working-state v2 entry source ID is invalid"; return false; }
    json payload;
    if (!a.get_json_bounded(id, branch, source_id, MAX_METADATA_BYTES, payload, error)) return false;
    if (!parse_entry(payload, result, error)) return false;
    result.source_id = source_id;
    return true;
}

} // namespace

const char * server_working_state_v2::field_name(field value) {
    switch (value) {
        case field::goal: return "goal";
        case field::decision: return "decision";
        case field::constraint: return "constraint";
        case field::open_item: return "open_item";
        case field::key_value: return "key_value";
        case field::current_step: return "current_step";
    }
    return "invalid";
}

bool server_working_state_v2::derive_claims_for_source(
        archive & a, const identity & id, const std::string & branch_id,
        const std::string & source_id, std::vector<exact_claim> & claims,
        std::string & error) {
    try {
        if (!id || branch_id.empty() || source_id.empty() || claims.size() > MAX_CLAIMS_PER_REVISION) {
            error = "working-state v2 derivation inputs are invalid or exceed their bounds";
            return false;
        }
        json original;
        if (!a.get_json(id, branch_id, source_id, original, error)) {
            if (error.empty()) error = "working-state v2 source is not in this branch";
            return false;
        }
        std::string role = "unknown";
        if (original.is_object() && original.contains("role") && original.at("role").is_string()) {
            if (!bounded_string(original.at("role"), 128)) {
                error = "working-state v2 source role exceeds its metadata bound";
                return false;
            }
            role = original.at("role").get<std::string>();
        }
        server_memory_archive::text_range all_text;
        if (original.is_object() && original.contains("content") && original.at("content").is_string()) {
            // The archive's display extraction appends a separator newline to
            // string leaves. A string message's exact body is its original
            // content bytes, including only separators the sender supplied.
            all_text.text = original.at("content").get<std::string>();
            all_text.total_bytes = all_text.text.size();
        } else if (!a.get_text_range(id, branch_id, source_id, 0, MAX_CLAIM_BYTES, all_text, error)) {
            return false;
        }
        if (all_text.byte_offset != 0 || all_text.text.size() != all_text.total_bytes ||
                all_text.text.size() > MAX_CLAIM_BYTES || !valid_utf8(all_text.text)) {
            error = "working-state v2 source text exceeds the record bound or failed UTF-8 validation";
            return false;
        }
        std::vector<exact_claim> additions;
        auto add = [&](field name, size_t start, size_t length) {
            if (length > MAX_CLAIM_BYTES || claims.size() + additions.size() >= MAX_CLAIMS_PER_REVISION) {
                throw std::length_error("working-state v2 source produced too many or oversized exact claims");
            }
            additions.push_back({name, all_text.text.substr(start, length), source_id, true, start});
        };
        if (role == "user" && !all_text.text.empty()) add(field::goal, 0, all_text.text.size());
        if ((role == "assistant" || role == "tool" || role == "function") && !all_text.text.empty()) {
            add(field::current_step, 0, all_text.text.size());
        }
        if (role == "assistant" && all_text.text.empty() && original.is_object() &&
                original.contains("tool_calls") && original.at("tool_calls").is_array() &&
                !original.at("tool_calls").empty()) {
            const json proposed = { {"phase", "tool_call_proposed"},
                    {"tool_calls", original.at("tool_calls")} };
            const std::string exact_record = proposed.dump();
            if (exact_record.size() > MAX_CLAIM_BYTES || !valid_utf8(exact_record) ||
                    claims.size() + additions.size() >= MAX_CLAIMS_PER_REVISION) {
                error = "working-state v2 tool-call proposal exceeds its exact record bound";
                return false;
            }
            additions.push_back({field::current_step, exact_record, source_id, false, 0});
        }

        auto lower = [](std::string text) {
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return text;
        };
        auto has_any = [](const std::string & text, const std::vector<std::string> & needles) {
            for (const auto & needle : needles) if (text.find(needle) != std::string::npos) return true;
            return false;
        };
        size_t line_start = 0;
        while (line_start < all_text.text.size()) {
            size_t line_end = all_text.text.find('\n', line_start);
            if (line_end == std::string::npos) line_end = all_text.text.size();
            size_t first = line_start;
            size_t last = line_end;
            while (first < last && std::isspace(static_cast<unsigned char>(all_text.text[first]))) ++first;
            while (last > first && std::isspace(static_cast<unsigned char>(all_text.text[last - 1]))) --last;
            if (last > first) {
                const std::string line = all_text.text.substr(first, last - first);
                const std::string normalized = lower(line);
                if (has_any(normalized, {"decided", "decision:", "we chose", "we choose", "selected:", "adopted:", "approved:"})) {
                    add(field::decision, line_start, line_end - line_start);
                }
                if (role == "user" && has_any(normalized,
                        {"must", "never", "only", "do not", "don't", "required", "requirement", "at least", "at most", "maximum", "minimum", "limit:"})) {
                    add(field::constraint, line_start, line_end - line_start);
                }
                if (line.find('?') != std::string::npos || has_any(normalized,
                        {"todo", "pending", "blocked", "remaining", "still need", "needs to be done", "open item"})) {
                    add(field::open_item, line_start, line_end - line_start);
                }
                if (line.find_first_of("=:") != std::string::npos &&
                        std::any_of(line.begin(), line.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                    add(field::key_value, line_start, line_end - line_start);
                }
            }
            line_start = line_end == all_text.text.size() ? all_text.text.size() : line_end + 1;
        }
        if (claims.size() + additions.size() > MAX_CLAIMS_PER_REVISION) {
            error = "working-state v2 derived claims exceed the per-revision bound";
            return false;
        }
        claims.insert(claims.end(), std::make_move_iterator(additions.begin()), std::make_move_iterator(additions.end()));
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool server_working_state_v2::derive_activity_for_sources(
        archive & a, const identity & id, const std::string & branch_id,
        const std::vector<std::string> & source_ids, std::vector<activity_entry> & result,
        std::string & error, size_t first_source_index) {
    try {
        if (!id || branch_id.empty() || source_ids.size() > MAX_ACTIVITY_SOURCE_IDS ||
                first_source_index > source_ids.size() ||
                result.size() > MAX_ACTIVITY_PER_REVISION) {
            error = "working-state v2 activity derivation inputs exceed their bounds";
            return false;
        }
        struct tool_call_record {
            std::string call_id;
            std::string source_id;
            std::string tool_name;
            size_t source_index = 0;
            std::string result_source_id;
            bool has_result_is_error = false;
            bool result_is_error = false;
            std::vector<std::pair<activity_kind, std::pair<std::string, std::string>>> values;
        };
        struct tool_result_record {
            std::string source_id;
            std::string call_id;
            std::string tool_name;
            std::string call_source_id;
            size_t call_source_index = std::numeric_limits<size_t>::max();
            size_t source_index = 0;
            std::string replay_receipt_source_id;
            std::string replay_receipt_sha256;
            bool has_error = false;
            bool is_error = false;
            std::string exact_content;
            std::vector<std::pair<std::string, std::string>> identifiers;
        };
        std::vector<tool_call_record> calls;
        std::unordered_map<std::string, std::vector<size_t>> pending_calls_by_id;
        std::vector<tool_result_record> tool_results;
        size_t visited_argument_nodes = 0;
        constexpr size_t MAX_ARGUMENT_NODES = 4 * 1024 * 1024;

        auto lower = [](std::string text) {
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return text;
        };
        auto has_any = [](const std::string & text, std::initializer_list<const char *> needles) {
            for (const auto * needle : needles) if (text.find(needle) != std::string::npos) return true;
            return false;
        };
        auto bounded_activity_text = [](const std::string & value) {
            if (value.size() > MAX_CLAIM_BYTES || !valid_utf8(value))
                throw std::length_error("working-state v2 activity value exceeds its exact UTF-8 record bound");
        };
        auto is_identifier_key = [](const std::string & key) {
            static const std::set<std::string> exact = {
                "id", "uuid", "guid", "url", "uri", "href", "ref", "reference",
                "sha", "sha1", "sha256", "sha512", "hash", "checksum", "digest",
                "commit", "commit_sha", "revision", "revision_id", "issue", "issue_id",
                "pull_request", "pull_request_id", "pr_number", "ticket", "ticket_id",
            };
            if (exact.count(key) || (key.size() > 3 && key.compare(key.size() - 3, 3, "_id") == 0)) return true;
            return false;
        };
        auto is_sensitive_key = [](const std::string & key) {
            return key.find("token") != std::string::npos || key.find("password") != std::string::npos ||
                    key.find("secret") != std::string::npos || key.find("credential") != std::string::npos ||
                    key.find("api_key") != std::string::npos || key.find("authorization") != std::string::npos ||
                    key.find("cookie") != std::string::npos || key.find("private_key") != std::string::npos;
        };

        for (size_t source_index = 0; source_index < source_ids.size(); ++source_index) {
            const auto & source_id = source_ids[source_index];
            if (!valid_source_id(source_id)) {
                error = "working-state v2 activity source ID is malformed";
                return false;
            }
            json original;
            if (!a.get_json(id, branch_id, source_id, original, error)) {
                if (error.empty()) error = "working-state v2 activity source is not visible in this branch";
                return false;
            }
            if (!original.is_object()) continue;
            const std::string role = original.contains("role") && original.at("role").is_string()
                    ? original.at("role").get<std::string>() : std::string();
            if (role == "assistant" && original.contains("tool_calls") && original.at("tool_calls").is_array()) {
                for (const auto & call : original.at("tool_calls")) {
                    if (!call.is_object()) continue;
                    const std::string call_id = call.contains("id") && call.at("id").is_string()
                            ? call.at("id").get<std::string>() : std::string();
                    const json function = call.contains("function") && call.at("function").is_object()
                            ? call.at("function") : json::object();
                    const std::string tool_name = function.contains("name") && function.at("name").is_string()
                            ? function.at("name").get<std::string>() : std::string();
                    if (call_id.size() > 256 || tool_name.size() > 256) {
                        error = "working-state v2 activity call ID or tool name exceeds its metadata bound";
                        return false;
                    }
                    const json argument_value = function.contains("arguments") ? function.at("arguments") : json();
                    const std::string raw_arguments = argument_value.is_string()
                            ? argument_value.get<std::string>() : argument_value.dump();
                    bounded_activity_text(raw_arguments);
                    json parsed_arguments = argument_value;
                    if (argument_value.is_string()) {
                        try { parsed_arguments = json::parse(raw_arguments); }
                        catch (...) { parsed_arguments = json(); }
                    }

                    tool_call_record record;
                    record.call_id = call_id;
                    record.source_id = source_id;
                    record.tool_name = tool_name;
                    record.source_index = source_index;
                    // Keep one exact, source-backed row for every call. The
                    // typed rows below are useful indexes, but they must not
                    // make unknown MCP tools or wait-style calls disappear
                    // just because their name or argument keys are novel.
                    record.values.push_back({activity_kind::tool_call, {"arguments", raw_arguments}});
                    const std::string normalized_name = lower(tool_name);
                    const bool command_name_hint = has_any(normalized_name,
                            {"command", "powershell", "shell", "terminal", "execute"});
                    const bool search_name_hint = has_any(normalized_name, {"search", "grep", "find", "query"});
                    const bool file_write_name_hint = has_any(normalized_name,
                            {"write", "edit", "create", "delete", "remove", "move", "copy", "patch", "save"});
                    const bool file_read_name_hint = normalized_name == "read_file" ||
                            normalized_name == "read_text_file" || normalized_name == "get_file" ||
                            normalized_name == "get_file_contents" || normalized_name == "view_file" ||
                            normalized_name == "open_file" || normalized_name == "read_document" ||
                            normalized_name == "list_files" || normalized_name == "list_directory";
                    const bool file_name_hint = file_write_name_hint || file_read_name_hint;

                    // Build typed continuity records from argument shape, not
                    // just a tool-name allowlist. MCP servers routinely use
                    // custom names; their exact tool_call row is preserved
                    // above, and structured command/query/path fields must be
                    // discoverable even when the name is unfamiliar.
                    std::vector<std::pair<std::string, std::string>> command_fields;
                    std::vector<std::pair<std::string, std::string>> search_fields;
                    std::vector<std::pair<std::string, std::string>> file_fields;
                    std::vector<std::pair<std::string, std::string>> identifier_fields;
                    struct pending_node { const json * value; size_t depth; };
                    std::vector<pending_node> pending;
                    if (parsed_arguments.is_object() || parsed_arguments.is_array())
                        pending.push_back({&parsed_arguments, 0});
                    constexpr size_t MAX_ARGUMENT_DEPTH = 128;
                    while (!pending.empty()) {
                        const auto current = pending.back();
                        pending.pop_back();
                        if (++visited_argument_nodes > MAX_ARGUMENT_NODES)
                            throw std::length_error("working-state v2 activity argument traversal exceeded its bounded node budget");
                        if (current.depth > MAX_ARGUMENT_DEPTH)
                            throw std::length_error("working-state v2 activity argument nesting exceeds its depth bound");
                        if (current.value->is_object()) {
                            std::vector<pending_node> children;
                            for (auto it = current.value->begin(); it != current.value->end(); ++it) {
                                const std::string key = lower(it.key());
                                if (it.value().is_string() || it.value().is_number_integer()) {
                                    const bool is_text = it.value().is_string();
                                    const std::string text = is_text ? it.value().get<std::string>() : it.value().dump();
                                    if (!text.empty()) {
                                        if (is_text && (key == "command" || key == "cmd" || key == "script" ||
                                                key == "shell_command" || key == "powershell" || key == "command_line")
                                           )
                                            command_fields.emplace_back(key, text);
                                        if (is_text && (key == "query" || key == "pattern" || key == "search_term" ||
                                                key == "search_query")
                                           )
                                            search_fields.emplace_back(key, text);
                                        if (is_text && (key == "path" || key == "file_path" || key == "filepath" ||
                                                key == "filename" || key == "destination" || key == "target_path" ||
                                                key == "source_path")
                                           )
                                            file_fields.emplace_back(key, text);
                                        // The exact call payload remains the source of truth. Promote only
                                        // recognizable scalar identifiers into this typed index, and keep
                                        // credential-like fields out of it so they are not replicated into
                                        // searchable derived records.
                                        if (is_identifier_key(key) && !is_sensitive_key(key))
                                            identifier_fields.emplace_back(key, text);
                                    }
                                }
                                if (it.value().is_object() || it.value().is_array())
                                    children.push_back({&it.value(), current.depth + 1});
                            }
                            // nlohmann::json objects iterate in canonical key
                            // order; reverse push preserves that order in DFS.
                            for (auto it = children.rbegin(); it != children.rend(); ++it) pending.push_back(*it);
                        } else if (current.value->is_array()) {
                            std::vector<pending_node> children;
                            for (const auto & child : *current.value) {
                                if (child.is_object() || child.is_array()) children.push_back({&child, current.depth + 1});
                            }
                            // Arrays retain source order in the activity index.
                            for (auto it = children.rbegin(); it != children.rend(); ++it) pending.push_back(*it);
                        }
                    }

                    if (parsed_arguments.is_string() && !parsed_arguments.get<std::string>().empty())
                        command_fields.emplace_back("arguments", parsed_arguments.get<std::string>());
                    if (command_fields.empty() && command_name_hint)
                        command_fields.emplace_back("arguments", raw_arguments);
                    for (const auto & command : command_fields) {
                        bounded_activity_text(command.second);
                        record.values.push_back({activity_kind::command, command});
                    }
                    if (!command_fields.empty() && parsed_arguments.is_object())
                        record.values.push_back({activity_kind::command, {"arguments", raw_arguments}});

                    if (search_fields.empty() && search_name_hint)
                        search_fields.emplace_back("arguments", raw_arguments);
                    for (const auto & query : search_fields) {
                        bounded_activity_text(query.second);
                        record.values.push_back({activity_kind::search, query});
                    }
                    if (!search_fields.empty() && parsed_arguments.is_object())
                        record.values.push_back({activity_kind::search, {"arguments", raw_arguments}});

                    for (const auto & path : file_fields) {
                        bounded_activity_text(path.second);
                        record.values.push_back({activity_kind::file_operation, path});
                    }
                    if (!file_fields.empty() && parsed_arguments.is_object())
                        record.values.push_back({activity_kind::file_operation, {"arguments", raw_arguments}});
                    else if (file_name_hint)
                        record.values.push_back({activity_kind::file_operation, {"arguments", raw_arguments}});

                    for (const auto & identifier : identifier_fields) {
                        bounded_activity_text(identifier.second);
                        record.values.push_back({activity_kind::identifier, identifier});
                    }

                    if (record.values.empty()) continue;
                    const size_t record_index = calls.size();
                    calls.push_back(std::move(record));
                    if (!call_id.empty()) pending_calls_by_id[call_id].push_back(record_index);
                    if (calls.size() + result.size() > MAX_ACTIVITY_PER_REVISION)
                        throw std::length_error("working-state v2 activity exceeds the per-revision record bound");
                }
            } else if ((role == "tool" || role == "function") && original.contains("tool_call_id") && original.at("tool_call_id").is_string()) {
                const std::string call_id = original.at("tool_call_id").get<std::string>();
                if (call_id.size() > 256) {
                    error = "working-state v2 activity result call ID exceeds its metadata bound";
                    return false;
                }
                tool_result_record record;
                record.source_id = source_id;
                record.call_id = call_id;
                record.tool_name = original.contains("name") && original.at("name").is_string()
                        ? original.at("name").get<std::string>() : std::string();
                record.source_index = source_index;
                if (record.tool_name.size() > 256) {
                    error = "working-state v2 activity result tool name exceeds its metadata bound";
                    return false;
                }
                for (const auto * key : {"isError", "is_error"}) {
                    if (original.contains(key) && original.at(key).is_boolean()) {
                        record.has_error = true;
                        record.is_error = original.at(key).get<bool>();
                        break;
                    }
                }
                record.exact_content = original.contains("content")
                        ? (original.at("content").is_string() ? original.at("content").get<std::string>() : original.at("content").dump())
                        : std::string();
                bounded_activity_text(record.exact_content);
                // The generic runtime wrapper is intentionally a reserved,
                // exact schema. Do not unwrap lookalike JSON or partial
                // metadata; a malformed reserved wrapper fails closed.
                if (original.contains("content") &&
                        ((original.at("content").is_string() &&
                                record.exact_content.find("\"_llama_tool_result_v1\"") != std::string::npos) ||
                         (original.at("content").is_object() &&
                                original.at("content").contains("_llama_tool_result_v1")))) {
                    try {
                        const json wrapper = original.at("content").is_object()
                                ? original.at("content") : json::parse(record.exact_content);
                        if (!wrapper.is_object() || wrapper.size() != 1 ||
                                !wrapper.contains("_llama_tool_result_v1") ||
                                !wrapper.at("_llama_tool_result_v1").is_object())
                            throw std::runtime_error("tool result receipt wrapper has an invalid outer shape");
                        const json & metadata = wrapper.at("_llama_tool_result_v1");
                        if (metadata.size() != 3 || !metadata.contains("result_bytes") ||
                                !metadata.at("result_bytes").is_string() ||
                                !metadata.contains("receipt_source_id") ||
                                !metadata.at("receipt_source_id").is_string() ||
                                !metadata.contains("receipt_sha256") ||
                                !metadata.at("receipt_sha256").is_string())
                            throw std::runtime_error("tool result receipt wrapper metadata is malformed");
                        record.exact_content = metadata.at("result_bytes").get<std::string>();
                        record.replay_receipt_source_id = metadata.at("receipt_source_id").get<std::string>();
                        record.replay_receipt_sha256 = metadata.at("receipt_sha256").get<std::string>();
                        if (!valid_source_id(record.replay_receipt_source_id) ||
                                !valid_hex64(record.replay_receipt_sha256))
                            throw std::runtime_error("tool result receipt wrapper identity is malformed");
                        bounded_activity_text(record.exact_content);
                    } catch (...) {
                        error = "tool result contains the reserved replay wrapper marker but is malformed";
                        return false;
                    }
                }
                // Tool outputs are archived exactly above. Also index explicit
                // machine identifiers from JSON-shaped results so a later
                // retrieval can cite the original result source directly. Plain
                // prose is left untouched, and credential-like keys are never
                // copied into derived searchable records.
                if (!record.exact_content.empty()) {
                    const auto first = record.exact_content.find_first_not_of(" \t\r\n");
                    if (first != std::string::npos &&
                            (record.exact_content[first] == '{' || record.exact_content[first] == '[')) {
                        json parsed_result;
                        bool parsed = false;
                        try {
                            parsed_result = json::parse(record.exact_content);
                            parsed = parsed_result.is_object() || parsed_result.is_array();
                        } catch (...) {
                            // A text result that happens to start with a brace
                            // is not a machine record unless it is valid JSON.
                        }
                        if (parsed) {
                            struct pending_result_node { const json * value; size_t depth; };
                            std::vector<pending_result_node> pending;
                            pending.push_back({&parsed_result, 0});
                            constexpr size_t MAX_RESULT_DEPTH = 128;
                            while (!pending.empty()) {
                                const auto current = pending.back();
                                pending.pop_back();
                                if (++visited_argument_nodes > MAX_ARGUMENT_NODES)
                                    throw std::length_error("working-state v2 activity result traversal exceeded its bounded node budget");
                                if (current.depth > MAX_RESULT_DEPTH)
                                    throw std::length_error("working-state v2 activity result nesting exceeds its depth bound");
                                if (current.value->is_object()) {
                                    std::vector<pending_result_node> children;
                                    for (auto it = current.value->begin(); it != current.value->end(); ++it) {
                                        const std::string key = lower(it.key());
                                        if ((it.value().is_string() || it.value().is_number_integer()) &&
                                                is_identifier_key(key) && !is_sensitive_key(key)) {
                                            const std::string text = it.value().is_string()
                                                    ? it.value().get<std::string>() : it.value().dump();
                                            if (!text.empty()) {
                                                bounded_activity_text(text);
                                                record.identifiers.emplace_back(key, text);
                                                if (record.identifiers.size() > MAX_ACTIVITY_PER_REVISION)
                                                    throw std::length_error("working-state v2 activity result has too many identifier fields");
                                            }
                                        }
                                        if (it.value().is_object() || it.value().is_array())
                                            children.push_back({&it.value(), current.depth + 1});
                                    }
                                    for (auto it = children.rbegin(); it != children.rend(); ++it) pending.push_back(*it);
                                } else if (current.value->is_array()) {
                                    std::vector<pending_result_node> children;
                                    for (const auto & child : *current.value) {
                                        if (child.is_object() || child.is_array()) children.push_back({&child, current.depth + 1});
                                    }
                                    for (auto it = children.rbegin(); it != children.rend(); ++it) pending.push_back(*it);
                                }
                            }
                        }
                    }
                }
                auto pending = pending_calls_by_id.find(call_id);
                if (!call_id.empty() && pending != pending_calls_by_id.end() && !pending->second.empty()) {
                    const size_t call_index = pending->second.back();
                    pending->second.pop_back();
                    calls[call_index].result_source_id = source_id;
                    calls[call_index].has_result_is_error = record.has_error;
                    calls[call_index].result_is_error = record.is_error;
                    record.call_source_id = calls[call_index].source_id;
                    record.call_source_index = calls[call_index].source_index;
                }
                tool_results.push_back(std::move(record));
            }
        }

        {
            bool need_replay_backfill = false;
            for (const auto & r : tool_results) {
                if (r.source_index < first_source_index || !r.replay_receipt_source_id.empty()) continue;
                std::string tname = r.tool_name;
                if (tname.empty() && !r.call_source_id.empty()) {
                    for (const auto & c : calls) {
                        if (c.source_id == r.call_source_id) { tname = c.tool_name; break; }
                    }
                }
                if (tname == "read_file" || tname == "grep_search" || tname == "file_glob_search" || tname == "get_info") {
                    need_replay_backfill = true;
                    break;
                }
            }
            if (need_replay_backfill) {
                std::vector<server_memory_archive::auxiliary_event_record> replay_records;
                std::string replay_err;
                if (a.get_recent_auxiliary_events_bounded(id, branch_id, "read_only_tool_replay_v2",
                        64, 1024 * 1024, 4 * 1024 * 1024, replay_records, replay_err) &&
                        replay_err.empty() && !replay_records.empty()) {
                    auto verify_replay_digest = [](const std::string & req_h, const std::string & file_h,
                            const std::string & res_h, bool replayable, const std::string & expected_h) {
                        std::string material = "read_only_tool_receipt_v1";
                        auto append_part = [&](const std::string & part) {
                            material += std::to_string(part.size());
                            material.push_back(':');
                            material.append(part);
                        };
                        append_part(req_h);
                        append_part(file_h);
                        append_part(res_h);
                        append_part(replayable ? "1" : "0");
                        return hash_sha256_hex(material.data(), material.size()) == expected_h;
                    };
                    for (auto & r : tool_results) {
                        if (r.source_index < first_source_index || !r.replay_receipt_source_id.empty()) continue;
                        std::string tname = r.tool_name;
                        std::vector<std::string> call_args_texts;
                        if (!r.call_source_id.empty()) {
                            for (const auto & c : calls) {
                                if (c.source_id == r.call_source_id) {
                                    if (tname.empty()) tname = c.tool_name;
                                    for (const auto & kv : c.values) call_args_texts.push_back(kv.second.second);
                                    break;
                                }
                            }
                        }
                        if (tname != "read_file" && tname != "grep_search" &&
                                tname != "file_glob_search" && tname != "get_info") continue;
                        if (r.tool_name.empty()) r.tool_name = tname;
                        const std::string content_sha = hash_sha256_hex(r.exact_content.data(), r.exact_content.size());
                        const server_memory_archive::auxiliary_event_record * matched = nullptr;
                        bool ambiguous = false;
                        for (const auto & rec : replay_records) {
                            if (!rec.payload.is_object() ||
                                    rec.payload.value("tool_name", std::string()) != tname ||
                                    !rec.payload.contains("receipt") || !rec.payload.at("receipt").is_object()) continue;
                            const json & rc = rec.payload.at("receipt");
                            if (!rc.value("replayable", false) ||
                                    !rc.contains("request_sha256") || !rc.at("request_sha256").is_string() ||
                                    !rc.contains("file_sha256") || !rc.at("file_sha256").is_string() ||
                                    !rc.contains("result_sha256") || !rc.at("result_sha256").is_string() ||
                                    !rc.contains("receipt_sha256") || !rc.at("receipt_sha256").is_string()) continue;
                            const std::string req_h  = rc.at("request_sha256").get<std::string>();
                            const std::string file_h = rc.at("file_sha256").get<std::string>();
                            const std::string res_h  = rc.at("result_sha256").get<std::string>();
                            const std::string rec_h  = rc.at("receipt_sha256").get<std::string>();
                            if (!valid_hex64(req_h) || !valid_hex64(file_h) || !valid_hex64(res_h) || !valid_hex64(rec_h)) continue;
                            if (!verify_replay_digest(req_h, file_h, res_h, true, rec_h)) continue;

                            bool result_matches = (res_h == content_sha);
                            if (!result_matches && rec.payload.contains("result_bytes") &&
                                    rec.payload.at("result_bytes").is_string()) {
                                const std::string rb = rec.payload.at("result_bytes").get<std::string>();
                                if (hash_sha256_hex(rb.data(), rb.size()) == res_h) {
                                    try {
                                        const json parsed_rb = json::parse(rb);
                                        if (parsed_rb.is_object() && parsed_rb.contains("plain_text_response") &&
                                                parsed_rb.at("plain_text_response").is_string() &&
                                                parsed_rb.at("plain_text_response").get<std::string>() == r.exact_content) {
                                            result_matches = true;
                                        }
                                    } catch (...) {}
                                }
                            }
                            if (!result_matches) continue;
                            if (!call_args_texts.empty() && rec.payload.contains("canonical_path") &&
                                    rec.payload.at("canonical_path").is_string()) {
                                const std::string cp = rec.payload.at("canonical_path").get<std::string>();
                                bool any_arg_match = false;
                                for (const auto & arg_val : call_args_texts) {
                                    if (!arg_val.empty() && (cp.find(arg_val) != std::string::npos ||
                                            arg_val.find(cp) != std::string::npos)) {
                                        any_arg_match = true;
                                        break;
                                    }
                                }
                                if (!any_arg_match && rec.payload.contains("arguments_bytes") &&
                                        rec.payload.at("arguments_bytes").is_string()) {
                                    const std::string ab = rec.payload.at("arguments_bytes").get<std::string>();
                                    for (const auto & arg_val : call_args_texts) {
                                        if (arg_val == ab) { any_arg_match = true; break; }
                                    }
                                }
                                if (!any_arg_match) continue;
                            }
                            if (matched && matched->source_id != rec.source_id) {
                                ambiguous = true;
                                break;
                            }
                            matched = &rec;
                        }
                        if (matched && !ambiguous && valid_source_id(matched->source_id)) {
                            r.replay_receipt_source_id = matched->source_id;
                            r.replay_receipt_sha256 = matched->payload.at("receipt").at("receipt_sha256").get<std::string>();
                        }
                    }
                }
            }
        }

        std::vector<activity_entry> additions;
        for (const auto & call : calls) {
            if (call.source_index < first_source_index) continue;
            for (const auto & value : call.values) {
                activity_entry entry;
                entry.kind = value.first;
                entry.tool_name = call.tool_name;
                entry.call_id = call.call_id;
                entry.call_source_id = call.source_id;
                entry.value_field = value.second.first;
                entry.value_utf8 = value.second.second;
                entry.status = "attempted";
                if (!call.result_source_id.empty()) {
                    entry.result_source_id = call.result_source_id;
                    entry.status = call.has_result_is_error && call.result_is_error
                            ? "result_received_error" : "result_received";
                    entry.has_result_is_error = call.has_result_is_error;
                    entry.result_is_error = call.result_is_error;
                }
                additions.push_back(std::move(entry));
            }
        }
        for (const auto & result_record : tool_results) {
            if (result_record.source_index < first_source_index) continue;
            const bool emit_exact_result = result_record.call_source_index < first_source_index ||
                    result_record.call_source_id.empty() || !result_record.replay_receipt_source_id.empty();
            if (emit_exact_result) {
                activity_entry entry;
                entry.kind = activity_kind::tool_result;
                entry.call_source_id = result_record.call_source_id;
                entry.call_id = result_record.call_id;
                entry.tool_name = result_record.tool_name;
                entry.result_source_id = result_record.source_id;
                entry.status = result_record.has_error && result_record.is_error
                        ? "result_received_error" : "result_received";
                entry.has_result_is_error = result_record.has_error;
                entry.result_is_error = result_record.is_error;
                entry.value_field = "content";
                entry.value_utf8 = result_record.exact_content;
                entry.replay_receipt_source_id = result_record.replay_receipt_source_id;
                entry.replay_receipt_sha256 = result_record.replay_receipt_sha256;
                additions.push_back(std::move(entry));
            }
            for (const auto & identifier : result_record.identifiers) {
                activity_entry identifier_entry;
                identifier_entry.kind = activity_kind::identifier;
                identifier_entry.call_source_id = result_record.call_source_id;
                identifier_entry.call_id = result_record.call_id;
                identifier_entry.tool_name = result_record.tool_name;
                identifier_entry.result_source_id = result_record.source_id;
                identifier_entry.status = result_record.has_error && result_record.is_error
                        ? "result_received_error" : "result_received";
                identifier_entry.has_result_is_error = result_record.has_error;
                identifier_entry.result_is_error = result_record.is_error;
                identifier_entry.value_field = identifier.first;
                identifier_entry.value_utf8 = identifier.second;
                additions.push_back(std::move(identifier_entry));
            }
        }
        if (result.size() > MAX_ACTIVITY_PER_REVISION - additions.size()) {
            error = "working-state v2 activity exceeds the per-revision record bound";
            return false;
        }
        result.insert(result.end(), std::make_move_iterator(additions.begin()), std::make_move_iterator(additions.end()));
        return canonicalize_activity_manifest(result, error);
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool server_working_state_v2::canonicalize_activity_manifest(
        std::vector<activity_entry> & entries, std::string & error) {
    error.clear();
    try {
        if (entries.size() > MAX_ACTIVITY_PER_REVISION) {
            error = "working-state v2 activity exceeds the per-revision record bound";
            return false;
        }
        std::vector<activity_entry> canonical;
        canonical.reserve(entries.size());
        std::set<std::string> seen;
        for (auto & entry : entries) {
            if (entry.kind < activity_kind::command || entry.kind > activity_kind::tool_result ||
                    entry.tool_name.size() > 256 || entry.call_id.size() > 256 ||
                    entry.value_field.empty() || entry.value_field.size() > 64 ||
                    entry.value_utf8.size() > MAX_CLAIM_BYTES || !valid_utf8(entry.value_utf8) ||
                    entry.status.empty() || entry.status.size() > 32 ||
                    (entry.status != "attempted" && entry.status != "result_received" &&
                            entry.status != "result_received_error") ||
                    (entry.status == "attempted" && !entry.result_source_id.empty()) ||
                    (entry.status == "result_received_error" &&
                            (!entry.has_result_is_error || !entry.result_is_error)) ||
                    (!entry.call_source_id.empty() && !valid_source_id(entry.call_source_id)) ||
                    (!entry.result_source_id.empty() && !valid_source_id(entry.result_source_id)) ||
                    (entry.call_source_id.empty() && entry.result_source_id.empty()) ||
                    (entry.replay_receipt_source_id.empty() != entry.replay_receipt_sha256.empty()) ||
                    (!entry.replay_receipt_source_id.empty() &&
                            (!valid_source_id(entry.replay_receipt_source_id) || !valid_hex64(entry.replay_receipt_sha256)))) {
                error = "working-state v2 activity entry is invalid or exceeds its bounds";
                return false;
            }
            entry.value_sha256 = sha256(entry.value_utf8);
            entry.record_sha256 = activity_record_sha256(entry, entry.value_sha256);
            if (seen.insert(entry.record_sha256).second) canonical.push_back(entry);
        }
        entries.swap(canonical);
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool server_working_state_v2::publish_revision(
        archive & a, const identity & id, const std::string & branch_id,
        const std::string & expected_previous_source_id, const frontier & transcript_frontier,
        const std::vector<exact_claim> & delta, head & published, std::string & error,
        bool reset_lineage, const std::vector<activity_entry> & activity_delta) {
    try {
        if (!id || branch_id.empty() || !valid_hex64(transcript_frontier.sha256) ||
                delta.size() > MAX_CLAIMS_PER_REVISION || activity_delta.size() > MAX_ACTIVITY_PER_REVISION ||
                expected_previous_source_id.size() > 128) {
            throw std::invalid_argument("working-state v2 publication inputs exceed their bounds");
        }
        std::vector<activity_entry> canonical_activity_delta = activity_delta;
        if (!canonicalize_activity_manifest(canonical_activity_delta, error)) return false;
        head previous;
        if (!expected_previous_source_id.empty()) {
            head compare_head;
            if (!load_head(a, id, branch_id, expected_previous_source_id, compare_head, error)) return false;
            if (!reset_lineage) previous = std::move(compare_head);
        }

        json delta_identity = json::array();
        std::vector<std::string> roles(delta.size(), "unknown");
        std::string cached_source_id, cached_source_text, cached_role;
        for (size_t begin = 0; begin < delta.size();) {
            size_t end = begin + 1;
            while (end < delta.size() && delta[end].source_id == delta[begin].source_id) ++end;
            const auto & first_claim = delta[begin];
            json source;
            if (!a.get_json(id, branch_id, first_claim.source_id, source, error)) {
                if (error.empty()) error = "working-state v2 provenance source is not in this branch";
                return false;
            }
            cached_source_id = first_claim.source_id;
            cached_role = "unknown";
            if (source.is_object() && source.contains("role") && source.at("role").is_string()) {
                if (!bounded_string(source.at("role"), 128)) throw std::length_error("working-state v2 source role exceeds its metadata bound");
                cached_role = source.at("role").get<std::string>();
            }
            const bool group_has_slices = std::any_of(delta.begin() + static_cast<std::ptrdiff_t>(begin),
                    delta.begin() + static_cast<std::ptrdiff_t>(end), [](const exact_claim & claim) {
                        return claim.has_source_slice;
                    });
            cached_source_text.clear();
            if (group_has_slices) {
                if (source.is_object() && source.contains("content") && source.at("content").is_string()) {
                    cached_source_text = source.at("content").get<std::string>();
                } else {
                    source = json();
                    server_memory_archive::text_range source_range;
                    if (!a.get_text_range(id, branch_id, cached_source_id, 0, MAX_CLAIM_BYTES,
                            source_range, error)) return false;
                    if (source_range.byte_offset != 0 || source_range.text.size() != source_range.total_bytes ||
                            source_range.text.size() > MAX_CLAIM_BYTES || !valid_utf8(source_range.text)) {
                        error = "working-state v2 provenance source text exceeds the archive record bound";
                        return false;
                    }
                    cached_source_text = std::move(source_range.text);
                }
            }
            source = json();
            if (cached_source_text.size() > MAX_CLAIM_BYTES || !valid_utf8(cached_source_text)) {
                error = "working-state v2 provenance source text exceeds the archive record bound";
                return false;
            }
            for (size_t i = begin; i < end; ++i) {
                const auto & claim = delta[i];
                const int field_value = static_cast<int>(claim.name);
                if (!valid_field(field_value) || claim.value_utf8.size() > MAX_CLAIM_BYTES ||
                        !valid_utf8(claim.value_utf8) || claim.source_id.empty() || claim.source_id.size() > 128) {
                    throw std::invalid_argument("working-state v2 exact claim is invalid or exceeds the archive record bound");
                }
                if (claim.has_source_slice) {
                    const uint64_t slice_end = claim.source_byte_offset + claim.value_utf8.size();
                    if (slice_end < claim.source_byte_offset || slice_end > cached_source_text.size() ||
                            cached_source_text.compare(static_cast<size_t>(claim.source_byte_offset),
                                    claim.value_utf8.size(), claim.value_utf8) != 0) {
                        error = "working-state v2 exact claim does not match its verified archive source slice";
                        return false;
                    }
                }
                roles[i] = cached_role;
                delta_identity.push_back({{"field", field_name(claim.name)}, {"source_id", claim.source_id},
                        {"source_byte_offset", claim.source_byte_offset}, {"has_source_slice", claim.has_source_slice},
                        {"value_bytes", claim.value_utf8.size()}, {"value_sha256", sha256(claim.value_utf8)},
                        {"role", cached_role}});
            }
            begin = end;
        }
        const std::string delta_hash = sha256(delta_identity.dump());
        std::vector<std::string> activity_source_ids;
        std::set<std::string> activity_source_set;
        json activity_identity = json::array();
        for (const auto & activity : canonical_activity_delta) {
            if (activity.kind < activity_kind::command || activity.kind > activity_kind::tool_result ||
                    activity.tool_name.size() > 256 || activity.call_id.size() > 256 ||
                    activity.value_field.empty() || activity.value_field.size() > 64 ||
                    activity.value_utf8.size() > MAX_CLAIM_BYTES || !valid_utf8(activity.value_utf8) ||
                    activity.status.empty() || activity.status.size() > 32 ||
                    (activity.status != "attempted" && activity.status != "result_received" &&
                            activity.status != "result_received_error") ||
                    (activity.status == "attempted" && !activity.result_source_id.empty()) ||
                    (activity.status == "result_received_error" &&
                            (!activity.has_result_is_error || !activity.result_is_error)) ||
                    (!activity.call_source_id.empty() && !valid_source_id(activity.call_source_id)) ||
                    (!activity.result_source_id.empty() && !valid_source_id(activity.result_source_id)) ||
                    (activity.call_source_id.empty() && activity.result_source_id.empty())) {
                throw std::invalid_argument("working-state v2 activity entry is invalid or exceeds its bounds");
            }
            for (const auto & source : {activity.call_source_id, activity.result_source_id}) {
                if (!source.empty() && activity_source_set.insert(source).second) activity_source_ids.push_back(source);
            }
            activity_identity.push_back({{"kind", activity_kind_name(activity.kind)},
                    {"tool_name", activity.tool_name}, {"call_id", activity.call_id},
                    {"call_source_id", activity.call_source_id}, {"result_source_id", activity.result_source_id},
                    {"status", activity.status}, {"has_result_is_error", activity.has_result_is_error},
                    {"result_is_error", activity.result_is_error}, {"value_field", activity.value_field},
                    {"value_bytes", activity.value_utf8.size()}, {"value_sha256", activity.value_sha256},
                    {"record_sha256", activity.record_sha256},
                    {"replay_receipt_source_id", activity.replay_receipt_source_id},
                    {"replay_receipt_sha256", activity.replay_receipt_sha256}});
        }
        if (!canonical_activity_delta.empty()) {
            std::vector<activity_entry> verified_activity;
            if (!derive_activity_for_sources(a, id, branch_id, activity_source_ids, verified_activity, error)) return false;
            std::vector<bool> matched(verified_activity.size(), false);
            for (const auto & requested : canonical_activity_delta) {
                if (!requested.replay_receipt_source_id.empty()) {
                    json receipt_event;
                    if (!a.get_json(id, branch_id, requested.replay_receipt_source_id, receipt_event, error) ||
                            !receipt_event.is_object() || !receipt_event.contains("receipt") ||
                            !receipt_event.at("receipt").is_object()) {
                        error = "working-state v2 activity replay receipt is not a verified scoped archive record";
                        return false;
                    }
                    const std::string receipt_schema = receipt_event.value("schema", std::string());
                    const bool is_replay_record = receipt_schema == "read_only_tool_replay_v1" ||
                            receipt_schema == "read_only_tool_replay_v2";
                    if ((!is_replay_record && receipt_schema != "read_only_tool_attempt_v1") ||
                            receipt_event.at("receipt").value("schema", std::string()) != "read_only_tool_receipt_v1" ||
                            receipt_event.at("receipt").value("receipt_sha256", std::string()) !=
                                    requested.replay_receipt_sha256 ||
                            receipt_event.at("receipt").value("receipt_sha256", std::string()) !=
                                    replay_receipt_sha256(receipt_event.at("receipt")) ||
                            receipt_event.at("receipt").value("replayable", false) != is_replay_record ||
                            receipt_event.at("receipt").value("replayed", true)) {
                        error = "working-state v2 activity replay receipt is not a verified scoped archive record";
                        return false;
                    }
                    if (!replay_receipt_matches_activity(a, id, branch_id, requested, receipt_event)) {
                        error = "working-state v2 replay receipt does not match the exact archived tool call, arguments, result, or scope";
                        return false;
                    }
                }
                if (requested.kind == activity_kind::tool_result) {
                    json raw_result;
                    if (requested.result_source_id.empty() ||
                            !a.get_json(id, branch_id, requested.result_source_id, raw_result, error) ||
                            !raw_result.is_object() ||
                            (raw_result.value("role", std::string()) != "tool" && raw_result.value("role", std::string()) != "function") ||
                            raw_result.value("tool_call_id", std::string()) != requested.call_id) {
                        error = "working-state v2 tool result activity does not match its verified archive source";
                        return false;
                    }
                    std::string result_text = raw_result.contains("content")
                            ? (raw_result.at("content").is_string() ? raw_result.at("content").get<std::string>() : raw_result.at("content").dump())
                            : std::string();
                    if (raw_result.contains("content") &&
                            (raw_result.at("content").is_string() || raw_result.at("content").is_object())) {
                        try {
                            const json wrapper = raw_result.at("content").is_object()
                                    ? raw_result.at("content") : json::parse(result_text);
                            if (wrapper.is_object() && wrapper.contains("_llama_tool_result_v1")) {
                                if (wrapper.size() != 1 || !wrapper.at("_llama_tool_result_v1").is_object()) {
                                    error = "working-state v2 tool-result receipt wrapper has an invalid shape";
                                    return false;
                                }
                                const json & metadata = wrapper.at("_llama_tool_result_v1");
                                if (metadata.size() != 3 || !metadata.contains("result_bytes") ||
                                        !metadata.at("result_bytes").is_string() ||
                                        metadata.value("receipt_source_id", std::string()) != requested.replay_receipt_source_id ||
                                        metadata.value("receipt_sha256", std::string()) != requested.replay_receipt_sha256) {
                                    error = "working-state v2 tool-result wrapper metadata does not match its activity receipt";
                                    return false;
                                }
                                result_text = metadata.at("result_bytes").get<std::string>();
                            }
                        } catch (...) {
                            if (!requested.replay_receipt_source_id.empty()) {
                                error = "working-state v2 tool-result receipt wrapper is malformed";
                                return false;
                            }
                        }
                    }
                    bool has_error = false, is_error = false;
                    for (const auto * key : {"isError", "is_error"}) {
                        if (raw_result.contains(key) && raw_result.at(key).is_boolean()) {
                            has_error = true;is_error = raw_result.at(key).get<bool>();break;
                        }
                    }
                    if (requested.value_field != "content" || requested.value_utf8 != result_text ||
                            requested.has_result_is_error != has_error || requested.result_is_error != is_error ||
                            requested.status != (has_error && is_error ? "result_received_error" : "result_received")) {
                        error = "working-state v2 tool result activity bytes or status mismatch";
                        return false;
                    }
                    if (!requested.call_source_id.empty()) {
                        json raw_call;
                        if (!a.get_json(id, branch_id, requested.call_source_id, raw_call, error) ||
                                !raw_call.is_object() || raw_call.value("role", std::string()) != "assistant" ||
                                !raw_call.contains("tool_calls") || !raw_call.at("tool_calls").is_array()) {
                            error = "working-state v2 tool result call provenance is invalid";
                            return false;
                        }
                        bool found_call = false;
                        for (const auto & call : raw_call.at("tool_calls")) {
                            if (!call.is_object() || call.value("id", std::string()) != requested.call_id) continue;
                            const auto function = call.contains("function") && call.at("function").is_object()
                                    ? call.at("function") : json::object();
                            if (function.value("name", std::string()) == requested.tool_name) found_call = true;
                        }
                        if (!found_call) {
                            error = "working-state v2 tool result call ID/name does not match its archived call";
                            return false;
                        }
                    }
                    continue;
                }
                bool found = false;
                for (size_t i = 0; i < verified_activity.size(); ++i) {
                    const auto & verified = verified_activity[i];
                    if (matched[i] || verified.kind != requested.kind || verified.tool_name != requested.tool_name ||
                            verified.call_id != requested.call_id || verified.call_source_id != requested.call_source_id ||
                            verified.result_source_id != requested.result_source_id || verified.status != requested.status ||
                            verified.has_result_is_error != requested.has_result_is_error ||
                            verified.result_is_error != requested.result_is_error || verified.value_field != requested.value_field ||
                            verified.value_utf8 != requested.value_utf8 ||
                            verified.replay_receipt_source_id != requested.replay_receipt_source_id ||
                            verified.replay_receipt_sha256 != requested.replay_receipt_sha256) continue;
                    matched[i] = true;
                    found = true;
                    break;
                }
                if (!found) {
                    error = "working-state v2 activity record does not match its verified archived sources";
                    return false;
                }
            }
        }
        const std::string activity_hash = sha256(activity_identity.dump());
        const std::string revision_seed = (expected_previous_source_id.empty() ? "root" : expected_previous_source_id) +
                "\nchunk-index-format=1\nreset=" + (reset_lineage ? "1" : "0") + "\n" + transcript_frontier.sha256 + "\n" +
                std::to_string(transcript_frontier.count) + "\n" + delta_hash + "\nactivity=" + activity_hash;
        const std::string revision_key = sha256(revision_seed);

        head next;
        next.transcript_frontier = transcript_frontier;
        next.previous_source_id = reset_lineage ? std::string() : expected_previous_source_id;
        next.previous_revision_sha256 = previous.revision_sha256;
        next.latest_entry_source_ids = previous.latest_entry_source_ids;
        if (next.latest_entry_source_ids.empty()) next.latest_entry_source_ids.resize(6);
        next.field_entry_counts = previous.field_entry_counts;
        if (next.field_entry_counts.empty()) next.field_entry_counts.resize(6, 0);
        next.field_omission_counts = previous.field_omission_counts;
        if (next.field_omission_counts.empty()) next.field_omission_counts.resize(6, 0);
        next.has_activity_metadata = true;
        next.activity_entry_count = previous.activity_entry_count;
        if (canonical_activity_delta.size() > std::numeric_limits<uint64_t>::max() - next.activity_entry_count)
            throw std::overflow_error("working-state v2 activity count overflow");
        next.activity_entry_count += canonical_activity_delta.size();
        next.activity_delta_count = canonical_activity_delta.size();

        // Batch writes per dependency tier: chunks -> entries -> pages -> CAS head.
        // Cuts N claims from ~2N individual SQLite transactions + O(N^2) quota walks
        // down to 3 batched commits + 1 atomic CAS head commit.
        struct pending_entry_meta {
            bool        is_activity = false;
            size_t      ordinal = 0;
            entry_ref   entry;
            size_t      chunk_begin = 0;
            size_t      chunk_count = 0;
        };
        std::vector<archive::auxiliary_event_batch_item> chunk_batch;
        std::vector<pending_entry_meta> pending_entries;
        pending_entries.reserve(delta.size() + canonical_activity_delta.size());

        auto enqueue_chunks = [&](const std::string & value_utf8, const std::string & value_hash,
                                  entry_ref & entry, size_t & chunk_begin, size_t & chunk_count) {
            chunk_begin = chunk_batch.size();
            for (size_t offset = 0, chunk_index = 0; offset < value_utf8.size(); ++chunk_index) {
                size_t end = offset;
                if (!safe_chunk_end(value_utf8, offset, CHUNK_BYTES, end))
                    throw std::runtime_error("working-state v2 could not split UTF-8 value safely");
                const std::string chunk = value_utf8.substr(offset, end - offset);
                const std::string chunk_hash = sha256(chunk);
                const json chunk_payload = {{"schema", 2}, {"value_sha256", value_hash},
                        {"chunk_index", chunk_index}, {"byte_offset", offset}, {"total_bytes", value_utf8.size()},
                        {"chunk_sha256", chunk_hash}, {"text", chunk}};
                chunk_batch.push_back({"memory", KIND_CHUNK, "derived",
                        "v2-chunk:" + value_hash + ":" + std::to_string(chunk_index), chunk_payload, {}});
                entry.chunk_sha256.push_back(chunk_hash);
                entry.chunk_byte_lengths.push_back(chunk.size());
                entry.chunk_byte_offsets.push_back(offset);
                offset = end;
            }
            if (value_utf8.empty()) {
                const std::string empty_hash = sha256(std::string());
                const json chunk_payload = {{"schema", 2}, {"value_sha256", value_hash}, {"chunk_index", 0},
                        {"byte_offset", 0}, {"total_bytes", 0}, {"chunk_sha256", empty_hash}, {"text", ""}};
                chunk_batch.push_back({"memory", KIND_CHUNK, "derived",
                        "v2-chunk:" + value_hash + ":0", chunk_payload, {}});
                entry.chunk_sha256.push_back(empty_hash);
                entry.chunk_byte_lengths.push_back(0);
                entry.chunk_byte_offsets.push_back(0);
            }
            chunk_count = chunk_batch.size() - chunk_begin;
        };

        for (size_t ordinal = 0; ordinal < delta.size(); ++ordinal) {
            const auto & claim = delta[ordinal];
            const auto index = field_index(claim.name);
            pending_entry_meta meta;
            meta.is_activity = false;
            meta.ordinal = ordinal;
            meta.entry.name = claim.name;
            meta.entry.role = roles[ordinal];
            meta.entry.ordinal = next.field_entry_counts[index];
            meta.entry.value_bytes = claim.value_utf8.size();
            meta.entry.value_sha256 = sha256(claim.value_utf8);
            meta.entry.provenance_source_id = claim.source_id;
            meta.entry.has_source_slice = claim.has_source_slice;
            meta.entry.source_byte_offset = claim.source_byte_offset;
            meta.entry.chunk_index_format = 1;
            enqueue_chunks(claim.value_utf8, meta.entry.value_sha256, meta.entry, meta.chunk_begin, meta.chunk_count);
            pending_entries.push_back(std::move(meta));
            if (next.field_entry_counts[index] == std::numeric_limits<uint64_t>::max())
                throw std::overflow_error("working-state v2 field count overflow");
            ++next.field_entry_counts[index];
        }
        for (size_t ordinal = 0; ordinal < canonical_activity_delta.size(); ++ordinal) {
            const auto & activity = canonical_activity_delta[ordinal];
            pending_entry_meta meta;
            meta.is_activity = true;
            meta.ordinal = ordinal;
            meta.entry.name = field::key_value;
            meta.entry.role = "activity";
            meta.entry.ordinal = previous.activity_entry_count + ordinal;
            meta.entry.value_bytes = activity.value_utf8.size();
            meta.entry.value_sha256 = sha256(activity.value_utf8);
            meta.entry.provenance_source_id = activity.call_source_id.empty()
                    ? activity.result_source_id : activity.call_source_id;
            meta.entry.has_source_slice = false;
            meta.entry.chunk_index_format = 1;
            enqueue_chunks(activity.value_utf8, meta.entry.value_sha256, meta.entry, meta.chunk_begin, meta.chunk_count);
            pending_entries.push_back(std::move(meta));
        }

        if (!chunk_batch.empty() && !a.append_auxiliary_events_batch(id, branch_id, chunk_batch, error)) {
            return false;
        }

        std::vector<archive::auxiliary_event_batch_item> entry_batch;
        entry_batch.reserve(pending_entries.size());
        for (auto & meta : pending_entries) {
            meta.entry.chunk_source_ids.reserve(meta.chunk_count);
            for (size_t k = 0; k < meta.chunk_count; ++k) {
                meta.entry.chunk_source_ids.push_back(chunk_batch[meta.chunk_begin + k].source_id);
            }
            if (!meta.is_activity) {
                entry_batch.push_back({"memory", KIND_ENTRY, "derived",
                        "v2-entry:" + revision_key + ":" + std::to_string(meta.ordinal),
                        serialize_entry(meta.entry), {}});
            } else {
                entry_batch.push_back({"memory", KIND_ENTRY, "derived",
                        "v2-activity-entry:" + revision_key + ":" + std::to_string(meta.ordinal),
                        serialize_activity_entry(canonical_activity_delta[meta.ordinal], meta.entry), {}});
            }
        }
        if (!entry_batch.empty() && !a.append_auxiliary_events_batch(id, branch_id, entry_batch, error)) {
            return false;
        }

        std::vector<std::string> entry_source_ids;
        entry_source_ids.reserve(delta.size());
        std::vector<std::string> activity_entry_source_ids;
        activity_entry_source_ids.reserve(canonical_activity_delta.size());
        for (size_t i = 0; i < pending_entries.size(); ++i) {
            const auto & meta = pending_entries[i];
            const std::string & sid = entry_batch[i].source_id;
            if (!meta.is_activity) {
                entry_source_ids.push_back(sid);
                next.latest_entry_source_ids[field_index(meta.entry.name)] = sid;
            } else {
                activity_entry_source_ids.push_back(sid);
            }
        }

        std::vector<archive::auxiliary_event_batch_item> page_batch;
        const size_t delta_page_count = (entry_source_ids.size() + MAX_ENTRIES_PER_PAGE - 1) / MAX_ENTRIES_PER_PAGE;
        for (size_t page_start = 0, page_index = 0; page_start < entry_source_ids.size();
                page_start += MAX_ENTRIES_PER_PAGE, ++page_index) {
            const size_t page_end = std::min(entry_source_ids.size(), page_start + MAX_ENTRIES_PER_PAGE);
            const std::vector<std::string> page_ids(entry_source_ids.begin() + static_cast<std::ptrdiff_t>(page_start),
                    entry_source_ids.begin() + static_cast<std::ptrdiff_t>(page_end));
            const json page_payload = {{"schema", 2}, {"revision_key", revision_key},
                    {"page_index", page_index}, {"entry_source_ids", page_ids}};
            page_batch.push_back({"memory", KIND_DELTA_PAGE, "derived",
                    "v2-page:" + revision_key + ":" + std::to_string(page_index), page_payload, {}});
        }
        for (size_t page_start = 0, page_index = 0; page_start < activity_entry_source_ids.size();
                page_start += MAX_ENTRIES_PER_PAGE, ++page_index) {
            const size_t page_end = std::min(activity_entry_source_ids.size(), page_start + MAX_ENTRIES_PER_PAGE);
            const std::vector<std::string> page_ids(activity_entry_source_ids.begin() + static_cast<std::ptrdiff_t>(page_start),
                    activity_entry_source_ids.begin() + static_cast<std::ptrdiff_t>(page_end));
            const json page_payload = {{"schema", 2}, {"revision_key", revision_key},
                    {"page_index", page_index}, {"activity_entry_source_ids", page_ids}};
            page_batch.push_back({"memory", KIND_ACTIVITY_PAGE, "derived",
                    "v2-activity-page:" + revision_key + ":" + std::to_string(page_index), page_payload, {}});
        }
        if (!page_batch.empty() && !a.append_auxiliary_events_batch(id, branch_id, page_batch, error)) {
            return false;
        }
        for (size_t i = 0; i < delta_page_count; ++i) {
            next.delta_page_source_ids.push_back(page_batch[i].source_id);
        }
        for (size_t i = delta_page_count; i < page_batch.size(); ++i) {
            next.activity_page_source_ids.push_back(page_batch[i].source_id);
        }

        json head_body = serialize_head(next);
        head_body.erase("source_id");
        head_body.erase("revision_sha256");
        next.revision_sha256 = sha256(head_body.dump());
        json head_payload = {{"schema", 2}, {"head", serialize_head(next)},
                {"revision_sha256", next.revision_sha256}, {"revision_key", revision_key}};
        std::string head_source;
        if (!a.append_auxiliary_event_if_latest(id, branch_id, "memory", KIND_HEAD, "derived",
                "v2-head:" + next.revision_sha256, expected_previous_source_id, head_payload,
                head_source, error)) return false;
        next.source_id = head_source;
        published = std::move(next);
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool server_working_state_v2::load_latest_head(
        archive & a, const identity & id, const std::string & branch_id,
        head & result, std::string & error) {
    json payload;
    std::string source_id;
    if (!a.get_latest_auxiliary_event_bounded(id, branch_id, KIND_HEAD, MAX_METADATA_BYTES,
            payload, source_id, error)) return false;
    if (!valid_source_id(source_id)) { error = "working-state v2 latest head source ID is invalid"; return false; }
    if (!payload.is_object() || payload.value("schema", 0) != 2 || !payload.contains("head")) {
        error = "working-state v2 latest head payload is invalid";
        return false;
    }
    if (!parse_head(payload.at("head"), result, error)) return false;
    result.source_id = source_id;
    if (!payload.contains("revision_sha256") || !bounded_string(payload.at("revision_sha256"), 64) ||
            payload.at("revision_sha256").get<std::string>() != result.revision_sha256) {
        error = "working-state v2 head revision hash mismatch";
        return false;
    }
    json body = serialize_head(result);
    body.erase("source_id");
    body.erase("revision_sha256");
    if (sha256(body.dump()) != result.revision_sha256) {
        error = "working-state v2 head contents failed revision verification";
        return false;
    }
    return true;
}

bool server_working_state_v2::load_head(
        archive & a, const identity & id, const std::string & branch_id,
        const std::string & head_source_id, head & result, std::string & error) {
    if (!valid_source_id(head_source_id)) { error = "working-state v2 head source ID is invalid"; return false; }
    json payload;
    if (!a.get_json_bounded(id, branch_id, head_source_id, MAX_METADATA_BYTES, payload, error)) return false;
    if (!payload.is_object() || payload.value("schema", 0) != 2 || !payload.contains("head")) {
        error = "working-state v2 head payload is invalid";
        return false;
    }
    if (!parse_head(payload.at("head"), result, error)) return false;
    result.source_id = head_source_id;
    if (!payload.contains("revision_sha256") || !bounded_string(payload.at("revision_sha256"), 64) ||
            payload.at("revision_sha256").get<std::string>() != result.revision_sha256) {
        error = "working-state v2 head revision hash mismatch";
        return false;
    }
    json body = serialize_head(result);
    body.erase("source_id");
    body.erase("revision_sha256");
    if (sha256(body.dump()) != result.revision_sha256) {
        error = "working-state v2 head contents failed revision verification";
        return false;
    }
    return true;
}

bool server_working_state_v2::read_revision_entries(
        archive & a, const identity & id, const std::string & branch_id,
        const head & revision, size_t page_index, std::vector<entry_ref> & entries,
        std::string & error) {
    if (page_index >= revision.delta_page_source_ids.size()) {
        entries.clear();
        return true;
    }
    json page;
    const auto & source_id = revision.delta_page_source_ids[page_index];
    if (!a.get_json_bounded(id, branch_id, source_id, MAX_METADATA_BYTES, page, error)) return false;
    uint64_t stored_page_index = 0;
    if (!page.is_object() || page.value("schema", 0) != 2 ||
            !page.contains("revision_key") || !bounded_string(page.at("revision_key"), 64) ||
            !valid_hex64(page.at("revision_key").get<std::string>()) || !page.contains("page_index") ||
            !nonnegative_integer(page.at("page_index"), stored_page_index) || stored_page_index != page_index ||
            !page.contains("entry_source_ids") ||
            !page.at("entry_source_ids").is_array() || page.at("entry_source_ids").size() > MAX_ENTRIES_PER_PAGE) {
        error = "working-state v2 delta page is invalid";
        return false;
    }
    std::vector<entry_ref> result;
    result.reserve(page.at("entry_source_ids").size());
    for (const auto & entry_id : page.at("entry_source_ids")) {
        if (!bounded_string(entry_id, 128) || !valid_source_id(entry_id.get<std::string>())) {
            error = "working-state v2 delta entry ID is invalid";
            return false;
        }
        entry_ref entry;
        if (!load_entry(a, id, branch_id, entry_id.get<std::string>(), entry, error)) return false;
        result.push_back(std::move(entry));
    }
    entries = std::move(result);
    return true;
}

bool server_working_state_v2::read_activity_page(
        archive & a, const identity & id, const std::string & branch_id,
        const head & revision, size_t page_index, std::vector<activity_ref> & entries,
        std::string & error) {
    entries.clear();
    if (page_index >= revision.activity_page_source_ids.size()) return true;
    json page;
    if (!a.get_json_bounded(id, branch_id, revision.activity_page_source_ids[page_index], MAX_METADATA_BYTES, page, error)) return false;
    uint64_t stored_index = 0;
    if (!page.is_object() || page.value("schema", 0) != 2 || !page.contains("revision_key") ||
            !bounded_string(page.at("revision_key"), 64) || !valid_hex64(page.at("revision_key").get<std::string>()) ||
            !page.contains("page_index") || !nonnegative_integer(page.at("page_index"), stored_index) ||
            stored_index != page_index || !page.contains("activity_entry_source_ids") ||
            !page.at("activity_entry_source_ids").is_array() ||
            page.at("activity_entry_source_ids").size() > MAX_ENTRIES_PER_PAGE ||
            page.at("activity_entry_source_ids").empty()) {
        error = "working-state v2 activity page is invalid";
        return false;
    }
    std::vector<activity_ref> result;
    result.reserve(page.at("activity_entry_source_ids").size());
    for (const auto & activity_id : page.at("activity_entry_source_ids")) {
        if (!bounded_string(activity_id, 128) || !valid_source_id(activity_id.get<std::string>())) {
            error = "working-state v2 activity entry ID is invalid";
            return false;
        }
        json payload;
        if (!a.get_json_bounded(id, branch_id, activity_id.get<std::string>(), MAX_METADATA_BYTES, payload, error)) return false;
        activity_ref entry;
        if (!parse_activity_entry(payload, activity_id.get<std::string>(), entry, error)) return false;
        result.push_back(std::move(entry));
    }
    entries = std::move(result);
    return true;
}

bool server_working_state_v2::read_value_page(
        archive & a, const identity & id, const std::string & branch_id,
        const entry_ref & entry, uint64_t byte_offset, size_t max_bytes,
        value_page & result, std::string & error) {
    if (max_bytes == 0 || max_bytes > MAX_VALUE_PAGE_BYTES || byte_offset > entry.value_bytes) {
        error = "working-state v2 value page bounds are invalid";
        return false;
    }
    entry_ref verified;
    if (!load_entry(a, id, branch_id, entry.source_id, verified, error)) return false;
    if (serialize_entry(verified) != serialize_entry(entry)) {
        error = "working-state v2 entry descriptor mismatch";
        return false;
    }
    std::string requested;
    requested.reserve(max_bytes + 8);
    uint64_t requested_offset = std::numeric_limits<uint64_t>::max();
    auto append_chunk_range = [&](size_t i, uint64_t total_offset, bool indexed,
            std::string * validated_text = nullptr) -> bool {
        json chunk;
        if (!a.get_json_bounded(id, branch_id, verified.chunk_source_ids[i], CHUNK_BYTES * 6 + 4096, chunk, error)) return false;
        uint64_t parsed_chunk_index = 0, parsed_chunk_offset = 0;
        if (!chunk.is_object() || chunk.value("schema", 0) != 2 || !chunk.contains("chunk_index") ||
                !nonnegative_integer(chunk.at("chunk_index"), parsed_chunk_index) || parsed_chunk_index != i ||
                !chunk.contains("byte_offset") || !nonnegative_integer(chunk.at("byte_offset"), parsed_chunk_offset) ||
                parsed_chunk_offset != total_offset || !chunk.contains("text") || !chunk.at("text").is_string() ||
                !chunk.contains("total_bytes") || !nonnegative_integer(chunk.at("total_bytes"), parsed_chunk_offset) ||
                parsed_chunk_offset != verified.value_bytes) {
            error = "working-state v2 value chunk descriptor is invalid";
            return false;
        }
        const std::string text = chunk.at("text").get<std::string>();
        const std::string actual_hash = sha256(text);
        if (text.size() > CHUNK_BYTES || !valid_utf8(text) ||
                (indexed && (text.size() != verified.chunk_byte_lengths[i] || actual_hash != verified.chunk_sha256[i])) ||
                (!chunk.contains("chunk_sha256") || !bounded_string(chunk.at("chunk_sha256"), 64) ||
                        chunk.at("chunk_sha256").get<std::string>() != actual_hash) ||
                !chunk.contains("value_sha256") || !bounded_string(chunk.at("value_sha256"), 64) ||
                chunk.at("value_sha256").get<std::string>() != verified.value_sha256) {
            error = "working-state v2 value chunk integrity check failed";
            return false;
        }
        if (validated_text) *validated_text = text;
        const uint64_t chunk_end = total_offset + text.size();
        const uint64_t wanted_start = byte_offset;
        const uint64_t wanted_end = std::min<uint64_t>(verified.value_bytes,
                byte_offset > std::numeric_limits<uint64_t>::max() - max_bytes - 3
                        ? verified.value_bytes : byte_offset + max_bytes + 3);
        uint64_t take_start = std::max(total_offset, wanted_start);
        uint64_t take_end = std::min(chunk_end, wanted_end);
        while (take_start < chunk_end && take_start >= total_offset &&
                (static_cast<unsigned char>(text[size_t(take_start - total_offset)]) & 0xc0) == 0x80) ++take_start;
        while (take_end < chunk_end && take_end > total_offset &&
                (static_cast<unsigned char>(text[size_t(take_end - total_offset)]) & 0xc0) == 0x80) ++take_end;
        if (take_end > take_start) {
            if (requested_offset == std::numeric_limits<uint64_t>::max()) requested_offset = take_start;
            if (requested_offset + requested.size() != take_start) {
                error = "working-state v2 chunk range is not contiguous";
                return false;
            }
            requested.append(text.data() + (take_start - total_offset), size_t(take_end - take_start));
        }
        return true;
    };
        uint64_t total_offset = 0;
    if (verified.chunk_index_format == 1) {
        // The publication path verified every source slice, chunk hash, and the full value hash.
        // This index is bound into the immutable entry payload; a page reads only its overlaps.
        const uint64_t wanted_end = std::min<uint64_t>(verified.value_bytes,
                byte_offset > std::numeric_limits<uint64_t>::max() - max_bytes - 3
                        ? verified.value_bytes : byte_offset + max_bytes + 3);
        size_t first_chunk = 0;
        if (verified.value_bytes != 0) {
            const auto after = std::upper_bound(verified.chunk_byte_offsets.begin(),
                    verified.chunk_byte_offsets.end(), byte_offset);
            first_chunk = after == verified.chunk_byte_offsets.begin() ? 0 :
                    static_cast<size_t>(after - verified.chunk_byte_offsets.begin() - 1);
        }
        for (size_t i = first_chunk; i < verified.chunk_source_ids.size(); ++i) {
            const uint64_t offset = verified.chunk_byte_offsets[i];
            if (verified.value_bytes != 0 && offset >= wanted_end) break;
            if (!append_chunk_range(i, offset, true)) return false;
        }
    } else {
        // Compatibility for v2 entries published before the chunk index was added.
        sha256_t context{};
        sha256_init(&context);
        for (size_t i = 0; i < verified.chunk_source_ids.size(); ++i) {
            std::string text;
            if (!append_chunk_range(i, total_offset, false, &text)) return false;
            sha256_update(&context, reinterpret_cast<const unsigned char *>(text.data()), text.size());
            total_offset += text.size();
        }
        unsigned char digest_bytes[SHA256_DIGEST_SIZE]{};
        sha256_final(&context, digest_bytes);
        static constexpr char digits[] = "0123456789abcdef";
        std::string calculated;
        calculated.reserve(64);
        for (const auto byte : digest_bytes) { calculated.push_back(digits[byte >> 4]); calculated.push_back(digits[byte & 15]); }
        if (total_offset != verified.value_bytes || calculated != verified.value_sha256) {
            error = "working-state v2 reconstructed value failed length or SHA-256 verification";
            return false;
        }
    }
    if (requested_offset == std::numeric_limits<uint64_t>::max()) requested_offset = verified.value_bytes;
    if (!valid_utf8(requested)) {
        error = "working-state v2 reconstructed page is not valid UTF-8";
        return false;
    }
    const size_t start = 0;
    size_t end = std::min(requested.size(), start + max_bytes);
    while (end < requested.size() && end > start &&
            (static_cast<unsigned char>(requested[end]) & 0xc0) == 0x80) ++end;
    result.entry = verified;
    result.byte_offset = requested_offset;
    result.text = requested.substr(start, end - start);
    result.next_offset = result.byte_offset + result.text.size();
    result.total_bytes = verified.value_bytes;
    json provenance;
    // Indexed entries bind publication-time source verification in the entry descriptor and
    // avoid reparsing a potentially 256 MiB source body for every 64 KiB page.
    if (verified.chunk_index_format == 0 &&
            !a.get_json_bounded(id, branch_id, verified.provenance_source_id, MAX_CLAIM_BYTES, provenance, error)) {
        if (error.empty()) error = "working-state v2 provenance source is no longer verifiable";
        return false;
    }
    if (verified.chunk_index_format == 0 && verified.has_source_slice) {
        const uint64_t source_offset = verified.source_byte_offset + result.byte_offset;
        bool matches = false;
        if (provenance.is_object() && provenance.contains("content") && provenance.at("content").is_string()) {
            const std::string source_text = provenance.at("content").get<std::string>();
            const uint64_t end = source_offset + result.text.size();
            matches = end >= source_offset && end <= source_text.size() &&
                    source_text.compare(static_cast<size_t>(source_offset), result.text.size(), result.text) == 0;
        } else {
            server_memory_archive::text_range source_range;
            if (!a.get_text_range(id, branch_id, verified.provenance_source_id, source_offset,
                    std::max<size_t>(1, result.text.size()), source_range, error)) return false;
            matches = result.text.empty()
                    ? (source_range.byte_offset == source_offset && source_range.total_bytes == source_offset)
                    : (source_range.byte_offset == source_offset && source_range.text == result.text);
        }
        if (!matches) {
            error = "working-state v2 stored page differs from its verified source slice";
            return false;
        }
    }
    return true;
}

bool server_working_state_v2::read_recall_range(
        archive & a, const identity & id, const std::string & branch_id,
        const std::string & source_id, uint64_t byte_offset, size_t max_bytes,
        server_memory_archive::text_range & result, bool & handled,
        std::string & error) {
    handled = false;
    std::string kind;
    bool found = false, visible = false;
    if (!a.get_source_kind(id, branch_id, source_id, kind, found, visible, error)) return false;
    const bool reserved = kind == KIND_HEAD || kind == KIND_DELTA_PAGE || kind == KIND_ACTIVITY_PAGE ||
            kind == KIND_ENTRY || kind == KIND_CHUNK;
    if (!found || !reserved) return true;
    handled = true;
    if (!visible) {
        error = "working-state v2 source is not visible in this conversation branch";
        return false;
    }
    if (max_bytes == 0 || max_bytes > MAX_VALUE_PAGE_BYTES) {
        error = "working-state v2 recall page must be between 1 byte and 64 KiB";
        return false;
    }

    auto slice_utf8 = [&](const std::string & text, uint64_t requested_offset,
            size_t limit, server_memory_archive::text_range & output) {
        size_t start = static_cast<size_t>(std::min<uint64_t>(requested_offset, text.size()));
        while (start > 0 && start < text.size() &&
                (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) --start;
        size_t end = std::min(text.size(), start + limit);
        while (end < text.size() && end > start &&
                (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) ++end;
        output.text = text.substr(start, end - start);
        output.byte_offset = start;
        output.next_offset = end;
        output.total_bytes = text.size();
    };

    json payload;
    if (!a.get_json_bounded(id, branch_id, source_id, MAX_METADATA_BYTES, payload, error)) return false;
    if (kind == KIND_HEAD) {
        head decoded;
        if (!load_head(a, id, branch_id, source_id, decoded, error)) return false;
        const std::string canonical = payload.dump();
        slice_utf8(canonical, byte_offset, max_bytes, result);
        return true;
    }
    if (kind == KIND_DELTA_PAGE) {
        uint64_t page_index = 0;
        if (!payload.is_object() || payload.value("schema", 0) != 2 ||
                !payload.contains("revision_key") || !bounded_string(payload.at("revision_key"), 64) ||
                !valid_hex64(payload.at("revision_key").get<std::string>()) ||
                !payload.contains("page_index") || !nonnegative_integer(payload.at("page_index"), page_index) ||
                !payload.contains("entry_source_ids") || !payload.at("entry_source_ids").is_array() ||
                payload.at("entry_source_ids").empty() || payload.at("entry_source_ids").size() > MAX_ENTRIES_PER_PAGE) {
            error = "working-state v2 recall page metadata is invalid";
            return false;
        }
        for (const auto & entry_id : payload.at("entry_source_ids")) {
            if (!bounded_string(entry_id, 128) || !valid_source_id(entry_id.get<std::string>())) {
                error = "working-state v2 recall entry reference is invalid";
                return false;
            }
        }
        const std::string canonical = payload.dump();
        slice_utf8(canonical, byte_offset, max_bytes, result);
        return true;
    }
    if (kind == KIND_ACTIVITY_PAGE) {
        uint64_t page_index = 0;
        if (!payload.is_object() || payload.value("schema", 0) != 2 ||
                !payload.contains("revision_key") || !bounded_string(payload.at("revision_key"), 64) ||
                !valid_hex64(payload.at("revision_key").get<std::string>()) ||
                !payload.contains("page_index") || !nonnegative_integer(payload.at("page_index"), page_index) ||
                !payload.contains("activity_entry_source_ids") || !payload.at("activity_entry_source_ids").is_array() ||
                payload.at("activity_entry_source_ids").empty() ||
                payload.at("activity_entry_source_ids").size() > MAX_ENTRIES_PER_PAGE) {
            error = "working-state v2 activity recall page metadata is invalid";
            return false;
        }
        for (const auto & entry_id : payload.at("activity_entry_source_ids")) {
            if (!bounded_string(entry_id, 128) || !valid_source_id(entry_id.get<std::string>())) {
                error = "working-state v2 activity recall entry reference is invalid";
                return false;
            }
        }
        const std::string canonical = payload.dump();
        slice_utf8(canonical, byte_offset, max_bytes, result);
        return true;
    }
    if (kind == KIND_ENTRY) {
        entry_ref entry;
        if (!parse_entry(payload, entry, error)) return false;
        entry.source_id = source_id;
        value_page page;
        if (!read_value_page(a, id, branch_id, entry, std::min<uint64_t>(byte_offset,entry.value_bytes), max_bytes, page, error)) return false;
        result.text = std::move(page.text);
        result.byte_offset = page.byte_offset;
        result.next_offset = page.next_offset;
        result.total_bytes = page.total_bytes;
        return true;
    }

    uint64_t chunk_index = 0, chunk_offset = 0, total_bytes = 0;
    if (!payload.is_object() || payload.value("schema", 0) != 2 ||
            !payload.contains("chunk_index") || !nonnegative_integer(payload.at("chunk_index"), chunk_index) ||
            !payload.contains("byte_offset") || !nonnegative_integer(payload.at("byte_offset"), chunk_offset) ||
            !payload.contains("total_bytes") || !nonnegative_integer(payload.at("total_bytes"), total_bytes) ||
            !payload.contains("text") || !payload.at("text").is_string() ||
            !payload.contains("chunk_sha256") || !payload.at("chunk_sha256").is_string()) {
        error = "working-state v2 recall chunk metadata is invalid";
        return false;
    }
    const std::string text = payload.at("text").get<std::string>();
    if (chunk_index > 16384 || text.size() > CHUNK_BYTES || !valid_utf8(text) ||
            chunk_offset > total_bytes || text.size() > total_bytes - chunk_offset ||
            payload.at("chunk_sha256").get<std::string>() != sha256(text)) {
        error = "working-state v2 recall chunk failed its integrity checks";
        return false;
    }
    slice_utf8(text, byte_offset, max_bytes, result);
    return true;
}

json server_working_state_v2::make_bounded_projection(
        const head & durable_head, const std::vector<entry_ref> & recent_entries,
        size_t max_bytes, size_t max_entries) {
    if (max_bytes < 256) throw std::invalid_argument("working-state v2 projection byte budget is too small for its required provenance fields");
    json result = {{"schema", 2}, {"revision_sha256", durable_head.revision_sha256},
            {"frontier", serialize_frontier(durable_head.transcript_frontier)},
            {"fields", json::array()}, {"total_entries", durable_head.field_entry_counts},
            {"durable_omissions", durable_head.field_omission_counts}, {"projection_omissions", json::array()},
            {"recall_refs", json::array()}};
    for (const auto & entry : recent_entries) {
        result["recall_refs"].push_back({{"field", field_name(entry.name)}, {"entry_source_id", entry.source_id},
                {"provenance_source_id", entry.provenance_source_id}, {"value_bytes", entry.value_bytes},
                {"value_sha256", entry.value_sha256}});
        result["fields"].push_back({{"field", field_name(entry.name)}, {"entry_source_id", entry.source_id},
                {"role", entry.role}, {"value_bytes", entry.value_bytes}, {"value_sha256", entry.value_sha256}});
        while (result.dump().size() > max_bytes || result["fields"].size() > max_entries) {
            if (result["fields"].empty()) break;
            const auto dropped = result["fields"].front();
            result["fields"].erase(size_t(0));
            for (size_t i = 0; i < result["recall_refs"].size(); ++i) {
                if (result["recall_refs"][i].value("entry_source_id", std::string()) == dropped.value("entry_source_id", std::string())) {
                    result["recall_refs"].erase(i);
                    break;
                }
            }
        }
    }
    json projected_counts = json::array({0,0,0,0,0,0});
    for (const auto & value : result["fields"]) {
        const std::string name = value.value("field", std::string());
        for (size_t i = 0; i < 6; ++i) {
            if (field_name(static_cast<field>(i)) == name) {
                projected_counts[i] = projected_counts[i].get<uint64_t>() + 1;
                break;
            }
        }
    }
    json omitted = json::array({0,0,0,0,0,0});
    for (size_t i = 0; i < 6; ++i) {
        const uint64_t total = durable_head.field_entry_counts.size() == 6 ? durable_head.field_entry_counts[i] : 0;
        const uint64_t projected = projected_counts[i].get<uint64_t>();
        omitted[i] = total > projected ? total - projected : 0;
    }
    result["projection_omissions"] = omitted;
    if (result.dump().size() > max_bytes) {
        for (size_t i = 0; i < 6; ++i) omitted[i] = durable_head.field_entry_counts.size() == 6
                ? durable_head.field_entry_counts[i] : 0;
        result = {{"schema", 2}, {"status", "budget_too_small"},
                {"revision_sha256", durable_head.revision_sha256},
                {"frontier", serialize_frontier(durable_head.transcript_frontier)},
                {"total_entries", durable_head.field_entry_counts},
                {"durable_omissions", durable_head.field_omission_counts},
                {"projection_omissions", std::move(omitted)}, {"recall_refs", json::array()}};
        if (result.dump().size() > max_bytes) throw std::length_error("working-state v2 projection budget cannot hold required provenance metadata");
    }
    return result;
}

json server_working_state_v2::runtime_tail_view(
        const json & legacy_state, const std::string & durable_state_source_id, size_t max_bytes) {
    if (!legacy_state.is_object() || !valid_source_id(durable_state_source_id) || max_bytes < 768) {
        throw std::invalid_argument("working-state runtime tail requires an archived source ID and at least 768 bytes");
    }
    if (!legacy_state.contains("exact_state_v2") || !legacy_state.at("exact_state_v2").is_object()) {
        throw std::invalid_argument("working-state runtime tail has no exact v2 archive head");
    }
    const auto & exact = legacy_state.at("exact_state_v2");
    for (const auto * key : {"head_source_id", "revision_sha256", "frontier"}) {
        if (!exact.contains(key)) throw std::invalid_argument("working-state runtime tail is missing a durable v2 head reference");
    }
    if (!exact.at("head_source_id").is_string() || !valid_source_id(exact.at("head_source_id").get<std::string>()) ||
            !exact.at("revision_sha256").is_string() || !valid_hex64(exact.at("revision_sha256").get<std::string>()) ||
            !exact.at("frontier").is_object()) {
        throw std::invalid_argument("working-state runtime tail v2 head reference is malformed");
    }

    json exact_view = {
        {"head_source_id", exact.at("head_source_id")},
        {"revision_sha256", exact.at("revision_sha256")},
        {"frontier", exact.at("frontier")},
        {"field_entry_counts", exact.value("field_entry_counts", json::array())},
        {"field_omission_counts", exact.value("field_omission_counts", json::array())},
        {"activity_entry_count", exact.value("activity_entry_count", uint64_t(0))},
        {"activity_page_count", exact.value("activity_page_source_ids", json::array()).is_array()
                ? exact.value("activity_page_source_ids", json::array()).size() : size_t(0)},
        {"latest_entry_refs", exact.value("latest_entry_refs", json::array())},
        {"projection", json::object()},
    };
    if (exact.contains("projection") && exact.at("projection").is_object()) {
        const auto & projection = exact.at("projection");
        for (const auto * key : {"fields", "recall_refs"}) {
            if (projection.contains(key)) exact_view["projection"][key] = projection.at(key);
        }
    }
    json result = {{"schema", 1}, {"durable_state_source_id", durable_state_source_id},
            {"exact_state_v2", std::move(exact_view)}, {"preview_status", "archive_only"},
            {"tail_projection_omitted_refs", 0}};
    auto encoded_size = [](const json & value) { return value.dump(2).size(); };

    auto & projection = result["exact_state_v2"]["projection"];
    while (encoded_size(result) > max_bytes && projection.contains("fields") &&
            projection["fields"].is_array() && !projection["fields"].empty()) {
        const json dropped = projection["fields"].front();
        projection["fields"].erase(size_t(0));
        if (projection.contains("recall_refs") && projection["recall_refs"].is_array()) {
            for (size_t i = 0; i < projection["recall_refs"].size(); ++i) {
                if (projection["recall_refs"][i].value("entry_source_id", std::string()) ==
                        dropped.value("entry_source_id", std::string())) {
                    projection["recall_refs"].erase(i);
                    break;
                }
            }
        }
        result["tail_projection_omitted_refs"] = result["tail_projection_omitted_refs"].get<size_t>() + 1;
        result["preview_status"] = "archive_only";
    }
    if (encoded_size(result) > max_bytes && projection.contains("recall_refs") &&
            projection["recall_refs"].is_array()) {
        while (encoded_size(result) > max_bytes && !projection["recall_refs"].empty()) {
            projection["recall_refs"].erase(size_t(0));
            result["tail_projection_omitted_refs"] = result["tail_projection_omitted_refs"].get<size_t>() + 1;
        }
    }
    while (encoded_size(result) > max_bytes && result["exact_state_v2"].contains("latest_entry_refs") &&
            result["exact_state_v2"]["latest_entry_refs"].is_array() &&
            !result["exact_state_v2"]["latest_entry_refs"].empty()) {
        result["exact_state_v2"]["latest_entry_refs"].erase(size_t(0));
        result["tail_projection_omitted_refs"] = result["tail_projection_omitted_refs"].get<size_t>() + 1;
    }
    if (encoded_size(result) > max_bytes) {
        auto & exact_compact = result["exact_state_v2"];
        for (const auto * key : {"latest_entry_refs", "field_entry_counts", "field_omission_counts",
                "activity_entry_count", "activity_page_count"}) {
            if (exact_compact.contains(key)) {
                exact_compact.erase(key);
                result["metadata_elided"] = true;
                if (encoded_size(result) <= max_bytes) break;
            }
        }
    }
    if (encoded_size(result) > max_bytes) {
        throw std::length_error("working-state runtime tail cannot fit durable references within its minimum budget");
    }

    auto add_preview = [&](const char * field_name, const char * output_key) {
        if (!legacy_state.contains(field_name) || !legacy_state.at(field_name).is_object()) return;
        const json original = legacy_state.at(field_name);
        json preview = original;
        if (encoded_size(result) + encoded_size(json{{output_key, preview}}) + 8 <= max_bytes) {
            result[output_key] = std::move(preview);
            result["preview_status"] = "included";
            return;
        }
        if (!original.contains("text") || !original.at("text").is_string()) return;
        const std::string text = original.at("text").get<std::string>();
        if (!valid_utf8(text)) return;
        size_t budget = std::min<size_t>(text.size(), 2048);
        while (budget > 0) {
            size_t end = std::min(budget, text.size());
            while (end > 0 && end < text.size() &&
                    (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) --end;
            preview = json::object();
            if (original.contains("source_id")) preview["source_id"] = original.at("source_id");
            if (original.contains("role")) preview["role"] = original.at("role");
            preview["text"] = text.substr(0, end);
            preview["preview_truncated"] = end < text.size();
            if (encoded_size(result) + encoded_size(json{{output_key, preview}}) + 8 <= max_bytes) {
                result[output_key] = std::move(preview);
                result["preview_status"] = "partial";
                return;
            }
            budget /= 2;
        }
    };
    add_preview("goal", "goal_preview");
    add_preview("current_step", "current_step_preview");
    while (encoded_size(result) > max_bytes &&
            result["exact_state_v2"]["projection"].contains("recall_refs") &&
            result["exact_state_v2"]["projection"]["recall_refs"].is_array() &&
            !result["exact_state_v2"]["projection"]["recall_refs"].empty()) {
        result["exact_state_v2"]["projection"]["recall_refs"].erase(size_t(0));
        result["tail_projection_omitted_refs"] = result["tail_projection_omitted_refs"].get<size_t>() + 1;
        result.erase("current_step_preview");
        result.erase("goal_preview");
        result["preview_status"] = "archive_only";
    }
    if (encoded_size(result) > max_bytes) {
        result.erase("current_step_preview");
        result.erase("goal_preview");
        result["preview_status"] = "archive_only";
    }
    if (encoded_size(result) > max_bytes) {
        throw std::length_error("working-state runtime tail exceeded its configured byte budget");
    }
    return result;
}
