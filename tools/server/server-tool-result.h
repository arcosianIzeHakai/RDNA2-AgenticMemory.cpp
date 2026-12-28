#pragma once
// 9.10/9.11 - unified tool-result classification shared by dispatch,
// streaming early execution, replay recording/consumption and Argus.
// One rule everywhere: an explicit failure shape is never a success, and a
// contradictory shape fails closed. Legitimate non-object results (scalars,
// arrays) and objects without failure markers remain valid per-tool results.

#include <string>

#include "nlohmann/json.hpp"

namespace server_tool_result {

using json = nlohmann::json;

inline bool is_success(const json & value) {
    if (!value.is_object()) {
        // Per-tool contracts may legitimately return scalars/arrays. A null
        // or discarded value is not a produced result.
        return !value.is_null() && !value.is_discarded();
    }
    if (value.contains("isError")) {
        if (!value.at("isError").is_boolean()) return false;
        if (value.at("isError").get<bool>()) return false;
    }
    if (value.contains("ok")) {
        if (!value.at("ok").is_boolean()) return false;
        if (!value.at("ok").get<bool>()) return false;
    }
    if (value.contains("success")) {
        if (!value.at("success").is_boolean()) return false;
        if (!value.at("success").get<bool>()) return false;
    }
    if (value.contains("error")) {
        const json & err = value.at("error");
        if (!err.is_null()) {
            if (err.is_boolean()) {
                if (err.get<bool>()) return false;
            } else if (err.is_string()) {
                if (!err.get<std::string>().empty()) return false;
            } else if (err.is_object() && err.empty()) {
                // An empty error object carries no failure information.
            } else {
                return false;
            }
        }
    }
    if (value.contains("status") && value.at("status").is_string()) {
        const std::string status = value.at("status").get<std::string>();
        if (status == "error" || status == "failed" || status == "failure") return false;
    }
    return true;
}

inline bool is_success_bytes(const std::string & bytes) {
    try {
        return is_success(json::parse(bytes));
    } catch (...) {
        return false;
    }
}

// Best-effort human-readable failure text for receipts; empty on success.
inline std::string error_text(const json & value) {
    if (value.is_object()) {
        if (value.contains("error")) {
            const json & err = value.at("error");
            if (err.is_string() && !err.get<std::string>().empty()) return err.get<std::string>();
            if (!err.is_null() && !err.is_boolean()) return err.dump();
        }
        if (value.contains("message") && value.at("message").is_string() &&
                value.at("message").get<std::string>() != "") {
            // Only use message text when the shape already failed.
            if (!is_success(value)) return value.at("message").get<std::string>();
        }
    }
    return is_success(value) ? std::string() : std::string("tool result reports failure");
}

} // namespace server_tool_result
