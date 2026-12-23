#pragma once

#include <nlohmann/json.hpp>

#include <string>

struct server_router_flush_reply {
    bool success = false;
    std::string message;
};

inline server_router_flush_reply server_router_parse_flush_reply(int status, const std::string & body) {
    if (status != 200) {
        return {false, "HTTP status " + std::to_string(status)};
    }
    try {
        const auto result = nlohmann::json::parse(body);
        if (!result.is_object() || !result.contains("success") || !result["success"].is_boolean()) {
            return {false, "worker returned an invalid flush response"};
        }
        const std::string message = result.contains("message") && result["message"].is_string()
                ? result["message"].get<std::string>() : std::string();
        if (!result["success"].get<bool>()) {
            return {false, message.empty() ? "worker did not confirm durability" : message};
        }
        return {true, message};
    } catch (...) {
        return {false, "worker returned invalid JSON"};
    }
}

// The router must ask a worker to publish pending model state before asking it
// to exit. Keep the ordering independent of the HTTP transport so it can be
// checked with fake worker callbacks.
template<typename Flush, typename RequestExit>
bool server_router_flush_before_exit(Flush && flush, RequestExit && request_exit) {
    bool flushed = false;
    try {
        flushed = flush();
    } catch (...) {
        // Shutdown still proceeds through the bounded exit/kill path.
    }
    request_exit();
    return flushed;
}
