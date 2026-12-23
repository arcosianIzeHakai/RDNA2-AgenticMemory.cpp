#pragma once
// Native planners compute data only. The trusted host separately authorizes
// and dispatches the returned operation; replay never dispatches it.
#include "nlohmann/json.hpp"
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace server_tool_plan {
inline bool capability(const std::string & value) {
    return value == "workspace_write" || value == "process_exec" ||
           value == "network_local" || value == "memory_write";
}
inline void validate(const nlohmann::json & plan) {
    if (!plan.is_object() || plan.size() != 2 || !plan.contains("tool") ||
        !plan.at("tool").is_string() || plan.at("tool").get_ref<const std::string &>().empty() ||
        plan.at("tool").get_ref<const std::string &>().size() > 256 ||
        plan.at("tool").get_ref<const std::string &>().find('\0') != std::string::npos ||
        !plan.contains("arguments") || !plan.at("arguments").is_object() || plan.dump().size() > 65535)
        throw std::runtime_error("planner must return exactly {tool:string,arguments:object} within ABI bounds");
}
inline nlohmann::json parse(const std::string & bytes) {
    if (bytes.empty() || bytes.size() > 65535) throw std::runtime_error("planner output exceeds ABI bounds");
    std::vector<std::set<std::string>> keys;
    auto result = nlohmann::json::parse(bytes, [&](int depth, nlohmann::json::parse_event_t event, nlohmann::json & value) {
        if (depth > 64) throw std::runtime_error("planner nesting exceeds limit");
        if (event == nlohmann::json::parse_event_t::object_start) keys.emplace_back();
        if (event == nlohmann::json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate planner JSON key");
        if (event == nlohmann::json::parse_event_t::object_end) keys.pop_back();
        return true;
    });
    validate(result);
    return result;
}
inline void match(const nlohmann::json & plan, const nlohmann::json & args, const nlohmann::json & provenance) {
    validate(plan);
    if (provenance.at("schema") != "tool_evolution_fixture_v1" ||
        !provenance.at("original_tool").is_string() || plan.at("tool") != provenance.at("original_tool") ||
        !args.is_object() || plan.at("arguments").dump() != args.dump())
        throw std::runtime_error("planner operation differs from exact authenticated archive fixture");
}
} // namespace server_tool_plan
