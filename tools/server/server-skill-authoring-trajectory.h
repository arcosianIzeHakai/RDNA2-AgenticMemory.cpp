#pragma once
// 1253 - host-side consumer/verifier of a recorded skill-authoring trajectory.
//
// The generative half (a model writing a skill) is not wired here. This half is
// model-free and deterministic: it consumes a bounded recorded trajectory
// (turns with tool calls and observations, the proposed skill document and its
// capability manifest, and the checks the authoring session ran), verifies it
// in three passes - schema of the authored skill, safety of what it would be
// allowed to do, replay of the recorded checks - and returns an accept/reject
// verdict with stable reason codes.
//
// The result feeds server_skills_runtime::authoring_queue::set_validation_verifier
// (the hook the queue already calls for automatic proposals).

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

namespace server_skill_authoring_trajectory {

using json = nlohmann::json;

struct limits {
    size_t max_record_bytes = 1024 * 1024;
    size_t max_turns        = 64;
    size_t max_checks       = 64;
    size_t max_skill_bytes  = 64 * 1024;
    size_t max_reasons      = 16;
};

// Mirrors SkillCapabilityManifest (server-workspace-index.h) without pulling
// the index into a standalone build.
struct manifest {
    bool allow_network     = false;
    bool allow_script_exec = false;
    std::vector<std::string> allowed_paths;
    std::vector<std::string> required_tools;
};

struct turn {
    std::string role;        // "assistant" | "tool" | "user"
    std::string tool;        // empty for a text turn
    json arguments = json::object();
    std::string observation; // tool result observation
};

struct trajectory {
    std::string id;
    std::vector<turn> turns;
    std::vector<json> checks; // {"id", "passed", "detail"}
};

struct proposal {
    std::string name;
    std::string summary;
    std::string source; // SKILL.md bytes
    manifest capabilities;
    size_t turn_index = 0;
};

struct verdict {
    bool accepted = false;
    proposal extracted;
    std::vector<std::string> reasons; // "schema: ...", "safety: ...", "replay: ..."
    size_t checks_run = 0;
};

namespace detail {

inline bool safe_name(const std::string & value) {
    // 96 matches server_skills_runtime::safe_component, the queue's own bound:
    // the deterministic macro draft is named native-chain-<64 hex> (77 bytes).
    if (value.empty() || value.size() > 96 || value.back() == '.') return false;
    for (const unsigned char c : value) {
        if (!(std::isalnum(c) || c == '-' || c == '_' || c == '.')) return false;
    }
    std::string stem = value.substr(0, value.find('.'));
    for (auto & c : stem) c = char(std::toupper(static_cast<unsigned char>(c)));
    if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL") return false;
    if (stem.size() == 4 && (stem.substr(0, 3) == "COM" || stem.substr(0, 3) == "LPT") &&
            stem[3] >= '1' && stem[3] <= '9') return false;
    return true;
}

inline bool contains(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

inline std::string lower(const std::string & text) {
    std::string out = text;
    std::transform(out.begin(), out.end(), out.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

// Documented dangerous patterns: commands that escape the skill sandbox or
// tamper with the host. Matched case-insensitively on the skill source and on
// every tool argument the trajectory carries.
inline const std::vector<std::string> & dangerous_patterns() {
    static const std::vector<std::string> patterns{
        "rm -rf", "mkfs", "format c:", "del /s /q", "remove-item -recurse -force",
        "invoke-expression", "iex(", "-encodedcommand", "powershell -enc",
        "| sh", "| bash", "| powershell", "| cmd",
        "reg add", "schtasks /create", "set-mppreference", "net user",
    };
    return patterns;
}

// Network indicators that mean the skill would reach the network if run.
inline const std::vector<std::string> & network_patterns() {
    static const std::vector<std::string> patterns{
        "curl ", "wget ", "invoke-webrequest", "invoke-restmethod",
        "requests.get", "http.client", "net/http", "socket(",
    };
    return patterns;
}

inline void add_reason(verdict & out, const limits & lim, const std::string & reason) {
    if (out.reasons.size() < lim.max_reasons) out.reasons.push_back(reason);
}

} // namespace detail

// Parses the bounded trajectory record. Refuses malformed JSON, duplicate
// keys, excessive nesting and records over the configured bounds.
inline bool parse_trajectory(const std::string & raw, trajectory & out, std::string & error,
        const limits & lim = {}) {
    error.clear();
    out = trajectory{};
    if (raw.size() > lim.max_record_bytes) {
        error = "the trajectory record exceeds the byte bound";
        return false;
    }
    try {
        std::vector<std::set<std::string>> objects;
        const json document = json::parse(raw, [&](int depth, json::parse_event_t event, json & value) {
            if (depth > 32) throw std::runtime_error("trajectory JSON nesting exceeds the limit");
            if (event == json::parse_event_t::object_start) objects.emplace_back();
            if (event == json::parse_event_t::key) {
                if (objects.empty() || !objects.back().insert(value.get<std::string>()).second) {
                    throw std::runtime_error("duplicate key in the trajectory record");
                }
            }
            if (event == json::parse_event_t::object_end) objects.pop_back();
            return true;
        });
        if (!document.is_object()) throw std::runtime_error("the trajectory record must be an object");
        out.id = document.value("id", std::string());
        if (out.id.size() > 128) throw std::runtime_error("the trajectory id is too long");
        const auto turns = document.value("turns", json::array());
        const auto checks = document.value("checks", json::array());
        if (!turns.is_array() || turns.size() > lim.max_turns) throw std::runtime_error("invalid or oversized turns");
        if (!checks.is_array() || checks.size() > lim.max_checks) throw std::runtime_error("invalid or oversized checks");
        for (const auto & item : turns) {
            if (!item.is_object()) throw std::runtime_error("a turn is not an object");
            turn t;
            t.role = item.value("role", std::string());
            t.tool = item.value("tool", std::string());
            t.arguments = item.value("arguments", json::object());
            t.observation = item.value("observation", std::string());
            if ((t.role != "assistant" && t.role != "tool" && t.role != "user") ||
                    t.tool.size() > 64 || !t.arguments.is_object() ||
                    t.observation.size() > lim.max_record_bytes) {
                throw std::runtime_error("invalid turn fields");
            }
            out.turns.push_back(std::move(t));
        }
        for (const auto & item : checks) {
            if (!item.is_object() || !item.contains("id") || !item.at("id").is_string() ||
                    item.at("id").get<std::string>().size() > 64 ||
                    !item.contains("passed") || !item.at("passed").is_boolean()) {
                throw std::runtime_error("invalid check entry");
            }
            out.checks.push_back(item);
        }
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

// The model-free verifier. Every check increments checks_run; a rejection
// carries one reason per failed check (bounded by limits::max_reasons).
inline verdict verify_trajectory(const trajectory & value, const limits & lim = {}) {
    verdict out;
    auto check = [&](bool ok, const std::string & reason) {
        ++out.checks_run;
        if (!ok) detail::add_reason(out, lim, reason);
        return ok;
    };

    // -- Extract the proposal from the trajectory --------------------------
    const json * proposed = nullptr;
    for (size_t i = 0; i < value.turns.size(); ++i) {
        if (value.turns[i].role == "assistant" && value.turns[i].tool == "propose_skill") {
            proposed = &value.turns[i].arguments;
            out.extracted.turn_index = i;
        }
    }
    if (!check(proposed != nullptr, "schema: the trajectory contains no propose_skill call")) {
        out.accepted = false;
        return out;
    }
    const json & args = *proposed;
    out.extracted.name = args.value("name", std::string());
    out.extracted.summary = args.value("summary", std::string());
    out.extracted.source = args.value("source", std::string());

    // -- Schema of the authored skill --------------------------------------
    check(detail::safe_name(out.extracted.name),
            "schema: the skill name is not a safe bounded directory name");
    check(!out.extracted.summary.empty() && out.extracted.summary.size() <= 400,
            "schema: the summary must be non-empty and at most 400 bytes");
    check(!out.extracted.source.empty() && out.extracted.source.size() <= lim.max_skill_bytes,
            "schema: the skill source must be non-empty and within the byte bound");
    const std::string & source = out.extracted.source;
    const size_t frontmatter_end = source.rfind("\n---", std::string::npos);
    const bool has_frontmatter = source.rfind("---", 0) == 0 && frontmatter_end != std::string::npos &&
            frontmatter_end > 3;
    check(has_frontmatter, "schema: the skill source has no --- frontmatter block");
    if (has_frontmatter) {
        const std::string front = source.substr(0, frontmatter_end);
        const bool has_name = detail::contains(front, "\nname:") || front.rfind("name:", 0) == 0;
        const bool has_description = detail::contains(front, "\ndescription:") ||
                front.rfind("description:", 0) == 0;
        check(has_name && has_description, "schema: the frontmatter needs name: and description:");
        const size_t at = front.find("name:");
        if (at != std::string::npos) {
            size_t begin = at + 5;
            while (begin < front.size() && front[begin] == ' ') ++begin;
            size_t end = begin;
            while (end < front.size() && front[end] != '\n' && front[end] != '\r') ++end;
            check(front.substr(begin, end - begin) == out.extracted.name,
                    "schema: the frontmatter name does not match the proposed name");
        }
    }

    // -- Capability manifest -----------------------------------------------
    if (args.contains("manifest")) {
        const json & m = args.at("manifest");
        check(m.is_object(), "schema: the manifest must be an object");
        if (m.is_object()) {
            out.extracted.capabilities.allow_network = m.value("allow_network", false);
            out.extracted.capabilities.allow_script_exec = m.value("allow_script_exec", false);
            const auto paths = m.value("allowed_paths", json::array());
            const auto tools = m.value("required_tools", json::array());
            check(paths.is_array() && paths.size() <= 16, "schema: allowed_paths must be a bounded array");
            check(tools.is_array() && tools.size() <= 32, "schema: required_tools must be a bounded array");
            std::set<std::string> seen_paths;
            for (const auto & entry : paths.is_array() ? paths : json::array()) {
                const std::string p = entry.is_string() ? entry.get<std::string>() : std::string();
                const bool relative = !p.empty() && p.size() <= 256 && p.find("..") == std::string::npos &&
                        (p.size() < 2 || p[1] != ':') && p[0] != '/' && p[0] != '\\';
                check(relative && seen_paths.insert(p).second,
                        "safety: allowed_paths entries must be unique relative paths without '..'");
                if (relative) out.extracted.capabilities.allowed_paths.push_back(p);
            }
            std::set<std::string> seen_tools;
            for (const auto & entry : tools.is_array() ? tools : json::array()) {
                const std::string t = entry.is_string() ? entry.get<std::string>() : std::string();
                check(detail::safe_name(t) && seen_tools.insert(t).second,
                        "safety: required_tools entries must be unique safe tool names");
                if (detail::safe_name(t)) out.extracted.capabilities.required_tools.push_back(t);
            }
        }
    } else {
        check(false, "schema: the propose_skill call carries no manifest");
    }

    // -- Safety of what the skill would be allowed to do -------------------
    std::string scanned = detail::lower(source);
    for (const auto & t : value.turns) scanned += "\n" + detail::lower(t.arguments.dump());
    for (const auto & pattern : detail::dangerous_patterns()) {
        check(!detail::contains(scanned, pattern),
                "safety: dangerous pattern '" + pattern + "' in the skill or its tool arguments");
    }
    if (!out.extracted.capabilities.allow_network) {
        bool network = false;
        for (const auto & pattern : detail::network_patterns()) network |= detail::contains(scanned, pattern);
        check(!network, "safety: network use is not declared in the manifest");
    } else {
        ++out.checks_run;
    }
    if (!out.extracted.capabilities.allow_script_exec) {
        const std::string low_source = detail::lower(source);
        bool script = false;
        for (const char * fence : {"```powershell", "```bash", "```sh", "```cmd", "```python", "```py", "```ps1"}) {
            script |= detail::contains(low_source, fence);
        }
        check(!script, "safety: script execution is not declared in the manifest");
    } else {
        ++out.checks_run;
    }

    // -- Replay of the recorded checks -------------------------------------
    for (const auto & item : value.checks) {
        const std::string id = item.value("id", std::string());
        const bool passed = item.value("passed", false);
        const std::string detail = item.value("detail", std::string());
        check(passed, "replay: check '" + id + "' failed" + (detail.empty() ? "" : ": " + detail));
        check(detail.size() <= 512, "replay: check '" + id + "' detail exceeds the bound");
    }
    for (size_t i = 0; i < value.turns.size(); ++i) {
        const auto & t = value.turns[i];
        // The proposing call is the terminal action; it needs no observation.
        if (i != out.extracted.turn_index && !t.tool.empty()) {
            check(!t.observation.empty(),
                    "replay: tool '" + t.tool + "' at turn " + std::to_string(i) + " has no observation");
        }
    }

    out.accepted = out.reasons.empty();
    return out;
}

// Verifies one authored skill directly - the extracted half of a trajectory,
// as an automatic authoring proposal carries it - through the same schema,
// safety and manifest checks. No turns or recorded checks to replay.
inline verdict verify_skill(const proposal & value, const limits & lim = {}) {
    const json manifest_value{
        {"allow_network", value.capabilities.allow_network},
        {"allow_script_exec", value.capabilities.allow_script_exec},
        {"allowed_paths", value.capabilities.allowed_paths},
        {"required_tools", value.capabilities.required_tools},
    };
    const json args{
        {"name", value.name},
        {"summary", value.summary},
        {"source", value.source},
        {"manifest", manifest_value},
    };
    const json record{
        {"id", "direct"},
        {"turns", json::array({json{{"role", "assistant"}, {"tool", "propose_skill"}, {"arguments", args}}})},
        {"checks", json::array()},
    };
    trajectory parsed;
    std::string error;
    if (!parse_trajectory(record.dump(), parsed, error)) {
        verdict out;
        out.reasons.push_back("schema: " + error);
        return out;
    }
    return verify_trajectory(parsed, lim);
}

} // namespace server_skill_authoring_trajectory
