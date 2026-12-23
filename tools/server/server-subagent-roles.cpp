#include "server-subagent-roles.h"

#include <algorithm>
#include <cctype>
#include <set>

namespace server_subagent {

namespace {

bool safe_component(const std::string & name) {
    if (name.empty() || name.size() > 48) return false;
    for (char c : name) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (!(std::islower(u) || std::isdigit(u) || u == '-' || u == '_')) return false;
    }
    return true;
}

std::string clip_bytes(const std::string & value, size_t max_bytes) {
    if (value.size() <= max_bytes) return value;
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(value[n]) & 0xC0) == 0x80) --n;
    return value.substr(0, n);
}

} // namespace

bool role_schema::allows_tool(const std::string & tool) const {
    return std::find(allowed_tools.begin(), allowed_tools.end(), tool) != allowed_tools.end();
}

nlohmann::json role_schema::to_json() const {
    return {
        {"name", name},
        {"description", description},
        {"preamble_bytes", system_preamble.size()},
        {"allowed_tools", allowed_tools},
        {"max_steps", max_steps},
        {"max_output_bytes", max_output_bytes},
        {"needs_context", needs_context},
    };
}

role_registry::role_registry() {
    std::string error;
    {
        role_schema role;
        role.name = "assistant";
        role.description = "General bounded delegated turn with no tool access.";
        role.system_preamble = "You are a delegated sub-agent. Answer the task directly and briefly; "
                "do not restate the caller's context.";
        role.max_steps = 4;
        role.max_output_bytes = 4096;
        register_role(role, &error);
    }
    {
        role_schema role;
        role.name = "reviewer";
        role.description = "Reviews a proposed change and reports defects; reads but never executes.";
        role.system_preamble = "You are a reviewing sub-agent. Judge the work, name concrete defects, "
                "and do not execute tools.";
        role.allowed_tools = {"read_file", "repo_search", "repo_symbols"};
        role.max_steps = 3;
        role.max_output_bytes = 4096;
        register_role(role, &error);
    }
    {
        role_schema role;
        role.name = "researcher";
        role.description = "Read-only investigation over the workspace with an evidence-bound context.";
        role.system_preamble = "You are a research sub-agent. Examine only the provided context and "
                "read-only tools; cite what you found.";
        role.allowed_tools = {"read_file", "grep_search", "repo_search", "repo_symbols"};
        role.max_steps = 6;
        role.max_output_bytes = 8192;
        role.needs_context = true;
        register_role(role, &error);
    }
    {
        role_schema role;
        role.name = "executor";
        role.description = "Runs a bounded read/verify loop with declared tools.";
        role.system_preamble = "You are an execution sub-agent. Use only the declared tools, verify "
                "each result, and finish with a short report.";
        role.allowed_tools = {"read_file", "grep_search"};
        role.max_steps = 8;
        role.max_output_bytes = 8192;
        register_role(role, &error);
    }
    {
        role_schema role;
        role.name = "desktop";
        role.description = "Bounded desktop observation and dry-run input planning over UI Automation.";
        role.system_preamble = "You are a desktop automation sub-agent. Observe with uia_tree first, "
                "then plan input with hid_input using dry_run=true only. Never request real input.";
        role.allowed_tools = {"uia_tree", "glance", "uia_find", "hid_input"};
        role.max_steps = 4;
        role.max_output_bytes = 4096;
        register_role(role, &error);
    }
}

bool role_registry::register_role(role_schema schema, std::string * error) {
    if (!safe_component(schema.name)) {
        if (error) *error = "role name must be 1..48 lowercase [a-z0-9_-] characters";
        return false;
    }
    if (schema.description.empty() || schema.description.size() > 400) {
        if (error) *error = "role description is required and bounded to 400 bytes";
        return false;
    }
    if (schema.system_preamble.size() > 4096) {
        if (error) *error = "role preamble is bounded to 4096 bytes";
        return false;
    }
    if (schema.max_steps < 1 || schema.max_steps > 16) {
        if (error) *error = "role max_steps must be within 1..16";
        return false;
    }
    if (schema.max_output_bytes < 64 || schema.max_output_bytes > 64 * 1024) {
        if (error) *error = "role max_output_bytes must be within 64..65536";
        return false;
    }
    if (schema.allowed_tools.size() > 32) {
        if (error) *error = "role declares more than 32 tools";
        return false;
    }
    std::set<std::string> unique;
    for (const auto & tool : schema.allowed_tools) {
        if (!safe_component(tool) || !unique.insert(tool).second) {
            if (error) *error = "role tool names must be unique safe components: " + tool;
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (roles_.count(schema.name)) {
        if (error) *error = "role already registered: " + schema.name;
        return false;
    }
    roles_.emplace(schema.name, std::move(schema));
    return true;
}

bool role_registry::resolve(const std::string & name, role_schema & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = roles_.find(name);
    if (it == roles_.end()) return false;
    out = it->second;
    return true;
}

std::vector<std::string> role_registry::names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    for (const auto & kv : roles_) out.push_back(kv.first);
    return out;
}

nlohmann::json role_registry::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json roles = nlohmann::json::array();
    for (const auto & kv : roles_) roles.push_back(kv.second.to_json());
    return {{"count", roles.size()}, {"roles", roles}};
}

nlohmann::json delegated_result::to_json() const {
    return {
        {"ok", ok},
        {"reason_code", reason_code},
        {"error", error},
        {"output", output},
        {"sub_agent_conversation_id", conversation_id},
        {"sub_agent_branch_id", branch_id},
        {"tool_calls", tool_calls},
        {"steps", steps},
    };
}

void isolated_slot::set_backend(model_backend backend) {
    backend_ = std::move(backend);
}

bool isolated_slot::backend_available() const {
    return static_cast<bool>(backend_);
}

void isolated_slot::set_tool_executor(tool_executor executor) {
    tools_ = std::move(executor);
}

delegated_result isolated_slot::run(const role_registry & roles, const delegated_request & request) {
    delegated_result out;
    out.branch_id = "subagent";
    // Length-prefix the branch so embedded separators cannot alias another
    // parent's identity. Keep legacy main-branch identities stable.
    const std::string parent = request.parent_branch.empty() || request.parent_branch == "main"
            ? request.parent_conversation
            : request.parent_conversation + "/branch/" + std::to_string(request.parent_branch.size()) +
                ":" + request.parent_branch;
    out.conversation_id = parent + "/subagent/" + request.role + "/" +
            std::to_string(request.seq);

    role_schema role;
    if (!roles.resolve(request.role, role)) {
        out.reason_code = "role_unknown";
        out.error = "unknown subagent role: " + request.role;
        return out;
    }
    if (request.prompt.empty()) {
        out.reason_code = "prompt_required";
        out.error = "a subagent turn requires a prompt";
        return out;
    }
    if (role.needs_context && request.context_slice.empty()) {
        out.reason_code = "context_required";
        out.error = "role '" + role.name + "' requires a context slice";
        return out;
    }
    if (!backend_) {
        out.reason_code = "subagent_backend_unavailable";
        out.error = "no model-backed subagent backend is registered";
        return out;
    }

    const std::string effective_prompt = role.system_preamble.empty()
            ? request.prompt
            : role.system_preamble + "\n\nTask:\n" + request.prompt;
    std::vector<std::string> history;
    for (size_t step = 1; step <= role.max_steps; ++step) {
        out.steps = step;
        backend_reply reply;
        try {
            reply = backend_(role, effective_prompt, request.context_slice, history);
        } catch (...) {
            out.reason_code = "backend_failed";
            out.error = "the subagent model backend raised an exception";
            return out;
        }
        if (!reply.ok) {
            out.reason_code = "backend_failed";
            out.error = reply.error.empty() ? "the subagent model backend failed" : reply.error;
            return out;
        }
        if (!reply.wants_tool) {
            out.ok = true;
            out.output = clip_bytes(reply.output, role.max_output_bytes);
            return out;
        }
        if (reply.tool.empty()) {
            history.push_back("tool request without a tool name was refused");
            continue;
        }
        if (!role.allows_tool(reply.tool)) {
            // The role manifest wins over the model: the call never executes
            // and the refusal is fed back into this slot's own history.
            history.push_back("tool " + reply.tool + " refused: not declared by role '" + role.name + "'");
            continue;
        }
        if (!tools_) {
            history.push_back("tool " + reply.tool + " refused: no tool executor is installed");
            continue;
        }
        out.tool_calls.push_back(reply.tool);
        nlohmann::json tool_result;
        try {
            tool_result = tools_(reply.tool, reply.args);
        } catch (...) {
            out.reason_code = "tool_failed";
            out.error = "the subagent tool executor raised an exception";
            return out;
        }
        history.push_back("tool " + reply.tool + " -> " + tool_result.dump());
    }
    out.reason_code = "budget_exhausted";
    out.error = "the subagent used its step budget without a final answer";
    return out;
}

} // namespace server_subagent
