#pragma once

// 1256 - subagent roles backed by a real model backend.
//
// A role is a bounded schema (preamble, tool allowlist, step budget, output
// budget), not a free-form string. One delegated turn runs in an isolated
// conversation/branch identity through `isolated_slot`, whose backend is the
// runtime's own inference path (the same loaded model or a configured CPU
// helper) - never a callback that fabricates an answer from excerpts. A tool
// call is executed only when the role declares the tool and an executor is
// installed; otherwise it is refused and the refusal is part of the history.
//
// The contract is CPU-testable: the slot logic, the role schema validation,
// the isolation identity and the budgets are deterministic; only the model
// call itself needs a loaded model.

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_subagent {

struct role_schema {
    std::string name;                 // safe component: [a-z0-9_-], 1..48
    std::string description;
    std::string system_preamble;      // role instructions prepended to the task
    std::vector<std::string> allowed_tools; // empty = the role may call no tool
    size_t max_steps = 4;              // bounded model/tool rounds
    size_t max_output_bytes = 4096;    // bounded final answer
    bool   needs_context = false;     // context_slice must be provided

    bool allows_tool(const std::string & tool) const;
    nlohmann::json to_json() const;
};

class role_registry {
public:
    role_registry(); // installs the built-in roles

    // Refuses an invalid name, bounds, tool name or a duplicate.
    bool register_role(role_schema schema, std::string * error = nullptr);
    bool resolve(const std::string & name, role_schema & out) const;
    std::vector<std::string> names() const;
    nlohmann::json list() const;

private:
    mutable std::mutex mu_;
    std::map<std::string, role_schema> roles_;
};

// What the model backend returns for one round.
struct backend_reply {
    bool        ok = false;
    std::string error;
    bool        wants_tool = false;
    std::string tool;
    nlohmann::json args = nlohmann::json::object();
    std::string output; // the final answer when wants_tool is false
};

struct delegated_request {
    std::string role;
    std::string prompt;
    std::string context_slice;
    std::string parent_conversation;
    std::string parent_branch;
    uint64_t    seq = 0;
};

struct delegated_result {
    bool        ok = false;
    std::string reason_code;   // role_unknown | prompt_required | context_required |
                               // subagent_backend_unavailable | backend_failed | tool_failed | budget_exhausted
    std::string error;
    std::string output;
    std::string conversation_id; // branch-scoped parent + /subagent/<role>/<seq>
    std::string branch_id;       // always "subagent"
    std::vector<std::string> tool_calls; // tools actually executed
    size_t      steps = 0;

    nlohmann::json to_json() const;
};

class isolated_slot {
public:
    // The runtime's own model turn. `history` holds the prior tool rounds of
    // this slot only; the caller's context is never visible here.
    using model_backend = std::function<backend_reply(const role_schema & role,
            const std::string & prompt, const std::string & context_slice,
            const std::vector<std::string> & history)>;
    using tool_executor = std::function<nlohmann::json(
            const std::string & tool, const nlohmann::json & args)>;

    void set_backend(model_backend backend);
    bool backend_available() const;
    void set_tool_executor(tool_executor executor);

    delegated_result run(const role_registry & roles, const delegated_request & request);

private:
    model_backend backend_;
    tool_executor tools_;
};

} // namespace server_subagent
