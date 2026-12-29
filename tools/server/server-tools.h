#pragma once

#include "server-common.h"
#include "server-http.h"
#include "server-queue.h"
#include "server-mcp.h"

#include "nlohmann/json.hpp"

#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>

struct server_tool {
    std::string name;
    std::string display_name;
    bool permission_write = false;
    bool support_stream = false; // if true, output can be streamed
    bool uses_cwd = false;       // if true, the tool resolves paths and runs against the working directory

    virtual ~server_tool() = default;
    virtual json get_definition() const = 0;
    virtual std::string type() const { return "server"; }
    // Optional UI grouping label carried in the /tools listing (additive;
    // empty groups omit the field entirely).
    virtual std::string group() const { return {}; }

    struct stream {
        server_response & qr;
        int id;
        std::function<bool()> alive;
        void push(const std::string & chunk);
        void push_data(const json & data);
    };
    // should_stop: true once the caller stopped waiting, e.g. the client dropped the connection; a null should_stop means "never stop"
    virtual json invoke(json params, stream * st = nullptr, const std::function<bool()> & should_stop = nullptr) const = 0;

    virtual json to_json() const;
};

struct server_tools_runtime; // impl detail, defined in server-tools.cpp
struct tools_tasks;         // impl detail, defined in server-tools.cpp

// Narrow deterministic seams shared with the server-component tests. These
// exercise the same MCP preflight and raw-wire parameter extraction used by
// the HTTP dispatcher without starting an MCP subprocess.
bool server_tools_mcp_preflight(const server_mcp_tool_def & def, const json & params, json & receipt);
bool server_tools_extract_raw_params(const std::string & body, std::string & raw_params);

// Lane D - POST /tools call_id dedupe receipts. A call_id the client scopes
// to (profile, conversation, branch, tool, params) executes once; a repeat
// returns the first outcome verbatim (success OR failure) with the
// x-llama-tool-early: hit header. Bounded FIFO store.
struct ServerToolCallReceipt {
    int         status = 0;
    std::string data;
};

class ServerToolCallDedupeStore {
public:
    bool   lookup(const std::string & key, ServerToolCallReceipt & out) const;
    void   store(const std::string & key, int status, std::string data);
    size_t size() const;
    void   clear();

private:
    static constexpr size_t kCapacity = 512;
    mutable std::mutex                     mu_;
    std::map<std::string, ServerToolCallReceipt> by_key_;
    std::deque<std::string>                order_;
};

// Trusted /tools scope propagation for extended-runtime tools. The HTTP
// handler resolves profile/conversation/branch from headers/body (never
// from model tool arguments), erases every client-supplied scope key from
// params, and only AFTER schema coercion injects these server-owned keys
// for extended-runtime tools. Ordinary/background tools keep their legacy
// params["conversation_id"] background-task identity untouched. The
// extended adapter resolves trusted keys first, falls back to legacy
// params fields, and strips all routing fields before hub execution.
namespace server_tool_scope {
inline constexpr const char * k_profile_id      = "__llama_profile_id";
inline constexpr const char * k_conversation_id = "__llama_conversation_id";
inline constexpr const char * k_branch_id       = "__llama_branch_id";
// Templated on the JSON object type: this header's `json` is common_json,
// while server-tools.cpp dispatch works in nlohmann::json.
template <typename J> void erase_client_scope(J & params) {
    if (!params.is_object()) return;
    for (const char * key : {"profile_id", "conversation_id", "branch_id"}) params.erase(key);
    params.erase(k_profile_id);
    params.erase(k_conversation_id);
    params.erase(k_branch_id);
}
template <typename J>
void inject_trusted(J & params, const std::string & profile_id,
                    const std::string & conversation_id, const std::string & branch_id) {
    if (!params.is_object()) return;
    params[k_profile_id]      = profile_id;
    params[k_conversation_id] = conversation_id;
    params[k_branch_id]       = branch_id;
}
template <typename J>
std::string trusted_value(const J & params, const char * trusted, const char * legacy,
                          const char * fallback) {
    if (params.is_object()) {
        if (params.contains(trusted) && params.at(trusted).is_string() &&
                !params.at(trusted).template get<std::string>().empty())
            return params.at(trusted).template get<std::string>();
        if (params.contains(legacy) && params.at(legacy).is_string())
            return params.at(legacy).template get<std::string>();
    }
    return fallback;
}
template <typename J> void strip_routing_fields(J & params) {
    erase_client_scope(params);
    if (!params.is_object()) return;
    params.erase("cwd");
    params.erase("runtime");
    params.erase("resp_type");
}
} // namespace server_tool_scope

std::string server_tool_call_dedupe_key(const std::string & profile_id,
                                        const std::string & conversation_id,
                                        const std::string & branch_id,
                                        const std::string & tool_name,
                                        const std::string & call_id,
                                        const std::string & params_dump);

// Native code execution (code_exec tool). The plan validates the source before
// any process exists and carries the exact interpreter invocation; the code is
// always delivered on stdin, never on the command line.
struct code_exec_plan {
    std::string              language;
    std::vector<std::string> args;
    std::string              stdin_data;
    std::string              cwd;
    int                      timeout_secs = 10;
    size_t                   max_output = 0;
    int                      repair_attempt = 0;
    // 1167 - the bounded preflight rewrite loop: what changed and why.
    bool                     repaired = false;
    std::vector<std::string> repairs;
};
bool server_tools_code_exec_plan(const json & params, code_exec_plan & plan, std::string & error);
// 1167 - one mechanical rewrite stage for a rejected candidate. `stage` is the
// attempt index (0-2); `defect_code` is the repair hint's classification.
// Returns true only when the source changed; the caller re-validates.
bool server_tools_code_exec_rewrite(const std::string & language, const std::string & source,
        const std::string & defect_code, int stage, std::string & out);
// 1167 - bounded repair lifecycle for a failed run: classify the interpreter
// failure (syntax, name, import, timeout, unavailable...), decide whether a
// corrected candidate may retry, and echo the attempt budget the next plan
// reads back through `repair_attempt`.
json server_tools_code_exec_repair_hint(
        const std::string & language, int exit_code, bool timed_out,
        const std::string & output, int attempt);
// Runs one prepared plan through the same subprocess backend as the live tool
// and returns its receipt: language, exit code, timeout flag, bounded output,
// duration and source hash.
json server_tools_code_exec_run(const code_exec_plan & plan,
        const std::function<bool(const std::string &)> & on_chunk = nullptr,
        const std::function<bool()> & should_stop = nullptr);

struct server_tools {
    std::vector<std::unique_ptr<server_tool>> tools;

    // for streaming
    server_response queue_res;
    std::atomic<int> res_id{0};

    // set when --tools-runtime is configured; routes every tool call through an isolate
    std::unique_ptr<server_tools_runtime> runtime;

    // background tasks started by exec_shell_command, stopped with everything they started when this is destroyed
    std::unique_ptr<tools_tasks> tasks;

    void setup(const std::vector<std::string> & enabled_tools,
               server_mcp & mcp_mgr,
               const std::string & tools_runtime);

    // Invokes one built-in tool by name. Used by the streaming early dispatch
    // executor (1178); the registry is immutable after setup(), so this is
    // safe to call from a dispatcher worker thread.
    nlohmann::json invoke_tool(const std::string & name, const nlohmann::json & params);

    // Trusted host scope for native read-only macro steps. Arguments cannot
    // override this context. Host capability/broker/hook checks precede this API.
    struct read_only_scope {
        std::string profile_id;
        std::string conversation_id;
        std::string branch_id;
        std::string working_directory;
    };
    // Returns the exact current built-in definition even when its arguments
    // fail validation. No coercion, execution, or registry mutation occurs.
    bool preflight_read_only(const read_only_scope & scope, const std::string & name, const nlohmann::json & params,
            nlohmann::json & definition, std::string & error) const;
    // Invokes the ordinary nonstreaming /tools handler exactly once. Returns
    // its untouched body/status/headers, including any replay receipt envelope.
    server_http_res_ptr invoke_read_only_scoped(const read_only_scope & scope,
            const std::string & name, const nlohmann::json & params,
            const std::function<bool()> & should_stop = {});

    server_http_context::handler_t handle_get;
    server_http_context::handler_t handle_post;
    server_http_context::handler_t handle_tasks_events; // GET    /tools/tasks/events?conv_ids=a,b
    server_http_context::handler_t handle_tasks_create; // POST   /tools/tasks {"conv_id": c, "from_exec_id": n}
    server_http_context::handler_t handle_tasks_output; // GET    /tools/tasks/output?conv_id=c&id=n&from=offset
    server_http_context::handler_t handle_tasks_stop;   // DELETE /tools/tasks?conv_id=c&id=n

    server_tools();
    ~server_tools();
    // Only the registry bound by the server host owns runtime callbacks.
    void mark_runtime_dispatch_owner() { runtime_dispatch_owner = true; }

private:
    bool runtime_dispatch_owner = false;
    void setup_tasks_routes();
};
