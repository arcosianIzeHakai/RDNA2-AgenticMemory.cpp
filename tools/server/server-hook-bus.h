#pragma once

// 1177 - user-scriptable hook bus.
//
// Hooks are declared per event (pre_tool, post_tool, pre_compaction, on_loop,
// on_snapshot), opt-in per hook, and executed as a bounded child process with
// a timeout, a confined working directory, a scrubbed environment and capped
// output. Every hook receives one JSON payload on stdin and must answer with a
// JSON object on stdout: {"decision":"allow"} or {"decision":"deny","reason":...}.
//
// Failure policy is closed: a disabled hook never runs, and a hook that times
// out, exits non-zero, writes malformed output or answers anything other than
// an explicit allow refuses the guarded action. Hooks can only refuse; they
// never grant a capability the runtime would not otherwise have.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace server_hook_bus {

enum class event {
    pre_tool,
    post_tool,
    pre_compaction,
    on_loop,
    on_snapshot,
};

const char * event_name(event ev);
bool parse_event(const std::string & name, event & out);

struct hook_spec {
    std::string              id;
    event                    ev        = event::pre_tool;
    // Opt-in: a hook is never executed unless enabled is explicitly true.
    bool                     enabled   = false;
    // argv form. argv[0] is an executable file (absolute or resolved on PATH);
    // there is no shell, so no argument is ever re-parsed.
    std::vector<std::string> command;
    // Must resolve inside the configured workspace root.
    std::string              cwd;
    uint32_t                 timeout_ms       = 2000;
    size_t                   max_output_bytes = 16 * 1024;

    nlohmann::json to_json() const;
};

struct exec_result {
    bool        ok          = false;
    bool        timed_out   = false;
    int         exit_code   = -1;
    std::string stdout_text;
    std::string stderr_text;
    std::string error;
    double      elapsed_ms  = 0.0;
};

// One bounded invocation. Exposed for tests and for callers that need the raw
// receipt; the bus uses the same path.
exec_result run_bounded_command(
        const std::vector<std::string> & argv,
        const std::string & cwd,
        const std::string & stdin_data,
        uint32_t timeout_ms,
        size_t max_output_bytes);

struct hook_decision {
    bool        allow   = true;
    bool        ran     = false;
    std::string hook_id;
    std::string reason;
    int         exit_code = 0;
};

struct event_record {
    event       ev = event::pre_tool;
    std::string hook_id;
    bool        ran = false;
    bool        allow = true;
    int         exit_code = 0;
    double      elapsed_ms = 0.0;
    std::string reason;
    int64_t     at_ms = 0;

    nlohmann::json to_json() const;
};

class bus {
public:
    explicit bus(size_t max_events = 256);

    // Anchors the sandbox: hook cwd values must resolve inside this root.
    void set_workspace_root(const std::string & root);
    const std::string & workspace_root() const { return workspace_root_; }

    // Executor bounds read from the hook_bus feature config. Registration
    // clamps every spec to them and refuses a new hook past max_hooks.
    struct limits {
        size_t   max_hooks        = 32;
        uint32_t max_timeout_ms   = 30000;
        size_t   max_output_bytes = 64 * 1024;
    };
    void set_limits(const limits & value);
    limits get_limits() const;

    // Validates the spec (unique id, argv, confined cwd, clamped bounds) and
    // stores it. Re-registering an existing id replaces it.
    bool register_hook(const hook_spec & spec, std::string * error = nullptr);
    bool remove_hook(const std::string & id);
    bool set_enabled(const std::string & id, bool enabled, std::string * error = nullptr);
    std::vector<hook_spec> hooks() const;
    std::vector<hook_spec> hooks_for(event ev) const;

    // Runs every enabled hook for the event in registration order. Stops at
    // the first refusal. `payload` is merged into the envelope under "data".
    hook_decision run(event ev, const nlohmann::json & payload = nlohmann::json::object());

    // Bypasses the bus for one hook: runs it even when disabled (used by the
    // /v1/runtime op's explicit "test" action). The decision is still closed.
    hook_decision run_one(const std::string & id, const nlohmann::json & payload = nlohmann::json::object());

    std::vector<event_record> recent_events(size_t limit = 32) const;
    nlohmann::json status() const;

private:
    bool run_hook_locked(const hook_spec & spec, const nlohmann::json & payload, hook_decision & out);

    mutable std::mutex mu_;
    std::string workspace_root_;
    std::vector<hook_spec> hooks_;
    std::deque<event_record> events_;
    size_t max_events_ = 256;
    limits limits_;
    uint64_t runs_ = 0;
    uint64_t denials_ = 0;
};

} // namespace server_hook_bus
