#pragma once

// Argus native tools + background task store (server-side, client-agnostic).
//
// The eight native tools are registered in the server tool registry, injected
// into every chat-completions request while the Argus feature is enabled, and
// executed by the runtime hub for any client (web UI, HUD, raw API). Background
// tasks run as native PowerShell/Python worker subprocesses supervised by this
// store; a task always has exactly one responsible owner, is completed (DoD
// met), or is paused/handoff with a checkpoint - never orphaned.

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace server_argus_native {

using json = nlohmann::json;

// Stable native tool definitions (OpenAI-style) for injection into chat
// requests. Names and schemas are the frozen contract shared with clients.
json tool_definitions();
bool is_native_tool(const std::string & name);
std::vector<std::string> native_tool_names();

// ---------------------------------------------------------------------------
// Background task store
// ---------------------------------------------------------------------------

struct task_record {
    std::string id;
    std::string title;
    std::string mission_id;
    std::string kind;          // powershell | python
    std::string script;
    std::string cwd;
    std::string owner;         // responsible agent (model reference or actor identity)
    std::string state;         // queued|running|blocked|handoff_pending|paused|completed|failed|cancelled
    std::string on_done;       // report | handoff_next
    json        criteria = json::array();
    json        origin = json::object();      // {profile_id, conversation_id, branch_id, actor}
    json        history = json::array();      // {at_ms, event, actor, detail}
    json        notifications = json::array();// {at_ms, kind, detail}
    json        inbox = json::array();        // messages sent without adoption
    json        checkpoint = json::object();  // durable resume state
    int64_t     created_ms = 0;
    int64_t     updated_ms = 0;
    int64_t     heartbeat_ms = 0;             // last observed progress
    std::optional<int64_t> exit_code;
    std::string log_path;
    std::string error;
};

using spawn_fn = std::function<bool(const task_record &, std::string & error)>;
using poll_fn = std::function<std::optional<int64_t>(const task_record &)>;
using kill_fn = std::function<void(const task_record &)>;
using log_size_fn = std::function<int64_t(const task_record &)>;
using dod_fn = std::function<bool(const task_record &, int64_t exit_code, const std::string & log_text)>;
using notify_fn = std::function<void(const task_record &, const std::string & kind, const std::string & detail)>;

class task_store {
public:
    task_store();

    // Opens (or creates) the durable store under `dir`. Running processes from
    // a previous lifetime cannot be supervised, so their tasks restart as
    // handoff_pending with a checkpoint instead of being orphaned.
    bool open(const std::string & dir, std::string & error);
    void set_process_ops(spawn_fn spawn, poll_fn poll, kill_fn kill, log_size_fn log_size);
    void set_dod_fn(dod_fn fn);
    void set_notify_fn(notify_fn fn);
    void set_watchdog_ms(int64_t ms) { watchdog_ms_ = ms > 0 ? ms : 120000; }
    int64_t watchdog_ms() const { return watchdog_ms_; }

    task_record create(task_record spec, int64_t now_ms, std::string & error);
    // Advances every task: process completion, DoD gate at step boundaries,
    // heartbeat/watchdog observation. Never kills work for a budget.
    void tick(int64_t now_ms);
    // Owner model unloaded: DoD-met tasks complete, the rest go handoff_pending.
    void owner_unloaded(const std::string & model, int64_t now_ms);
    // task_send: adopt (target_model set) or message the current owner.
    bool send(const std::string & task_id, const std::string & target_model,
              const std::string & message, const std::string & actor, int64_t now_ms, std::string & error);
    bool cancel(const std::string & task_id, const std::string & reason,
                const std::string & actor, int64_t now_ms, std::string & error);

    std::optional<task_record> get(const std::string & id) const;
    std::vector<task_record> list(const std::string & mission_id = std::string()) const;
    json to_json(const task_record & task, bool include_log_tail) const;
    json list_json(const std::string & mission_id = std::string()) const;
    std::string log_tail(const task_record & task, size_t max_bytes = 65536) const;
    std::string log_text(const task_record & task) const;

    // Default DoD: exit 0 and every criterion present in the log (case-insensitive).
    static bool default_dod(const task_record & task, int64_t exit_code, const std::string & log_text);

private:
    void transition_locked(task_record & task, const std::string & state, int64_t now_ms,
                           const std::string & event, const std::string & detail);
    void notify_locked(task_record & task, int64_t now_ms, const std::string & kind, const std::string & detail);
    void evaluate_exit_locked(task_record & task, int64_t exit_code, int64_t now_ms);
    bool persist_locked(std::string & error);
    std::string now_iso(int64_t now_ms) const;

    mutable std::mutex mutex_;
    std::string dir_;
    std::map<std::string, task_record> tasks_;
    int64_t watchdog_ms_ = 120000;
    spawn_fn spawn_;
    poll_fn poll_;
    kill_fn kill_;
    log_size_fn log_size_;
    dod_fn dod_;
    notify_fn notify_;
    std::map<std::string, int64_t> last_log_size_;
};

} // namespace server_argus_native
