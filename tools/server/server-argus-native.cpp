#include "server-argus-native.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace server_argus_native {
namespace {

std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool write_file(const std::filesystem::path & path, const std::string & content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << content;
    return static_cast<bool>(out);
}

std::string read_file(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int64_t file_size_of(const std::filesystem::path & path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? -1 : static_cast<int64_t>(size);
}

json tool_def(const char * name, const std::string & description, json parameters) {
    return {{"type", "function"},
            {"function", {{"name", name},
                          {"description", description},
                          {"parameters", std::move(parameters)}}}};
}

json object_schema(json properties, std::vector<std::string> required = {}) {
    json schema = {{"type", "object"}, {"additionalProperties", true}, {"properties", std::move(properties)}};
    if (!required.empty()) schema["required"] = required;
    return schema;
}

const char * const kNoLimits =
    " No default token/step/time limits; only explicit caller budgets apply.";

// Real subprocess backend (Windows): script file + redirected log file.
struct process_handles {
    std::mutex mutex;
    std::map<std::string, void *> handles; // HANDLE values, runtime only
};

process_handles & handles() {
    static process_handles store;
    return store;
}

bool real_spawn(const task_record & task, std::string & error) {
#ifdef _WIN32
    const auto dir = std::filesystem::u8path(task.log_path).parent_path();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string ext = task.kind == "python" ? ".py" : ".ps1";
    const auto script_path = dir / (task.id + ext);
    if (!write_file(script_path, task.script)) { error = "cannot write task script"; return false; }
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE log = CreateFileW(std::filesystem::u8path(task.log_path).c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                             &inheritable, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (log == INVALID_HANDLE_VALUE) { error = "cannot open task log"; return false; }
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ, &inheritable, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = log;
    si.hStdError = log;
    si.hStdInput = nul == INVALID_HANDLE_VALUE ? nullptr : nul;
    std::wstring cmdline;
    if (task.kind == "python") {
        cmdline = L"python.exe \"" + std::filesystem::u8path(script_path.u8string()).wstring() + L"\"";
    } else {
        cmdline = L"powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"" +
                  std::filesystem::u8path(script_path.u8string()).wstring() + L"\"";
    }
    PROCESS_INFORMATION pi{};
    const std::wstring cwd = task.cwd.empty() ? dir.wstring() : std::filesystem::u8path(task.cwd).wstring();
    const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP,
                                   nullptr, cwd.c_str(), &si, &pi);
    CloseHandle(log);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { error = "task process spawn failed (Windows error " + std::to_string(GetLastError()) + ")"; return false; }
    CloseHandle(pi.hThread);
    {
        std::lock_guard<std::mutex> lock(handles().mutex);
        handles().handles[task.id] = pi.hProcess;
    }
    return true;
#else
    (void) task; (void) error;
    error = "native task subprocesses are supported on Windows";
    return false;
#endif
}

std::optional<int64_t> real_poll(const task_record & task) {
#ifdef _WIN32
    HANDLE handle = nullptr;
    {
        std::lock_guard<std::mutex> lock(handles().mutex);
        const auto it = handles().handles.find(task.id);
        if (it == handles().handles.end()) return std::nullopt;
        handle = static_cast<HANDLE>(it->second);
    }
    if (WaitForSingleObject(handle, 0) != WAIT_OBJECT_0) return std::nullopt;
    DWORD code = 0;
    if (!GetExitCodeProcess(handle, &code)) return std::nullopt;
    {
        std::lock_guard<std::mutex> lock(handles().mutex);
        handles().handles.erase(task.id);
    }
    CloseHandle(handle);
    return static_cast<int64_t>(code);
#else
    (void) task;
    return std::nullopt;
#endif
}

void real_kill(const task_record & task) {
#ifdef _WIN32
    HANDLE handle = nullptr;
    {
        std::lock_guard<std::mutex> lock(handles().mutex);
        const auto it = handles().handles.find(task.id);
        if (it == handles().handles.end()) return;
        handle = static_cast<HANDLE>(it->second);
    }
    TerminateProcess(handle, 1);
    WaitForSingleObject(handle, 5000);
    {
        std::lock_guard<std::mutex> lock(handles().mutex);
        handles().handles.erase(task.id);
    }
    CloseHandle(handle);
#else
    (void) task;
#endif
}

} // namespace

json tool_definitions() {
    const std::string bounds_note = kNoLimits;
    return json::array({
        tool_def("argus_consult",
            ("Synchronously consult panel models (sequential roster at launcher presets) and return every "
             "member response plus a synthesis — for a second opinion, evidence review, or a fully-contextualized "
             "delegated question." + bounds_note),
            object_schema({
                {"question", {{"type", "string"}, {"description", "The question or task for the members."}}},
                {"context", {{"type", "object"}, {"description", "Seeded context: source is message|tool_result|conversation|archive_query; text carries the full seeded source, query an archive search."},
                             {"properties", {{"source", {{"type", "string"}}}, {"text", {{"type", "string"}}}, {"query", {{"type", "string"}}}}}}},
                {"models", {{"type", "array"}, {"items", {{"type", "string"}}}, {"description", "Model references; omitted = the full available panel."}}},
                {"mode", {{"type", "string"}, {"enum", {"answer", "work"}}, {"description", "answer = no member tools; work = members may execute real tools."}}},
            }, {"question"})),
        tool_def("argus_review",
            ("Synchronously have panel members verify a subject (message, tool result, archive reference, or "
             "mission) against criteria with real tools where needed, returning a verdict per criterion plus all "
             "member responses." + bounds_note),
            object_schema({
                {"subject", {{"type", "object"}, {"description", "kind: message|tool_result|archive_ref|mission; ref or text carries the subject."},
                             {"properties", {{"kind", {{"type", "string"}}}, {"ref", {{"type", "string"}}}, {"text", {{"type", "string"}}}}}}},
                {"criteria", {{"type", "array"}, {"items", {{"type", "string"}}}}},
                {"models", {{"type", "array"}, {"items", {{"type", "string"}}}}},
            }, {"subject"})),
        tool_def("argus_mission_start",
            ("Start an asynchronous Argus mission with the given model roster and optional acceptance criteria. "
             "Returns immediately with the mission id; completion notifications carry the full member transcripts." + bounds_note),
            object_schema({
                {"goal", {{"type", "string"}}},
                {"models", {{"type", "array"}, {"items", {{"type", "string"}}}}},
                {"criteria", {{"type", "array"}, {"items", {{"type", "string"}}}}},
                {"parent_id", {{"type", "string"}}},
            }, {"goal", "models"})),
        tool_def("argus_mission_transcript",
            "Return the full transcripts of a mission or one member: exact prompt sent, tool activity, response, usage and tokens. No truncation.",
            object_schema({
                {"mission_id", {{"type", "string"}}},
                {"model", {{"type", "string"}}},
            }, {"mission_id"})),
        tool_def("task_create",
            ("Create a background task running in a native PowerShell/Python worker subprocess with streamed "
             "logs. The creating agent owns it until it completes, is adopted via task_send, or its DoD is met." + bounds_note),
            object_schema({
                {"command", {{"type", "object"}, {"description", "kind: powershell|python; script; optional cwd."},
                             {"properties", {{"kind", {{"type", "string"}}}, {"script", {{"type", "string"}}}, {"cwd", {{"type", "string"}}}}}}},
                {"title", {{"type", "string"}}},
                {"mission_id", {{"type", "string"}}},
                {"on_done", {{"type", "string"}, {"enum", {"report", "handoff_next"}}}},
            }, {"command", "title"})),
        tool_def("task_send",
            "Send a message to a background task and optionally adopt it (target_model) when its owner is gone or handing off. Adoption is journaled.",
            object_schema({
                {"task_id", {{"type", "string"}}},
                {"target_model", {{"type", "string"}}},
                {"message", {{"type", "string"}}},
            }, {"task_id", "message"})),
        tool_def("task_list",
            "List background tasks, optionally filtered by mission, with state and owner.",
            object_schema({{"mission_id", {{"type", "string"}}}})),
        tool_def("task_cancel",
            "Cancel a background task (terminates its worker subprocess) with a recorded reason.",
            object_schema({
                {"task_id", {{"type", "string"}}},
                {"reason", {{"type", "string"}}},
            }, {"task_id", "reason"})),
        tool_def("task_result",
            "Return one background task's status, log tail, artifacts, owner and history.",
            object_schema({{"task_id", {{"type", "string"}}}}, {"task_id"})),
    });
}

bool is_native_tool(const std::string & name) {
    static const std::vector<std::string> names = {
        "argus_consult", "argus_review", "argus_mission_start", "argus_mission_transcript",
        "task_create", "task_send", "task_list", "task_cancel", "task_result",
    };
    return std::find(names.begin(), names.end(), name) != names.end();
}

std::vector<std::string> native_tool_names() {
    return {"argus_consult", "argus_review", "argus_mission_start", "argus_mission_transcript",
            "task_create", "task_send", "task_list", "task_cancel", "task_result"};
}

// ---------------------------------------------------------------------------
// task_store
// ---------------------------------------------------------------------------

task_store::task_store()
    : spawn_(real_spawn), poll_(real_poll), kill_(real_kill),
      log_size_([](const task_record & task) { return file_size_of(task.log_path); }),
      dod_([](const task_record & task, int64_t exit_code, const std::string & log) {
          return default_dod(task, exit_code, log);
      }) {}

void task_store::set_process_ops(spawn_fn spawn, poll_fn poll, kill_fn kill, log_size_fn log_size) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (spawn) spawn_ = std::move(spawn);
    if (poll) poll_ = std::move(poll);
    if (kill) kill_ = std::move(kill);
    if (log_size) log_size_ = std::move(log_size);
}

void task_store::set_dod_fn(dod_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (fn) dod_ = std::move(fn);
}

void task_store::set_notify_fn(notify_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    notify_ = std::move(fn);
}

bool task_store::open(const std::string & dir, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    dir_ = dir;
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    const std::filesystem::path path = std::filesystem::u8path(dir_) / "argus-tasks.json";
    if (std::filesystem::exists(path)) {
        json parsed = json::parse(read_file(path), nullptr, false);
        if (!parsed.is_object() || !parsed.contains("tasks") || !parsed.at("tasks").is_array()) {
            error = "argus task store is malformed";
            return false;
        }
        for (const auto & item : parsed.at("tasks")) {
            task_record task;
            task.id = item.value("id", std::string());
            task.title = item.value("title", std::string());
            task.mission_id = item.value("mission_id", std::string());
            task.kind = item.value("kind", std::string("powershell"));
            task.script = item.value("script", std::string());
            task.cwd = item.value("cwd", std::string());
            task.owner = item.value("owner", std::string());
            task.state = item.value("state", std::string("queued"));
            task.on_done = item.value("on_done", std::string("report"));
            task.criteria = item.value("criteria", json::array());
            task.origin = item.value("origin", json::object());
            task.history = item.value("history", json::array());
            task.notifications = item.value("notifications", json::array());
            task.inbox = item.value("inbox", json::array());
            task.checkpoint = item.value("checkpoint", json::object());
            task.created_ms = item.value("created_ms", int64_t(0));
            task.updated_ms = item.value("updated_ms", int64_t(0));
            task.heartbeat_ms = item.value("heartbeat_ms", int64_t(0));
            if (item.contains("exit_code") && item.at("exit_code").is_number_integer())
                task.exit_code = item.at("exit_code").get<int64_t>();
            task.log_path = item.value("log_path", std::string());
            task.error = item.value("error", std::string());
            if (task.id.empty()) continue;
            // A process from a previous lifetime is unsupervised: hand off with
            // a checkpoint rather than orphaning the task.
            if (task.state == "running" || task.state == "blocked" || task.state == "queued") {
                task.state = "handoff_pending";
                task.checkpoint["restart"] = "previous process unsupervised; awaiting adoption";
                task.history.push_back({{"at_ms", task.updated_ms}, {"event", "restart_handoff"},
                                        {"actor", "task_store"}, {"detail", "store reopened"}});
            }
            tasks_[task.id] = task;
        }
    }
    return true;
}

bool task_store::persist_locked(std::string & error) {
    if (dir_.empty()) return true;
    json tasks = json::array();
    for (const auto & entry : tasks_) tasks.push_back(to_json(entry.second, false));
    const std::filesystem::path path = std::filesystem::u8path(dir_) / "argus-tasks.json";
    const std::filesystem::path tmp = std::filesystem::u8path(dir_) / "argus-tasks.json.tmp";
    if (!write_file(tmp, json{{"schema", 1}, {"tasks", tasks}}.dump())) {
        error = "cannot persist argus task store";
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) { error = "cannot persist argus task store: " + ec.message(); return false; }
    return true;
}

void task_store::transition_locked(task_record & task, const std::string & state, int64_t now_ms,
                                   const std::string & event, const std::string & detail) {
    task.state = state;
    task.updated_ms = now_ms;
    task.history.push_back({{"at_ms", now_ms}, {"event", event}, {"actor", task.owner}, {"detail", detail}});
}

void task_store::notify_locked(task_record & task, int64_t now_ms, const std::string & kind, const std::string & detail) {
    task.notifications.push_back({{"at_ms", now_ms}, {"kind", kind}, {"detail", detail}, {"owner", task.owner}});
    if (notify_) {
        const auto copy = task;
        notify_(copy, kind, detail);
    }
}

bool task_store::default_dod(const task_record & task, int64_t exit_code, const std::string & log_text) {
    if (exit_code != 0) return false;
    const std::string haystack = lower_ascii(log_text);
    if (task.criteria.is_array()) {
        for (const auto & criterion : task.criteria) {
            if (!criterion.is_string()) continue;
            if (haystack.find(lower_ascii(criterion.get<std::string>())) == std::string::npos) return false;
        }
    }
    return true;
}

task_record task_store::create(task_record spec, int64_t now_ms, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (spec.kind != "powershell" && spec.kind != "python") { error = "task command kind must be powershell or python"; return {}; }
    if (spec.script.empty()) { error = "task command script is required"; return {}; }
    if (spec.title.empty()) { error = "task title is required"; return {}; }
    static int64_t serial = 0;
    spec.id = "task-" + std::to_string(now_ms) + "-" + std::to_string(++serial);
    spec.state = "queued";
    spec.created_ms = spec.updated_ms = spec.heartbeat_ms = now_ms;
    spec.on_done = spec.on_done == "handoff_next" ? "handoff_next" : "report";
    const auto task_dir = std::filesystem::u8path(dir_) / "tasks" / spec.id;
    std::error_code ec;
    std::filesystem::create_directories(task_dir, ec);
    spec.log_path = (task_dir / "output.log").u8string();
    spec.history.push_back({{"at_ms", now_ms}, {"event", "created"}, {"actor", spec.owner}, {"detail", spec.title}});
    tasks_[spec.id] = spec;
    task_record & stored = tasks_[spec.id];
    std::string spawn_error;
    if (!spawn_(stored, spawn_error)) {
        stored.error = spawn_error;
        transition_locked(stored, "failed", now_ms, "spawn_failed", spawn_error);
        persist_locked(error);
        return stored;
    }
    transition_locked(stored, "running", now_ms, "started", "worker subprocess spawned");
    last_log_size_[stored.id] = 0;
    persist_locked(error);
    return stored;
}

void task_store::evaluate_exit_locked(task_record & task, int64_t exit_code, int64_t now_ms) {
    task.exit_code = exit_code;
    const std::string log = log_text(task);
    const bool dod_met = dod_ && dod_(task, exit_code, log);
    task.checkpoint = {{"exit_code", exit_code}, {"dod_met", dod_met},
                       {"log_bytes", static_cast<int64_t>(log.size())}, {"at_ms", now_ms}};
    if (task.state == "handoff_pending") {
        if (dod_met) {
            transition_locked(task, "completed", now_ms, "completed",
                              "process exited " + std::to_string(exit_code) + " and DoD met while awaiting adoption");
            notify_locked(task, now_ms, "completed", "task completed while handoff was pending");
        } else {
            transition_locked(task, "paused", now_ms, "paused_at_boundary",
                              "process exited " + std::to_string(exit_code) + " before adoption; checkpointed");
            notify_locked(task, now_ms, "paused", "task paused at a step boundary with a checkpoint");
        }
        return;
    }
    if (exit_code != 0) {
        transition_locked(task, "failed", now_ms, "failed",
                          "worker exited " + std::to_string(exit_code));
        notify_locked(task, now_ms, "failed", "task worker exited " + std::to_string(exit_code));
    } else if (dod_met) {
        transition_locked(task, "completed", now_ms, "completed", "worker exited 0 and DoD met");
        notify_locked(task, now_ms, "completed", "task completed");
    } else {
        transition_locked(task, "blocked", now_ms, "dod_unmet",
                          "worker exited 0 but the definition of done is unmet");
        notify_locked(task, now_ms, "blocked_dod", "task finished but DoD criteria are unmet; owner action required");
    }
}

void task_store::tick(int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string error;
    bool changed = false;
    for (auto & entry : tasks_) {
        task_record & task = entry.second;
        if (task.state != "running" && task.state != "blocked" && task.state != "handoff_pending") continue;
        // A paused task adopted after its process already exited re-evaluates
        // the stored exit code at this step boundary (poll handles are gone).
        if (task.state == "running" && task.exit_code.has_value()) {
            evaluate_exit_locked(task, *task.exit_code, now_ms);
            changed = true;
            continue;
        }
        if (const auto exit_code = poll_ ? poll_(task) : std::nullopt) {
            evaluate_exit_locked(task, *exit_code, now_ms);
            changed = true;
            continue;
        }
        // Heartbeat: log growth counts as progress.
        const int64_t size = log_size_ ? log_size_(task) : -1;
        if (size > last_log_size_[task.id]) {
            last_log_size_[task.id] = size;
            task.heartbeat_ms = now_ms;
        }
        // Watchdog is observation-only: mark blocked and notify; never kill.
        if (task.state == "running" && now_ms - task.heartbeat_ms > watchdog_ms_) {
            transition_locked(task, "blocked", now_ms, "watchdog_blocked",
                              "no progress for " + std::to_string(now_ms - task.heartbeat_ms) + " ms");
            notify_locked(task, now_ms, "blocked_watchdog",
                          "task made no progress within the heartbeat window; owner notified");
            changed = true;
        }
    }
    if (changed) persist_locked(error);
}

void task_store::owner_unloaded(const std::string & model, int64_t now_ms) {
    if (model.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    std::string error;
    bool changed = false;
    for (auto & entry : tasks_) {
        task_record & task = entry.second;
        if (task.owner != model) continue;
        if (task.state != "running" && task.state != "blocked" && task.state != "queued") continue;
        // DoD already satisfied by a finished process completes instead of orphaning.
        if (task.exit_code.has_value() && dod_ && dod_(task, *task.exit_code, log_text(task))) {
            transition_locked(task, "completed", now_ms, "completed",
                              "DoD met before owner unload (" + model + ")");
            notify_locked(task, now_ms, "completed", "task completed at owner unload (DoD met)");
        } else {
            transition_locked(task, "handoff_pending", now_ms, "owner_unloaded",
                              "owner model " + model + " unloaded; awaiting adoption");
            notify_locked(task, now_ms, "handoff_pending",
                          "owner unloaded; task awaits adoption by the next panel model");
        }
        changed = true;
    }
    if (changed) persist_locked(error);
}

bool task_store::send(const std::string & task_id, const std::string & target_model,
                      const std::string & message, const std::string & actor, int64_t now_ms, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = tasks_.find(task_id);
    if (it == tasks_.end()) { error = "unknown task: " + task_id; return false; }
    task_record & task = it->second;
    if (message.empty()) { error = "task_send message is required"; return false; }
    if (task.state == "completed" || task.state == "failed" || task.state == "cancelled") {
        error = "task is already " + task.state;
        return false;
    }
    if (!target_model.empty()) {
        const std::string previous = task.owner;
        task.owner = target_model;
        task.inbox.push_back({{"at_ms", now_ms}, {"from", actor}, {"message", message}});
        task.history.push_back({{"at_ms", now_ms}, {"event", "adopted"}, {"actor", actor},
                                {"detail", previous + " -> " + target_model + ": " + message}});
        if (task.state == "handoff_pending" || task.state == "paused" || task.state == "blocked") {
            task.state = "running";
            task.heartbeat_ms = now_ms;
            task.updated_ms = now_ms;
        }
        persist_locked(error);
        return true;
    }
    task.inbox.push_back({{"at_ms", now_ms}, {"from", actor}, {"message", message}});
    task.history.push_back({{"at_ms", now_ms}, {"event", "message"}, {"actor", actor}, {"detail", message}});
    task.updated_ms = now_ms;
    persist_locked(error);
    return true;
}

bool task_store::cancel(const std::string & task_id, const std::string & reason,
                        const std::string & actor, int64_t now_ms, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = tasks_.find(task_id);
    if (it == tasks_.end()) { error = "unknown task: " + task_id; return false; }
    task_record & task = it->second;
    if (task.state == "completed" || task.state == "failed" || task.state == "cancelled") {
        error = "task is already " + task.state;
        return false;
    }
    if (kill_) kill_(task);
    task.history.push_back({{"at_ms", now_ms}, {"event", "cancelled"}, {"actor", actor}, {"detail", reason}});
    transition_locked(task, "cancelled", now_ms, "cancelled", reason);
    persist_locked(error);
    return true;
}

std::optional<task_record> task_store::get(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = tasks_.find(id);
    if (it == tasks_.end()) return std::nullopt;
    return it->second;
}

std::vector<task_record> task_store::list(const std::string & mission_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<task_record> out;
    for (const auto & entry : tasks_) {
        if (!mission_id.empty() && entry.second.mission_id != mission_id) continue;
        out.push_back(entry.second);
    }
    return out;
}

std::string task_store::log_text(const task_record & task) const {
    if (task.log_path.empty()) return {};
    return read_file(std::filesystem::u8path(task.log_path));
}

std::string task_store::log_tail(const task_record & task, size_t max_bytes) const {
    std::string text = log_text(task);
    if (text.size() > max_bytes) text = text.substr(text.size() - max_bytes);
    return text;
}

json task_store::to_json(const task_record & task, bool include_log_tail) const {
    json out = {{"task_id", task.id}, {"id", task.id}, {"title", task.title},
                {"mission_id", task.mission_id}, {"kind", task.kind}, {"cwd", task.cwd},
                {"owner", task.owner}, {"state", task.state}, {"on_done", task.on_done},
                {"criteria", task.criteria}, {"origin", task.origin},
                {"history", task.history}, {"notifications", task.notifications},
                {"inbox", task.inbox}, {"checkpoint", task.checkpoint},
                {"created_ms", task.created_ms}, {"updated_ms", task.updated_ms},
                {"heartbeat_ms", task.heartbeat_ms}, {"log_path", task.log_path},
                {"error", task.error}};
    if (task.exit_code.has_value()) out["exit_code"] = *task.exit_code;
    if (include_log_tail) out["log_tail"] = log_tail(task);
    return out;
}

json task_store::list_json(const std::string & mission_id) const {
    json out = json::array();
    for (const auto & task : list(mission_id)) out.push_back(to_json(task, true));
    return out;
}

} // namespace server_argus_native
