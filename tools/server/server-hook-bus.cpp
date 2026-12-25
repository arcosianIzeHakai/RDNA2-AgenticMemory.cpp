#include "server-hook-bus.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <csignal>
#    include <fcntl.h>
#    include <poll.h>
#    include <sys/types.h>
#    include <sys/wait.h>
#    include <unistd.h>
#endif

namespace server_hook_bus {
namespace fs = std::filesystem;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string to_lower(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool path_inside(const std::string & root_norm, const std::string & target_norm) {
    if (root_norm.empty()) return false;
    std::string root = to_lower(root_norm);
    std::string target = to_lower(target_norm);
    while (root.size() > 1 && (root.back() == '/' || root.back() == '\\')) root.pop_back();
    if (target == root) return true;
    root.push_back('\\');
    return target.rfind(root, 0) == 0;
}

std::string normalize_slashes(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

// Resolves argv[0] to an existing executable. A bare name is searched on PATH
// (with the platform's executable suffix on Windows); a path with a separator
// must exist directly.
bool resolve_executable(const std::string & name, std::string & out, std::string & error) {
    std::error_code ec;
    const bool has_separator = name.find('/') != std::string::npos || name.find('\\') != std::string::npos;
    if (has_separator) {
        fs::path p(name);
        if (!fs::exists(p, ec) || fs::is_directory(p, ec)) {
            error = "executable not found: " + name;
            return false;
        }
        out = fs::weakly_canonical(p, ec).string();
        return true;
    }
    const char * path_env = std::getenv("PATH");
    std::string path = path_env ? path_env : "";
    size_t start = 0;
    while (start <= path.size()) {
        size_t end = path.find(';', start);
#if !defined(_WIN32)
        end = path.find(':', start);
#endif
        std::string dir = path.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!dir.empty()) {
            fs::path candidate = fs::path(dir) / name;
#if defined(_WIN32)
            if (!candidate.has_extension()) candidate += ".exe";
#endif
            if (fs::exists(candidate, ec) && !fs::is_directory(candidate, ec)) {
                out = candidate.string();
                return true;
            }
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    error = "executable not found on PATH: " + name;
    return false;
}

#if defined(_WIN32)

std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring out(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &out[0], len);
    return out;
}

std::string wide_to_utf8(const std::wstring & w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &out[0], len, nullptr, nullptr);
    return out;
}

std::wstring quote_win32_arg(const std::wstring & arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    for (size_t i = 0; i < arg.size(); ++i) {
        size_t backslashes = 0;
        while (i < arg.size() && arg[i] == L'\\') { ++backslashes; ++i; }
        if (i == arg.size()) {
            out.append(backslashes * 2, L'\\');
            break;
        } else if (arg[i] == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back(L'"');
    return out;
}

// One argv element never goes through a shell, so there is nothing to
// interpolate; this only rejects NUL bytes which cannot be represented.
bool argv_is_representable(const std::vector<std::string> & argv) {
    for (const auto & a : argv) {
        if (a.find('\0') != std::string::npos) return false;
    }
    return !argv.empty();
}

exec_result run_windows(const std::vector<std::string> & argv,
        const std::string & cwd, const std::string & stdin_data,
        uint32_t timeout_ms, size_t max_output_bytes) {
    exec_result res;
    const auto started = std::chrono::steady_clock::now();

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE in_read = nullptr, in_write = nullptr;
    HANDLE out_read = nullptr, out_write = nullptr;
    HANDLE err_read = nullptr, err_write = nullptr;
    if (!CreatePipe(&in_read, &in_write, &sa, 0) ||
            !CreatePipe(&out_read, &out_write, &sa, 0) ||
            !CreatePipe(&err_read, &err_write, &sa, 0)) {
        for (HANDLE h : {in_read, in_write, out_read, out_write, err_read, err_write}) {
            if (h) CloseHandle(h);
        }
        res.error = "CreatePipe failed";
        return res;
    }
    SetHandleInformation(in_write, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);

    std::wstring cmdline = quote_win32_arg(utf8_to_wide(argv[0]));
    for (size_t i = 1; i < argv.size(); ++i) {
        cmdline.push_back(L' ');
        cmdline.append(quote_win32_arg(utf8_to_wide(argv[i])));
    }
    std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = in_read;
    si.hStdOutput = out_write;
    si.hStdError = err_write;

    // Scrubbed environment: the child gets the system essentials only.
    std::string env_block;
    auto add_env = [&](const std::string & k, const std::string & v) {
        if (v.empty()) return;
        env_block += k + "=" + v;
        env_block.push_back('\0');
    };
    add_env("SystemRoot", [] {
        char buf[MAX_PATH] = {};
        const UINT n = GetWindowsDirectoryA(buf, MAX_PATH);
        return n > 0 && n < MAX_PATH ? std::string(buf) : std::string("C:\\Windows");
    }());
    add_env("PATH", std::getenv("PATH") ? std::getenv("PATH") : "");
    add_env("TEMP", std::getenv("TEMP") ? std::getenv("TEMP") : "");
    add_env("TMP", std::getenv("TMP") ? std::getenv("TMP") : "");
    env_block.push_back('\0');

    PROCESS_INFORMATION pi{};
    std::wstring wdir = utf8_to_wide(cwd);
    const BOOL created = CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED, env_block.data(),
            wdir.empty() ? nullptr : wdir.c_str(), &si, &pi);
    CloseHandle(in_read);
    CloseHandle(out_write);
    CloseHandle(err_write);
    if (!created) {
        CloseHandle(in_write);
        CloseHandle(out_read);
        CloseHandle(err_read);
        res.error = "CreateProcessW failed: " + std::to_string(GetLastError());
        return res;
    }

    // The job object owns the whole process tree: a timeout kills every child
    // and UI restrictions prevent desktop/clipboard/global-atom interaction.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
        ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
            JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
            JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
            JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
        SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof(ui));
        if (!AssignProcessToJobObject(job, pi.hProcess)) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(job);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            CloseHandle(in_write);
            CloseHandle(out_read);
            CloseHandle(err_read);
            res.error = "AssignProcessToJobObject failed: " + std::to_string(GetLastError());
            return res;
        }
    }
    ResumeThread(pi.hThread);

    std::thread input_thread([&] {
        size_t written = 0;
        while (written < stdin_data.size()) {
            DWORD n = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(stdin_data.size() - written, 8192));
            if (!WriteFile(in_write, stdin_data.data() + written, chunk, &n, nullptr) || n == 0) break;
            written += n;
        }
        CloseHandle(in_write);
    });

    auto read_thread = [&](HANDLE h, std::string * dst) {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(h, buf, sizeof(buf), &n, nullptr) && n > 0) {
            if (dst->size() < max_output_bytes) {
                const size_t room = max_output_bytes - dst->size();
                dst->append(buf, buf + std::min<size_t>(n, room));
            }
        }
    };
    std::thread out_thread(read_thread, out_read, &res.stdout_text);
    std::thread err_thread(read_thread, err_read, &res.stderr_text);

    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        res.timed_out = true;
        res.error = "hook timed out";
        if (job) TerminateJobObject(job, 1);
        else TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (wait_rc != WAIT_TIMEOUT) {
        res.exit_code = static_cast<int>(code);
        res.ok = wait_rc == WAIT_OBJECT_0 && code == 0;
    } else {
        res.exit_code = static_cast<int>(code);
    }

    input_thread.join();
    out_thread.join();
    err_thread.join();
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(out_read);
    CloseHandle(err_read);
    if (job) CloseHandle(job);

    res.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    return res;
}

#else // POSIX

struct PipeFd {
    int fd[2] = {-1, -1};
    ~PipeFd() {
        if (fd[0] >= 0) close(fd[0]);
        if (fd[1] >= 0) close(fd[1]);
    }
};

exec_result run_posix(const std::vector<std::string> & argv,
        const std::string & cwd, const std::string & stdin_data,
        uint32_t timeout_ms, size_t max_output_bytes) {
    exec_result res;
    const auto started = std::chrono::steady_clock::now();
    PipeFd in, out, err;
    if (pipe(in.fd) != 0 || pipe(out.fd) != 0 || pipe(err.fd) != 0) {
        res.error = "pipe failed";
        return res;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        dup2(in.fd[0], STDIN_FILENO);
        dup2(out.fd[1], STDOUT_FILENO);
        dup2(err.fd[1], STDERR_FILENO);
        if (!cwd.empty()) {
            if (chdir(cwd.c_str()) != 0) _exit(127);
        }
        std::vector<char *> cargv;
        for (const auto & a : argv) cargv.push_back(const_cast<char *>(a.c_str()));
        cargv.push_back(nullptr);
        execv(argv[0].c_str(), cargv.data());
        _exit(127);
    }
    if (pid < 0) {
        res.error = "fork failed";
        return res;
    }
    setpgid(pid, pid);
    close(in.fd[0]); in.fd[0] = -1;
    close(out.fd[1]); out.fd[1] = -1;
    close(err.fd[1]); err.fd[1] = -1;

    size_t written = 0;
    while (written < stdin_data.size()) {
        const ssize_t n = write(in.fd[1], stdin_data.data() + written,
                std::min<size_t>(stdin_data.size() - written, 8192));
        if (n <= 0) break;
        written += static_cast<size_t>(n);
    }
    close(in.fd[1]); in.fd[1] = -1;

    const auto deadline = started + std::chrono::milliseconds(timeout_ms);
    bool open_out = true, open_err = true;
    while (open_out || open_err) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            res.error = "hook timed out";
            kill(-pid, SIGKILL);
            break;
        }
        const int wait_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        pollfd fds[2];
        int nfds = 0;
        if (open_out) fds[nfds++] = {out.fd[0], POLLIN, 0};
        if (open_err) fds[nfds++] = {err.fd[0], POLLIN, 0};
        const int rc = poll(fds, static_cast<nfds_t>(nfds), std::min(wait_ms, 100));
        if (rc <= 0) continue;
        char buf[4096];
        for (int i = 0; i < nfds; ++i) {
            if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            const ssize_t n = read(fds[i].fd, buf, sizeof(buf));
            std::string * dst = fds[i].fd == out.fd[0] ? &res.stdout_text : &res.stderr_text;
            if (n > 0) {
                if (dst->size() < max_output_bytes) {
                    const size_t room = max_output_bytes - dst->size();
                    dst->append(buf, std::min<size_t>(static_cast<size_t>(n), room));
                }
            } else if (fds[i].fd == out.fd[0]) {
                open_out = false;
            } else {
                open_err = false;
            }
        }
    }
    int status = 0;
    const pid_t waited = waitpid(pid, &status, 0);
    if (waited == pid && WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
        res.ok = res.exit_code == 0 && !res.timed_out;
    } else if (waited == pid && WIFSIGNALED(status)) {
        res.exit_code = 128 + WTERMSIG(status);
    }
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    return res;
}

#endif

} // namespace

const char * event_name(event ev) {
    switch (ev) {
        case event::pre_tool: return "pre_tool";
        case event::post_tool: return "post_tool";
        case event::pre_compaction: return "pre_compaction";
        case event::on_loop: return "on_loop";
        case event::on_snapshot: return "on_snapshot";
    }
    return "unknown";
}

bool parse_event(const std::string & name, event & out) {
    if (name == "pre_tool") { out = event::pre_tool; return true; }
    if (name == "post_tool") { out = event::post_tool; return true; }
    if (name == "pre_compaction") { out = event::pre_compaction; return true; }
    if (name == "on_loop") { out = event::on_loop; return true; }
    if (name == "on_snapshot") { out = event::on_snapshot; return true; }
    return false;
}

nlohmann::json hook_spec::to_json() const {
    return {
        {"id", id},
        {"event", event_name(ev)},
        {"enabled", enabled},
        {"command", command},
        {"cwd", cwd},
        {"timeout_ms", timeout_ms},
        {"max_output_bytes", max_output_bytes},
    };
}

nlohmann::json event_record::to_json() const {
    return {
        {"event", event_name(ev)},
        {"hook_id", hook_id},
        {"ran", ran},
        {"allow", allow},
        {"exit_code", exit_code},
        {"elapsed_ms", elapsed_ms},
        {"reason", reason},
        {"at_ms", at_ms},
    };
}

exec_result run_bounded_command(
        const std::vector<std::string> & argv,
        const std::string & cwd,
        const std::string & stdin_data,
        uint32_t timeout_ms,
        size_t max_output_bytes) {
    exec_result res;
    if (!argv_is_representable(argv)) {
        res.error = "empty or invalid argv";
        return res;
    }
    const uint32_t clamped_timeout = std::clamp<uint32_t>(timeout_ms, 10, 30000);
    const size_t clamped_output = std::clamp<size_t>(max_output_bytes, 64, 1024 * 1024);
#if defined(_WIN32)
    return run_windows(argv, cwd, stdin_data, clamped_timeout, clamped_output);
#else
    return run_posix(argv, cwd, stdin_data, clamped_timeout, clamped_output);
#endif
}

bus::bus(size_t max_events) : max_events_(std::max<size_t>(max_events, 1)) {}

void bus::set_workspace_root(const std::string & root) {
    std::lock_guard<std::mutex> lock(mu_);
    workspace_root_ = root;
}

void bus::set_limits(const limits & value) {
    std::lock_guard<std::mutex> lock(mu_);
    limits_.max_hooks = std::min<size_t>(value.max_hooks, 256);
    limits_.max_timeout_ms = std::clamp<uint32_t>(value.max_timeout_ms, 10, 300000);
    limits_.max_output_bytes = std::clamp<size_t>(value.max_output_bytes, 64, 16 * 1024 * 1024);
}

bus::limits bus::get_limits() const {
    std::lock_guard<std::mutex> lock(mu_);
    return limits_;
}

bool bus::register_hook(const hook_spec & spec, std::string * error) {
    if (spec.id.empty()) {
        if (error) *error = "hook id is required";
        return false;
    }
    if (spec.command.empty()) {
        if (error) *error = "hook command is required";
        return false;
    }
    for (const auto & a : spec.command) {
        if (a.find('\0') != std::string::npos) {
            if (error) *error = "hook command contains a NUL byte";
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(mu_);
    hook_spec stored = spec;
    stored.timeout_ms = std::clamp<uint32_t>(spec.timeout_ms, 10, limits_.max_timeout_ms);
    stored.max_output_bytes = std::clamp<size_t>(spec.max_output_bytes, 64, limits_.max_output_bytes);
    if (workspace_root_.empty()) {
        if (error) *error = "workspace root is not configured";
        return false;
    }
    std::error_code ec;
    const fs::path root = fs::weakly_canonical(fs::path(workspace_root_), ec);
    if (ec) {
        if (error) *error = "workspace root is not resolvable";
        return false;
    }
    const fs::path cwd = fs::weakly_canonical(
            stored.cwd.empty() ? root : fs::path(stored.cwd), ec);
    if (ec) {
        if (error) *error = "hook cwd is not resolvable";
        return false;
    }
    if (!fs::is_directory(cwd, ec) ||
            !path_inside(normalize_slashes(root.string()), normalize_slashes(cwd.string()))) {
        if (error) *error = "hook cwd must be an existing directory inside the workspace root";
        return false;
    }
    stored.cwd = cwd.string();

    for (auto & existing : hooks_) {
        if (existing.id == stored.id) {
            existing = stored;
            return true;
        }
    }
    if (hooks_.size() >= limits_.max_hooks) {
        if (error) *error = "hook limit reached (" + std::to_string(limits_.max_hooks) + ")";
        return false;
    }
    hooks_.push_back(stored);
    return true;
}

bool bus::remove_hook(const std::string & id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = std::find_if(hooks_.begin(), hooks_.end(), [&](const hook_spec & h) { return h.id == id; });
    if (it == hooks_.end()) return false;
    hooks_.erase(it);
    return true;
}

bool bus::set_enabled(const std::string & id, bool enabled, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & h : hooks_) {
        if (h.id == id) {
            h.enabled = enabled;
            return true;
        }
    }
    if (error) *error = "unknown hook: " + id;
    return false;
}

std::vector<hook_spec> bus::hooks() const {
    std::lock_guard<std::mutex> lock(mu_);
    return hooks_;
}

std::vector<hook_spec> bus::hooks_for(event ev) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<hook_spec> out;
    for (const auto & h : hooks_) {
        if (h.ev == ev) out.push_back(h);
    }
    return out;
}

bool bus::run_hook_locked(const hook_spec & spec, const nlohmann::json & payload, hook_decision & out) {
    out.ran = true;
    out.hook_id = spec.id;
    nlohmann::json envelope = {
        {"hook", spec.id},
        {"event", event_name(spec.ev)},
        {"timestamp_ms", now_ms()},
        {"data", payload},
    };
    const std::string input = envelope.dump();
    const exec_result r = run_bounded_command(
            spec.command, spec.cwd, input, spec.timeout_ms, spec.max_output_bytes);
    out.exit_code = r.exit_code;

    event_record rec;
    rec.ev = spec.ev;
    rec.hook_id = spec.id;
    rec.ran = true;
    rec.exit_code = r.exit_code;
    rec.elapsed_ms = r.elapsed_ms;

    auto finish = [&](bool allow, const std::string & reason) {
        out.allow = allow;
        out.reason = reason;
        rec.allow = allow;
        rec.reason = reason;
        rec.at_ms = now_ms();
        events_.push_back(rec);
        while (events_.size() > max_events_) events_.pop_front();
        ++runs_;
        if (!allow) ++denials_;
        return allow;
    };

    if (r.timed_out) return finish(false, "hook timed out");
    if (!r.error.empty() && !r.ok) return finish(false, "hook failed: " + r.error);
    if (r.exit_code != 0) return finish(false, "hook exited with code " + std::to_string(r.exit_code));

    nlohmann::json answer;
    try {
        answer = nlohmann::json::parse(r.stdout_text);
    } catch (...) {
        return finish(false, "hook output is not valid JSON");
    }
    if (!answer.is_object()) return finish(false, "hook output must be a JSON object");
    const std::string decision = answer.value("decision", std::string());
    if (decision == "allow") {
        return finish(true, answer.value("reason", std::string("allowed")));
    }
    if (decision == "deny" || decision == "ask") {
        return finish(false, answer.value("reason", std::string("denied by hook")));
    }
    return finish(false, "hook returned an unknown decision");
}

hook_decision bus::run(event ev, const nlohmann::json & payload) {
    std::lock_guard<std::mutex> lock(mu_);
    hook_decision last;
    for (const auto & h : hooks_) {
        if (h.ev != ev || !h.enabled) continue;
        hook_decision d;
        run_hook_locked(h, payload, d);
        if (!d.allow) return d;
        last = d;
    }
    if (!last.ran) {
        last.allow = true;
        last.reason = "no enabled hook";
    }
    return last;
}

hook_decision bus::run_one(const std::string & id, const nlohmann::json & payload) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto & h : hooks_) {
        if (h.id != id) continue;
        hook_decision d;
        run_hook_locked(h, payload, d);
        return d;
    }
    hook_decision d;
    d.allow = false;
    d.reason = "unknown hook: " + id;
    return d;
}

std::vector<event_record> bus::recent_events(size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<event_record> out;
    const size_t n = std::min(limit, events_.size());
    out.reserve(n);
    for (size_t i = events_.size() - n; i < events_.size(); ++i) out.push_back(events_[i]);
    return out;
}

nlohmann::json bus::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json list = nlohmann::json::array();
    for (const auto & h : hooks_) list.push_back(h.to_json());
    nlohmann::json evs = nlohmann::json::array();
    const size_t start = events_.size() > 16 ? events_.size() - 16 : 0;
    for (size_t i = start; i < events_.size(); ++i) evs.push_back(events_[i].to_json());
    return {
        {"workspace_root", workspace_root_},
        {"hooks", list},
        {"runs", runs_},
        {"denials", denials_},
        {"recent_events", evs},
    };
}

} // namespace server_hook_bus
