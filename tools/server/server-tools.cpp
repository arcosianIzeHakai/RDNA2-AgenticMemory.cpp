#include "server-tools.h"
#include "server-stream.h"
#include "server-memory-archive.h"
#include "server-tool-replay.h"
#include "server-agent-safety.h"
#include "server-standing-orders.h"
#include "server-flight-recorder.h"
#include "server-runtime-hub.h"
#include "server-tool-call-recovery.h"
#include "server-edit-transaction.h"
#include "server-skill-macro-discovery.h"
#include "server-argus-native.h"
#include "server-tool-evolution.h"

#include "subproc.h"
#include "base64.hpp"

#include <filesystem>
#include <fstream>
#include <regex>
#include <thread>
#include <chrono>
#include <atomic>
#include <cstring>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <deque>
#include <iterator>
#include <set>
#include <unordered_set>
#include <tuple>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <climits>
#include <string_view>

#include "hash/hash.h"

#if defined(_WIN32)
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#   include <fcntl.h>
#   include <io.h>
#else
#   include <cerrno>
#   include <csignal>
#   include <fcntl.h>
#   include <poll.h>
#   include <spawn.h>
#   include <sys/wait.h>
#   include <unistd.h>
#endif

namespace fs = std::filesystem;

//
// internal helpers
//

#if defined(_WIN32)
// code page of the system locale, read once at first use
static UINT legacy_oem_code_page() {
    static const UINT cp = [] {
        DWORD value = 0;
        const int ret = GetLocaleInfoEx(LOCALE_NAME_SYSTEM_DEFAULT, LOCALE_IDEFAULTCODEPAGE | LOCALE_RETURN_NUMBER,
                                        reinterpret_cast<LPWSTR>(&value), sizeof(value) / sizeof(WCHAR));
        if (ret > 0 && value && value != CP_OEMCP) {
            return static_cast<UINT>(value);
        }
        return GetOEMCP();
    }();
    return cp;
}
#endif

// a child process writes in the legacy console code page, so accented output would reach
// the JSON layer as invalid bytes. run() spawns without a console, so the console
// code page never applies
static std::string console_output_to_utf8(const std::string & text) {
#if defined(_WIN32)
    // a chunk can end mid sequence, so the incomplete tail is dropped first
    if (text.empty() || is_valid_utf8(text.substr(0, validate_utf8(text)))) {
        // never decode twice a child that already emits UTF-8
        return text;
    }

    const UINT cp = legacy_oem_code_page();

    // fail rather than emit replacement characters when the code page is wrong
    const int wide_len = MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, text.data(), (int) text.size(), nullptr, 0);
    if (wide_len <= 0) {
        return text;
    }
    std::wstring wide(wide_len, L'\0');
    MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, text.data(), (int) text.size(), wide.data(), wide_len);

    const int utf8_len = WideCharToMultiByte(CP_UTF8, 0, wide.data(), wide_len, nullptr, 0, nullptr, nullptr);
    if (utf8_len <= 0) {
        return text;
    }
    std::string utf8(utf8_len, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), wide_len, utf8.data(), utf8_len, nullptr, nullptr);
    return utf8;
#else
    return text;
#endif
}

json server_tool::to_json() const {
    json out = {
        {"display_name", display_name},
        {"tool", name},
        {"type", type()},
        {"permissions", json{
            {"write", permission_write}
        }},
        {"uses_cwd", uses_cwd},
        {"definition", get_definition()},
    };
    if (!group().empty()) out["group"] = group();
    return out;
}

static constexpr size_t SERVER_TOOL_GIT_LS_FILES_MAX_OUTPUT = 8 * 1024 * 1024; // 8 MB
// budget for one listing call, shared by the git and walker paths
static constexpr int SERVER_TOOL_LIST_ENTRIES_TIMEOUT = 15; // seconds

// entry kinds a directory listing may return
enum class list_kind {
    files, // regular files only
    dirs,  // directories only
    all,   // both
};

// home directory, read once at first use (getenv is not thread safe against setenv)
static const std::string & home_dir() {
    static const std::string home = [] {
#ifdef _WIN32
        const std::string h = common_get_env("HOME");
        return h.empty() ? common_get_env("USERPROFILE") : h;
#else
        return common_get_env("HOME");
#endif
    }();
    return home;
}

static std::string expand_home(const std::string & path) {
    if (path.empty() || path[0] != '~') return path;
    if (path.size() > 1 && path[1] != '/' && path[1] != '\\') return path;
    const std::string & home = home_dir();
    if (home.empty()) return path;
    return home + path.substr(1);
}

// depth of a '/'-separated relative path: "a/b/c" is 3
static int entry_depth(const std::string & rel) {
    return 1 + (int) std::count(rel.begin(), rel.end(), '/');
}

// directories that a listing reports but never descends into: they can be enormous
// lowercase only, the local walker case-folds a name before the lookup
static const char * const SERVER_TOOL_JUNK_DIR_NAMES[] = {
    ".git", ".svn", ".hg", "node_modules", "__pycache__",
    ".venv", "venv", "dist", "build", "target", ".cache", ".idea", ".vscode",
};

class tools_io {
public:
    struct exec_result {
        std::string output;
        int  exit_code = -1;
        bool timed_out = false;
    };

    virtual ~tools_io() = default;

    virtual bool is_directory(const std::string & path) const = 0;
    virtual bool is_regular_file(const std::string & path) const = 0;
    virtual bool file_size(const std::string & path, uintmax_t & out_size) const = 0;
    virtual bool read_file(const std::string & path, std::string & out) const = 0;
    virtual bool write_file(const std::string & path, const std::string & content) const = 0;
    // resolve `path` against the IO's working directory; absolute paths are returned unchanged
    virtual std::string resolve(const std::string & path) const = 0;
    struct list_entry {
        std::string rel; // '/'-separated, relative to `base`
        bool is_dir = false;
    };
    struct list_result {
        std::vector<list_entry> entries;
        std::string err;        // set when `base` is not a directory
        bool truncated = false; // set when the walk could not see everything
    };
    // entries relative to `base`, which must already be resolved (absolute)
    // max_depth == 0 means unlimited, 1 means direct children of `base` only
    virtual list_result list_entries(const std::string & base, int max_depth, list_kind kind) const = 0;
    // on_chunk, if set, is called with each chunk of output as it is read (before truncation cuts in);
    // returning false terminates the process early (e.g. the client disconnected)
    // should_stop, if set, is checked while the process runs, even when it writes nothing; true terminates it
    virtual exec_result run(
            const std::vector<std::string> & args,
            size_t max_output,
            int timeout_secs,
            const std::function<bool(const std::string &)> & on_chunk = nullptr,
            const std::function<bool()> & should_stop = nullptr) const = 0;
};

#if defined(LLAMA_SUBPROCESS)
// time the output gets to close once the job is killed, and between two checks of exit, deadline and stop
static constexpr int SERVER_TOOL_SUBPROCESS_DRAIN_MS = 2000;
static constexpr int SERVER_TOOL_SUBPROCESS_POLL_MS  = 100;
#endif

// output of a job, capped at max_output, handed to on_chunk as it arrives until on_chunk returns false
struct subprocess_output {
    size_t max_output;
    const std::function<bool(const std::string &)> & on_chunk;
    std::string text;
    bool truncated = false;
    bool stopped   = false;

    subprocess_output(size_t max_output, const std::function<bool(const std::string &)> & on_chunk)
        : max_output(max_output), on_chunk(on_chunk) {}

    void add(const char * buf, size_t len) {
        if (truncated) {
            return;
        }
        if (text.size() + len > max_output) {
            len = max_output - text.size();
            truncated = true;
        }
        text.append(buf, len);
        if (on_chunk && !stopped && len > 0) {
            stopped = !on_chunk(console_output_to_utf8(std::string(buf, len)));
        }
    }
};

struct subprocess_job_result {
    bool spawned   = false;
    bool timed_out = false;
    int  exit_code = -1;
};

// runs args as a job (process group on POSIX, Job Object on Windows), killed with everything it started once it exits, times out, or sink or should_stop asks to stop
// sink takes the output as it arrives, false stops the job; a timeout_secs of 0 or less means no deadline
// combine_stderr=false when the raw stdout bytes must not be tainted by stderr, e.g. reading file contents
static subprocess_job_result run_job(
        const std::vector<std::string> & args,
        bool combine_stderr,
        const std::string & cwd,
        const std::string * stdin_data,
        int timeout_secs,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop);

#if !defined(LLAMA_SUBPROCESS)

static subprocess_job_result run_job(
        const std::vector<std::string> &, bool, const std::string &, const std::string *, int,
        const std::function<bool(const char *, size_t)> &, const std::function<bool()> &) {
    return {};
}

#elif defined(_WIN32)

struct subprocess_handle {
    HANDLE h = nullptr;

    subprocess_handle() = default;
    explicit subprocess_handle(HANDLE h) : h(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
    subprocess_handle(const subprocess_handle &) = delete;
    subprocess_handle & operator=(const subprocess_handle &) = delete;
    ~subprocess_handle() { reset(); }

    void reset() {
        if (h) {
            CloseHandle(h);
            h = nullptr;
        }
    }
};

static std::wstring subprocess_wide(const std::string & s) {
    const int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w(len, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), len);
    return w;
}

// the command line the MSVC runtime of the child parses back into args
// cmd.exe parses its own command line without the C runtime rules, so its args go as written
static std::wstring subprocess_command_line(const std::vector<std::string> & args) {
    const bool verbatim = !args.empty() && _stricmp(args[0].c_str(), "cmd") == 0;
    std::string line;
    for (const auto & arg : args) {
        if (!line.empty()) {
            line += ' ';
        }
        if (verbatim) {
            line += arg;
            continue;
        }
        const bool quote = arg.empty() || arg.find_first_of(" \t\v") != std::string::npos;
        if (quote) {
            line += '"';
        }
        size_t backslashes = 0;
        for (const char c : arg) {
            if (c == '\\') {
                backslashes++;
                continue;
            }
            line.append(c == '"' ? backslashes * 2 + 1 : backslashes, '\\');
            line += c;
            backslashes = 0;
        }
        line.append(quote ? backslashes * 2 : backslashes, '\\');
        if (quote) {
            line += '"';
        }
    }
    return subprocess_wide(line);
}

// reads the output of the job until every writer closed its end
struct subprocess_reader {
    HANDLE pipe;
    std::mutex mutex;
    std::string pending;

    std::string take() {
        std::string chunk;
        std::lock_guard<std::mutex> lock(mutex);
        chunk.swap(pending);
        return chunk;
    }

    static DWORD WINAPI run(void * p) {
        auto * r = (subprocess_reader *) p;
        char buf[4096];
        DWORD got = 0;
        while (ReadFile(r->pipe, buf, sizeof(buf), &got, nullptr) && got > 0) {
            std::lock_guard<std::mutex> lock(r->mutex);
            r->pending.append(buf, got);
        }
        return 0;
    }
};

// writes the stdin data of the job, then closes it
struct subprocess_writer {
    HANDLE pipe;
    const std::string * data;

    static DWORD WINAPI run(void * p) {
        auto * w = (subprocess_writer *) p;
        size_t done = 0;
        DWORD put = 0;
        while (done < w->data->size() &&
               WriteFile(w->pipe, w->data->data() + done, (DWORD) std::min<size_t>(w->data->size() - done, 65536), &put, nullptr)) {
            done += put;
        }
        CloseHandle(w->pipe);
        return 0;
    }
};

static subprocess_job_result run_job(
        const std::vector<std::string> & args,
        bool combine_stderr,
        const std::string & cwd,
        const std::string * stdin_data,
        int timeout_secs,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    subprocess_job_result res;

    // only the child ends are inheritable, and only by this child (handle list below)
    SECURITY_ATTRIBUTES sa = { sizeof(sa), nullptr, TRUE };
    HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
    if (!CreatePipe(&in_r, &in_w, &sa, 0)) {
        return res;
    }
    subprocess_handle in_child(in_r), in_parent(in_w);
    if (!CreatePipe(&out_r, &out_w, &sa, 0)) {
        return res;
    }
    subprocess_handle out_parent(out_r), out_child(out_w);
    subprocess_handle err_child(combine_stderr ? nullptr :
        CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr));
    SetHandleInformation(in_parent.h,  HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_parent.h, HANDLE_FLAG_INHERIT, 0);
    HANDLE err = combine_stderr ? out_child.h : err_child.h;
    if (!err) {
        return res;
    }

    subprocess_handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.h) {
        return res;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    JOBOBJECT_BASIC_UI_RESTRICTIONS ui = {};
    ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_ALL;
    SetInformationJobObject(job.h, JobObjectBasicUIRestrictions, &ui, sizeof(ui));

    // Same restricted-token confinement as server-os-ipc ConfinedProcess:
    // all privileges dropped, admin groups deny-only, UI restricted; no
    // unconfined full-user-token fallback.
    HANDLE process_token = nullptr;
    HANDLE restricted_token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ALL_ACCESS, &process_token) ||
            !CreateRestrictedToken(process_token, DISABLE_MAX_PRIVILEGE | LUA_TOKEN,
                    0, nullptr, 0, nullptr, 0, nullptr, &restricted_token)) {
        if (process_token) CloseHandle(process_token);
        return res;
    }
    CloseHandle(process_token);

    HANDLE inherited[3] = { in_child.h, out_child.h, err };
    const DWORD n_inherited = combine_stderr ? 2 : 3;
    SIZE_T attrs_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attrs_size);
    std::vector<char> attrs_buf(attrs_size);
    auto attrs = (LPPROC_THREAD_ATTRIBUTE_LIST) attrs_buf.data();
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attrs_size)) {
        return res;
    }
    UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, n_inherited * sizeof(HANDLE), nullptr, nullptr);

    STARTUPINFOEXW si = {};
    si.StartupInfo.cb         = sizeof(si);
    si.StartupInfo.dwFlags    = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.StartupInfo.wShowWindow = SW_HIDE;
    si.StartupInfo.hStdInput  = in_child.h;
    si.StartupInfo.hStdOutput = out_child.h;
    si.StartupInfo.hStdError  = err;
    si.lpAttributeList        = attrs;

    // If this server is attached to a console (visible shell or launcher CREATE_NO_WINDOW),
    // let the child share it with SW_HIDE so powershell.exe 5.1 keeps stdout and no new
    // restricted-token conhost.exe fails DLL init (0xC0000142). If the server itself has
    // no console (DETACHED_PROCESS), use DETACHED_PROCESS so non-PowerShell tools still run.
    DWORD console_pids[1] = {};
    const DWORD console_flag = GetConsoleProcessList(console_pids, 1) > 0 ? 0 : DETACHED_PROCESS;
    std::wstring command = subprocess_command_line(args);
    const std::wstring directory = subprocess_wide(cwd);
    PROCESS_INFORMATION pi = {};
    const BOOL spawned = CreateProcessAsUserW(restricted_token, nullptr, command.data(), nullptr, nullptr, TRUE,
                                        console_flag | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        cwd.empty() ? nullptr : directory.c_str(), &si.StartupInfo, &pi);
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(restricted_token);
    in_child.reset();
    out_child.reset();
    err_child.reset();
    if (!spawned) {
        return res;
    }
    subprocess_handle process(pi.hProcess), thread(pi.hThread);
    if (!AssignProcessToJobObject(job.h, process.h)) {
        TerminateProcess(process.h, 1);
        return res;
    }
    ResumeThread(thread.h);

    subprocess_reader reader;
    reader.pipe = out_parent.h;
    subprocess_handle reading(CreateThread(nullptr, 0, subprocess_reader::run, &reader, 0, nullptr));

    subprocess_writer writer = { in_parent.h, stdin_data };
    subprocess_handle writing;
    if (stdin_data != nullptr && !stdin_data->empty()) {
        // the writer closes the pipe once done
        in_parent.h = nullptr;
        writing.h = CreateThread(nullptr, 0, subprocess_writer::run, &writer, 0, nullptr);
        if (!writing.h) {
            CloseHandle(writer.pipe);
        }
    } else {
        in_parent.reset();
    }

    res.spawned = true;
    bool stopped = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_secs);
    while (WaitForSingleObject(process.h, SERVER_TOOL_SUBPROCESS_POLL_MS) == WAIT_TIMEOUT) {
        const std::string chunk = reader.take();
        if (!chunk.empty() && !sink(chunk.data(), chunk.size())) {
            stopped = true;
        }
        if (timeout_secs > 0 && std::chrono::steady_clock::now() >= deadline) {
            res.timed_out = true;
            break;
        }
        if (stopped || (should_stop && should_stop())) {
            break;
        }
    }

    TerminateJobObject(job.h, 1);
    WaitForSingleObject(process.h, INFINITE);
    if (WaitForSingleObject(reading.h, SERVER_TOOL_SUBPROCESS_DRAIN_MS) == WAIT_TIMEOUT) {
        CancelSynchronousIo(reading.h);
        WaitForSingleObject(reading.h, INFINITE);
    }
    const std::string rest = reader.take();
    if (!rest.empty()) {
        sink(rest.data(), rest.size());
    }
    if (writing.h) {
        CancelSynchronousIo(writing.h);
        WaitForSingleObject(writing.h, INFINITE);
    }

    DWORD code = 1;
    GetExitCodeProcess(process.h, &code);
    res.exit_code = (int) code;
    return res;
}

#else

extern char ** environ;

// a pipe no concurrent spawn inherits
static bool subprocess_pipe(int fd[2]) {
#if defined(__APPLE__)
    if (pipe(fd) != 0) {
        return false;
    }
    fcntl(fd[0], F_SETFD, FD_CLOEXEC);
    fcntl(fd[1], F_SETFD, FD_CLOEXEC);
    return true;
#else
    return pipe2(fd, O_CLOEXEC) == 0;
#endif
}

// the spelling of the chdir file action follows the detection of the vendored subprocess.h
static int subprocess_addchdir(posix_spawn_file_actions_t * actions, const char * cwd) {
#if SUBPROCESS_ADDCHDIR_IS_POSIX
    return posix_spawn_file_actions_addchdir(actions, cwd);
#elif SUBPROCESS_HAVE_CWD && !SUBPROCESS_SPAWN_VIA_FORK
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    return posix_spawn_file_actions_addchdir_np(actions, cwd);
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    (void) actions;
    (void) cwd;
    return ENOSYS;
#endif
}

static subprocess_job_result run_job(
        const std::vector<std::string> & args,
        bool combine_stderr,
        const std::string & cwd,
        const std::string * stdin_data,
        int timeout_secs,
        const std::function<bool(const char *, size_t)> & sink,
        const std::function<bool()> & should_stop) {
    subprocess_job_result res;

    int in[2], out_pipe[2];
    if (!subprocess_pipe(in)) {
        return res;
    }
    if (!subprocess_pipe(out_pipe)) {
        close(in[0]);
        close(in[1]);
        return res;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, in[0], 0);
    posix_spawn_file_actions_adddup2(&actions, out_pipe[1], 1);
    if (combine_stderr) {
        posix_spawn_file_actions_adddup2(&actions, out_pipe[1], 2);
    } else {
        posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
    }
    int err = cwd.empty() ? 0 : subprocess_addchdir(&actions, cwd.c_str());

    // a group of its own, with the signals the server ignores back to their default, so a pipeline dies of SIGPIPE as usual
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
    sigset_t none, defaults;
    sigemptyset(&none);
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawnattr_setsigdefault(&attr, &defaults);
    posix_spawnattr_setpgroup(&attr, 0);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);

    std::vector<char *> argv;
    for (const auto & a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);

    pid_t pid = 0;
    if (err == 0) {
        err = posix_spawnp(&pid, argv[0], &actions, &attr, argv.data(), environ);
    }
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    close(in[0]);
    close(out_pipe[1]);
    if (err != 0) {
        close(in[1]);
        close(out_pipe[0]);
        return res;
    }

    int in_fd  = in[1];
    int out_fd = out_pipe[0];
    size_t written = 0;
    if (stdin_data == nullptr || stdin_data->empty()) {
        close(in_fd);
        in_fd = -1;
    } else {
        fcntl(in_fd, F_SETFL, fcntl(in_fd, F_GETFL) | O_NONBLOCK);
    }

    res.spawned = true;
    bool stopped = false;
    using clock = std::chrono::steady_clock;
    const auto deadline = clock::now() + std::chrono::seconds(timeout_secs);
    auto drain_end = clock::time_point::max();
    bool exited = false;
    bool killed = false;
    int status = 0;

    for (;;) {
        pollfd fds[2] = {
            { out_fd, POLLIN,  0 },
            { in_fd,  POLLOUT, 0 },
        };
        if (poll(fds, 2, SERVER_TOOL_SUBPROCESS_POLL_MS) < 0 && errno != EINTR) {
            break;
        }
        if (out_fd >= 0 && (fds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            char buf[4096];
            const ssize_t got = read(out_fd, buf, sizeof(buf));
            if (got > 0) {
                if (!sink(buf, (size_t) got)) {
                    stopped = true;
                }
            } else if (got == 0 || errno != EINTR) {
                close(out_fd);
                out_fd = -1;
            }
        }
        if (in_fd >= 0 && (fds[1].revents & (POLLOUT | POLLHUP | POLLERR))) {
            const ssize_t put = write(in_fd, stdin_data->data() + written, stdin_data->size() - written);
            if (put > 0) {
                written += (size_t) put;
            }
            if ((put < 0 && errno != EAGAIN && errno != EINTR) || written == stdin_data->size()) {
                close(in_fd);
                in_fd = -1;
            }
        }
        if (!exited && waitpid(pid, &status, WNOHANG) == pid) {
            exited = true;
        }
        const auto now = clock::now();
        if (!killed && !exited && timeout_secs > 0 && now >= deadline) {
            res.timed_out = true;
        }
        // the command exits or is ended: what it left running dies with it
        if (!killed && (exited || res.timed_out || stopped || (should_stop && should_stop()))) {
            killed = true;
            kill(-pid, SIGKILL);
            drain_end = now + std::chrono::milliseconds(SERVER_TOOL_SUBPROCESS_DRAIN_MS);
        }
        if ((exited && out_fd < 0) || now >= drain_end) {
            break;
        }
    }

    if (in_fd >= 0) {
        close(in_fd);
    }
    if (out_fd >= 0) {
        close(out_fd);
    }
    if (!exited) {
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
    }

    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    return res;
}

#endif

// shared subprocess execution helper, used by both the local and the isolate-backed tools_io implementations
static tools_io::exec_result run_subprocess(
        const std::vector<std::string> & args,
        size_t max_output,
        int timeout_secs,
        const std::function<bool(const std::string &)> & on_chunk,
        bool combine_stderr,
        const std::string & cwd = "",
        const std::string * stdin_data = nullptr,
        const std::function<bool()> & should_stop = nullptr) {
    subprocess_output out(max_output, on_chunk);
    const subprocess_job_result job = run_job(args, combine_stderr, cwd, stdin_data, timeout_secs,
        [&out](const char * buf, size_t len) {
            out.add(buf, len);
            return !out.stopped;
        }, should_stop);

    tools_io::exec_result res;
    if (!job.spawned) {
        res.output = "failed to spawn process";
        return res;
    }
    res.exit_code = job.exit_code;
    res.timed_out = job.timed_out;
    res.output    = console_output_to_utf8(out.text);
    if (out.truncated) {
        res.output += "\n[output truncated]";
    }
    return res;
}

class tools_io_basic : public tools_io {
public:
    // cwd, if non-empty, is used to resolve relative paths and as the working directory for run()
    explicit tools_io_basic(std::string cwd = "") : cwd(std::move(cwd)) {}

    // expands a leading `~`, then resolves `path` against `cwd` (or the server
    // working directory when `cwd` is unset); the result is always absolute
    std::string resolve(const std::string & path) const override {
        const std::string p = expand_home(path);

        fs::path full = p;
        if (!full.is_absolute()) {
            if (cwd.empty()) {
                std::error_code ec;
                const fs::path cur = fs::current_path(ec);
                if (ec) return p;
                full = cur / full;
            } else {
                full = fs::path(cwd) / full;
            }
        }

        // drop "." and ".." so they never reach git or the client
        full = full.lexically_normal();
        // a trailing ".." normalizes to a path that ends with a separator
        if (!full.has_filename() && full != full.root_path()) {
            full = full.parent_path();
        }
        return full.generic_string();
    }

    bool is_directory(const std::string & path) const override {
        std::error_code ec;
        return fs::is_directory(resolve(path), ec) && !ec;
    }

    bool is_regular_file(const std::string & path) const override {
        std::error_code ec;
        return fs::is_regular_file(resolve(path), ec) && !ec;
    }

    bool file_size(const std::string & path, uintmax_t & out_size) const override {
        std::error_code ec;
        out_size = fs::file_size(resolve(path), ec);
        return !ec;
    }

    bool read_file(const std::string & path, std::string & out) const override {
        std::ifstream f(resolve(path), std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        out = ss.str();
        return true;
    }

    bool write_file(const std::string & path, const std::string & content) const override {
        std::error_code ec;
        fs::path fpath = resolve(path);
        if (fpath.has_parent_path()) {
            fs::create_directories(fpath.parent_path(), ec);
            if (ec) return false;
        }
        std::ofstream f(fpath, std::ios::binary);
        if (!f) return false;
        f << content;
        return (bool) f;
    }

    list_result list_entries(const std::string & base, int max_depth, list_kind kind) const override {
        list_result out;

        std::error_code ec;
        if (!fs::is_directory(base, ec) || ec) {
            out.err = "path does not exist or is not a directory";
            return out;
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(SERVER_TOOL_LIST_ENTRIES_TIMEOUT);

        // git ls-files cannot list directories; use the walker when they are requested
        if (kind == list_kind::files) {
            auto res = run(
                {"git", "-C", base, "ls-files", "--cached", "--others", "--exclude-standard"},
                SERVER_TOOL_GIT_LS_FILES_MAX_OUTPUT, SERVER_TOOL_LIST_ENTRIES_TIMEOUT);

            if (res.exit_code == 0 && !res.timed_out) {
                std::istringstream iss(res.output);
                std::string line;
                while (std::getline(iss, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.empty()) continue;
                    std::replace(line.begin(), line.end(), '\\', '/');
                    if (max_depth > 0 && entry_depth(line) > max_depth) continue;
                    if (is_regular_file((fs::path(base) / line).generic_string())) {
                        out.entries.push_back({line, false});
                    }
                }
                return out;
            }
        }

        out.entries = list_entries_fallback(base, max_depth, kind, deadline, out.truncated);
        return out;
    }

    exec_result run(
            const std::vector<std::string> & args,
            size_t max_output,
            int timeout_secs,
            const std::function<bool(const std::string &)> & on_chunk = nullptr,
            const std::function<bool()> & should_stop = nullptr) const override {
        return run_subprocess(args, max_output, timeout_secs, on_chunk, /*combine_stderr=*/true, cwd, nullptr, should_stop);
    }

private:
    std::string cwd;

    // a link can point back to an ancestor and loop forever, so it is never walked
    static bool is_link(const fs::directory_entry & entry) {
        std::error_code ec;
        if (entry.is_symlink(ec) || ec) {
            return true;
        }
#if defined(_WIN32)
        // a junction looks like a plain directory to std::filesystem, so read the reparse tag
        WIN32_FIND_DATAW data;
        const HANDLE h = FindFirstFileW(entry.path().c_str(), &data);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        FindClose(h);
        if ((data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
            return false;
        }
        // other reparse points (cloud placeholder, dedup stub) are real directories
        return data.dwReserved0 == IO_REPARSE_TAG_SYMLINK || data.dwReserved0 == IO_REPARSE_TAG_MOUNT_POINT;
#else
        return false;
#endif
    }

    // NTFS is case insensitive, so Build and build are the same directory
    static std::string get_effective_name(const std::string & fname) {
#if defined(_WIN32)
        std::string lowered = fname;
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        return lowered;
#else
        return fname;
#endif
    }

    static const std::unordered_set<std::string> & junk_dir_names() {
        static const std::unordered_set<std::string> names(
            std::begin(SERVER_TOOL_JUNK_DIR_NAMES), std::end(SERVER_TOOL_JUNK_DIR_NAMES));
        return names;
    }

    std::vector<list_entry> list_entries_fallback(const std::string & base, int max_depth, list_kind kind,
                                                  std::chrono::steady_clock::time_point deadline, bool & truncated) const {
        std::vector<list_entry> result;

        std::vector<std::tuple<fs::path, fs::path, int>> stack;
        stack.emplace_back(base, fs::path(), 0);

        while (!stack.empty()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                truncated = true;
                return result;
            }

            auto [dir, rel_dir, depth] = std::move(stack.back());
            stack.pop_back();

            std::error_code ec;
            // step the iterator by hand: the throwing increment escapes on a directory that goes away
            fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec);
            // permission errors are skipped above, so this is a subtree the caller never sees
            if (ec) {
                truncated = true;
                continue;
            }
            for (const fs::directory_iterator end; it != end; it.increment(ec)) {
                if (ec) {
                    truncated = true;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    truncated = true;
                    return result;
                }
                const fs::directory_entry & entry = *it;
                const fs::path fname = entry.path().filename();
                std::error_code tec;
                const bool is_dir = entry.is_directory(tec);
                if (tec) continue;
                if (is_dir) {
                    if (kind == list_kind::dirs || kind == list_kind::all) {
                        result.push_back({(rel_dir / fname).generic_string(), true});
                    }
                    // junk directories stay selectable but are never walked: they can be enormous
                    if (junk_dir_names().count(get_effective_name(fname.generic_string())) > 0) continue;
                    if (!is_link(entry) && (max_depth == 0 || depth + 1 < max_depth)) {
                        stack.emplace_back(entry.path(), rel_dir / fname, depth + 1);
                    }
                } else if (entry.is_regular_file(tec)) {
                    if (kind == list_kind::files || kind == list_kind::all) {
                        result.push_back({(rel_dir / fname).generic_string(), false});
                    }
                }
            }
        }

        return result;
    }
};

// timeout for auxiliary isolate calls (stat/mkdir/ls helpers); exec_shell_command uses its own
// caller-controlled timeout instead, enforced separately in run()
static constexpr int SERVER_TOOL_ISOLATE_EXEC_TIMEOUT = 15; // seconds
static constexpr size_t SERVER_TOOL_ISOLATE_READ_FILE_MAX_SIZE = 64 * 1024 * 1024; // 64 MB

// runs every tools_io operation as a command inside an isolate: a container, a remote host, ...
// the isolate is created, mounted, and torn down externally by the caller
// it must provide a POSIX environment: sh, cat, wc, mkdir, dirname, find, timeout
class tools_io_isolate : public tools_io {
public:
    // cwd, if non-empty, is used to resolve relative paths and as the working directory for run()
    explicit tools_io_isolate(std::string cwd = "") : cwd(std::move(cwd)) {}

    // resolves `path` against `cwd` if `path` is relative and `cwd` is set; otherwise returns `path` unchanged.
    // isolate paths are always POSIX-style ('/'), regardless of host OS.
    std::string resolve(const std::string & path) const override {
        if (cwd.empty() || (!path.empty() && path[0] == '/')) {
            return path;
        }
        return cwd + "/" + path;
    }

    bool is_directory(const std::string & path) const override {
        return shell_test("-d", resolve(path));
    }

    bool is_regular_file(const std::string & path) const override {
        return shell_test("-f", resolve(path));
    }

    bool file_size(const std::string & path, uintmax_t & out_size) const override {
        auto res = exec({"sh", "-c", "wc -c < \"$1\"", "_", resolve(path)}, 64, true);
        if (res.exit_code != 0 || res.timed_out) return false;
        try {
            size_t pos;
            out_size = (uintmax_t) std::stoull(res.output, &pos);
        } catch (...) {
            return false;
        }
        return true;
    }

    bool read_file(const std::string & path, std::string & out) const override {
        // combine_stderr=false: stderr must not be spliced into raw file bytes
        auto res = exec({"cat", "--", resolve(path)}, SERVER_TOOL_ISOLATE_READ_FILE_MAX_SIZE, false);
        if (res.exit_code != 0 || res.timed_out) return false;
        out = res.output;
        return true;
    }

    bool write_file(const std::string & path, const std::string & content) const override {
        // the content travels on stdin: no argv for the far side to re-parse, no temp file on the host
        auto res = run_subprocess(
            build_argv({"sh", "-c", "mkdir -p \"$(dirname \"$1\")\" && cat > \"$1\"", "_", resolve(path)},
                       /*needs_stdin=*/true),
            4096, SERVER_TOOL_ISOLATE_EXEC_TIMEOUT, nullptr, true, "", &content);
        return res.exit_code == 0 && !res.timed_out;
    }

    list_result list_entries(const std::string & base, int max_depth, list_kind kind) const override {
        list_result out;

        const std::string abs_base = resolve(base);
        if (!is_directory(base)) {
            out.err = "path does not exist or is not a directory";
            return out;
        }

        // git ls-files cannot list directories; use the walker when they are requested
        if (kind == list_kind::files) {
            auto res = exec(
                {"sh", "-c", "cd \"$1\" && git ls-files --cached --others --exclude-standard", "_", abs_base},
                SERVER_TOOL_GIT_LS_FILES_MAX_OUTPUT, true);

            if (res.exit_code == 0 && !res.timed_out) {
                for (const auto & rel : split_lines(res.output, /*strip_dot_slash=*/false)) {
                    if (max_depth > 0 && entry_depth(rel) > max_depth) continue;
                    out.entries.push_back({rel, false});
                }
                return out;
            }
        }

        if (kind == list_kind::dirs || kind == list_kind::all) {
            for (auto & rel : find_entries(abs_base, max_depth, /*dirs=*/true, out.truncated)) {
                out.entries.push_back({std::move(rel), true});
            }
        }
        if (kind == list_kind::files || kind == list_kind::all) {
            for (auto & rel : find_entries(abs_base, max_depth, /*dirs=*/false, out.truncated)) {
                out.entries.push_back({std::move(rel), false});
            }
        }

        return out;
    }

    // wraps the command with an in-isolate `timeout`, since killing the host-side client
    // does not kill the process tree running inside the isolate
    exec_result run(
            const std::vector<std::string> & args,
            size_t max_output,
            int timeout_secs,
            const std::function<bool(const std::string &)> & on_chunk = nullptr,
            const std::function<bool()> & should_stop = nullptr) const override {
        std::vector<std::string> inner = {"timeout", std::to_string(timeout_secs) + "s"};
        inner.insert(inner.end(), args.begin(), args.end());
        // small buffer over timeout_secs so the in-isolate `timeout` has a chance to exit cleanly
        // before the host-side supervisory timeout forcibly kills the client
        return run_subprocess(
            build_argv(with_cwd(inner), /*needs_stdin=*/true),
            max_output, timeout_secs + 5, on_chunk, true, "", nullptr, should_stop);
    }

protected:
    // wrap `inner` (a complete POSIX argv) into the host-side argv that runs it in the isolate
    // a transport that re-parses its args in a remote shell (ssh) must join `inner` with shell_quote_join()
    virtual std::vector<std::string> build_argv(const std::vector<std::string> & inner, bool needs_stdin) const = 0;

    // quote `argv` into a single string that a POSIX shell re-parses into exactly `argv`
    static std::string shell_quote_join(const std::vector<std::string> & argv) {
        std::string out;
        for (const auto & arg : argv) {
            if (!out.empty()) out += ' ';
            out += '\'';
            for (const char c : arg) {
                // a single quote cannot be escaped inside single quotes: close, escape, reopen
                if (c == '\'') out += "'\\''";
                else           out += c;
            }
            out += '\'';
        }
        return out;
    }

private:
    std::string cwd;

    // set the working directory in the command itself, no `-w` equivalent exists on every transport
    // auxiliary calls do not need this, they use the absolute paths from resolve()
    std::vector<std::string> with_cwd(const std::vector<std::string> & inner) const {
        if (cwd.empty()) {
            return inner;
        }
        // 127 is what a shell reports for a command it could not run
        std::vector<std::string> out = {"sh", "-c", "cd \"$1\" || exit 127; shift; exec \"$@\"", "_", cwd};
        out.insert(out.end(), inner.begin(), inner.end());
        return out;
    }

    exec_result exec(const std::vector<std::string> & inner, size_t max_output, bool combine_stderr) const {
        return run_subprocess(
            build_argv(inner, /*needs_stdin=*/false),
            max_output, SERVER_TOOL_ISOLATE_EXEC_TIMEOUT, nullptr, combine_stderr);
    }

    bool shell_run(const std::vector<std::string> & inner) const {
        auto res = exec(inner, 4096, true);
        return res.exit_code == 0 && !res.timed_out;
    }

    bool shell_test(const char * flag, const std::string & path) const {
        return shell_run({"sh", "-c", std::string("[ ") + flag + " \"$1\" ]", "_", path});
    }

    static std::vector<std::string> split_lines(const std::string & text, bool strip_dot_slash) {
        std::vector<std::string> result;
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (strip_dot_slash && line.rfind("./", 0) == 0) line = line.substr(2);
            std::replace(line.begin(), line.end(), '\\', '/');
            result.push_back(line);
        }
        return result;
    }

    // one `find` pass in the isolate. junk directories stay selectable but are never descended into,
    // and -mindepth/-maxdepth keep a busybox image working as well as a GNU one
    std::vector<std::string> find_entries(const std::string & abs_base, int max_depth, bool dirs, bool & truncated) const {
        std::string prune_expr;
        for (const char * n : SERVER_TOOL_JUNK_DIR_NAMES) {
            if (!prune_expr.empty()) prune_expr += " -o ";
            prune_expr += std::string("-name ") + n;
        }

        std::string cmd = "cd \"$1\" && find . -mindepth 1";
        if (max_depth > 0) {
            cmd += " -maxdepth " + std::to_string(max_depth);
        }
        cmd += " \\( " + prune_expr + " \\) -prune";
        cmd += dirs ? " -print -o -type d -print" : " -o -type f -print";

        auto res = exec({"sh", "-c", cmd, "_", abs_base}, SERVER_TOOL_GIT_LS_FILES_MAX_OUTPUT, true);
        truncated = truncated || res.timed_out;
        return split_lines(res.output, /*strip_dot_slash=*/true);
    }
};

// an already-running container, driven through `<engine> exec`
// docker and podman take the same verbs and the same argument order, so one class drives both
class tools_io_container : public tools_io_isolate {
public:
    tools_io_container(std::string bin, std::string container_id, std::string cwd = "")
        : tools_io_isolate(std::move(cwd)), bin(std::move(bin)), container_id(std::move(container_id)) {}

protected:
    std::vector<std::string> build_argv(const std::vector<std::string> & inner, bool needs_stdin) const override {
        std::vector<std::string> argv = {bin, "exec"};
        if (needs_stdin) {
            argv.push_back("-i");
        }
        argv.push_back(container_id);
        argv.insert(argv.end(), inner.begin(), inner.end());
        return argv;
    }

private:
    std::string bin;
    std::string container_id;
};

// a remote host reached over ssh
// this is remoting, not isolation: the tools can do anything the target account can do
class tools_io_ssh : public tools_io_isolate {
public:
    tools_io_ssh(std::string target, std::string cwd = "")
        : tools_io_isolate(std::move(cwd)), target(std::move(target)) {}

    // the target can come from a client header, and ssh reads options from its argv
    // a target starting with '-' would become one, e.g. -oProxyCommand=<anything> runs on the host
    static bool is_valid_target(const std::string & target) {
        if (target.empty() || target[0] == '-') {
            return false;
        }
        return std::all_of(target.begin(), target.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '.' || c == '-' || c == '_' || c == '@';
        });
    }

protected:
    std::vector<std::string> build_argv(const std::vector<std::string> & inner, bool needs_stdin) const override {
        // the remote shell re-parses the command line, so `inner` travels as one quoted word
        std::vector<std::string> argv = ssh_argv();
        if (!needs_stdin) {
            argv.push_back("-n");
        }
        argv.push_back(target);
        argv.push_back(shell_quote_join(inner));
        return argv;
    }

private:
    std::string target;

    // there is no console here, so a prompt would hang the tool call
    // key-based auth only, and the admin must trust the host key beforehand
    static std::vector<std::string> ssh_argv() {
        return {
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "PasswordAuthentication=no",
            "-o", "KbdInteractiveAuthentication=no",
            "-o", "StrictHostKeyChecking=yes",
        };
    }
};

// "<engine>:<image>" spawns a container and owns it, "<engine>-container:<id>" attaches to one
struct container_runtime_spec {
    std::string bin;
    std::string arg; // image name when spawning, container id when attaching
    bool attach = false;

    static bool parse(const std::string & spec, container_runtime_spec & out) {
        // docker and podman take the same verbs, hence a single implementation
        static const char * engines[] = {"docker", "podman"};
        for (const char * bin : engines) {
            const std::string attach_prefix = std::string(bin) + "-container:";
            if (spec.rfind(attach_prefix, 0) == 0) {
                out = {bin, spec.substr(attach_prefix.size()), true};
                return true;
            }
            const std::string spawn_prefix = std::string(bin) + ":";
            if (spec.rfind(spawn_prefix, 0) == 0) {
                out = {bin, spec.substr(spawn_prefix.size()), false};
                return true;
            }
        }
        return false;
    }

    // same risk as the ssh target: an id starting with '-' would become an engine option,
    // e.g. --privileged
    static bool is_valid_id(const std::string & id) {
        if (id.empty() || !std::isalnum((unsigned char) id[0])) {
            return false;
        }
        return std::all_of(id.begin(), id.end(), [](unsigned char c) {
            return std::isalnum(c) || c == '.' || c == '-' || c == '_';
        });
    }
};

static std::unique_ptr<tools_io> make_tools_io(const json & params) {
    std::string cwd     = json_value(params, "cwd", std::string());
    std::string runtime = json_value(params, "runtime", std::string());
    if (runtime.empty()) {
        // an empty runtime runs the tools on the host
        return std::make_unique<tools_io_basic>(cwd);
    }
    container_runtime_spec container;
    if (container_runtime_spec::parse(runtime, container)) {
        // spawning belongs to the runtime that owns the container, a tool call only attaches
        if (!container.attach) {
            throw std::runtime_error("tool runtime must name a running container: " + runtime);
        }
        if (!container_runtime_spec::is_valid_id(container.arg)) {
            throw std::runtime_error("invalid container id: " + container.arg);
        }
        return std::make_unique<tools_io_container>(container.bin, container.arg, cwd);
    }
    const std::string ssh_prefix = "ssh:";
    if (runtime.rfind(ssh_prefix, 0) == 0) {
        std::string target = runtime.substr(ssh_prefix.size());
        if (!tools_io_ssh::is_valid_target(target)) {
            throw std::runtime_error("invalid ssh target: " + target);
        }
        return std::make_unique<tools_io_ssh>(target, cwd);
    }
    // do not fall back to the host, the caller asked for an isolate
    throw std::runtime_error("unknown tool runtime: " + runtime);
}

// no '/' in pattern -> match basename at any depth; else match full relative path
static bool path_glob_match(const std::string & pattern, const std::string & rel_path) {
    if (pattern.find('/') == std::string::npos) {
        return glob_match(pattern, fs::path(rel_path).filename().generic_string());
    }
    if (pattern == "**" || pattern.rfind("**/", 0) == 0 || pattern.rfind('/', 0) == 0) {
        return glob_match(pattern, rel_path);
    }
    return glob_match("**/" + pattern, rel_path);
}

//
// read_file: read a file with optional line range and line-number prefix
//

static constexpr size_t SERVER_TOOL_READ_FILE_MAX_SIZE = 16 * 1024; // 16 KB
static constexpr size_t SERVER_TOOL_READ_FILE_MAX_SIZE_BASE64 = 32 * 1024 * 1024; // 32 MB

struct server_tool_read_file : server_tool {
    server_tool_read_file() {
        name = "read_file";
        display_name = "Read file";
        uses_cwd = true;
        permission_write = false;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "Read the contents of a file. Optionally specify a 1-based line range. "
                                "If append_loc is true, each line is prefixed with its line number (e.g. \"1\u2192...\")."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path",       {{"type", "string"},  {"description", "Path to the file"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}}},
                        {"start_line", {{"type", "integer"}, {"description", "First line to read, 1-based (default: 1)"}}},
                        {"end_line",   {{"type", "integer"}, {"description", "Last line to read, 1-based inclusive (default: end of file)"}}},
                        {"append_loc", {{"type", "boolean"}, {"description", "Prefix each line with its line number"}}},
                    }},
                    {"required", json::array({"path"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        std::string path  = params.at("path").get<std::string>();
        int  start_line   = json_value(params, "start_line", 1);
        int  end_line     = json_value(params, "end_line",  -1); // -1 = no limit
        bool append_loc   = json_value(params, "append_loc", false);
        // comes from the x-resp-type header, the model cannot ask for it
        bool as_base64    = json_value(params, "resp_type", std::string()) == "base64";

        auto io = make_tools_io(params);

        uintmax_t file_size = 0;
        if (!io->file_size(path, file_size)) {
            return {{"error", "cannot stat file: " + path}};
        }

        if (as_base64) {
            if (file_size > SERVER_TOOL_READ_FILE_MAX_SIZE_BASE64) {
                return {{"error", string_format(
                    "file too large (%zu bytes, max %zu)",
                    (size_t)file_size, SERVER_TOOL_READ_FILE_MAX_SIZE_BASE64)}};
            }
            std::string content;
            if (!io->read_file(path, content)) {
                return {{"error", "failed to open file: " + path}};
            }
            return {
                {"base64",     base64::encode(content.data(), content.size())},
                {"size_bytes", (size_t) content.size()},
            };
        }

        if (file_size > SERVER_TOOL_READ_FILE_MAX_SIZE && end_line == -1) {
            return {{"error", string_format(
                "file too large (%zu bytes, max %zu). Use start_line/end_line to read a portion.",
                (size_t)file_size, SERVER_TOOL_READ_FILE_MAX_SIZE)}};
        }

        std::string content;
        if (!io->read_file(path, content)) {
            return {{"error", "failed to open file: " + path}};
        }

        std::istringstream f(content);
        std::string result;
        std::string line;
        int lineno = 0;

        while (std::getline(f, line)) {
            lineno++;
            if (lineno < start_line) continue;
            if (end_line != -1 && lineno > end_line) break;

            std::string out_line;
            if (append_loc) {
                out_line = std::to_string(lineno) + "\u2192" + line + "\n";
            } else {
                out_line = line + "\n";
            }

            if (result.size() + out_line.size() > SERVER_TOOL_READ_FILE_MAX_SIZE) {
                result += "[output truncated]";
                break;
            }
            result += out_line;
        }

        return {{"plain_text_response", result}};
    }
};

//
// file_glob_search: find files matching a glob pattern under a base directory
//

static constexpr int SERVER_TOOL_FILE_SEARCH_MAX_RESULTS = 100;
static constexpr const char * SERVER_TOOL_FILE_SEARCH_TYPE_FILE = "file";
static constexpr const char * SERVER_TOOL_FILE_SEARCH_TYPE_DIR  = "dir";
static constexpr const char * SERVER_TOOL_FILE_SEARCH_TYPE_ALL  = "all";

struct server_tool_file_glob_search : server_tool {
    server_tool_file_glob_search() {
        name = "file_glob_search";
        display_name = "File search";
        uses_cwd = true;
        permission_write = false;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description",
                    "Recursively search for files matching a glob pattern under a directory, skipping "
                    ".gitignore-ignored and common junk paths; a pattern with '/' matches the full "
                    "relative path, otherwise the basename at any depth."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path",      {{"type", "string"},  {"description", "Base directory to search in"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}}},
                        {"include",   {{"type", "string"},  {"description", "Glob pattern for files to include (e.g. \"*.cpp\" or \"src/**/*.cpp\"). Default: **"}}},
                        {"exclude",   {{"type", "string"},  {"description", "Glob pattern for files to exclude"}}},
                        {"type",      {{"type", "string"},  {"description", "Entry type to return: \"file\" (default), \"dir\" or \"all\""}}},
                        {"max_depth", {{"type", "integer"}, {"description", "Maximum depth to descend into subdirectories (default: 0 = unlimited; 1 = direct children only)"}}},
                        {"limit",     {{"type", "integer"}, {"description", string_format("Maximum number of results to return, capped at %d (default %d)", SERVER_TOOL_FILE_SEARCH_MAX_RESULTS, SERVER_TOOL_FILE_SEARCH_MAX_RESULTS)}}},
                    }},
                    {"required", json::array({"path"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        auto io = make_tools_io(params);

        const std::string path = params.at("path").get<std::string>();

        std::string base      = io->resolve(path);
        std::string include   = json_value(params, "include", std::string("**"));
        std::string exclude   = json_value(params, "exclude", std::string(""));
        std::string type      = json_value(params, "type",    std::string("file"));
        int         max_depth = std::max(0, json_value(params, "max_depth", 0));
        const int   limit_req = json_value(params, "limit", SERVER_TOOL_FILE_SEARCH_MAX_RESULTS);
        if (limit_req < 1) {
            return {{"error", "invalid limit: " + std::to_string(limit_req) + " (expected 1 or more)"}};
        }
        const int   limit     = std::min(limit_req, SERVER_TOOL_FILE_SEARCH_MAX_RESULTS);

        list_kind kind;
        if (type == SERVER_TOOL_FILE_SEARCH_TYPE_FILE) {
            kind = list_kind::files;
        } else if (type == SERVER_TOOL_FILE_SEARCH_TYPE_DIR) {
            kind = list_kind::dirs;
        } else if (type == SERVER_TOOL_FILE_SEARCH_TYPE_ALL) {
            kind = list_kind::all;
        } else {
            return {{"error", "invalid type: " + type + " (expected \"file\", \"dir\" or \"all\")"}};
        }

        const auto listing = io->list_entries(base, max_depth, kind);
        if (!listing.err.empty()) {
            return {{"error", listing.err + ": " + path}};
        }

        std::vector<tools_io::list_entry> matches;
        for (const auto & entry : listing.entries) {
            if (!path_glob_match(include, entry.rel)) continue;
            if (!exclude.empty() && path_glob_match(exclude, entry.rel)) continue;
            matches.push_back(entry);
        }

        size_t total = matches.size();
        size_t shown = std::min(total, (size_t) limit);

        std::ostringstream output_text;
        json entries_json = json::array();
        for (size_t i = 0; i < shown; i++) {
            output_text << matches[i].rel << (matches[i].is_dir ? "/" : "") << "\n";
            entries_json.push_back({
                {"path", matches[i].rel},
                {"type", matches[i].is_dir ? "dir" : "file"},
            });
        }

        output_text << "\n---\nTotal matches: " << total << "\n";
        if (total > shown) {
            output_text << string_format(
                "[%zu results limit reached (%zu total matches). Refine the glob pattern to narrow the search.]\n",
                shown, total);
        }
        if (listing.truncated) {
            output_text << "[results truncated: time budget or unreadable directory]\n";
        }

        // `base` is always absolute (resolve falls back to the server cwd), so
        // API clients (e.g. the Llama Chat picker) can join the relative entries
        // into absolute paths. `plain_text_response` is what the model sees;
        // `entries` is the same data as structured JSON for the UI picker,
        // which reads `entries`/`base` instead of re-parsing the text.
        return {{"plain_text_response", output_text.str()}, {"entries", entries_json}, {"base", base}};
    }
};

//
// grep_search: search for a regex pattern in files
//

static constexpr size_t SERVER_TOOL_GREP_SEARCH_MAX_RESULTS = 100;

struct server_tool_grep_search : server_tool {
    server_tool_grep_search() {
        name = "grep_search";
        display_name = "Grep search";
        uses_cwd = true;
        permission_write = false;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description",
                    "Search file contents under a path for a pattern and return matching lines with file "
                    "paths, skipping .gitignore-ignored and common junk paths."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path",                {{"type", "string"},  {"description", "File or directory to search in"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}}},
                        {"pattern",             {{"type", "string"},  {"description", "Pattern to search for (regular expression unless literal is true)"}}},
                        {"include",             {{"type", "string"},  {"description", "Glob pattern to filter files (default: **)"}}},
                        {"exclude",             {{"type", "string"},  {"description", "Glob pattern to exclude files"}}},
                        {"return_line_numbers", {{"type", "boolean"}, {"description", "If true, include line numbers in results"}}},
                        {"literal",             {{"type", "boolean"}, {"description", "Treat pattern as a literal string instead of a regular expression (default: false)"}}},
                        {"ignore_case",         {{"type", "boolean"}, {"description", "Case-insensitive search (default: false)"}}},
                        {"context_lines",       {{"type", "integer"}, {"description", "Number of lines of context to show before and after each match (default: 0)"}}},
                        {"offset",              {{"type", "integer"}, {"description", "Number of matching lines to skip (default: 0)"}}},
                    }},
                    {"required", json::array({"path", "pattern"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        std::string path        = params.at("path").get<std::string>();
        std::string pat_str     = params.at("pattern").get<std::string>();
        std::string include     = json_value(params, "include", std::string("**"));
        std::string exclude     = json_value(params, "exclude", std::string(""));
        bool        show_lineno = json_value(params, "return_line_numbers", false);
        bool        literal     = json_value(params, "literal", false);
        bool        ignore_case = json_value(params, "ignore_case", false);
        int         ctx_lines   = std::max(0, json_value(params, "context_lines", 0));
        uint64_t    offset      = std::max<int64_t>(0, json_value(params, "offset", int64_t{0}));

        std::string pattern_src = pat_str;
        if (literal) {
            static const std::string specials = "\\^$.|?*+()[]{}";
            std::string escaped;
            escaped.reserve(pat_str.size() * 2);
            for (char c : pat_str) {
                if (specials.find(c) != std::string::npos) escaped += '\\';
                escaped += c;
            }
            pattern_src = escaped;
        }

        std::regex pattern;
        try {
            auto flags = std::regex::ECMAScript;
            if (ignore_case) flags |= std::regex::icase;
            pattern = std::regex(pattern_src, flags);
        } catch (const std::regex_error & e) {
            return {{"error", std::string("invalid regex: ") + e.what()}};
        }

        auto io = make_tools_io(params);

        // collect (absolute_path, display_path) pairs to search
        std::vector<std::pair<std::string, std::string>> files;

        bool listing_truncated = false;
        const std::string abs_path = io->resolve(path);
        if (io->is_regular_file(abs_path)) {
            files.emplace_back(abs_path, path);
        } else if (io->is_directory(abs_path)) {
            const auto listing = io->list_entries(abs_path, 0, list_kind::files);
            if (!listing.err.empty()) {
                return {{"error", listing.err + ": " + path}};
            }
            listing_truncated = listing.truncated;
            for (const auto & entry : listing.entries) {
                if (!path_glob_match(include, entry.rel)) continue;
                if (!exclude.empty() && path_glob_match(exclude, entry.rel)) continue;
                files.emplace_back((fs::path(abs_path) / entry.rel).generic_string(), entry.rel);
            }
        } else {
            return {{"error", "path does not exist: " + path}};
        }
        std::sort(files.begin(), files.end(), [](const auto & a, const auto & b) {
            return a.second < b.second;
        });

        std::ostringstream output_text;
        uint64_t skipped = 0;
        size_t total = 0;
        bool has_more = false;
        bool show_num = show_lineno || ctx_lines > 0;

        for (const auto & file_entry : files) {
            if (has_more) break;
            const std::string & fpath        = file_entry.first;
            const std::string & display_path = file_entry.second;

            std::string content;
            if (!io->read_file(fpath, content)) continue;
            std::vector<std::string> lines;
            {
                std::istringstream f(content);
                std::string line;
                while (std::getline(f, line)) lines.push_back(line);
            }

            for (size_t i = 0; i < lines.size(); i++) {
                if (!std::regex_search(lines[i], pattern)) continue;
                if (skipped < offset) {
                    skipped++;
                    continue;
                }
                if (total >= SERVER_TOOL_GREP_SEARCH_MAX_RESULTS) {
                    has_more = true;
                    break;
                }

                long ctx_start = ctx_lines > 0 ? std::max<long>(0, (long) i - ctx_lines) : (long) i;
                long ctx_end   = ctx_lines > 0 ? std::min<long>((long) lines.size() - 1, (long) i + ctx_lines) : (long) i;

                for (long j = ctx_start; j <= ctx_end; j++) {
                    bool is_match = (j == (long) i);
                    output_text << display_path << (is_match ? ':' : '-');
                    if (show_num) {
                        output_text << (j + 1) << (is_match ? ':' : '-');
                    }
                    output_text << lines[j] << "\n";
                }
                if (ctx_lines > 0) {
                    output_text << "--\n";
                }
                total++;
            }
        }

        output_text << "\n---\nTotal matches: " << total << "\n";
        if (has_more) {
            output_text << "Continue with offset=" << offset + total << " and the same search arguments.\n";
        }
        if (listing_truncated) {
            output_text << "[results truncated: time budget or unreadable directory]\n";
        }

        return {{"plain_text_response", output_text.str()}};
    }
};

//
// tasks: every exec_shell_command runs as a task, attached to the call that waits for it
// a detached task outlives its call, owned by a conversation: started with background = true, it moves there after background_after_seconds,
// or a client moves it there while it runs; a detached task has no timeout
// everything still running is stopped when the server exits
//

static constexpr size_t SERVER_TOOL_TASK_OUTPUT_MAX_BYTES = 256 * 1024;
static constexpr size_t SERVER_TOOL_TASK_READ_MAX_BYTES   = 16 * 1024;  // tail a read gives the model
static constexpr size_t SERVER_TOOL_TASKS_MAX_PER_CONV    = 8;          // detached tasks running in one conversation
static constexpr size_t SERVER_TOOL_TASKS_MAX             = 32;         // detached tasks kept, running and finished
static constexpr int    SERVER_TOOL_TASK_OUTPUT_EVENT_MS  = 500;        // at most one output event per task in this time
static constexpr int    SERVER_TOOL_TASK_BACKGROUND_AFTER = 1;          // seconds a background command runs attached by default, so early errors show

enum tools_task_status {
    TOOLS_TASK_STATUS_RUNNING,
    TOOLS_TASK_STATUS_EXITED,
    TOOLS_TASK_STATUS_STOPPED,
};

static std::string tools_task_status_to_string(tools_task_status status) {
    switch (status) {
        case TOOLS_TASK_STATUS_RUNNING: return "running";
        case TOOLS_TASK_STATUS_EXITED:  return "exited";
        case TOOLS_TASK_STATUS_STOPPED: return "stopped";
        default:                        return "unknown";
    }
}

static int64_t tools_task_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct tools_task {
    int         id = 0;
    std::string conv_id; // empty when the client sent none: the task can not be detached
    std::string command;
    std::string description;
    std::string cwd;
    std::string notify;
    int64_t     started_at        = 0; // unix seconds
    bool        detach_at_deadline = false; // a background command: its deadline moves it to the background instead of killing it

    stream_session       output{"", SERVER_TOOL_TASK_OUTPUT_MAX_BYTES};
    std::atomic<bool>    stop{false};
    std::atomic<int64_t> deadline_ms{0}; // steady clock, 0 for none
    std::atomic<bool>    attached{true}; // written under tools_tasks::mutex, read without it
    std::thread          pump;
    std::mutex           pump_mutex; // guards pump, one joiner at a time

    // under tools_tasks::mutex
    bool              timed_out    = false;
    tools_task_status status       = TOOLS_TASK_STATUS_RUNNING;
    int               exit_code    = -1;
    size_t            model_offset = 0; // output the model has already read

    json to_json() const {
        json j = {
            {"id",          id},
            {"conv_id",     conv_id},
            {"command",     command},
            {"description", description},
            {"cwd",         cwd},
            {"notify",      notify},
            {"started_at",  started_at},
            {"status",      tools_task_status_to_string(status)},
            {"offset",      output.total_size()},
        };
        if (status != TOOLS_TASK_STATUS_RUNNING) {
            j["exit_code"] = exit_code;
        }
        if (timed_out) {
            j["timed_out"] = true;
        }
        return j;
    }
};

using tools_task_ptr = std::shared_ptr<tools_task>;

// the output of a task from offset, at most max_bytes of its tail, and where the next read starts
struct tools_task_read {
    std::string text;
    size_t      next    = 0;
    size_t      skipped = 0; // bytes between offset and what text starts with, dropped or cut to max_bytes
};

static tools_task_read tools_task_read_output(const tools_task & task, size_t offset, size_t max_bytes) {
    tools_task_read r;
    if (task.output.read_available(offset, r.text) == stream_read_status::OFFSET_LOST) {
        r.skipped = task.output.dropped_prefix() - offset;
        offset    = task.output.dropped_prefix();
        task.output.read_available(offset, r.text);
    }
    r.next = offset + r.text.size();
    if (r.text.size() > max_bytes) {
        r.skipped += r.text.size() - max_bytes;
        r.text.erase(0, r.text.size() - max_bytes);
    }
    return r;
}

struct tools_tasks {
    tools_tasks() = default;
    tools_tasks(const tools_tasks &) = delete;
    tools_tasks & operator=(const tools_tasks &) = delete;

    ~tools_tasks() {
        std::vector<tools_task_ptr> all;
        {
            std::lock_guard<std::mutex> lock(mutex);
            all = tasks;
        }
        for (auto & t : all) {
            t->stop = true;
        }
        for (auto & t : all) {
            join(*t);
        }
    }

    // starts args as a task attached to the calling exec
    // a command is killed after deadline_secs (0 for none), a background command moves to the background after deadline_secs instead
    // throws when a background command does not fit the limits
    tools_task_ptr start(const std::vector<std::string> & args, const std::string & conv_id, const json & params, bool background, int deadline_secs) {
        auto task = std::make_shared<tools_task>();
        task->conv_id           = conv_id;
        task->command           = json_value(params, "command",     std::string());
        task->description       = json_value(params, "description", std::string());
        task->cwd               = json_value(params, "cwd",         std::string());
        task->notify            = json_value(params, "notify",      std::string("exit"));
        task->started_at        = (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        task->detach_at_deadline = background;
        if (background || deadline_secs > 0) {
            task->deadline_ms = tools_task_now_ms() + (int64_t) deadline_secs * 1000;
        }

        tools_task_ptr evicted;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (background) {
                // fail now rather than when it moves to the background
                evicted = make_room(conv_id);
            }
            task->id = new_id();
            tasks.push_back(task);
        }
        if (evicted) {
            join(*evicted);
        }
        {
            std::lock_guard<std::mutex> lock(task->pump_mutex);
            task->pump = std::thread([this, task, args]() {
                run_task(task, args);
            });
        }
        return task;
    }

    // moves a running attached task to the background: its exec stops waiting and the task outlives it
    // false with the reason when it can not
    bool detach(tools_task & task, std::string & reason) {
        tools_task_ptr evicted;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!task.attached) {
                return true;
            }
            if (task.conv_id.empty()) {
                reason = "a background task belongs to a conversation: the client must send the X-Conversation-Id header";
                return false;
            }
            if (task.status != TOOLS_TASK_STATUS_RUNNING) {
                reason = "the command already finished";
                return false;
            }
            try {
                evicted = make_room(task.conv_id);
            } catch (const std::exception & e) {
                reason = e.what();
                return false;
            }
            task.attached    = false;
            task.deadline_ms = 0; // a detached task has no timeout
        }
        if (evicted) {
            join(*evicted);
        }
        notify_event("task_started", task);
        return true;
    }

    // a task of the conversation, attached ones only when asked for, to detach them
    tools_task_ptr get(int id, const std::string & conv_id, bool include_attached = false) {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto & t : tasks) {
            if (t->id == id && t->conv_id == conv_id && (include_attached || !t->attached)) {
                return t;
            }
        }
        return nullptr;
    }

    json list(const std::unordered_set<std::string> & conv_ids) {
        std::lock_guard<std::mutex> lock(mutex);
        json result = json::array();
        for (const auto & t : tasks) {
            if (!t->attached && conv_ids.count(t->conv_id)) {
                result.push_back(t->to_json());
            }
        }
        return result;
    }

    json to_json(const tools_task & task) {
        std::lock_guard<std::mutex> lock(mutex);
        return task.to_json();
    }

    // lock free, so it can be checked while holding the lock of the task output
    bool is_attached(const tools_task & task) const {
        return task.attached;
    }

    // the output the model has not read yet, marked as read
    tools_task_read read_for_model(tools_task & task) {
        size_t from;
        {
            std::lock_guard<std::mutex> lock(mutex);
            from = task.model_offset;
        }
        tools_task_read r = tools_task_read_output(task, from, SERVER_TOOL_TASK_READ_MAX_BYTES);
        std::lock_guard<std::mutex> lock(mutex);
        task.model_offset = r.next;
        return r;
    }

    void mark_read(tools_task & task, size_t offset) {
        std::lock_guard<std::mutex> lock(mutex);
        task.model_offset = offset;
    }

    // stops the task and waits for its job to end
    void stop(tools_task & task) {
        task.stop = true;
        join(task);
    }

    struct completed_wait_cache_entry {
        int         id = 0;
        std::string conv_id;
        json        info;
        std::string output_utf8;
        std::string output_sha256;
    };

    void cache_completed(const tools_task & task, const std::string & utf8_output) {
        std::lock_guard<std::mutex> lock(mutex);
        cache_completed_unlocked(task, utf8_output);
    }

    bool find_completed(int id, const std::string & conv_id, completed_wait_cache_entry & out) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = completed_wait_cache.rbegin(); it != completed_wait_cache.rend(); ++it) {
            if (it->id == id && it->conv_id == conv_id) {
                out = *it;
                return true;
            }
        }
        return false;
    }

    // drops a finished attached task, once its exec has its result
    void remove(tools_task & task) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [&task](const tools_task_ptr & t) {
                return t.get() == &task;
            }), tasks.end());
        }
        join(task);
    }

    // SSE events of the detached tasks, see setup_tasks_routes
    server_response events;
    std::atomic<int> next_client_id{0};

private:
    static constexpr size_t MAX_COMPLETED_WAIT_CACHE = 64;
    std::mutex mutex;
    std::vector<tools_task_ptr> tasks;
    std::deque<completed_wait_cache_entry> completed_wait_cache;
    std::mt19937 rng{std::random_device{}()};

    void cache_completed_unlocked(const tools_task & task, const std::string & utf8_output) {
        for (const auto & existing : completed_wait_cache) {
            if (existing.id == task.id && existing.conv_id == task.conv_id) {
                return;
            }
        }
        completed_wait_cache_entry entry;
        entry.id            = task.id;
        entry.conv_id       = task.conv_id;
        entry.info          = task.to_json();
        entry.output_utf8   = utf8_output;
        entry.output_sha256 = hash_sha256_hex(utf8_output.data(), utf8_output.size());
        completed_wait_cache.push_back(std::move(entry));
        while (completed_wait_cache.size() > MAX_COMPLETED_WAIT_CACHE) {
            completed_wait_cache.pop_front();
        }
    }

    // a random id, so a client can not guess the tasks of another conversation
    int new_id() {
        std::uniform_int_distribution<int> dist(1, INT_MAX);
        for (;;) {
            const int id = dist(rng);
            if (std::none_of(tasks.begin(), tasks.end(), [id](const tools_task_ptr & t) { return t->id == id; })) {
                return id;
            }
        }
    }

    void join(tools_task & task) {
        std::lock_guard<std::mutex> lock(task.pump_mutex);
        if (task.pump.joinable()) {
            task.pump.join();
        }
    }

    // room for one more detached task of conv_id, evicting the oldest finished one when needed; under mutex
    tools_task_ptr make_room(const std::string & conv_id) {
        size_t running_in_conv = 0;
        size_t detached        = 0;
        for (const auto & t : tasks) {
            if (t->attached) {
                continue;
            }
            detached++;
            if (t->conv_id == conv_id && t->status == TOOLS_TASK_STATUS_RUNNING) {
                running_in_conv++;
            }
        }
        if (running_in_conv >= SERVER_TOOL_TASKS_MAX_PER_CONV) {
            throw std::runtime_error(string_format("this conversation already runs %zu background tasks, stop one first", SERVER_TOOL_TASKS_MAX_PER_CONV));
        }
        if (detached < SERVER_TOOL_TASKS_MAX) {
            return nullptr;
        }
        auto it = std::find_if(tasks.begin(), tasks.end(), [](const tools_task_ptr & t) {
            return !t->attached && t->status != TOOLS_TASK_STATUS_RUNNING;
        });
        if (it == tasks.end()) {
            throw std::runtime_error(string_format("the server already runs %zu background tasks", SERVER_TOOL_TASKS_MAX));
        }
        tools_task_ptr evicted = *it;
        tasks.erase(it);
        return evicted;
    }

    void notify_event(const std::string & event, const tools_task & task, json data = json::object()) {
        auto result = std::make_unique<server_task_result_router>();
        data["event"]   = event;
        data["conv_id"] = task.conv_id;
        if (event == "task_output") {
            data["id"] = task.id;
        } else {
            data["task"] = to_json(task);
        }
        result->data = std::move(data);
        events.broadcast(std::move(result));
    }

    void run_task(const tools_task_ptr & task_ptr, const std::vector<std::string> & args) {
        tools_task & task = *task_ptr;
        using clock = std::chrono::steady_clock;
        auto last_event = clock::time_point();
        bool dirty = false;
        // one output event per detached task at most every SERVER_TOOL_TASK_OUTPUT_EVENT_MS, the reader fetches the rest by offset
        auto flush = [&](bool force) {
            const auto now = clock::now();
            if (dirty && (force || now - last_event >= std::chrono::milliseconds(SERVER_TOOL_TASK_OUTPUT_EVENT_MS)) && !is_attached(task)) {
                dirty = false;
                last_event = now;
                notify_event("task_output", task, {{"offset", task.output.total_size()}});
            }
        };

        const subprocess_job_result job = run_job(args, true, task.cwd, nullptr, 0,
            [&](const char * buf, size_t len) {
                task.output.append(buf, len);
                dirty = true;
                flush(false);
                return true;
            }, [&]() {
                flush(false);
                const int64_t deadline = task.deadline_ms.load();
                if (deadline > 0 && tools_task_now_ms() >= deadline) {
                    std::string reason;
                    if (!task.detach_at_deadline || !detach(task, reason)) {
                        std::lock_guard<std::mutex> lock(mutex);
                        task.timed_out = true;
                        return true;
                    }
                }
                return task.stop.load();
            });
        if (!job.spawned) {
            const std::string msg = "failed to spawn process";
            task.output.append(msg.data(), msg.size());
            dirty = true;
        }
        flush(true);
        bool attached;
        {
            std::lock_guard<std::mutex> lock(mutex);
            task.status    = task.timed_out || !task.stop ? TOOLS_TASK_STATUS_EXITED : TOOLS_TASK_STATUS_STOPPED;
            task.exit_code = job.exit_code;
            attached       = task.attached;
        }
        task.output.finalize();
        if (!attached) {
            notify_event("task_exited", task);
        }
    }
};

// a conversation keeps its tasks when the user switches model: "<conv>::<model>" is keyed on <conv>
static std::string tools_task_conv_id(const std::string & conv_id) {
    return conv_id.substr(0, conv_id.find("::"));
}

// the text a model reads for a task: its new output, then its state
static std::string tools_task_report(const tools_task_read & r, const json & task) {
    std::string text;
    if (r.skipped > 0) {
        text += string_format("[%zu bytes skipped]\n", r.skipped);
    }
    text += console_output_to_utf8(r.text);
    if (!text.empty() && text.back() != '\n') {
        text += '\n';
    }
    const int id = task.at("id").get<int>();
    const std::string status = task.at("status").get<std::string>();
    if (status == "running") {
        text += string_format("[background task %d running]", id);
    } else {
        text += string_format("[background task %d %s, exit code: %d]", id, status.c_str(), task.at("exit_code").get<int>());
    }
    return text;
}

//
// exec_shell_command: run an arbitrary shell command
//

static constexpr size_t SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_OUTPUT_SIZE = 16 * 1024; // 16 KB
static constexpr int    SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT     = 60;        // seconds

struct server_tool_exec_shell_command : server_tool {
    tools_tasks * tasks;

    explicit server_tool_exec_shell_command(tools_tasks * tasks) : tasks(tasks) {
        name = "exec_shell_command";
        display_name = "Execute shell command";
        uses_cwd = true;
        permission_write = true;
        support_stream = true;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "Execute a shell command (Windows cmd, or the configured tools runtime when set) and return combined stdout/stderr; long-running commands can run as a background task."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        // first, so a client can show it while the command still streams; the tool ignores it
                        {"description",     {{"type", "string"},  {"description", "Short plain-language description of what this command does, starting with a verb, e.g. 'List files in the project root'. 3 to 10 words. Shown to the user."}}},
                        {"command",         {{"type", "string"},  {"description", "Shell command to execute"}}},
                        {"timeout",         {{"type", "integer"}, {"description", string_format("Timeout in seconds (default 10, max %d), none for a background command", SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT)}}},
                        {"max_output_size", {{"type", "integer"}, {"description", string_format("Maximum output size in bytes (default %zu)", SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_OUTPUT_SIZE)}}},
                        {"background",      {{"type", "boolean"}, {"description", "Run the command as a background task (default false), for long-running commands such as dev servers, watchers, builds or downloads. It has no timeout: if it still runs after background_after_seconds, the call returns with a task id and the first output; read the new output and stop the task with background_task. Do not add `&` or `nohup` yourself."}}},
                        {"notify",          {{"type", "string"},  {"enum", json::array({"exit", "progress", "none"})}, {"description", "For a background task: when you want to get an update without asking, on exit (default), on new output too, or never"}}},
                        {"background_after_seconds", {{"type", "integer"}, {"description", string_format("For a background command: seconds to wait for its output before the call returns (default %d, max %d)", SERVER_TOOL_TASK_BACKGROUND_AFTER, SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT)}}},
                    }},
                    {"required", json::array({"description", "command"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream * st, const std::function<bool()> & should_stop) const override {
        std::string command   = params.at("command").get<std::string>();
        int    timeout        = json_value(params, "timeout",         10);
        size_t max_output     = (size_t) json_value(params, "max_output_size", (int) SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_OUTPUT_SIZE);

        timeout    = std::min(timeout,    SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT);
        max_output = std::min(max_output, SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_OUTPUT_SIZE);

        // an isolate is always POSIX regardless of host OS, so it always gets `sh -c`
        // cmd gets the command as written: /d skips AutoRun, /s removes only the outer quotes
#ifdef _WIN32
        std::vector<std::string> args = !json_value(params, "runtime", std::string()).empty()
            ? std::vector<std::string>{"sh", "-c", command}
            : std::vector<std::string>{"cmd", "/d", "/s", "/c", "\"" + command + "\""};
#else
        std::vector<std::string> args = {"sh", "-c", command};
#endif

        const std::string conv_id    = json_value(params, "conversation_id", std::string());
        const bool        background = json_value(params, "background", false);

        // a tools runtime runs the command in an isolate, where a task can not follow it
        if (!json_value(params, "runtime", std::string()).empty()) {
            if (background) {
                return {{"error", "background tasks do not run in a tools runtime yet"}};
            }
            return run_in_runtime(args, params, max_output, timeout, st, should_stop);
        }
        if (background && conv_id.empty()) {
            return {{"error", "a background task belongs to a conversation: the client must send the X-Conversation-Id header"}};
        }

        tools_task_ptr task;
        try {
            // a background command has no timeout, its deadline only moves it to the background
            const int after = std::clamp(json_value(params, "background_after_seconds", SERVER_TOOL_TASK_BACKGROUND_AFTER), 0, SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT);
            task = tasks->start(args, conv_id, params, background, background ? after : timeout);
        } catch (const std::exception & e) {
            return {{"error", e.what()}};
        }
        if (st) {
            st->push_data({{"exec_id", task->id}});
        }
        return wait_attached(*task, max_output, st, should_stop);
    }

    json run_in_runtime(const std::vector<std::string> & args, const json & params, size_t max_output, int timeout,
                        server_tool::stream * st, const std::function<bool()> & should_stop) const {
        auto io = make_tools_io(params);

        if (st) {
            auto res = io->run(args, max_output, timeout, [st](const std::string & chunk) {
                st->push(chunk);
                return !st->alive || st->alive();
            }, [st]() {
                return st->alive && !st->alive();
            });
            if (st->alive && !st->alive()) {
                return json();
            }
            std::string tail = string_format("\n[exit code: %d]", res.exit_code);
            if (res.timed_out) {
                tail += " [exit due to timed out]";
            }
            st->push(tail);
            return json();
        }

        auto res = io->run(args, max_output, timeout, nullptr, should_stop);

        std::string text_output = res.output;
        text_output += string_format("\n[exit code: %d]", res.exit_code);
        if (res.timed_out) {
            text_output += " [exit due to timed out]";
        }

        return {{"plain_text_response", text_output}};
    }

    // waits for the command of an attached task, streaming its output, until it ends, the client leaves, or it is moved to the background
    json wait_attached(tools_task & task, size_t max_output, server_tool::stream * st, const std::function<bool()> & should_stop) const {
        auto client_gone = [&]() {
            return st ? (st->alive && !st->alive()) : (should_stop && should_stop());
        };
        std::function<bool(const std::string &)> on_chunk = nullptr;
        if (st) {
            on_chunk = [st](const std::string & chunk) {
                st->push(chunk);
                return !st->alive || st->alive();
            };
        }
        subprocess_output out(max_output, on_chunk);
        size_t consumed = 0;
        task.output.read_from(0, [&](const char * buf, size_t len) {
            out.add(buf, len);
            consumed += len;
            return true;
        }, [&]() {
            return !tasks->is_attached(task) || client_gone();
        });

        std::string text = console_output_to_utf8(out.text);
        if (out.truncated) {
            text += "\n[output truncated]";
        }
        if (!tasks->is_attached(task)) {
            tasks->mark_read(task, consumed);
            const std::string tail = string_format("\n[moved to the background as task %d: read its output and stop it with background_task]", task.id);
            if (st) {
                st->push(tail);
                return json();
            }
            return {{"plain_text_response", text + tail}, {"task_id", task.id}};
        }
        if (!task.output.is_done()) {
            // the client left: a background command still moves to the background, any other is stopped
            std::string reason;
            if (!task.detach_at_deadline || !tasks->detach(task, reason)) {
                tasks->stop(task);
                tasks->remove(task);
            }
            return json();
        }

        const json result = tasks->to_json(task);
        const tools_task_read cached_read = tools_task_read_output(task, 0, 256 * 1024);
        tasks->cache_completed(task, console_output_to_utf8(cached_read.text));
        tasks->remove(task);
        std::string tail = string_format("\n[exit code: %d]", result.at("exit_code").get<int>());
        if (result.contains("timed_out")) {
            tail += " [exit due to timed out]";
        }
        if (st) {
            st->push(tail);
            return json();
        }
        return {{"plain_text_response", text + tail}};
    }
};

//
// code_exec: run a short snippet in a native interpreter
//

static constexpr size_t SERVER_TOOL_CODE_EXEC_MAX_OUTPUT_SIZE = 64 * 1024;
static constexpr int    SERVER_TOOL_CODE_EXEC_MAX_TIMEOUT     = 60;
static constexpr size_t SERVER_TOOL_CODE_EXEC_MAX_SOURCE      = 256 * 1024;

static std::string code_exec_python_interpreter() {
    if (const char * configured = std::getenv("LLAMA_CODE_EXEC_PYTHON"); configured && *configured) {
        return configured;
    }
#if defined(_WIN32)
    // The launcher is present on stock Windows even when python.exe is not on
    // PATH; `py -3` selects a real interpreter.
    wchar_t found[MAX_PATH];
    if (SearchPathW(nullptr, L"python.exe", nullptr, MAX_PATH, found, nullptr)) return "python";
    if (SearchPathW(nullptr, L"py.exe", nullptr, MAX_PATH, found, nullptr)) return "py";
    return "python"; // a missing interpreter is reported in the receipt
#else
    return "python3";
#endif
}

// 1167 - mechanical, semantics-preserving rewrites only. Each stage is one
// bounded attempt; the caller re-validates after every stage and never runs an
// unvalidated candidate.
static std::string strip_markdown_fences(const std::string & source) {
    const size_t open = source.find("```");
    if (open == std::string::npos) return source;
    const size_t body = source.find('\n', open);
    if (body == std::string::npos) return source;
    const size_t close = source.find("```", body + 1);
    if (close == std::string::npos) return source;
    return source.substr(body + 1, close - body - 1);
}

static std::string normalize_code_quotes(const std::string & source) {
    // Typographic quotes and dashes are never valid code delimiters.
    static const std::pair<const char *, const char *> pairs[] = {
        {"\xe2\x80\x9c", "\""}, {"\xe2\x80\x9d", "\""},
        {"\xe2\x80\x98", "'"}, {"\xe2\x80\x99", "'"},
        {"\xe2\x80\x93", "-"}, {"\xe2\x80\x94", "-"},
    };
    std::string out = source;
    for (const auto & pair : pairs) {
        size_t at = 0;
        while ((at = out.find(pair.first, at)) != std::string::npos) {
            out.replace(at, std::strlen(pair.first), pair.second);
            at += std::strlen(pair.second);
        }
    }
    return out;
}

static std::string balance_code_brackets(const std::string & source) {
    // String-aware. Unclosed opens are closed in reverse order; an unterminated
    // string literal is terminated first so the appended closers are not
    // swallowed by it.
    std::string opens;
    char quote = 0;
    bool escape = false;
    for (char c : source) {
        if (quote) {
            if (escape) escape = false;
            else if (c == '\\') escape = true;
            else if (c == quote) quote = 0;
            continue;
        }
        if (c == '"' || c == '\'') { quote = c; continue; }
        if (c == '(' || c == '[' || c == '{') opens.push_back(c);
        else if (c == ')' || c == ']' || c == '}') {
            const char want = c == ')' ? '(' : c == ']' ? '[' : '{';
            if (!opens.empty() && opens.back() == want) opens.pop_back();
        }
    }
    std::string out = source;
    if (quote) out.push_back(quote);
    for (auto it = opens.rbegin(); it != opens.rend(); ++it) {
        out.push_back(*it == '(' ? ')' : *it == '[' ? ']' : '}');
    }
    return out;
}

static std::string add_block_colons(const std::string & source) {
    static const char * keywords[] = {"if", "elif", "else", "for", "while", "def",
                                      "class", "try", "except", "finally", "with"};
    std::string out;
    size_t start = 0;
    while (start <= source.size()) {
        const size_t end = source.find('\n', start);
        std::string line = source.substr(start, end == std::string::npos ? std::string::npos : end - start);
        size_t first = line.find_first_not_of(" \t");
        const std::string trimmed = first == std::string::npos ? std::string() : line.substr(first);
        bool header = false;
        for (const char * keyword : keywords) {
            const std::string k = keyword;
            if (trimmed == k || trimmed.rfind(k + " ", 0) == 0 || trimmed.rfind(k + "(", 0) == 0) header = true;
        }
        if (header && line.find(':') == std::string::npos) line += ':';
        out += line;
        if (end == std::string::npos) break;
        out += '\n';
        start = end + 1;
    }
    return out;
}

bool server_tools_code_exec_rewrite(const std::string & language, const std::string & source,
        const std::string & defect_code, int stage, std::string & out) {
    out = source;
    if (defect_code != "code_syntax_error" && defect_code != "code_ast_validation_failed") {
        return false; // runtime defects are not mechanically rewritable
    }
    switch (stage) {
        case 0: out = strip_markdown_fences(source); break;
        case 1: out = balance_code_brackets(normalize_code_quotes(source)); break;
        case 2:
            if (language == "powershell") return false;
            out = add_block_colons(source);
            break;
        default: return false;
    }
    return out != source;
}

bool server_tools_code_exec_plan(const json & params, code_exec_plan & plan, std::string & error) {
    error.clear();
    plan = {};
    if (!params.is_object() || !params.contains("language") || !params.at("language").is_string() ||
            !params.contains("code") || !params.at("code").is_string()) {
        error = "language and code are required strings";
        return false;
    }
    plan.language   = params.at("language").get<std::string>();
    plan.stdin_data = params.at("code").get<std::string>();
    if (plan.stdin_data.empty()) {
        error = "code is empty";
        return false;
    }
    if (plan.stdin_data.size() > SERVER_TOOL_CODE_EXEC_MAX_SOURCE) {
        error = "code exceeds the 256 KiB source limit";
        return false;
    }
    plan.timeout_secs = std::clamp(json_value(params, "timeout", 10), 1, SERVER_TOOL_CODE_EXEC_MAX_TIMEOUT);
    plan.max_output   = std::min<size_t>(
            static_cast<size_t>(std::max(json_value(params, "max_output_size", int(SERVER_TOOL_CODE_EXEC_MAX_OUTPUT_SIZE)), 1024)),
            SERVER_TOOL_CODE_EXEC_MAX_OUTPUT_SIZE);
    plan.cwd          = json_value(params, "cwd", std::string());
    plan.repair_attempt = std::clamp(json_value(params, "repair_attempt", 0), 0, 2);
    if (plan.language == "powershell") {
#if defined(_WIN32)
        plan.args = { "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", "-" };
#else
        plan.args = { "pwsh", "-NoProfile", "-NonInteractive", "-Command", "-" };
#endif
    } else if (plan.language == "python") {
        const std::string interpreter = code_exec_python_interpreter();
        plan.args = interpreter == "py" ? std::vector<std::string>{ "py", "-3", "-I", "-" }
                                        : std::vector<std::string>{ interpreter, "-I", "-" };
    } else {
        error = "unsupported language: " + plan.language;
        return false;
    }
    // 1167 - syntactically invalid output never reaches the interpreter. The
    // source is delivered on stdin, so this parse is the only thing that sees
    // it before execution. A rejection enters the bounded rewrite loop: one
    // mechanical stage per attempt, each followed by a fresh validation, and
    // the remaining budget is the repair attempt carried from the last hint.
    auto ast = server_agent_safety::validate_code_ast(plan.language, plan.stdin_data);
    if (ast.valid) return true;
    bool syntax_defect = false;
    for (const auto & diagnostic : ast.diagnostics) {
        if (diagnostic.code == "ast_syntax_error" || diagnostic.code == "powershell_syntax_error") syntax_defect = true;
    }
    if (!syntax_defect) {
        error = "code_ast_validation_failed";
        return false;
    }
    std::string current = plan.stdin_data;
    std::string defect = "code_syntax_error";
    for (int stage = plan.repair_attempt; stage < 3; ++stage) {
        std::string next;
        if (!server_tools_code_exec_rewrite(plan.language, current, defect, stage, next)) continue;
        current = next;
        plan.repairs.push_back("stage-" + std::to_string(stage));
        ast = server_agent_safety::validate_code_ast(plan.language, current);
        if (ast.valid) {
            plan.stdin_data = current;
            plan.repaired = true;
            return true;
        }
    }
    error = "code_ast_validation_failed";
    return false;
}

json server_tools_code_exec_run(const code_exec_plan & plan,
        const std::function<bool(const std::string &)> & on_chunk,
        const std::function<bool()> & should_stop) {
    const auto started = std::chrono::steady_clock::now();
    const auto res     = run_subprocess(plan.args, plan.max_output, plan.timeout_secs, on_chunk,
            /*combine_stderr=*/true, plan.cwd, &plan.stdin_data, should_stop);
    const auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started).count();
    json receipt = {
        {"language", plan.language},
        {"interpreter", plan.args.empty() ? std::string() : plan.args.front()},
        {"exit_code", res.exit_code},
        {"timed_out", res.timed_out},
        {"output", res.output},
        {"duration_ms", duration_ms},
        {"source_sha256", hash_sha256_hex(plan.stdin_data.data(), plan.stdin_data.size())},
        {"repair_attempt", plan.repair_attempt},
        {"repaired", plan.repaired},
        {"repairs", plan.repairs},
    };
    if (res.exit_code == -1 && !res.timed_out) {
        receipt["error"] = "interpreter could not be started: " + (plan.args.empty() ? std::string() : plan.args.front());
    }
    if (res.exit_code != 0 || res.timed_out) {
        receipt["repair"] = server_tools_code_exec_repair_hint(
                plan.language, res.exit_code, res.timed_out, res.output, plan.repair_attempt);
    }
    return receipt;
}

json server_tools_code_exec_repair_hint(
        const std::string & language, int exit_code, bool timed_out,
        const std::string & output, int attempt) {
    attempt = std::clamp(attempt, 0, 2);
    constexpr int max_attempts = 3;
    std::string defect = "code_runtime_error";
    std::string summary = "the interpreter exited with code " + std::to_string(exit_code);

    if (exit_code == -1 && !timed_out) {
        defect = "code_interpreter_unavailable";
        summary = "the interpreter could not be started";
    } else if (timed_out) {
        defect = "code_timeout";
        summary = "the interpreter was killed at the timeout";
    } else {
        std::string lower = output;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const auto has = [&lower](const char * needle) {
            return lower.find(needle) != std::string::npos;
        };
        if (language == "python") {
            if (has("syntaxerror") || has("indentationerror")) {
                defect = "code_syntax_error";
                summary = "python rejected the source syntax";
            } else if (has("nameerror")) {
                defect = "code_name_error";
                summary = "python raised NameError for an undefined name";
            } else if (has("modulenotfounderror") || has("importerror")) {
                defect = "code_import_error";
                summary = "python could not import a required module";
            } else if (has("typeerror")) {
                defect = "code_type_error";
                summary = "python raised TypeError for the given values";
            }
        } else if (language == "powershell") {
            if (has("parsererror")) {
                defect = "code_syntax_error";
                summary = "powershell rejected the source syntax";
            } else if (has("commandnotfoundexception")) {
                defect = "code_command_missing";
                summary = "powershell could not resolve a command";
            }
        }
    }

    const bool repairable = defect != "code_interpreter_unavailable";
    const bool retry_allowed = repairable && attempt + 1 < max_attempts;
    return {
        {"repairable", repairable},
        {"retry_allowed", retry_allowed},
        {"attempt", attempt},
        {"max_attempts", max_attempts},
        {"defect_code", defect},
        {"summary", summary},
        {"hint", retry_allowed
                ? "submit a corrected candidate with repair_attempt=" + std::to_string(attempt + 1)
                : std::string("no further automatic retry")},
    };
}

struct server_tool_code_exec : server_tool {
    server_tool_code_exec() {
        name            = "code_exec";
        display_name    = "Execute code";
        uses_cwd        = true;
        permission_write = true;
        support_stream  = true;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "Execute a short code snippet in a native interpreter (PowerShell or Python) and "
                                "return its output (stdout and stderr combined) with the exit code. The source is "
                                "syntax-checked before anything runs."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"description",     {{"type", "string"},  {"description", "Short plain-language description of what the code does, starting with a verb, e.g. 'Count lines in a file'. 3 to 10 words. Shown to the user."}}},
                        {"language",        {{"type", "string"},  {"enum", json::array({"powershell", "python"})}, {"description", "Native interpreter to run the code with."}}},
                        {"code",            {{"type", "string"},  {"description", "Code to execute. It is piped to the interpreter on stdin, never interpolated into a shell command line."}}},
                        {"timeout",         {{"type", "integer"}, {"description", string_format("Timeout in seconds (default 10, max %d)", SERVER_TOOL_CODE_EXEC_MAX_TIMEOUT)}}},
                        {"max_output_size", {{"type", "integer"}, {"description", string_format("Maximum output size in bytes (default %zu, max %zu)", SERVER_TOOL_CODE_EXEC_MAX_OUTPUT_SIZE, SERVER_TOOL_CODE_EXEC_MAX_OUTPUT_SIZE)}}},
                        {"cwd",             {{"type", "string"},  {"description", "Working directory (defaults to the server working directory)."}}},
                        {"repair_attempt",  {{"type", "integer"}, {"description", "Set to the attempt from the previous failed run's repair hint when resubmitting a corrected candidate (0-2)."}}},
                    }},
                    {"required", json::array({"description", "language", "code"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream * st, const std::function<bool()> & should_stop) const override {
        code_exec_plan plan;
        std::string    error;
        if (!server_tools_code_exec_plan(params, plan, error)) {
            return {{"error", error}};
        }
        if (st) {
            const json receipt = server_tools_code_exec_run(plan,
                    [st](const std::string & chunk) {
                        st->push(chunk);
                        return !st->alive || st->alive();
                    },
                    [st] { return st->alive && !st->alive(); });
            if (st->alive && !st->alive()) {
                return json();
            }
            std::string tail = string_format("\n[exit code: %d]", receipt.value("exit_code", -1));
            if (receipt.value("timed_out", false)) {
                tail += " [exit due to timed out]";
            }
            st->push(tail);
            return json();
        }
        return server_tools_code_exec_run(plan, nullptr, should_stop);
    }
};

//
// background_task: list, read and stop the background tasks of the conversation
//

struct server_tool_background_task : server_tool {
    tools_tasks * tasks;

    explicit server_tool_background_task(tools_tasks * tasks) : tasks(tasks) {
        name = "background_task";
        display_name = "Background task";
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "List the background tasks started by exec_shell_command in this conversation, read the output a task printed since the last read, or stop a task."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"action",  {{"type", "string"},  {"enum", json::array({"list", "output", "stop"})}}},
                        {"task_id", {{"type", "integer"}, {"description", "Task to read or stop, not needed to list"}}},
                    }},
                    {"required", json::array({"action"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        const std::string conv_id = json_value(params, "conversation_id", std::string());
        if (conv_id.empty()) {
            return {{"error", "background tasks belong to a conversation: the client must send the X-Conversation-Id header"}};
        }
        const std::string action = params.at("action").get<std::string>();

        if (action == "list") {
            std::string text;
            for (const auto & t : tasks->list({conv_id})) {
                text += string_format("%d: %s", t.at("id").get<int>(), t.at("status").get<std::string>().c_str());
                if (t.contains("exit_code")) {
                    text += string_format(" (exit code: %d)", t.at("exit_code").get<int>());
                }
                text += ", " + t.at("command").get<std::string>() + "\n";
            }
            return {{"plain_text_response", text.empty() ? "no background task" : text}};
        }

        const int requested_id = json_value(params, "task_id", 0);
        tools_task_ptr task = tasks->get(requested_id, conv_id);
        if (!task) {
            tools_tasks::completed_wait_cache_entry cached;
            if (action == "output" && tasks->find_completed(requested_id, conv_id, cached)) {
                tools_task_read r;
                r.text = cached.output_utf8;
                r.next = cached.output_utf8.size();
                return {
                    {"plain_text_response", tools_task_report(r, cached.info)},
                    {"wait_cached", true},
                    {"output_sha256", cached.output_sha256},
                };
            }
            return {{"error", "no such background task in this conversation"}};
        }
        if (action == "stop") {
            tasks->stop(*task);
        } else if (action != "output") {
            return {{"error", "unknown action: " + action}};
        }
        return {{"plain_text_response", tools_task_report(tasks->read_for_model(*task), tasks->to_json(*task))}};
    }
};

//
// write_file: create or overwrite a file
//

struct server_tool_write_file : server_tool {
    server_tool_write_file() {
        name = "write_file";
        display_name = "Write file";
        uses_cwd = true;
        permission_write = true;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "Write content to a file, creating it (including parent directories) if it does not exist. May use with edit_file for more complex edits."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path",    {{"type", "string"}, {"description", "Path of the file to write"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "write"}}},
                        {"content", {{"type", "string"}, {"description", "Content to write"}}},
                    }},
                    {"required", json::array({"path", "content"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        std::string path    = params.at("path").get<std::string>();
        std::string content = params.at("content").get<std::string>();

        auto io = make_tools_io(params);
        if (!io->write_file(path, content)) {
            return {{"error", "failed to write file: " + path}};
        }

        return {{"result", "file written successfully"}, {"path", path}, {"bytes", content.size()}};
    }
};

//
// edit_file: exact text replacement, one or more edits per call
//

struct server_tool_edit_file : server_tool {
    server_tool_edit_file() {
        name = "edit_file";
        display_name = "Edit file";
        uses_cwd = true;
        permission_write = true;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description",
                    "Edit a file using exact text replacement. Each edits[].old_text must be unique in the file "
                    "and is matched against the original content, not incrementally. Merge nearby changes into "
                    "one edit instead of overlapping edits. Use write_file to replace the whole file."},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path",  {{"type", "string"}, {"description", "Path to the file to edit"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}}},
                        {"preview", {{"type", "boolean"}, {"description", "Plan the edit and return the diff without writing anything"}}},
                        {"edits", {
                            {"type", "array"},
                            {"description", "One or more exact text replacements to apply"},
                            {"items", {
                                {"type", "object"},
                                {"properties", {
                                    {"old_text", {{"type", "string"}, {"description", "Exact text to find; must be unique in the file and must not overlap with other edits"}}},
                                    {"new_text", {{"type", "string"}, {"description", "Text to replace old_text with"}}},
                                }},
                                {"required", json::array({"old_text", "new_text"})},
                            }},
                        }},
                    }},
                    {"required", json::array({"path", "edits"})},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        std::string path = params.at("path").get<std::string>();
        const json & edits_json = params.at("edits");

        if (!edits_json.is_array() || edits_json.empty()) {
            return {{"error", "\"edits\" must be a non-empty array"}};
        }

        struct edit_req {
            std::string old_text;
            std::string new_text;
        };
        std::vector<edit_req> edits;
        edits.reserve(edits_json.size());
        for (const auto & e : edits_json) {
            edit_req er;
            er.old_text = e.at("old_text").get<std::string>();
            er.new_text = e.at("new_text").get<std::string>();
            if (er.old_text.empty()) {
                return {{"error", string_format("edits[%zu].old_text must not be empty", edits.size())}};
            }
            edits.push_back(std::move(er));
        }

        auto io = make_tools_io(params);
        std::string original_content;
        if (!io->read_file(path, original_content)) {
            return {{"error", "failed to open file: " + path}};
        }

        // does any old_text need fuzzy matching (no exact match found)?
        bool any_fuzzy = false;
        for (size_t i = 0; i < edits.size(); i++) {
            if (original_content.find(edits[i].old_text) != std::string::npos) continue;
            std::string fuzzy_content = normalize_for_fuzzy_match(original_content);
            std::string fuzzy_old     = normalize_for_fuzzy_match(edits[i].old_text);
            if (fuzzy_content.find(fuzzy_old) == std::string::npos) {
                return {{"error", string_format(
                    "could not find edits[%zu].old_text in %s, it must match the file's current content exactly",
                    i, path.c_str())}};
            }
            any_fuzzy = true;
        }

        std::string base_content = any_fuzzy ? normalize_for_fuzzy_match(original_content) : original_content;

        // uniqueness check always uses fuzzy-normalized text, so a whitespace-only duplicate still counts
        std::vector<matched_edit> matched;
        matched.reserve(edits.size());
        for (size_t i = 0; i < edits.size(); i++) {
            std::string needle = any_fuzzy ? normalize_for_fuzzy_match(edits[i].old_text) : edits[i].old_text;
            size_t occurrences = count_occurrences(
                normalize_for_fuzzy_match(original_content),
                normalize_for_fuzzy_match(edits[i].old_text));
            if (occurrences > 1) {
                return {{"error", string_format(
                    "found %zu occurrences of edits[%zu].old_text in %s, it must be unique",
                    occurrences, i, path.c_str())}};
            }
            size_t idx = base_content.find(needle);
            matched.push_back({i, idx, needle.size(), edits[i].new_text});
        }

        std::sort(matched.begin(), matched.end(), [](const matched_edit & a, const matched_edit & b) {
            return a.match_index < b.match_index;
        });
        for (size_t i = 1; i < matched.size(); i++) {
            if (matched[i - 1].match_index + matched[i - 1].match_length > matched[i].match_index) {
                return {{"error", string_format(
                    "edits[%zu] and edits[%zu] overlap in %s; merge them into one edit or target disjoint regions",
                    matched[i - 1].edit_index, matched[i].edit_index, path.c_str())}};
            }
        }

        std::string new_content = any_fuzzy
            ? apply_replacements_preserving_unchanged_lines(original_content, base_content, matched)
            : apply_replacements(base_content, matched, 0);

        if (new_content == original_content) {
            return {{"error", "no changes made: the replacement(s) produced identical content"}};
        }

        // 1172 - on the host runtime the write is a two-phase journal
        // transaction: the plan is validated against the file on disk, the
        // commit keeps the pre-image as an automatic undo point, and a preview
        // request writes nothing. Remote runtimes keep their own write path.
        const bool local_runtime = json_value(params, "runtime", std::string()).empty();
        const bool two_phase_enabled =
                server_runtime_hub::RuntimeHub::instance().features().is_enabled("two_phase_edits");
        if (local_runtime && two_phase_enabled) {
            auto & journal = server_edit_transaction::shared_journal();
            const std::string resolved = io->resolve(path);
            const auto staged = journal.stage(resolved, new_content);
            if (!staged.ok) {
                return {{"error", "edit transaction refused: " + staged.error}};
            }
            if (json_value(params, "preview", false)) {
                return {{"result", "preview only; nothing written"}, {"path", path},
                        {"plan_id", staged.plan_id}, {"preview", staged.preview},
                        {"edits_applied", (int) matched.size()}};
            }
            const auto committed = journal.commit(staged.plan_id);
            if (!committed.ok) {
                return {{"error", "edit transaction commit failed: " + committed.error}};
            }
            return {{"result", "file edited successfully"}, {"path", path},
                    {"edits_applied", (int) matched.size()},
                    {"undo_id", committed.undo_id}, {"preview", staged.preview}};
        }

        if (!io->write_file(path, new_content)) {
            return {{"error", "failed to write file: " + path}};
        }

        return {{"result", "file edited successfully"}, {"path", path}, {"edits_applied", (int) matched.size()}};
    }

private:
    // strip trailing whitespace, normalize smart quotes/dashes/spaces to ASCII
    static std::string normalize_line_for_fuzzy_match(const std::string & line) {
        size_t end = line.size();
        while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\t' || line[end - 1] == '\r')) {
            end--;
        }
        std::string s = line.substr(0, end);

        auto replace_all = [](std::string & str, const std::string & from, const std::string & to) {
            if (from.empty()) return;
            size_t pos = 0;
            while ((pos = str.find(from, pos)) != std::string::npos) {
                str.replace(pos, from.size(), to);
                pos += to.size();
            }
        };

        // smart single quotes -> '
        for (unsigned char b : {0x98, 0x99, 0x9A, 0x9B}) {
            replace_all(s, std::string("\xE2\x80") + (char) b, "'");
        }
        // smart double quotes -> "
        for (unsigned char b : {0x9C, 0x9D, 0x9E, 0x9F}) {
            replace_all(s, std::string("\xE2\x80") + (char) b, "\"");
        }
        // various dashes -> -
        for (unsigned char b = 0x90; b <= 0x95; b++) {
            replace_all(s, std::string("\xE2\x80") + (char) b, "-");
        }
        replace_all(s, "\xE2\x88\x92", "-"); // minus sign
        // special spaces -> ' '
        replace_all(s, "\xC2\xA0", " "); // no-break space
        for (unsigned char b = 0x82; b <= 0x8A; b++) {
            replace_all(s, std::string("\xE2\x80") + (char) b, " ");
        }
        replace_all(s, "\xE2\x80\xAF", " "); // narrow no-break space
        replace_all(s, "\xE2\x81\x9F", " "); // medium mathematical space
        replace_all(s, "\xE3\x80\x80", " "); // ideographic space

        return s;
    }

    // applies the per-line transform above to every line; preserves line count/positions
    static std::string normalize_for_fuzzy_match(const std::string & content) {
        std::string result;
        result.reserve(content.size());
        size_t start = 0;
        while (true) {
            size_t nl = content.find('\n', start);
            bool   is_last = nl == std::string::npos;
            std::string line = is_last ? content.substr(start) : content.substr(start, nl - start);
            result += normalize_line_for_fuzzy_match(line);
            if (is_last) break;
            result += '\n';
            start = nl + 1;
        }
        return result;
    }

    // lines with trailing '\n' kept, so untouched ones can be reconstructed verbatim
    static std::vector<std::string> split_lines_with_endings(const std::string & content) {
        std::vector<std::string> lines;
        size_t start = 0;
        while (start < content.size()) {
            size_t nl = content.find('\n', start);
            if (nl == std::string::npos) {
                lines.push_back(content.substr(start));
                break;
            }
            lines.push_back(content.substr(start, nl - start + 1));
            start = nl + 1;
        }
        return lines;
    }

    struct line_span {
        size_t start;
        size_t end;
    };

    static std::vector<line_span> get_line_spans(const std::string & content) {
        std::vector<line_span> spans;
        size_t offset = 0;
        for (const auto & line : split_lines_with_endings(content)) {
            spans.push_back({offset, offset + line.size()});
            offset += line.size();
        }
        return spans;
    }

    // count non-overlapping occurrences of `needle` in `content`
    static size_t count_occurrences(const std::string & content, const std::string & needle) {
        if (needle.empty()) return 0;
        size_t count = 0, pos = 0;
        while ((pos = content.find(needle, pos)) != std::string::npos) {
            count++;
            pos += needle.size();
        }
        return count;
    }

    struct matched_edit {
        size_t      edit_index;
        size_t      match_index;  // offset into the "base content" (see below)
        size_t      match_length;
        std::string new_text;
    };

    // replacements must be sorted ascending by match_index and non-overlapping
    static std::string apply_replacements(
            const std::string & content,
            const std::vector<matched_edit> & replacements,
            size_t offset) {
        std::string result = content;
        for (auto it = replacements.rbegin(); it != replacements.rend(); ++it) {
            size_t local_index = it->match_index - offset;
            result = result.substr(0, local_index) + it->new_text + result.substr(local_index + it->match_length);
        }
        return result;
    }

    // widen a replacement's byte range to the line(s) of `lines` it touches
    static bool get_replacement_line_range(
            const std::vector<line_span> & lines,
            size_t match_index, size_t match_length,
            size_t & out_start_line, size_t & out_end_line /* exclusive */) {
        size_t replacement_start = match_index;
        size_t replacement_end   = match_index + match_length;

        size_t start_line = (size_t) -1;
        for (size_t i = 0; i < lines.size(); i++) {
            if (replacement_start >= lines[i].start && replacement_start < lines[i].end) {
                start_line = i;
                break;
            }
        }
        if (start_line == (size_t) -1) return false;

        size_t end_line = start_line;
        while (end_line < lines.size() && lines[end_line].end < replacement_end) {
            end_line++;
        }
        if (end_line >= lines.size()) return false;

        out_start_line = start_line;
        out_end_line   = end_line + 1;
        return true;
    }

    // like apply_replacements, but untouched lines come from `original_content`
    static std::string apply_replacements_preserving_unchanged_lines(
            const std::string & original_content,
            const std::string & base_content,
            const std::vector<matched_edit> & replacements /* ascending, non-overlapping */) {
        auto original_lines = split_lines_with_endings(original_content);
        auto base_lines      = get_line_spans(base_content);

        struct group {
            size_t start_line;
            size_t end_line; // exclusive
            std::vector<matched_edit> reps;
        };
        std::vector<group> groups;

        for (const auto & rep : replacements) {
            size_t start_line = 0, end_line = 0;
            get_replacement_line_range(base_lines, rep.match_index, rep.match_length, start_line, end_line);
            if (!groups.empty() && start_line < groups.back().end_line) {
                groups.back().end_line = std::max(groups.back().end_line, end_line);
                groups.back().reps.push_back(rep);
            } else {
                groups.push_back({start_line, end_line, {rep}});
            }
        }

        size_t original_line_index = 0;
        std::string result;
        for (auto & g : groups) {
            for (size_t i = original_line_index; i < g.start_line; i++) {
                result += original_lines[i];
            }

            size_t group_start_offset = base_lines[g.start_line].start;
            size_t group_end_offset   = base_lines[g.end_line - 1].end;
            std::string slice = base_content.substr(group_start_offset, group_end_offset - group_start_offset);
            result += apply_replacements(slice, g.reps, group_start_offset);

            original_line_index = g.end_line;
        }
        for (size_t i = original_line_index; i < original_lines.size(); i++) {
            result += original_lines[i];
        }

        return result;
    }
};

//
// get_info: returns runtime info (OS name/version and cwd)
//

static constexpr size_t SERVER_TOOL_GET_INFO_MAX_OUTPUT = 4096;
static constexpr int    SERVER_TOOL_GET_INFO_TIMEOUT    = 5; // seconds

struct server_tool_get_info : server_tool {
    server_tool_get_info() {
        name = "get_info";
        display_name = "Get Runtime Info";
        uses_cwd = true;
        permission_write = false;
    }

    json get_definition() const override {
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", "Returns runtime info: the OS name/version and the current working directory"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", json::object()},
                }},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        auto io = make_tools_io(params);

        // inside an isolate, we always use the linux command
#ifdef _WIN32
        std::vector<std::string> args = !json_value(params, "runtime", std::string()).empty()
            ? std::vector<std::string>{"uname", "-a"}
            : std::vector<std::string>{"cmd", "/c", "ver"};
#else
        std::vector<std::string> args = {"uname", "-a"};
#endif

        auto res = io->run(args, SERVER_TOOL_GET_INFO_MAX_OUTPUT, SERVER_TOOL_GET_INFO_TIMEOUT);
        // "ver" prints a blank line before the version, so the output is stripped on both ends;
        // a failed spawn or a timeout leaves a diagnostic in res.output, which is not an OS name
        std::string os_info = res.exit_code == 0 && !res.timed_out ? string_strip(res.output) : "unknown";

        std::string cwd = json_value(params, "cwd", std::string());
        if (cwd.empty()) {
            if (json_value(params, "runtime", std::string()).empty()) {
                std::error_code ec;
                cwd = fs::current_path(ec).generic_string();
            } else {
                auto pwd = io->run({"pwd"}, SERVER_TOOL_GET_INFO_MAX_OUTPUT, SERVER_TOOL_GET_INFO_TIMEOUT);
                cwd = pwd.exit_code == 0 && !pwd.timed_out ? string_strip(pwd.output) : "unknown";
            }
        }

        return {
            {"os",  os_info},
            {"cwd", cwd},
        };
    }
};

struct server_tool_stream_result : server_task_result {
    std::string chunk;
    json data; // fields sent beside the chunk, e.g. the exec_id of a command
    bool done = false;
    std::string error_msg;

    json to_json() override {
        if (!done) {
            json result = {{"chunk", chunk}};
            if (data.is_object()) {
                for (const auto & item : data.items()) {
                    result[item.key()] = item.value();
                }
            }
            return result;
        } else {
            json result = {{"done", true}};
            if (!error_msg.empty()) {
                result["error"] = error_msg;
            }
            return result;
        }
    }
};

void server_tool::stream::push(const std::string & chunk) {
    if (chunk.empty()) return;
    auto r = std::make_unique<server_tool_stream_result>();
    r->id    = id;
    r->chunk = chunk;
    qr.send(std::move(r));
}

void server_tool::stream::push_data(const json & data) {
    auto r = std::make_unique<server_tool_stream_result>();
    r->id   = id;
    r->data = data;
    qr.send(std::move(r));
}

struct server_tools_res : server_http_res {
    std::thread worker;
    server_response * qr = nullptr; // set only for streaming responses
    int id = -1;

    ~server_tools_res() override {
        if (worker.joinable()) {
            worker.join();
        }
        if (qr) {
            qr->remove_waiting_task_id(id);
        }
    }
};

namespace {

constexpr size_t MCP_DISPATCH_SCHEMA_MAX_BYTES = 1024u * 1024u;
constexpr size_t MCP_DISPATCH_ARGS_MAX_BYTES = 1024u * 1024u;

std::string bounded_sha256(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

struct mcp_dispatch_rejection : std::runtime_error {
    json receipt;

    mcp_dispatch_rejection(const std::string & message, json value)
        : std::runtime_error(message), receipt(std::move(value)) {}
};

size_t skip_json_space(std::string_view bytes, size_t pos) {
    while (pos < bytes.size() && (bytes[pos] == ' ' || bytes[pos] == '\t' || bytes[pos] == '\r' || bytes[pos] == '\n')) ++pos;
    return pos;
}

bool scan_json_string(std::string_view bytes, size_t start, size_t & end) {
    if (start >= bytes.size() || bytes[start] != '"') return false;
    bool escaped = false;
    for (size_t i = start + 1; i < bytes.size(); ++i) {
        const char ch = bytes[i];
        if (escaped) {
            escaped = false;
        } else if (ch == '\\') {
            escaped = true;
        } else if (ch == '"') {
            end = i + 1;
            return true;
        }
    }
    return false;
}

bool scan_json_value(std::string_view bytes, size_t start, size_t & end) {
    if (start >= bytes.size()) return false;
    if (bytes[start] == '"') return scan_json_string(bytes, start, end);
    if (bytes[start] != '{' && bytes[start] != '[') {
        end = start;
        while (end < bytes.size() && bytes[end] != ',' && bytes[end] != '}' && bytes[end] != ']' &&
                bytes[end] != ' ' && bytes[end] != '\t' && bytes[end] != '\r' && bytes[end] != '\n') ++end;
        return end > start;
    }

    size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (size_t i = start; i < bytes.size(); ++i) {
        const char ch = bytes[i];
        if (in_string) {
            if (escaped) escaped = false;
            else if (ch == '\\') escaped = true;
            else if (ch == '"') in_string = false;
            continue;
        }
        if (ch == '"') {
            in_string = true;
        } else if (ch == '{' || ch == '[') {
            ++depth;
        } else if (ch == '}' || ch == ']') {
            if (depth == 0) return false;
            if (--depth == 0) {
                end = i + 1;
                return true;
            }
        }
    }
    return false;
}

bool extract_raw_json_member(std::string_view bytes, std::string_view wanted, std::string & value) {
    size_t pos = skip_json_space(bytes, 0);
    if (pos >= bytes.size() || bytes[pos++] != '{') return false;
    bool found = false;
    while (true) {
        pos = skip_json_space(bytes, pos);
        if (pos >= bytes.size()) return false;
        if (bytes[pos] == '}') return found;

        const size_t key_start = pos;
        size_t key_end = 0;
        if (!scan_json_string(bytes, key_start, key_end)) return false;
        // nlohmann/json's input overloads accept owning strings and streams,
        // but not std::string_view on every supported version. Materialize
        // only the bounded key slice after the scanner has found its end.
        const std::string key_bytes(bytes.substr(key_start, key_end - key_start));
        const json key_json = json::parse(key_bytes);
        if (!key_json.is_string()) return false;
        pos = skip_json_space(bytes, key_end);
        if (pos >= bytes.size() || bytes[pos++] != ':') return false;
        pos = skip_json_space(bytes, pos);
        const size_t value_start = pos;
        size_t value_end = 0;
        if (!scan_json_value(bytes, value_start, value_end)) return false;
        if (key_json.get<std::string>() == wanted) {
            // Match nlohmann's last-key-wins behavior while retaining the
            // exact source bytes selected from the request body.
            value.assign(bytes.data() + value_start, value_end - value_start);
            found = true;
        }
        pos = skip_json_space(bytes, value_end);
        if (pos >= bytes.size()) return false;
        if (bytes[pos] == ',') {
            ++pos;
            continue;
        }
        if (bytes[pos] == '}') return found;
        return false;
    }
}

json mcp_dispatch_reject_receipt(const std::string & tool_name, const std::string & capability,
        const json & schema, const json & params, const std::string & reason) {
    const std::string schema_bytes = schema.dump();
    const std::string args_bytes = params.dump();
    const std::string safe_tool_name = tool_name.substr(0, 128);
    const json manifest = {
        {"tool", safe_tool_name},
        {"access", capability},
        {"read_only", false},
    };
    const std::string material = json{
        {"tool", safe_tool_name},
        {"capability", manifest},
        {"schema_sha256", bounded_sha256(schema_bytes)},
        {"arguments_sha256", bounded_sha256(args_bytes)},
        {"reason", reason},
    }.dump();
    return {
        {"status", "rejected"},
        {"capability", manifest},
        {"schema_sha256", bounded_sha256(schema_bytes)},
        {"arguments_sha256", bounded_sha256(args_bytes)},
        {"reason_code", reason},
        {"receipt_sha256", bounded_sha256(material)},
    };
}

thread_local std::string active_mcp_flight_scope_hash;

void record_mcp_dispatch_event(const server_mcp_tool_def & def, const json & params,
        server_flight_recorder::reason why, server_flight_recorder::admission decision) {
    const std::string args_bytes = params.dump();
    const std::string tool_name = def.server_name + "/" + def.name;
    const std::string schema_hash = bounded_sha256(def.input_schema.dump());
    const std::string args_hash = bounded_sha256(args_bytes);
    // Scope MCP faults to the active client conversation so the standard
    // flight-recorder endpoint can retrieve them with native-tool events.
    const std::string scope_hash = active_mcp_flight_scope_hash.empty()
            ? bounded_sha256("mcp-tool-capability\n" + tool_name)
            : active_mcp_flight_scope_hash;
    const std::string operation_id = "req-" + bounded_sha256(tool_name + "\n" + schema_hash + "\n" + args_hash);
    server_flight_recorder::record_fields fields;
    fields.scope_hash = scope_hash;
    fields.operation_id = operation_id;
    fields.where = why == server_flight_recorder::reason::tool_error
            ? server_flight_recorder::stage::tool_dispatch
            : server_flight_recorder::stage::tool_preflight;
    fields.decision = decision;
    fields.why = why;
    fields.payload_bytes = static_cast<int64_t>(std::min<size_t>(args_bytes.size(), INT64_MAX));
    server_flight_recorder::shared_recorder().record(fields);
}

bool server_tools_mcp_preflight_impl(const server_mcp_tool_def & def, const json & params, json & receipt) {
    const std::string tool_name = def.server_name + "/" + def.name;
    const std::string schema_bytes = def.input_schema.is_null() ? std::string("{}") : def.input_schema.dump();
    const std::string args_bytes = params.dump();
    const bool read_only = def.has_annotations && def.read_only_hint && !def.destructive_hint;
    const std::string action = read_only ? "read" : "write";
    auto reject = [&](const std::string & code) {
        receipt = mcp_dispatch_reject_receipt(tool_name, action, def.input_schema, params, code);
        return false;
    };

    // MCP tools without trusted annotations are treated as write-capable. A
    // declared readOnlyHint is used only when the server did not also declare
    // the tool destructive. Keep the original schema and parameters
    // untouched; validation must never coerce arguments for execution.
    if (schema_bytes.size() > MCP_DISPATCH_SCHEMA_MAX_BYTES) return reject("schema_too_large");
    if (args_bytes.size() > MCP_DISPATCH_ARGS_MAX_BYTES) return reject("arguments_too_large");
    if (!params.is_object()) return reject("arguments_not_object");
    if (!def.input_schema.is_null() && !def.input_schema.is_object()) return reject("schema_not_object");

    // 1166 - compiled standing orders run in the same preflight as the CRepair
    // gate, before the process boundary is crossed. No installed orders means
    // no change to existing dispatch behavior.
    {
        nlohmann::json native_params;
        try {
            native_params = nlohmann::json::parse(params.dump());
        } catch (...) {
            native_params = nlohmann::json::object();
        }
        const auto order = server_standing_orders::check_shared_tool(tool_name, native_params);
        if (order.blocked) {
            receipt = mcp_dispatch_reject_receipt(tool_name, action, def.input_schema, params,
                    "standing_order_violation");
            receipt["standing_order"] = json::parse(order.to_json().dump());
            return false;
        }
    }

    json schema = def.input_schema;
    if (schema.is_null() || schema.empty()) schema = {{"type", "object"}};

    server_agent_safety::validation_result validation;
    try {
        // server-tools uses common_json while the independent safety module
        // uses nlohmann::json. Round-trip only the bounded JSON payloads so
        // validation receives an unambiguous data value instead of relying on
        // iterator-based implicit conversion between the wrapper types.
        const nlohmann::json strict_schema = nlohmann::json::parse(schema.dump());
        const nlohmann::json strict_params = nlohmann::json::parse(params.dump());
        validation = server_agent_safety::validate_tool_args_strict(strict_schema, strict_params);
    } catch (...) {
        return reject("schema_validation_failed");
    }
    if (!validation.valid) {
        reject("schema_validation_failed");
        // Keep a stable machine-readable diagnostic in the receipt while
        // avoiding raw argument values or validator prose in the response.
        receipt["validator_code"] = validation.diagnostics.empty()
                ? "unspecified"
                : validation.diagnostics.front().code;
        return false;
    }
    if (validation.repaired) return reject("arguments_require_coercion");

    if (params.contains("language") && params.at("language").is_string() &&
            params.contains("code") && params.at("code").is_string()) {
        const auto ast = server_agent_safety::validate_code_ast(
                params.at("language").get<std::string>(), params.at("code").get<std::string>());
        if (!ast.valid) return reject("code_ast_validation_failed");
    }

    receipt = json::object();
    return true;
}

bool server_tools_extract_raw_params_impl(const std::string & body, std::string & raw_params) {
    try {
        if (!json::parse(body).is_object()) return false;
        if (extract_raw_json_member(body, "params", raw_params)) return json::parse(raw_params).is_object();
        raw_params = "{}";
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

// Kept as a narrow, deterministic seam for the server component tests. The
// live MCP dispatcher calls the same preflight before crossing the process
// boundary.
bool server_tools_mcp_preflight(const server_mcp_tool_def & def, const json & params, json & receipt) {
    return server_tools_mcp_preflight_impl(def, params, receipt);
}

bool server_tools_extract_raw_params(const std::string & body, std::string & raw_params) {
    return server_tools_extract_raw_params_impl(body, raw_params);
}

//
// server_mcp_tool: exposes one tool from a running MCP server as a server_tool.
//
struct server_mcp_tool : server_tool {
    std::string server_name;
    std::string tool_name;
    server_mcp_tool_def def;
    server_mcp & mcp_mgr;
    mutable server_agent_safety::CRepairDispatchGate crepair_gate;
    mutable server_agent_safety::LoopCircuitBreaker loop_breaker;

    server_mcp_tool(server_mcp_tool_def d, server_mcp & mgr)
        : server_name(d.server_name)
        , tool_name(d.name)
        , def(std::move(d))
        , mcp_mgr(mgr)
    {
        name = server_name + "_" + tool_name;
        display_name = name;
        // A server-declared read-only annotation is honored only when the
        // server did not also mark the tool destructive; otherwise the tool
        // stays write-capable.
        permission_write = !(def.has_annotations && def.read_only_hint && !def.destructive_hint);
        support_stream = false;
    }

    std::string type() const override { return "mcp"; }

    // names the server, so a client can group its tools without splitting <server>_<tool>
    json to_json() const override {
        json res = server_tool::to_json();
        res["mcp_server"] = server_name;
        const bool read_only = !permission_write;
        res["capability_manifest"] = {
            {"schema", "mcp_tool_capability_v1"},
            {"tool", server_name + "/" + tool_name},
            // Annotations are attributed, never treated as verified facts:
            // without them the tool stays conservatively write-capable.
            {"access", read_only ? "read" : "write"}, {"read_only", read_only},
            {"external_side_effect", read_only ? "none_declared" : "possible"},
            {"classification_source", def.has_annotations ? "server_annotation" : "conservative_default"},
            {"destructive_hint", def.destructive_hint},
            {"open_world_hint", def.open_world_hint},
            {"schema_sha256", bounded_sha256(def.input_schema.dump())},
        };
        return res;
    }

    json get_definition() const override {
        json schema = def.input_schema;
        if (schema.is_null() || !schema.is_object()) {
            schema = json::object();
        }
        try {
            const nlohmann::json native_schema = nlohmann::json::parse(schema.dump());
            if (server_agent_safety::CRepairDispatchGate::supports_code_repair(native_schema)) {
                schema = json::parse(server_agent_safety::CRepairDispatchGate::client_schema(native_schema).dump());
            }
        } catch (...) {
            // Keep the source MCP schema unchanged if it cannot be represented
            // by the strict CRepair schema adapter; dispatch will fail closed.
        }
        return {
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", def.description},
                {"parameters", schema},
            }},
        };
    }

    json invoke(json params, server_tool::stream *, const std::function<bool()> & should_stop) const override {
        json receipt;
        json dispatch_params = params;
        nlohmann::json breaker_args;
        try { breaker_args = nlohmann::json::parse(params.dump()); }
        catch (...) { breaker_args = nlohmann::json::object(); }
        const std::string qualified_tool = server_name + "/" + tool_name;
        const auto breaker_state = loop_breaker.check_attempt(qualified_tool, breaker_args);
        if (breaker_state.blocked) {
            receipt = mcp_dispatch_reject_receipt(qualified_tool, "write", def.input_schema, params,
                    "loop_circuit_open");
            receipt["loop_guard"] = {{"blocked", true}, {"failure_count", breaker_state.failure_count},
                    {"tuple_sha256", breaker_state.tuple_hash}, {"hint", breaker_state.prunetir_hint}};
            record_mcp_dispatch_event(def, params, server_flight_recorder::reason::circuit_breaker,
                    server_flight_recorder::admission::refused);
            throw mcp_dispatch_rejection("MCP tool call blocked after repeated identical failures", std::move(receipt));
        }
        bool preflight_ok = false;
        bool code_capable_schema = false;
        try {
            code_capable_schema = server_agent_safety::CRepairDispatchGate::supports_code_repair(
                    nlohmann::json::parse(def.input_schema.dump()));
        } catch (...) {
            code_capable_schema = false;
        }
        if (code_capable_schema) {
            // 1166 - standing orders apply to code-capable MCP tools too; this
            // path otherwise goes straight to CRepair and would skip them.
            {
                const auto order = server_standing_orders::check_shared_tool(qualified_tool, breaker_args);
                if (order.blocked) {
                    receipt = mcp_dispatch_reject_receipt(qualified_tool, "write", def.input_schema, params,
                            "standing_order_violation");
                    receipt["standing_order"] = json::parse(order.to_json().dump());
                    record_mcp_dispatch_event(def, params,
                            server_flight_recorder::reason::capability_denied,
                            server_flight_recorder::admission::refused);
                    throw mcp_dispatch_rejection("MCP tool call blocked by a standing order",
                            std::move(receipt));
                }
            }
            try {
                nlohmann::json verified_args;
                nlohmann::json gate_receipt;
                preflight_ok = crepair_gate.preflight(server_name + "/" + tool_name,
                        nlohmann::json::parse(def.input_schema.dump()), nlohmann::json::parse(params.dump()),
                        verified_args, gate_receipt);
                receipt = json::parse(gate_receipt.dump());
                if (preflight_ok) dispatch_params = json::parse(verified_args.dump());
            } catch (...) {
                preflight_ok = false;
                receipt = mcp_dispatch_reject_receipt(server_name + "/" + tool_name, "write",
                        def.input_schema, params, "crepair_preflight_failed");
            }
        } else {
            preflight_ok = server_tools_mcp_preflight_impl(def, params, receipt);
        }
        if (!preflight_ok) {
            server_flight_recorder::reason why = server_flight_recorder::reason::tool_schema_invalid;
            if (receipt.value("reason_code", std::string()) == "code_ast_validation_failed") {
                why = server_flight_recorder::reason::ast_rejected;
            }
            const auto failure = loop_breaker.record_attempt(qualified_tool, breaker_args, false, "preflight_rejected");
            if (failure.blocked) {
                receipt["loop_guard"] = {{"blocked", true}, {"failure_count", failure.failure_count},
                        {"tuple_sha256", failure.tuple_hash}, {"hint", failure.prunetir_hint}};
                why = server_flight_recorder::reason::circuit_breaker;
            }
            record_mcp_dispatch_event(def, params, why, server_flight_recorder::admission::refused);
            throw mcp_dispatch_rejection("MCP tool arguments rejected by pre-dispatch validation", std::move(receipt));
        }
        try {
            json result = mcp_mgr.call_tool(server_name, tool_name, dispatch_params, should_stop);
            const bool succeeded = !(result.is_object() && (result.value("isError", false) || result.contains("error")));
            const auto outcome = loop_breaker.record_attempt(qualified_tool, breaker_args, succeeded,
                    succeeded ? "success" : "tool_error");
            if (!succeeded) {
                record_mcp_dispatch_event(def, dispatch_params, server_flight_recorder::reason::tool_error,
                        server_flight_recorder::admission::fallback);
                // Execution feedback: a runtime failure of generated code opens
                // the bounded repair chain instead of ending the lifecycle.
                if (code_capable_schema && result.is_object()) {
                    nlohmann::json post_receipt;
                    try {
                        nlohmann::json execution = {{"ok", false}};
                        execution["exit_code"] = result.contains("exit_code") && result.at("exit_code").is_number_integer()
                                ? result.at("exit_code").get<int>() : -1;
                        execution["output"] = result.contains("error") && result.at("error").is_string()
                                ? result.at("error").get<std::string>() : result.dump();
                        crepair_gate.postflight(qualified_tool,
                                nlohmann::json::parse(def.input_schema.dump()),
                                nlohmann::json::parse(dispatch_params.dump()),
                                execution, post_receipt);
                        if (post_receipt.value("status", std::string()) == "rejected") {
                            result["crepair_receipt"] = json::parse(post_receipt.dump());
                        }
                    } catch (...) {
                    }
                }
                if (outcome.blocked && result.is_object()) {
                    result["loop_guard"] = {{"blocked", true}, {"failure_count", outcome.failure_count},
                            {"tuple_sha256", outcome.tuple_hash}, {"hint", outcome.prunetir_hint}};
                }
            }
            return result;
        } catch (...) {
            loop_breaker.record_attempt(qualified_tool, breaker_args, false, "dispatch_exception");
            record_mcp_dispatch_event(def, dispatch_params, server_flight_recorder::reason::tool_error,
                    server_flight_recorder::admission::fallback);
            throw;
        }
    }
};

// resolves --tools-runtime into the isolate that every tool call runs through
// spec() returns the runtime string make_tools_io() takes, and runs once per tool call
struct server_tools_runtime {
    virtual ~server_tools_runtime() = default;
    virtual std::string spec() = 0;
};

// a target that already exists and needs no lifecycle
// the spec is validated once at startup, then passed straight through
struct server_tools_static_runtime : server_tools_runtime {
    explicit server_tools_static_runtime(std::string spec) : runtime_spec(std::move(spec)) {}
    std::string spec() override { return runtime_spec; }

private:
    std::string runtime_spec;
};

// owns the container the tools run in, as set by --tools-runtime "<engine>:<image>"
// it is spawned here and stopped when the server exits
struct server_tools_container_runtime : server_tools_runtime {
    server_tools_container_runtime(const server_tools_container_runtime &) = delete;

    explicit server_tools_container_runtime(const std::string & spec) {
        container_runtime_spec parsed;
        if (!container_runtime_spec::parse(spec, parsed)) {
            throw std::runtime_error("unknown --tools-runtime option: " + spec);
        }

        bin   = parsed.bin;
        image = parsed.arg;
        if (image.empty()) {
            throw std::runtime_error("--tools-runtime " + bin + ":<image> requires an image name");
        }
        spawn();
    }

    ~server_tools_container_runtime() override {
        // closing stdin signals the container's shell (its pid 1) to exit; --rm then removes it
        proc.close_stdin();
        proc.join();
    }

    // respawns a container that died on its own, so the returned spec always names a running one
    std::string spec() override {
        std::lock_guard<std::mutex> lock(mutex);
        if (!proc.alive()) {
            SRV_WRN("%s tools runtime container \"%s\" died, respawning\n", bin.c_str(), container_id.c_str());
            spawn();
        }
        return bin + "-container:" + container_id;
    }

private:
    std::string bin;
    std::string image;
    std::string container_id;
    common_subproc proc; // `<engine> run` client that keeps the container alive
    std::mutex mutex;

    // spawns "<engine> run --rm -i <image> sh" and keeps its stdin open; the shell blocks reading stdin,
    // so the container stays alive until we close it (see destructor) or it is killed from the outside
    void spawn() {
        // create() writes over the handle it is given, so the previous one is released first
        proc.join();

        std::error_code ec;
        fs::path cidfile = fs::temp_directory_path(ec) / string_format(
            "llama-tools-runtime-cid-%zu.tmp", std::hash<std::thread::id>{}(std::this_thread::get_id()));
        fs::remove(cidfile, ec);

        std::vector<std::string> args = {bin, "run", "--rm", "-i", "--cidfile", cidfile.generic_string(), image, "sh"};
        int options = subprocess_option_no_window
                    | subprocess_option_inherit_environment
                    | subprocess_option_search_user_path;
        if (!proc.create(args, options)) {
            throw std::runtime_error("failed to spawn " + bin + " container for tools runtime (image: " + image + ")");
        }

        std::string cid;
        for (int i = 0; i < 100 && cid.empty(); i++) {
            std::ifstream f(cidfile);
            if (f) std::getline(f, cid);
            if (cid.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        fs::remove(cidfile, ec);
        if (cid.empty()) {
            proc.terminate();
            throw std::runtime_error("timed out waiting for " + bin + " container to start (image: " + image + ")");
        }
        container_id = cid;
    }
};

static server_tool & find_tool(std::vector<std::unique_ptr<server_tool>> & tools, const std::string & name, bool require_stream) {
    for (auto & t : tools) {
        if (t->name == name) {
            if (require_stream && !t->support_stream) {
                throw std::invalid_argument(string_format("tool \"%s\" does not support stream = true", name.c_str()));
            }
            return *t;
        }
    }
    throw std::invalid_argument(string_format("unknown tool \"%s\"", name.c_str()));
}

//
// public API
//

// Lane D - POST /tools call_id dedupe receipts. The UI forwards the provider
// call id (Lane B); the handler scopes receipts by
// (profile, conversation, branch, tool, call_id, params digest) so a retry
// of the SAME call returns the first outcome without re-execution, while a
// distinct call_id (or different params under a reused id) executes
// normally. Failure outcomes are stored verbatim too - a failed receipt is
// never replayed as a success. Streaming responses are not deduped.
std::string server_tool_call_dedupe_key(const std::string & profile_id,
                                        const std::string & conversation_id,
                                        const std::string & branch_id,
                                        const std::string & tool_name,
                                        const std::string & call_id,
                                        const std::string & params_dump) {
    return profile_id + "\n" + conversation_id + "\n" + branch_id + "\n" + tool_name + "\n" +
           call_id + "\n" + bounded_sha256(params_dump);
}

bool ServerToolCallDedupeStore::lookup(const std::string & key, ServerToolCallReceipt & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = by_key_.find(key);
    if (it == by_key_.end()) return false;
    out = it->second;
    return true;
}

void ServerToolCallDedupeStore::store(const std::string & key, int status, std::string data) {
    std::lock_guard<std::mutex> lock(mu_);
    if (by_key_.find(key) == by_key_.end()) {
        order_.push_back(key);
        while (order_.size() > kCapacity) {
            by_key_.erase(order_.front());
            order_.pop_front();
        }
    }
    by_key_[key] = ServerToolCallReceipt{status, std::move(data)};
}

size_t ServerToolCallDedupeStore::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return by_key_.size();
}

void ServerToolCallDedupeStore::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    by_key_.clear();
    order_.clear();
}

static ServerToolCallDedupeStore & tool_call_dedupe_store() {
    static ServerToolCallDedupeStore store;
    return store;
}

// Extended runtime manifest in GET /tools: every tool in the hub's
// unconditional extended set (RuntimeHub::is_extended_runtime_tool) is
// advertised here with its hub-manifest definition verbatim and invoked
// through POST /tools -> Hub::execute_tool, so dispatch, archive, hooks,
// receipts and call_id dedupe all apply exactly as in chat. No stubs:
// every name below has a real hub dispatch branch and a runtime-owned
// capability (capability table in server-runtime-hub.cpp); two-key/broker
// authorization for compile/IPC/HID remains inside hub execution.
// Families are carried as an additive "group" field in the listing.
struct extended_tool_entry {
    const char * name;
    const char * family;
};

static const std::vector<extended_tool_entry> & extended_runtime_tools() {
    static const std::vector<extended_tool_entry> entries = {
        // Memory & archive
        {"core_memory_append", "Memory & archive"}, {"core_memory_replace", "Memory & archive"},
        {"core_memory_get_as_of", "Memory & archive"}, {"archive_get_as_of", "Memory & archive"},
        {"zoom_in", "Memory & archive"}, {"zoom_out", "Memory & archive"},
        {"fork_timeline", "Memory & archive"}, {"rewind_timeline", "Memory & archive"},
        {"kv_checkpoint", "Memory & archive"},
        // Shell & code
        {"pty_exec", "Shell & code"}, {"rlm_exec", "Shell & code"},
        {"workspace_edit", "Shell & code"}, {"wasm_exec", "Shell & code"},
        {"compile_and_load_extension", "Shell & code"}, {"ipc_dispatch", "Shell & code"},
        {"mmap_file", "Shell & code"},
        // Repo & verify
        {"repo_search", "Repo & verify"}, {"repo_symbols", "Repo & verify"},
        {"get_range", "Repo & verify"}, {"repo_impact", "Repo & verify"},
        {"repo_dependencies", "Repo & verify"}, {"verify_logic", "Repo & verify"},
        {"verify_code", "Repo & verify"}, {"check_hallucination", "Repo & verify"},
        // Computer use
        {"capture_screen", "Computer use"}, {"uia_tree", "Computer use"},
        {"glance", "Computer use"}, {"uia_find", "Computer use"},
        {"uia_invoke", "Computer use"}, {"uia_set_value", "Computer use"},
        {"gui_action_memo", "Computer use"}, {"action_verify", "Computer use"},
        {"browser_cdp", "Computer use"}, {"hid_input", "Computer use"},
        // Media
        {"generate_image", "Media"}, {"generate_video", "Media"},
        {"generate_audio", "Media"}, {"generate_speech", "Media"},
        {"record_audio", "Media"},
        // Argus
        {"argus_consult", "Argus"}, {"argus_review", "Argus"},
        {"argus_mission_start", "Argus"}, {"argus_mission_transcript", "Argus"},
        // Tasks
        {"task_create", "Tasks"}, {"task_send", "Tasks"}, {"task_list", "Tasks"},
        {"task_cancel", "Tasks"}, {"task_result", "Tasks"},
        // Skills
        {"load_skill", "Skills"}, {"read_skill_resource", "Skills"},
        {"list_skill_macros", "Skills"}, {"run_skill_macro", "Skills"},
        // Misc
        {"hw_telemetry", "Misc"}, {"tool_output_page", "Misc"}, {"spawn_agent", "Misc"},
    };
    return entries;
}

static bool extended_tool_is_write(const std::string & name) {
    // Mirrors the capability table's read_only=false set for these names.
    static const std::set<std::string> write_names = {
        "core_memory_append", "core_memory_replace", "fork_timeline", "rewind_timeline",
        "rlm_exec", "pty_exec", "workspace_edit", "wasm_exec", "compile_and_load_extension",
        "ipc_dispatch", "spawn_agent", "generate_image", "generate_video", "generate_audio",
        "generate_speech", "kv_checkpoint", "uia_invoke", "uia_set_value", "hid_input",
        "task_create", "task_send", "task_cancel", "argus_consult", "argus_review",
        "argus_mission_start",
    };
    return write_names.count(name) > 0;
}

static json extended_runtime_definition(const std::string & name) {
    static std::map<std::string, json> definitions;
    static std::once_flag once;
    std::call_once(once, [&]() {
        const auto manifest = server_runtime_hub::RuntimeHub::with_runtime_tools(json::array(), false);
        for (const auto & tool : manifest) {
            if (tool.is_object() && tool.contains("function") && tool["function"].contains("name") &&
                    tool["function"]["name"].is_string()) {
                definitions[tool["function"]["name"].get<std::string>()] = json::parse(tool.dump());
            }
        }
        // Argus native tools (incl. task_*) carry their definitions in the
        // native module even when the Argus feature gate keeps them out of
        // the merged chat manifest.
        for (const auto & tool : server_argus_native::tool_definitions()) {
            if (tool.is_object() && tool.contains("function") && tool["function"].contains("name") &&
                    tool["function"]["name"].is_string()) {
                definitions.emplace(tool["function"]["name"].get<std::string>(), json::parse(tool.dump()));
            }
        }
    });
    const auto it = definitions.find(name);
    if (it != definitions.end()) return it->second;
    // Promoted (user-evolved) tools carry their own verbatim description and
    // parameters; never advertise them by name alone.
    server_tool_evolution::promoted_tool promoted;
    if (server_tool_evolution::get_promoted_tool(name, promoted) && !promoted.description.empty()) {
        return {
            {"type", "function"},
            {"function", {{"name", name}, {"description", promoted.description}, {"parameters", json::parse(promoted.parameters.dump())}}}};
    }
    return {
        {"type", "function"},
        {"function", {{"name", name}, {"description", name}, {"parameters", {{"type", "object"}, {"properties", json::object()}}}}},
    };
}

struct server_tool_extended_runtime : server_tool {
    std::string family_;
    server_tool_extended_runtime(std::string tool_name, std::string family) : family_(std::move(family)) {
        name = std::move(tool_name);
        display_name = name;
        permission_write = extended_tool_is_write(name);
        uses_cwd = false;
    }

    std::string group() const override { return family_; }
    json get_definition() const override { return extended_runtime_definition(name); }

    json invoke(json params, server_tool::stream *, const std::function<bool()> &) const override {
        // Trusted server-injected scope wins over legacy params fields; a
        // client-forged trusted key can never reach here through handle_post
        // (erased early, re-injected after coercion only).
        const std::string profile_id = server_tool_scope::trusted_value(
                params, server_tool_scope::k_profile_id, "profile_id", "default");
        const std::string conversation_id = server_tool_scope::trusted_value(
                params, server_tool_scope::k_conversation_id, "conversation_id", "");
        const std::string branch_id = server_tool_scope::trusted_value(
                params, server_tool_scope::k_branch_id, "branch_id", "main");
        // All routing fields (legacy + trusted) are not tool arguments.
        server_tool_scope::strip_routing_fields(params);
        const auto result = server_runtime_hub::RuntimeHub::instance().execute_tool(
                profile_id.empty() ? "default" : profile_id, conversation_id,
                branch_id.empty() ? "main" : branch_id, name,
                nlohmann::json::parse(params.dump()), false);
        return json::parse(result.dump());
    }
};

static std::vector<std::unique_ptr<server_tool>> build_tools(tools_tasks * tasks) {
    // IMPORTANT: for contributors, please keep this array of tools as minimal as possible
    //            we only accept minimal i/o and shell command tools here
    //            for example, do not add: web search, get date time, etc.
    //            high-level functionality should be added either via MCP or Llama Chat
    std::vector<std::unique_ptr<server_tool>> tools;
    tools.push_back(std::make_unique<server_tool_read_file>());
    tools.push_back(std::make_unique<server_tool_file_glob_search>());
    tools.push_back(std::make_unique<server_tool_grep_search>());
    tools.push_back(std::make_unique<server_tool_exec_shell_command>(tasks));
    tools.push_back(std::make_unique<server_tool_code_exec>());
    tools.push_back(std::make_unique<server_tool_background_task>(tasks));
    tools.push_back(std::make_unique<server_tool_write_file>());
    tools.push_back(std::make_unique<server_tool_edit_file>());
    tools.push_back(std::make_unique<server_tool_get_info>());
    {
        // Extended runtime tools: registered exactly once each, and never
        // colliding with a builtin name above (e.g. the background_task
        // builtin vs the task_* extended family).
        std::set<std::string> present;
        for (const auto & tool : tools) present.insert(tool->name);
        for (const auto & entry : extended_runtime_tools()) {
            if (present.count(entry.name) > 0) continue;
            present.insert(entry.name);
            tools.push_back(std::make_unique<server_tool_extended_runtime>(entry.name, entry.family));
        }
    }
    return tools;
}

static std::string str_to_lower(const std::string & value) {
    std::string lowered(value.size(), '\0');
    std::transform(value.begin(), value.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
    return lowered;
}

static std::string get_header(const std::map<std::string, std::string> & headers, const std::string & key, std::string default_value = "") {
    const auto lowered_key = str_to_lower(key);
    for (const auto & h : headers) {
        if (str_to_lower(h.first) == lowered_key) {
            return h.second;
        }
    }
    return default_value;
}

server_tools::server_tools() = default;
server_tools::~server_tools() {
    // The streaming early dispatch executor may still hold this registry
    // through a captured reference. Stop and join it before the tools die.
    if (runtime_dispatch_owner) {
        server_runtime_hub::RuntimeHub::instance().shutdown_streaming_tools();
    }
}

// 1171 - one tool boundary opens a shadow turn paired with the newest KV
// checkpoint and commits it when the boundary closes. Nested boundaries join
// the open turn (depth-counted inside RuntimeHub).
struct tool_turn_guard {
    std::string turn_id;
    tool_turn_guard(const std::string & conversation_id, const std::string & branch_id)
        : turn_id(server_runtime_hub::RuntimeHub::instance().begin_tool_turn(conversation_id, branch_id)) {}
    ~tool_turn_guard() {
        if (!turn_id.empty()) server_runtime_hub::RuntimeHub::instance().end_tool_turn(turn_id, true);
    }
};

nlohmann::json server_tools::invoke_tool(const std::string & name, const nlohmann::json & params) {
    tool_turn_guard turn(server_tool_scope::trusted_value(
                             params, server_tool_scope::k_conversation_id, "conversation_id", ""),
            server_tool_scope::trusted_value(
                    params, server_tool_scope::k_branch_id, "branch_id", "main"));
    server_tool & tool = find_tool(tools, name, false);
    const json ordered = json::parse(params.dump());
    return nlohmann::json::parse(tool.invoke(ordered, nullptr, nullptr).dump());
}

bool server_tools::preflight_read_only(const read_only_scope & scope, const std::string & name, const nlohmann::json & params,
        nlohmann::json & definition, std::string & error) const {
    definition = nullptr;
    error.clear();
    try {
        if (!handle_post || runtime) throw std::runtime_error("native scoped reads require the configured in-process /tools handler");
        if (name != "read_file" && name != "grep_search" && name != "file_glob_search" && name != "get_info")
            throw std::runtime_error("tool is not an allowed native read-only builtin: " + name);
        const server_tool * found = nullptr;
        for (const auto & tool : tools) if (tool->name == name) {
            if (found) throw std::runtime_error("native tool registration is ambiguous");
            found = tool.get();
        }
        if (!found || found->type() != "server" || found->permission_write ||
                !((name == "read_file" && dynamic_cast<const server_tool_read_file *>(found)) ||
                  (name == "grep_search" && dynamic_cast<const server_tool_grep_search *>(found)) ||
                  (name == "file_glob_search" && dynamic_cast<const server_tool_file_glob_search *>(found)) ||
                  (name == "get_info" && dynamic_cast<const server_tool_get_info *>(found))))
            throw std::runtime_error("native read-only builtin is not registered: " + name);
        definition = nlohmann::json::parse(found->get_definition().dump());
        if (definition.at("type") != "function" || definition.at("function").at("name") != name)
            throw std::runtime_error("native tool definition does not match its registration");
        auto schema = definition.at("function").at("parameters");
        // These are registered argument-domain annotations, not validation
        // keywords. Preserve them in the returned definition; remove only
        // these known annotations from the private strict-validator copy.
        std::function<void(nlohmann::json &)> remove_annotations = [&](nlohmann::json & node) {
            if (!node.is_object()) return;
            node.erase("x-rdna-domain");
            node.erase("x-rdna-mode");
            if (node.contains("properties") && node.at("properties").is_object())
                for (auto & property : node["properties"].items()) remove_annotations(property.value());
            if (node.contains("items")) remove_annotations(node["items"]);
            if (node.contains("additionalProperties") && node.at("additionalProperties").is_object())
                remove_annotations(node["additionalProperties"]);
        };
        remove_annotations(schema);
        if (!schema.is_object() || schema.value("type", std::string()) != "object" ||
                !schema.contains("properties") || !schema.at("properties").is_object())
            throw std::runtime_error("native tool has no strict object argument schema");
        // Caller context and unknown arguments must never be silently erased
        // or rewritten by /tools before the native operation runs.
        schema["additionalProperties"] = false;
        for (const char * reserved : {"cwd", "runtime", "resp_type", "conversation_id", "profile_id", "branch_id"})
            if (params.is_object() && params.contains(reserved))
                throw std::runtime_error(std::string("caller cannot override trusted native context: ") + reserved);
        const auto validation = server_agent_safety::validate_tool_args_strict(schema, params);
        if (!validation.valid || validation.repaired) {
            std::string reason = "native tool arguments failed strict schema validation";
            if (!validation.diagnostics.empty()) reason += ": " + validation.diagnostics.front().message;
            throw std::runtime_error(reason);
        }
        for (const auto & value : params.items()) {
            const auto & property = schema.at("properties").at(value.key());
            if (property.value("type", std::string()) == "integer" &&
                    ((value.value().is_number_unsigned() && value.value().get<uint64_t>() > uint64_t(INT_MAX)) ||
                     (!value.value().is_number_unsigned() &&
                      (value.value().get<int64_t>() < INT_MIN || value.value().get<int64_t>() > INT_MAX))))
                throw std::runtime_error("native integer argument exceeds its dispatch representation: " + value.key());
        }
        const auto archive_scope = server_memory_archive::archive::identity_from_request(
            {{"X-Llama-Profile-Id", scope.profile_id}, {"X-Conversation-Id", scope.conversation_id},
             {"X-Llama-Branch-Id", scope.branch_id}}, json::object());
        if (!archive_scope || archive_scope.profile_id != scope.profile_id ||
                archive_scope.conversation_id != scope.conversation_id || archive_scope.branch_id != scope.branch_id)
            throw std::runtime_error("native scoped read requires exact valid archive profile/conversation/branch identity");
        std::error_code ec;
        const auto cwd = scope.working_directory.empty() ? fs::current_path(ec) : fs::u8path(scope.working_directory);
        if (ec || !cwd.is_absolute()) throw std::runtime_error("trusted native working directory must be absolute");
        const auto root = fs::canonical(cwd, ec);
        if (ec || !fs::is_directory(root, ec) || ec) throw std::runtime_error("trusted native working directory is unavailable");
        if (name != "get_info") {
            const auto requested = fs::u8path(params.at("path").get<std::string>());
            const auto resolved = fs::weakly_canonical(requested.is_absolute() ? requested : root / requested, ec);
            if (ec) throw std::runtime_error("native read target cannot be resolved inside the workspace");
            auto base = root.begin(), target = resolved.begin();
            for (; base != root.end() && target != resolved.end(); ++base, ++target) {
#if defined(_WIN32)
                const auto a = base->native(), b = target->native();
                if (CompareStringOrdinal(a.data(), int(a.size()), b.data(), int(b.size()), TRUE) != CSTR_EQUAL) break;
#else
                if (*base != *target) break;
#endif
            }
            if (base != root.end()) throw std::runtime_error("native read target escapes the trusted workspace");
        }
        return true;
    } catch (const std::exception & ex) { error = ex.what(); return false; }
    catch (...) { error = "native read-only preflight failed"; return false; }
}

server_http_res_ptr server_tools::invoke_read_only_scoped(const read_only_scope & scope,
        const std::string & name, const nlohmann::json & params, const std::function<bool()> & should_stop) {
    const auto reject = [](int status, const std::string & reason) -> server_http_res_ptr {
        auto response = std::make_unique<server_http_res>();
        response->status = status;
        response->data = safe_json_to_str(format_error_response(reason, ERROR_TYPE_INVALID_REQUEST));
        return response;
    };
    try {
        nlohmann::json definition;
        std::string error;
        if (!preflight_read_only(scope, name, params, definition, error)) return reject(400, error);
        std::error_code ec;
        const auto cwd = scope.working_directory.empty() ? fs::current_path(ec) : fs::u8path(scope.working_directory);
        if (ec || !cwd.is_absolute()) return reject(400, "trusted native working directory must be absolute");
        const auto root = fs::canonical(cwd, ec);
        if (ec || !fs::is_directory(root, ec) || ec) return reject(400, "trusted native working directory is unavailable");
        const std::function<bool()> cancel = should_stop ? should_stop : std::function<bool()>([] { return false; });
        if (cancel()) return reject(499, "native scoped read was cancelled before dispatch");
        server_http_req request{{}, {{"X-Llama-Profile-Id", scope.profile_id},
            {"X-Llama-Conversation-Id", scope.conversation_id}, {"X-Conversation-Id", scope.conversation_id},
            {"X-Llama-Branch-Id", scope.branch_id}, {"X-Tool-Cwd", root.u8string()}},
            "/tools", {}, nlohmann::json{{"tool", name}, {"params", params}, {"stream", false}}.dump(), {}, cancel};
        return handle_post(request);
    } catch (const std::exception & ex) { return reject(400, ex.what()); }
    catch (...) { return reject(400, "native scoped read failed before dispatch"); }
}

// the "<engine>:<image>" form owns a container lifecycle
// anything else names an existing target, so only its spec is validated here at startup
static std::unique_ptr<server_tools_runtime> make_tools_runtime(const std::string & spec) {
    container_runtime_spec parsed;
    if (container_runtime_spec::parse(spec, parsed) && !parsed.attach) {
        return std::make_unique<server_tools_container_runtime>(spec);
    }
    make_tools_io({{"runtime", spec}}); // nothing to own, just reject a bad spec now
    return std::make_unique<server_tools_static_runtime>(spec);
}

void server_tools::setup(const std::vector<std::string> & enabled_tools,
                         server_mcp & mcp_mgr,
                         const std::string & tools_runtime) {
    if (!tools_runtime.empty()) {
        runtime = make_tools_runtime(tools_runtime);
    }

    if (!enabled_tools.empty()) {
        if (!common_subproc::is_supported()) {
            throw std::runtime_error("subprocess is not enabled on this build");
        }

        std::unordered_set<std::string> enabled_set(enabled_tools.begin(), enabled_tools.end());
        tasks = std::make_unique<tools_tasks>();
        auto all_tools = build_tools(tasks.get());

        // collect all known tool names for validation
        std::vector<std::string> known_names;
        known_names.reserve(all_tools.size());
        for (const auto & t : all_tools) {
            known_names.push_back(t->name);
        }

        // validate that every requested tool is known
        for (const auto & name : enabled_tools) {
            if (name == "all") continue;
            if (std::find(known_names.begin(), known_names.end(), name) == known_names.end()) {
                throw std::runtime_error(string_format(
                    "unknown tool \"%s\". available tools: %s",
                    name.c_str(),
                    string_join(known_names, ", ").c_str()));
            }
        }

        tools.clear();
        for (auto & t : all_tools) {
            if (enabled_set.count(t->name) > 0 || enabled_set.count("all") > 0) {
                tools.push_back(std::move(t));
            }
        }
    }

    // append MCP tools, skipping any that collide with a server tool or another MCP tool of the same "<server>_<tool>" name
    if (!mcp_mgr.empty()) {
        std::unordered_set<std::string> seen_names;
        for (auto & t : tools) {
            seen_names.insert(t->name);
        }
        size_t n_added = 0;
        for (const auto & def : mcp_mgr.list_tools()) {
            std::string mcp_name = def.server_name + "_" + def.name;
            if (seen_names.count(mcp_name)) {
                SRV_WRN("MCP tool \"%s\" from server \"%s\" collides with an existing tool, skipping\n",
                    mcp_name.c_str(), def.server_name.c_str());
                continue;
            }
            seen_names.insert(mcp_name);
            tools.push_back(std::make_unique<server_mcp_tool>(def, mcp_mgr));
            n_added++;
        }
        if (n_added > 0) {
            SRV_INF("Added %zu MCP tools\n", n_added);
        }
    }

    handle_get = [this](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        try {
            json result = json::array();
            for (const auto & t : tools) {
                result.push_back(t->to_json());
            }
            res->data = safe_json_to_str(result);
        } catch (const std::exception & e) {
            SRV_ERR("got exception: %s\n", e.what());
            res->status = 500;
            res->data   = safe_json_to_str(format_error_response(e.what(), ERROR_TYPE_SERVER));
        }
        return res;
    };

    handle_post = [this](const server_http_req & req) -> server_http_res_ptr {
        auto res = std::make_unique<server_tools_res>();
        const std::string previous_mcp_scope = active_mcp_flight_scope_hash;
        struct restore_mcp_scope {
            std::string previous;
            ~restore_mcp_scope() { active_mcp_flight_scope_hash = std::move(previous); }
        } restore_scope{previous_mcp_scope};
        try {
            json body = json::parse(req.body);
            // Resolve the trusted scope first (headers, then top-level body
            // fields); model-supplied params scope keys are erased below and
            // can never forge it. The turn guard uses the resolved scope so
            // it cannot diverge from the scope receipts are recorded under.
            std::string profile_id = get_header(req.headers, "x-llama-profile-id");
            if (profile_id.empty()) profile_id = body.value("profile_id", std::string("default"));
            std::string conversation_id = get_header(req.headers, "x-llama-conversation-id");
            if (conversation_id.empty()) conversation_id = get_header(req.headers, "x-conversation-id");
            if (conversation_id.empty()) conversation_id = body.value("conversation_id", std::string("default"));
            std::string branch_id = get_header(req.headers, "x-llama-branch-id");
            if (branch_id.empty()) branch_id = body.value("branch_id", std::string("main"));
            // 1171 - the whole /tools request is one tool boundary; every
            // invocation inside it (streaming/early dispatch, code_exec,
            // subagent) shares the paired shadow turn and KV checkpoint.
            tool_turn_guard turn(conversation_id, branch_id);
            active_mcp_flight_scope_hash = bounded_sha256(profile_id + "\n" + conversation_id + "\n" + branch_id);
            std::string tool_name = body.at("tool").get<std::string>();
            json params = body.value("params", json::object());
            // Forgery-proofing: no client/model-supplied scope key in params
            // (legacy or trusted-named) survives into dispatch.
            server_tool_scope::erase_client_scope(params);
            bool stream = body.value("stream", false);

            // Lane D - call_id dedupe: a scoped repeat returns the first
            // outcome (success or failure) without re-execution. The RAII
            // guard below stores whatever outcome this request produces
            // (including tool-level failures and 4xx/5xx responses) on
            // every return path; streaming responses are never deduped.
            struct dedupe_guard_t {
                std::string key;
                server_tools_res * res_ptr = nullptr;
                bool armed = false;
                ~dedupe_guard_t() {
                    if (armed && res_ptr != nullptr && res_ptr->status != 0) {
                        tool_call_dedupe_store().store(key, res_ptr->status, res_ptr->data);
                    }
                }
            };
            dedupe_guard_t dedupe_guard;
            if (!stream && body.is_object() && body.contains("call_id") && body["call_id"].is_string()) {
                const std::string call_id = body["call_id"].get<std::string>();
                if (!call_id.empty()) {
                    const std::string dedupe_key = server_tool_call_dedupe_key(
                            profile_id, conversation_id, branch_id, tool_name, call_id, params.dump());
                    ServerToolCallReceipt prior;
                    if (tool_call_dedupe_store().lookup(dedupe_key, prior)) {
                        res->status = prior.status;
                        res->data = prior.data;
                        res->headers["x-llama-tool-early"] = "hit";
                        res->headers["x-llama-tool-dedupe"] = "hit";
                        return res;
                    }
                    dedupe_guard.key = dedupe_key;
                    dedupe_guard.res_ptr = res.get();
                    dedupe_guard.armed = true;
                }
            }

            // 1178 - a read-only call may already have executed while the
            // model was still generating. Consume that exact result once
            // instead of running the tool a second time. The early execution
            // used exactly the model-emitted arguments, so this only applies
            // when the request does not inject or rewrite them (cwd, sandbox
            // runtime, response type) and only for the plain response shape.
            const bool early_eligible = !stream &&
                    !params.is_null() && params.is_object() && !params.contains("cwd") &&
                    get_header(req.headers, "x-tool-cwd").empty() &&
                    get_header(req.headers, "x-tool-runtime").empty() &&
                    !runtime &&
                    get_header(req.headers, "x-resp-type").empty();
            if (early_eligible) {
                nlohmann::json early;
                std::string early_reason;
                if (server_runtime_hub::RuntimeHub::instance().consume_client_early_call(
                        profile_id, conversation_id, tool_name,
                        nlohmann::json::parse(params.dump()), early, early_reason, 2000)) {
                    res->status = 200;
                    res->data = safe_json_to_str(json::parse(early.dump()));
                    res->headers["x-llama-tool-early"] = "hit";
                    return res;
                }
            }

            // accept x-tool-cwd header to override of the process
            if (params.contains("cwd")) {
                params.erase("cwd");
            }
            auto cwd = get_header(req.headers, "x-tool-cwd");
            if (!cwd.empty()) {
                params["cwd"] = cwd;
            }

            // accept x-tool-runtime header to route tool I/O through an isolate, e.g. "docker-container:<id>";
            // --tools-runtime wins: it is the sandbox, the client must not move tools out of it
            if (params.contains("runtime")) {
                params.erase("runtime");
            }
            auto runtime_header = get_header(req.headers, "x-tool-runtime");
            if (runtime) {
                if (!runtime_header.empty()) {
                    res->status = 403;
                    res->data   = safe_json_to_str(format_error_response("x-tool-runtime is not allowed when --tools-runtime is set", ERROR_TYPE_PERMISSION));
                    return res;
                }
                params["runtime"] = runtime->spec();
            } else if (!runtime_header.empty()) {
                params["runtime"] = runtime_header;
            }

            // the conversation background tasks belong to, set by the client, never by the model
            params.erase("conversation_id");
            const std::string conv_id = server_stream_conv_id_from_headers(req.headers);
            if (!conv_id.empty()) {
                params["conversation_id"] = tools_task_conv_id(conv_id);
            }

            // x-resp-type header is only used by read_file for now
            if (params.contains("resp_type")) {
                params.erase("resp_type");
            }
            auto resp_type = get_header(req.headers, "x-resp-type");
            if (!resp_type.empty()) {
                params["resp_type"] = resp_type;
            }

            server_tool & tool = find_tool(tools, tool_name, stream);

            // Lenient schema coercion before the tool runs: stringly-typed
            // arguments that parse exactly to the declared type are accepted.
            {
                const json definition = tool.get_definition();
                if (definition.contains("function") && definition.at("function").contains("parameters")) {
                    nlohmann::json coerced = nlohmann::json::parse(params.dump());
                    const nlohmann::json schema = nlohmann::json::parse(
                            definition.at("function").at("parameters").dump());
                    if (server_tool_call_recovery::coerce_arguments_to_schema(schema, coerced)) {
                        params = json::parse(coerced.dump());
                    }
                }
            }

            // Trusted scope injection: AFTER schema coercion (so coercion
            // can neither drop nor rewrite it) and ONLY for extended-runtime
            // tools, whose adapter strips it before hub execution. Ordinary
            // and background tools keep the legacy params["conversation_id"]
            // background-task identity set above, unchanged. The streaming
            // worker below captures params by value, so injected fields
            // survive into the worker thread.
            if (server_runtime_hub::RuntimeHub::is_extended_runtime_tool(tool_name)) {
                server_tool_scope::inject_trusted(params, profile_id, conversation_id, branch_id);
            }

            if (stream) {
                int id = res_id.fetch_add(1);
                queue_res.add_waiting_task_id(id);
                res->qr = &queue_res;
                res->id = id;

                res->worker = std::thread([this, id, &req, &tool, params]() mutable {
                    server_tool::stream st{queue_res, id, [&req]() {
                        return !req.should_stop();
                    }};

                    auto done = std::make_unique<server_tool_stream_result>();
                    try {
                        tool.invoke(params, &st, req.should_stop);
                    } catch (const std::exception & e) {
                        done->error_msg = e.what();
                    } catch (...) {
                        done->error_msg = "An unknown error occurred";
                    }
                    done->id    = st.id;
                    done->done  = true;
                    st.qr.send(std::move(done));
                });

                res->content_type = "text/event-stream";
                res->status = 200;
                res->next   = [this, id](std::string & output) -> bool {
                    auto result = queue_res.recv(id);
                    auto * r = dynamic_cast<server_tool_stream_result *>(result.get());
                    GGML_ASSERT(r != nullptr);
                    output = "data: " + safe_json_to_str(r->to_json()) + "\n\n";
                    if (r->done) {
                        queue_res.remove_waiting_task_id(id);
                        return false;
                    }
                    return true;
                };
            } else {
                const std::string raw_runtime = json_value(params, "runtime", std::string());
                const bool replay_candidate = (((tool_name == "read_file" || tool_name == "grep_search" ||
                        tool_name == "file_glob_search") &&
                        params.is_object() && params.contains("path") && params.at("path").is_string()) ||
                        tool_name == "get_info") &&
                        tool.type() == "server" &&
                        !runtime && raw_runtime.empty() && runtime_header.empty();
                if (replay_candidate) {
                    const std::string response_type = get_header(req.headers, "x-resp-type");
                    std::string effective_cwd = json_value(params, "cwd", std::string());
                    if (effective_cwd.empty()) effective_cwd = fs::current_path().u8string();
                    std::error_code path_ec;
                    fs::path cwd_path = fs::canonical(fs::u8path(effective_cwd), path_ec);
                    if (!path_ec && fs::is_directory(cwd_path, path_ec) && !path_ec) {
                        auto io = make_tools_io(params);
                        const auto resolved = tool_name == "get_info"
                                ? cwd_path
                                : fs::canonical(fs::u8path(io->resolve(params.at("path").get<std::string>())), path_ec);
                        const auto relative = resolved.lexically_relative(cwd_path);
                        const bool within_cwd = tool_name == "get_info" ||
                                (!path_ec && !relative.empty() && !relative.is_absolute() &&
                                *relative.begin() != fs::path(".."));
                        const bool target_is_file = !path_ec && fs::is_regular_file(resolved, path_ec) && !path_ec;
                        const bool target_is_directory = !path_ec && fs::is_directory(resolved, path_ec) && !path_ec;
                        const bool directory_replay = tool_name != "read_file" && target_is_directory;
                        bool supported_replay_target = target_is_file || directory_replay;
                        if (tool_name == "file_glob_search") {
                            const std::string type = json_value(params, "type", std::string("file"));
                            const int limit = json_value(params, "limit", SERVER_TOOL_FILE_SEARCH_MAX_RESULTS);
                            supported_replay_target = directory_replay &&
                                    (type == "file" || type == "dir" || type == "all") && limit >= 1;
                        } else if (tool_name == "grep_search") {
                            try {
                                const std::string raw_pattern = json_value(params, "pattern", std::string());
                                const bool literal = json_value(params, "literal", false);
                                std::string checked_pattern = raw_pattern;
                                if (literal) {
                                    static const std::string specials = "\\^$.|?*+()[]{}";
                                    std::string escaped;
                                    escaped.reserve(raw_pattern.size() * 2);
                                    for (char ch : raw_pattern) {
                                        if (specials.find(ch) != std::string::npos) escaped += '\\';
                                        escaped += ch;
                                    }
                                    checked_pattern = std::move(escaped);
                                }
                                std::regex checked(checked_pattern, json_value(params, "ignore_case", false)
                                        ? std::regex::ECMAScript | std::regex::icase : std::regex::ECMAScript);
                                (void) checked;
                            } catch (...) {
                                supported_replay_target = false;
                            }
                        }
                        if (within_cwd && supported_replay_target) {
                            server_memory_archive::archive archive;
                            auto identity = server_memory_archive::archive::identity_from_request(req.headers, body);
                            if (identity) {
                                const bool explicit_branch = !get_header(req.headers, "x-llama-branch-id").empty() ||
                                        (body.contains("branch_id") && body.at("branch_id").is_string()) ||
                                        (body.contains("_llama_memory_archive") && body.at("_llama_memory_archive").is_object() &&
                                         body.at("_llama_memory_archive").contains("branch_id"));
                                if (!explicit_branch) {
                                    std::string branch_error;
                                    identity.branch_id = archive.active_branch(identity, branch_error);
                                    if (!branch_error.empty() || identity.branch_id.empty()) {
                                        throw std::runtime_error("read-only tool replay archive branch lookup failed: " + branch_error);
                                    }
                                }
                                server_tool_replay::adapter replay(archive);
                                std::string policy_error;
                                std::set<std::string> replay_arguments = {"effective_cwd", "response_type"};
                                json replay_envelope = {
                                    {"path", resolved.u8string()},
                                    {"effective_cwd", cwd_path.u8string()},
                                    {"response_type", response_type},
                                };
                                if (tool_name == "read_file") {
                                    // These values all change the bytes returned to the model.
                                    // Store normalized effective defaults so omitted and explicit
                                    // default arguments identify the same deterministic read.
                                    replay_arguments.insert({"start_line", "end_line", "append_loc"});
                                    replay_envelope["start_line"] = json_value(params, "start_line", 1);
                                    replay_envelope["end_line"] = json_value(params, "end_line", -1);
                                    replay_envelope["append_loc"] = json_value(params, "append_loc", false);
                                } else if (tool_name == "grep_search") {
                                    // A single-file grep result still prints the caller's path as
                                    // its display name, so retain it in context even though the
                                    // file identity itself uses the canonical path.
                                    replay_arguments.insert({"pattern", "include", "exclude", "return_line_numbers",
                                            "literal", "ignore_case", "context_lines", "offset"});
                                    replay_envelope["pattern"] = json_value(params, "pattern", std::string());
                                    replay_envelope["include"] = json_value(params, "include", std::string("**"));
                                    replay_envelope["exclude"] = json_value(params, "exclude", std::string());
                                    replay_envelope["return_line_numbers"] = json_value(params, "return_line_numbers", false);
                                    replay_envelope["literal"] = json_value(params, "literal", false);
                                    replay_envelope["ignore_case"] = json_value(params, "ignore_case", false);
                                    replay_envelope["context_lines"] = std::max(0, json_value(params, "context_lines", 0));
                                    replay_envelope["offset"] = std::max<int64_t>(0, json_value(params, "offset", int64_t{0}));
                                } else if (tool_name == "file_glob_search") {
                                    replay_arguments.insert({"include", "exclude", "type", "max_depth", "limit"});
                                    replay_envelope["include"] = json_value(params, "include", std::string("**"));
                                    replay_envelope["exclude"] = json_value(params, "exclude", std::string());
                                    replay_envelope["type"] = json_value(params, "type", std::string("file"));
                                    replay_envelope["max_depth"] = std::max(0, json_value(params, "max_depth", 0));
                                    replay_envelope["limit"] = std::min(json_value(params, "limit", SERVER_TOOL_FILE_SEARCH_MAX_RESULTS),
                                            static_cast<int>(SERVER_TOOL_FILE_SEARCH_MAX_RESULTS));
                                }
                                const bool registered = directory_replay
                                        ? replay.register_read_only_directory_tool(tool_name, "path", cwd_path.u8string(),
                                                policy_error, replay_arguments)
                                        : replay.register_read_only_file_tool(tool_name, "path", cwd_path.u8string(),
                                                policy_error, replay_arguments);
                                if (!registered) {
                                    throw std::runtime_error("read-only tool replay policy setup failed: " + policy_error);
                                }
                                json replay_context_fields = json::array({cwd_path.u8string(), response_type});
                                if (tool_name == "grep_search") {
                                    // grep_search prints the original path for a
                                    // single-file result; read_file does not.
                                    replay_context_fields.push_back(params.at("path").get<std::string>());
                                }
                                const std::string replay_context = replay_context_fields.dump();
                                auto prepared = replay.prepare_dispatch(identity, tool_name, replay_envelope.dump(),
                                        resolved.u8string(), replay_context);
                                if (!prepared.ok && directory_replay && !prepared.observed.valid) {
                                    // Directory replay is optional when the
                                    // complete bounded tree cannot be safely
                                    // fingerprinted (for example an unreadable
                                    // entry, symlink, or oversized corpus). Keep
                                    // the native live tool behavior in that
                                    // case; archive lookup/integrity errors
                                    // after a valid observation still fail closed.
                                    const json result = tool.invoke(params, nullptr, req.should_stop);
                                    res->status = 200;
                                    res->data = safe_json_to_str(result);
                                    return res;
                                }
                                if (!prepared.ok) throw std::runtime_error("read-only tool replay failed closed: " + prepared.error);
                                server_tool_replay::dispatch_turn replay_turn;
                                std::string replay_turn_error;
                                std::string locked_request_sha256;
                                for (int attempt = 0; !prepared.cached.hit && attempt < 3; ++attempt) {
                                    const std::string request_sha256 = prepared.observed.request_sha256;
                                    if (request_sha256 != locked_request_sha256) {
                                        replay_turn.release();
                                        if (!replay_turn.acquire(request_sha256, std::chrono::minutes(5), replay_turn_error,
                                                [&req]() { return req.should_stop(); })) {
                                            throw std::runtime_error("read-only tool replay wait failed: " + replay_turn_error);
                                        }
                                        locked_request_sha256 = request_sha256;
                                    }
                                    prepared = replay.prepare_dispatch(identity, tool_name, replay_envelope.dump(),
                                            resolved.u8string(), replay_context);
                                    if (!prepared.ok && directory_replay && !prepared.observed.valid) {
                                        const json result = tool.invoke(params, nullptr, req.should_stop);
                                        res->status = 200;
                                        res->data = safe_json_to_str(result);
                                        return res;
                                    }
                                    if (!prepared.ok) throw std::runtime_error("read-only tool replay recheck failed closed: " + prepared.error);
                                    if (prepared.cached.hit || prepared.observed.request_sha256 == locked_request_sha256) break;
                                }
                                if (!prepared.cached.hit && prepared.observed.request_sha256 != locked_request_sha256) {
                                    throw std::runtime_error("read-only tool target changed repeatedly during replay serialization");
                                }
                                server_tool_replay::replay_receipt receipt;
                                std::string journal_error;
                                bool replayed = prepared.cached.hit;
                                std::string result_bytes;
                                if (replayed) {
                                    result_bytes = prepared.cached.bytes;
                                    receipt = prepared.cached.receipt;
                                } else {
                                    bool successful = false;
                                    bool cacheable = true;
                                    std::string dispatch_error;
                                    try {
                                        const json result = tool.invoke(params, nullptr, req.should_stop);
                                        successful = !(result.is_object() && (result.value("isError", false) || result.contains("error")));
                                        result_bytes = safe_json_to_str(result);
                                        // A recursive traversal that reports an unreadable/time-budget
                                        // truncation is a valid tool response, but not a complete
                                        // snapshot and therefore cannot certify a replay entry.
                                        if (result.is_object() && result.contains("plain_text_response") &&
                                                result.at("plain_text_response").is_string()) {
                                            const auto text = result.at("plain_text_response").get<std::string>();
                                            cacheable = text.find("[results truncated: time budget or unreadable directory]") == std::string::npos;
                                        }
                                    } catch (const std::exception & e) {
                                        dispatch_error = e.what();
                                        result_bytes = safe_json_to_str(format_error_response(e.what(), ERROR_TYPE_SERVER));
                                    } catch (...) {
                                        dispatch_error = "An unknown tool error occurred";
                                        result_bytes = safe_json_to_str(format_error_response("An unknown tool error occurred", ERROR_TYPE_SERVER));
                                    }
                                    if (successful && !cacheable) {
                                        res->status = 200;
                                        res->data = result_bytes;
                                        return res;
                                    }
                                    if (!replay.record_dispatch_result(prepared.observed, result_bytes, successful, receipt, journal_error)) {
                                        throw std::runtime_error("read-only tool result journal failed closed: " + journal_error);
                                    }
                                    if (successful && receipt.replayable && !receipt.replayed) {
                                        // Skill discovery observes a successful native execution,
                                        // without changing the normalized replay identity or dispatching again.
                                        const auto wire_args = body.value("params", json::object());
                                        std::string observation_source, observation_error;
                                        if (!server_skill_macro_discovery::observe_native_execution(archive, identity,
                                                tool_name, wire_args, receipt, observation_source, observation_error)) {
                                            SRV_DBG("skill macro observation unavailable for %s: %s\n",
                                                    tool_name.c_str(), observation_error.c_str());
                                        }
                                    }
                                    if (!successful) {
                                        std::string detail = dispatch_error;
                                        if (detail.empty() && result_bytes.size() <= 1024) {
                                            detail = result_bytes;
                                        }
                                        throw std::runtime_error(
                                                "read-only tool returned an error after journaling its non-replayable result" +
                                                (detail.empty() ? std::string() : ": " + detail));
                                    }
                                }
                                res->status = 200;
                                // Carry the immutable replay receipt through a generic client
                                // transcript. Chat requests unwrap this reserved envelope only
                                // after archiving it, then the working-state publisher verifies
                                // the receipt against the exact tool call, result, and branch.
                                // Non-replayable tools never enter this branch.
                                res->data = server_tool_replay::make_transcript_result_envelope(
                                        result_bytes, receipt).dump();
                                res->headers["x-llama-tool-replay"] = replayed ? "hit" : "miss";
                                res->headers["x-llama-tool-replay-source"] = replayed
                                        ? prepared.cached.source_id : receipt.source_id;
                                res->headers["x-llama-tool-receipt"] = receipt.receipt_sha256;
                            } else {
                                json result = tool.invoke(params, nullptr, req.should_stop);
                                res->status = 200;
                                res->data = safe_json_to_str(result);
                            }
                        } else {
                            json result = tool.invoke(params, nullptr, req.should_stop);
                            res->status = 200;
                            res->data = safe_json_to_str(result);
                        }
                    } else {
                        json result = tool.invoke(params, nullptr, req.should_stop);
                        res->status = 200;
                        res->data = safe_json_to_str(result);
                    }
                } else {
                    json result = tool.invoke(params, nullptr, req.should_stop);
                    res->status = 200;
                    res->data   = safe_json_to_str(result);
                }
            }
        } catch (const common_json_error & e) {
            res->status = 400;
            res->data   = safe_json_to_str(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        } catch (const mcp_dispatch_rejection & e) {
            res->status = 400;
            json error = format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST);
            error["dispatch_receipt"] = e.receipt;
            res->data = safe_json_to_str(error);
        } catch (const std::invalid_argument & e) {
            res->status = 404;
            res->data   = safe_json_to_str(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        } catch (const std::exception & e) {
            SRV_ERR("got exception: %s\n", e.what());
            res->status = 500;
            res->data   = safe_json_to_str(format_error_response(e.what(), ERROR_TYPE_SERVER));
        }
        return res;
    };

    setup_tasks_routes();
}

static constexpr int SERVER_TOOL_TASKS_EVENTS_KEEPALIVE_SECS = 15;

// one SSE client of the task events, waiting on its own id
struct tools_tasks_client {
    server_response & events;
    const int id;

    tools_tasks_client(server_response & events, int id) : events(events), id(id) {
        events.add_waiting_task_id(id);
    }
    ~tools_tasks_client() {
        events.remove_waiting_task_id(id);
    }
};

void server_tools::setup_tasks_routes() {
    auto res_error = [](int status, const std::string & msg) {
        auto res = std::make_unique<server_http_res>();
        res->status = status;
        res->data   = safe_json_to_str(format_error_response(msg, status == 404 ? ERROR_TYPE_NOT_FOUND : ERROR_TYPE_INVALID_REQUEST));
        return res;
    };
    // the task a request names, only within the conversation it names too
    auto find_task = [this](const server_http_req & req) -> tools_task_ptr {
        if (!tasks) {
            return nullptr;
        }
        int id = 0;
        try {
            id = std::stoi(req.get_param("id"));
        } catch (...) {
            return nullptr;
        }
        return tasks->get(id, tools_task_conv_id(req.get_param("conv_id")));
    };

    // GET /tools/tasks/events?conv_ids=a,b: a snapshot of the tasks of these conversations, then their events
    // the server only answers for the conversations it is asked about, it never lists the others
    handle_tasks_events = [this, res_error](const server_http_req & req) -> server_http_res_ptr {
        std::unordered_set<std::string> conv_ids;
        for (const auto & id : string_split<std::string>(req.get_param("conv_ids"), ',')) {
            if (!id.empty()) {
                conv_ids.insert(tools_task_conv_id(id));
            }
        }
        if (!tasks || conv_ids.empty()) {
            return res_error(400, "conv_ids is required");
        }
        auto client = std::make_shared<tools_tasks_client>(tasks->events, tasks->next_client_id.fetch_add(1));
        std::string snapshot = "data: " + safe_json_to_str({{"event", "snapshot"}, {"tasks", tasks->list(conv_ids)}}) + "\n\n";

        auto res = std::make_unique<server_http_res>();
        res->status       = 200;
        res->content_type = "text/event-stream";
        res->next = [client, conv_ids, snapshot = std::move(snapshot), &req](std::string & output) mutable -> bool {
            if (!snapshot.empty()) {
                output = std::move(snapshot);
                snapshot.clear();
                return true;
            }
            for (int idle = 0; ; idle++) {
                server_task_result_ptr result = client->events.recv_with_timeout({client->id}, 1);
                if (req.should_stop()) {
                    return false;
                }
                if (!result) {
                    if (idle >= SERVER_TOOL_TASKS_EVENTS_KEEPALIVE_SECS) {
                        output = ": keepalive\n\n";
                        return true;
                    }
                    continue;
                }
                json data = result->to_json();
                if (conv_ids.count(json_value(data, "conv_id", std::string()))) {
                    output = "data: " + safe_json_to_str(data) + "\n\n";
                    return true;
                }
            }
        };
        return res;
    };

    // GET /tools/tasks/output?conv_id=c&id=n&from=offset: the output of a task since an offset
    handle_tasks_output = [this, res_error, find_task](const server_http_req & req) -> server_http_res_ptr {
        size_t from = 0;
        try {
            from = std::stoull(req.get_param("from", "0"));
        } catch (...) {
            return res_error(400, "from must be an offset");
        }
        tools_task_ptr task = find_task(req);
        if (!task) {
            if (tasks) {
                try {
                    const int id = std::stoi(req.get_param("id"));
                    const std::string conv_id = tools_task_conv_id(req.get_param("conv_id"));
                    tools_tasks::completed_wait_cache_entry cached;
                    if (!conv_id.empty() && tasks->find_completed(id, conv_id, cached)) {
                        json data = cached.info;
                        const size_t total = cached.output_utf8.size();
                        const size_t clamped = std::min(from, total);
                        const size_t count = std::min(total - clamped, SERVER_TOOL_TASK_OUTPUT_MAX_BYTES);
                        data["output"]        = cached.output_utf8.substr(clamped, count);
                        data["next"]          = clamped + count;
                        data["skipped"]       = size_t(0);
                        data["wait_cached"]   = true;
                        data["output_sha256"] = cached.output_sha256;
                        auto res = std::make_unique<server_http_res>();
                        res->headers["x-llama-wait-cache"] = "hit";
                        res->data = safe_json_to_str(data);
                        return res;
                    }
                } catch (...) {
                }
            }
            return res_error(404, "no such background task in this conversation");
        }
        const tools_task_read r = tools_task_read_output(*task, from, SERVER_TOOL_TASK_OUTPUT_MAX_BYTES);
        json data = tasks->to_json(*task);
        data["output"]  = console_output_to_utf8(r.text);
        data["next"]    = r.next;
        data["skipped"] = r.skipped;
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(data);
        return res;
    };

    // POST /tools/tasks {"conv_id": c, "from_exec_id": n}: move a running command to the background, its call returns at once
    handle_tasks_create = [this, res_error](const server_http_req & req) -> server_http_res_ptr {
        std::string conv_id;
        int exec_id = 0;
        try {
            const json body = json::parse(req.body);
            conv_id = tools_task_conv_id(body.at("conv_id").get<std::string>());
            exec_id = body.at("from_exec_id").get<int>();
        } catch (...) {
            return res_error(400, "expected a JSON body with conv_id and from_exec_id");
        }
        tools_task_ptr task = tasks ? tasks->get(exec_id, conv_id, true) : nullptr;
        if (!task) {
            return res_error(404, "no such command in this conversation");
        }
        std::string reason;
        if (!tasks->detach(*task, reason)) {
            return res_error(400, reason);
        }
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(tasks->to_json(*task));
        return res;
    };

    // DELETE /tools/tasks?conv_id=c&id=n: stop a task, with everything it started
    handle_tasks_stop = [this, res_error, find_task](const server_http_req & req) -> server_http_res_ptr {
        tools_task_ptr task = find_task(req);
        if (!task) {
            return res_error(404, "no such background task in this conversation");
        }
        tasks->stop(*task);
        auto res = std::make_unique<server_http_res>();
        res->data = safe_json_to_str(tasks->to_json(*task));
        return res;
    };
}
