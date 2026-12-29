#include "server-os-ipc.h"

#include "hash/hash.h"
#include "miniz.h"

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <objbase.h>
#    include <oleauto.h>
#    include <d3d11.h>
#    include <dxgi1_2.h>
#    include <uiautomation.h>
#    include <winhttp.h>
#endif

// mtmd-helper.cpp uses MA_API static + MA_NO_DEVICE_IO. Using MA_API static here
// keeps miniaudio symbols internal to this translation unit with zero linker collisions
// while enabling WASAPI capture device enumeration & PCM recording.
#if defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4505) // unreferenced internal-linkage functions in miniaudio.h
#endif
#define MINIAUDIO_IMPLEMENTATION
#define MA_API static
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define ma_atomic_global_lock rdna2_ipc_ma_atomic_global_lock
#include "miniaudio/miniaudio.h"
#undef ma_atomic_global_lock

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace server_os_ipc {
namespace fs = std::filesystem;

namespace {

std::string to_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string normalize_slashes(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], len);
    return w;
}

std::string wide_to_utf8(const std::wstring & w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &out[0], len, nullptr, nullptr);
    return out;
}

std::string wide_bstr_to_utf8(BSTR bstr) {
    if (!bstr) return {};
    UINT len = SysStringLen(bstr);
    if (len == 0) return {};
    return wide_to_utf8(std::wstring(bstr, len));
}

std::string process_name_for_pid(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
    if (!h) return {};
    wchar_t buf[MAX_PATH] = {};
    DWORD size = MAX_PATH;
    std::string res;
    if (QueryFullProcessImageNameW(h, 0, buf, &size)) {
        const std::wstring w(buf, size);
        const size_t slash = w.find_last_of(L"\\/");
        res = wide_to_utf8(slash == std::wstring::npos ? w : w.substr(slash + 1));
    }
    CloseHandle(h);
    return res;
}
#endif

std::string strip_vt_sequences(const std::string & input) {
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        unsigned char ch = static_cast<unsigned char>(input[i]);
        if (ch == 0x1b) {
            if (i + 1 < input.size() && input[i + 1] == '[') {
                i += 2;
                unsigned char final_c = 0;
                while (i < input.size()) {
                    unsigned char c = static_cast<unsigned char>(input[i]);
                    if (c >= 0x40 && c <= 0x7e) {
                        final_c = c;
                        break;
                    }
                    ++i;
                }
                if ((final_c == 'H' || final_c == 'f' || final_c == 'E' || final_c == 'F') &&
                    !out.empty() && out.back() != '\n') {
                    out.push_back('\n');
                }
                continue;
            }
            if (i + 1 < input.size() && input[i + 1] == ']') {
                i += 2;
                while (i < input.size()) {
                    if (input[i] == '\x07') break;
                    if (input[i] == '\x1b' && i + 1 < input.size() && input[i + 1] == '\\') {
                        ++i;
                        break;
                    }
                    ++i;
                }
                continue;
            }
            continue;
        }
        if (ch == '\r') continue;
        out.push_back(static_cast<char>(ch));
    }
    return out;
}

} // namespace

// -----------------------------------------------------------------------------
// CapabilityBroker
// -----------------------------------------------------------------------------

CapabilityBroker::CapabilityBroker(BrokerPolicy policy)
    : policy_(std::move(policy)) {
#if defined(_WIN32)
    if (policy_.allowed_pid == 0) {
        policy_.allowed_pid = GetCurrentProcessId();
    }
#endif
}

void CapabilityBroker::set_policy(BrokerPolicy policy) {
    std::lock_guard<std::mutex> lock(mu_);
    policy_ = std::move(policy);
#if defined(_WIN32)
    if (policy_.allowed_pid == 0) {
        policy_.allowed_pid = GetCurrentProcessId();
    }
#endif
}

BrokerPolicy CapabilityBroker::policy() const {
    std::lock_guard<std::mutex> lock(mu_);
    return policy_;
}

bool CapabilityBroker::is_loopback_uri(const std::string & uri) {
    std::string low = to_lower(uri);
    return low.rfind("http://127.0.0.1", 0) == 0 ||
           low.rfind("http://localhost", 0) == 0 ||
           low.rfind("ws://127.0.0.1", 0) == 0 ||
           low.rfind("ws://localhost", 0) == 0 ||
           low.rfind("http://[::1]", 0) == 0 ||
           low == "127.0.0.1" || low == "localhost";
}

bool CapabilityBroker::is_within_workspace_locked(const std::string & path) const {
    if (path.empty() || policy_.workspace_roots.empty()) {
        return false;
    }
    // Explicitly reject raw traversal tokens
    std::string norm_raw = normalize_slashes(path);
    {
        std::stringstream ss(norm_raw);
        std::string seg;
        while (std::getline(ss, seg, '/')) {
            if (seg == "..") {
                return false;
            }
        }
    }

    std::error_code ec;
    fs::path p(path);
    if (!p.is_absolute()) {
        p = fs::path(policy_.workspace_roots[0]) / p;
    }
    fs::path canon = fs::weakly_canonical(p, ec);
    if (ec) {
        return false;
    }
    std::string p_norm = normalize_slashes(canon.string());

    for (const auto & root : policy_.workspace_roots) {
        fs::path rcanon = fs::weakly_canonical(fs::path(root), ec);
        if (ec) continue;
        std::string r_norm = normalize_slashes(rcanon.string());
        if (!r_norm.empty() && r_norm.back() != '/') r_norm.push_back('/');
#if defined(_WIN32)
        std::string pl = to_lower(p_norm);
        std::string rl = to_lower(r_norm);
        if (pl == rl.substr(0, rl.size() - 1) || pl.rfind(rl, 0) == 0) {
            return true;
        }
#else
        if (p_norm == r_norm.substr(0, r_norm.size() - 1) || p_norm.rfind(r_norm, 0) == 0) {
            return true;
        }
#endif
    }
    return false;
}

CapabilityDecision CapabilityBroker::authorize(
    ActionClass action,
    const std::string & target_path_or_uri,
    uint32_t caller_pid) {
    std::lock_guard<std::mutex> lock(mu_);

    if (policy_.allowed_actions.count(action) == 0) {
        return {false, "action class disallowed by policy"};
    }
    if (action == ActionClass::Destructive && !policy_.allow_destructive) {
        return {false, "destructive action disallowed by policy"};
    }
    if (caller_pid != 0 && policy_.allowed_pid != 0 && caller_pid != policy_.allowed_pid) {
        return {false, "caller PID mismatch"};
    }

    auto now = std::chrono::steady_clock::now();
    while (!rate_window_.empty() &&
           std::chrono::duration_cast<std::chrono::seconds>(now - rate_window_.front()).count() >= 60) {
        rate_window_.pop_front();
    }
    if (rate_window_.size() >= policy_.max_actions_per_minute) {
        return {false, "rate limit exceeded"};
    }

    if (action == ActionClass::WorkspaceWrite || action == ActionClass::ExtensionLoad || action == ActionClass::ReadOnly) {
        if (!target_path_or_uri.empty() || action != ActionClass::ReadOnly) {
            if (!is_within_workspace_locked(target_path_or_uri)) {
                return {false, "path denied: outside workspace allowlist or traversal detected"};
            }
        }
    } else if (action == ActionClass::NetworkLocal) {
        if (!target_path_or_uri.empty() && !is_loopback_uri(target_path_or_uri)) {
            return {false, "network denied: non-loopback target rejected"};
        }
    }

    rate_window_.push_back(now);
    return {true, "allowed"};
}

CapabilityDecision CapabilityBroker::authorize_command(
    const std::string & working_dir,
    const std::string & command,
    uint32_t caller_pid) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (working_dir.empty() || !is_within_workspace_locked(working_dir)) {
            return {false, "process working_dir denied: outside workspace allowlist or traversal detected"};
        }
        if (command.empty()) {
            return {false, "empty command denied"};
        }
        if (!policy_.allowed_command_prefixes.empty()) {
            if (command.find("&&") != std::string::npos || command.find("||") != std::string::npos ||
                    command.find(';') != std::string::npos || command.find('|') != std::string::npos ||
                    command.find('`') != std::string::npos || command.find("$(") != std::string::npos) {
                return {false, "shell chaining/metacharacters disallowed under prefix allowlist"};
            }
            const std::string low_cmd = to_lower(trim_copy(command));
            bool matched = false;
            for (const auto & prefix : policy_.allowed_command_prefixes) {
                const std::string low_pre = to_lower(trim_copy(prefix));
                if (!low_pre.empty() && low_cmd.rfind(low_pre, 0) == 0 &&
                        (low_cmd.size() == low_pre.size() ||
                         std::isspace(static_cast<unsigned char>(low_cmd[low_pre.size()])))) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                return {false, "command denied: executable not in allowed_command_prefixes"};
            }
        }
    }
    return authorize(ActionClass::ProcessExec, working_dir, caller_pid);
}

// -----------------------------------------------------------------------------
// ConfinedProcess
// -----------------------------------------------------------------------------

ConfinedProcess::ConfinedProcess(CapabilityBroker & broker) : broker_(broker) {}

#if defined(_WIN32)
namespace {

std::wstring utfl8_to_wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

// Standard Windows argument quoting (CommandLineToArgvW rules).
std::wstring quote_arg(const std::string & arg) {
    const std::wstring w = utfl8_to_wide(arg);
    if (!w.empty() && w.find_first_of(L" \t\n\v\"") == std::wstring::npos) return w;
    std::wstring out = L"\"";
    for (size_t i = 0; i < w.size(); ++i) {
        size_t backslashes = 0;
        while (i < w.size() && w[i] == L'\\') { ++i; ++backslashes; }
        if (i == w.size()) { out.append(backslashes * 2, L'\\'); break; }
        if (w[i] == L'"') { out.append(backslashes * 2 + 1, L'\\'); out.push_back(L'"'); }
        else { out.append(backslashes, L'\\'); out.push_back(w[i]); }
    }
    out.push_back(L'"');
    return out;
}

struct handle_guard {
    explicit handle_guard(HANDLE handle = nullptr) : h(handle) {}
    ~handle_guard() { reset(); }
    handle_guard(const handle_guard &) = delete;
    handle_guard & operator=(const handle_guard &) = delete;
    void reset(HANDLE next = nullptr) {
        if (h != nullptr && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = next;
    }
    HANDLE h = nullptr;
};

} // namespace
#endif

ConfinedProcessResult ConfinedProcess::run(
        const std::vector<std::string> & argv,
        const std::string & working_dir,
        const std::string & stdin_data,
        const ConfinementLimits & limits) {
    ConfinedProcessResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() -> ConfinedProcessResult {
        res.elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        return res;
    };
    if (argv.empty()) {
        res.error = "empty argv";
        return finish();
    }
    {
        std::string joined;
        for (const auto & a : argv) {
            if (!joined.empty()) joined += ' ';
            joined += a;
        }
        const auto decision = broker_.authorize_command(working_dir, joined, 0);
        if (!decision.allowed) {
            res.error = decision.reason;
            return finish();
        }
    }
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    handle_guard in_r, in_w, out_r, out_w, err_r, err_w;
    if (!CreatePipe(&in_r.h, &in_w.h, &sa, 0) ||
            !CreatePipe(&out_r.h, &out_w.h, &sa, 0) ||
            !CreatePipe(&err_r.h, &err_w.h, &sa, 0)) {
        res.error = "cannot create the child's stdio pipes";
        return finish();
    }
    SetHandleInformation(in_w.h, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r.h, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_r.h, HANDLE_FLAG_INHERIT, 0);

    // Restricted token: every privilege dropped, admin groups deny-only, low
    // integrity. Refusing to fall back keeps the launcher fail-closed.
    handle_guard process_token;
    handle_guard restricted;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ALL_ACCESS, &process_token.h) ||
            !CreateRestrictedToken(process_token.h, DISABLE_MAX_PRIVILEGE | LUA_TOKEN,
                    0, nullptr, 0, nullptr, 0, nullptr, &restricted.h)) {
        res.error = "cannot create the restricted token";
        return finish();
    }
    res.token_restricted = true;
    if (limits.low_integrity) {
        SID_IDENTIFIER_AUTHORITY authority = SECURITY_MANDATORY_LABEL_AUTHORITY;
        PSID low_sid = nullptr;
        if (AllocateAndInitializeSid(&authority, 1, SECURITY_MANDATORY_LOW_RID,
                0, 0, 0, 0, 0, 0, 0, &low_sid)) {
            TOKEN_MANDATORY_LABEL label{};
            label.Label.Attributes = SE_GROUP_INTEGRITY;
            label.Label.Sid = low_sid;
            SetTokenInformation(restricted.h, TokenIntegrityLevel, &label,
                    sizeof(label) + GetLengthSid(low_sid));
            FreeSid(low_sid);
        }
    }

    // Job object: memory, one active process and kill-on-close.
    handle_guard job(CreateJobObjectW(nullptr, nullptr));
    if (job.h == nullptr) {
        res.error = "cannot create the confinement job";
        return finish();
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION extended{};
    extended.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    extended.BasicLimitInformation.ActiveProcessLimit =
            std::max<uint32_t>(1, limits.active_process_limit);
    extended.ProcessMemoryLimit = std::max<uint64_t>(limits.memory_limit_bytes, 16 * 1024 * 1024);
    SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &extended, sizeof(extended));
    if (limits.ui_restricted) {
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
        ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_ALL;
        SetInformationJobObject(job.h, JobObjectBasicUIRestrictions, &ui, sizeof(ui));
    }

    // Rebuilt environment instead of the inherited one: API keys and other
    // parent secrets are not visible to the child.
    std::wstring environment;
    {
        wchar_t windows_dir[MAX_PATH] = {};
        GetWindowsDirectoryW(windows_dir, MAX_PATH);
        const std::wstring root = windows_dir;
        auto add = [&](const wchar_t * key, const std::wstring & value) {
            environment += key;
            environment += L'=';
            environment += value;
            environment += L'\0';
        };
        add(L"SystemRoot", root);
        add(L"windir", root);
        add(L"COMSPEC", root + L"\\System32\\cmd.exe");
        add(L"PATH", root + L"\\System32;" + root);
        add(L"PATHEXT", L".COM;.EXE;.BAT;.CMD");
        add(L"TEMP", utfl8_to_wide(working_dir));
        add(L"TMP", utfl8_to_wide(working_dir));
        add(L"USERPROFILE", utfl8_to_wide(working_dir));
        environment.push_back(L'\0');
    }

    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    startup.StartupInfo.wShowWindow = SW_HIDE;
    startup.StartupInfo.hStdInput = in_r.h;
    startup.StartupInfo.hStdOutput = out_w.h;
    startup.StartupInfo.hStdError = err_w.h;
    SIZE_T attributes_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attributes_size);
    std::vector<char> attributes_storage(attributes_size);
    auto * attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes_storage.data());
    const bool attributes_ok = InitializeProcThreadAttributeList(attributes, 1, 0, &attributes_size);
    if (!attributes_ok) {
        res.error = "cannot initialize the handle-inheritance attribute list";
        return finish();
    }
    HANDLE inherited[3] = {in_r.h, out_w.h, err_w.h};
    UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            inherited, sizeof(inherited), nullptr, nullptr);
    startup.lpAttributeList = attributes;

    std::wstring command_line;
    for (const auto & a : argv) {
        if (!command_line.empty()) command_line.push_back(L' ');
        command_line += quote_arg(a);
    }
    std::vector<wchar_t> command_buffer(command_line.begin(), command_line.end());
    command_buffer.push_back(L'\0');
    const std::wstring cwd = utfl8_to_wide(working_dir);

    PROCESS_INFORMATION process{};
    // DETACHED_PROCESS: the child gets no console at all (so no conhost process
    // and no window); its stdio are the pipes above.
    const DWORD flags = DETACHED_PROCESS | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT |
            CREATE_UNICODE_ENVIRONMENT;
    const BOOL created = CreateProcessAsUserW(restricted.h, nullptr, command_buffer.data(),
            nullptr, nullptr, TRUE, flags, environment.data(),
            cwd.empty() ? nullptr : cwd.c_str(), &startup.StartupInfo, &process);
    const DWORD create_error = created ? 0 : GetLastError();
    DeleteProcThreadAttributeList(attributes);
    if (!created) {
        res.error = "confined process creation failed (" + std::to_string(create_error) + ")";
        return finish();
    }
    handle_guard process_handle(process.hProcess);
    handle_guard thread_handle(process.hThread);
    in_r.reset();
    out_w.reset();
    err_w.reset();

    if (!AssignProcessToJobObject(job.h, process_handle.h)) {
        TerminateProcess(process_handle.h, 1);
        res.error = "cannot assign the child to the confinement job";
        return finish();
    }
    res.job_assigned = true;
    ResumeThread(thread_handle.h);
    thread_handle.reset();

    if (!stdin_data.empty()) {
        DWORD written = 0;
        WriteFile(in_w.h, stdin_data.data(), static_cast<DWORD>(stdin_data.size()), &written, nullptr);
    }
    in_w.reset();

    std::mutex io_mu;
    std::string out_text;
    std::string err_text;
    auto reader = [&](HANDLE handle, std::string & sink) {
        char buffer[4096];
        DWORD read = 0;
        while (ReadFile(handle, buffer, sizeof(buffer), &read, nullptr) && read > 0) {
            std::lock_guard<std::mutex> lock(io_mu);
            const size_t room = sink.size() < limits.max_output_bytes
                    ? limits.max_output_bytes - sink.size() : 0;
            if (room > 0) sink.append(buffer, std::min<size_t>(room, read));
        }
    };
    std::thread out_thread(reader, out_r.h, std::ref(out_text));
    std::thread err_thread(reader, err_r.h, std::ref(err_text));

    const DWORD waited = WaitForSingleObject(process_handle.h, limits.timeout_ms);
    if (waited == WAIT_TIMEOUT) {
        res.timed_out = true;
        TerminateJobObject(job.h, 1);
        WaitForSingleObject(process_handle.h, 5000);
    }
    DWORD exit_code = 1;
    GetExitCodeProcess(process_handle.h, &exit_code);
    out_thread.join();
    err_thread.join();
    // The readers own the pipe ends until they see EOF.
    out_r.reset();
    err_r.reset();

    res.launched = true;
    res.exit_code = static_cast<int>(exit_code);
    res.ok = !res.timed_out && exit_code == 0;
    {
        std::lock_guard<std::mutex> lock(io_mu);
        res.stdout_text = out_text;
        res.stderr_text = err_text;
    }
    return finish();
#else
    res.error = "confined process execution is implemented on Windows only";
    return finish();
#endif
}


// -----------------------------------------------------------------------------
// ConPtySessionManager
// -----------------------------------------------------------------------------

struct ConPtySessionManager::SessionImpl {
    std::string id;
    std::string working_dir;
    int64_t created_at_ms = 0;
    std::atomic<size_t> exec_count{0};
    bool is_powershell = false;
#if defined(_WIN32)
    HPCON hPC = nullptr;
    HANDLE hPipeInWrite = nullptr;
    HANDLE hPipeOutRead = nullptr;
    HANDLE hProcess = nullptr;
#endif
    std::thread reader_thread;
    std::atomic<bool> alive{false};

    std::mutex out_mu;
    std::condition_variable out_cv;
    std::string raw_output;
    std::atomic<uint64_t> marker_seq{1};
    std::mutex exec_mu;
};

ConPtySessionManager::~ConPtySessionManager() {
    close_all();
}

std::string ConPtySessionManager::create_session(
    const std::string & shell,
    const std::string & working_dir,
    int16_t cols,
    int16_t rows,
    std::string * err_out) {
#if !defined(_WIN32)
    (void) shell;
    (void) working_dir;
    (void) cols;
    (void) rows;
    if (err_out) *err_out = "ConPTY only supported on Windows";
    return "";
#else
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (sessions_.size() >= kMaxSessions) {
            if (err_out) *err_out = "ConPTY active session cap exceeded";
            return "";
        }
    }
    HANDLE hPipeInRead = nullptr, hPipeInWrite = nullptr;
    HANDLE hPipeOutRead = nullptr, hPipeOutWrite = nullptr;
    if (!CreatePipe(&hPipeInRead, &hPipeInWrite, nullptr, 0) ||
        !CreatePipe(&hPipeOutRead, &hPipeOutWrite, nullptr, 0)) {
        if (hPipeInRead) CloseHandle(hPipeInRead);
        if (hPipeInWrite) CloseHandle(hPipeInWrite);
        if (hPipeOutRead) CloseHandle(hPipeOutRead);
        if (hPipeOutWrite) CloseHandle(hPipeOutWrite);
        if (err_out) *err_out = "CreatePipe failed";
        return "";
    }

    COORD size{cols, rows};
    HPCON hPC = nullptr;
    HRESULT hr = CreatePseudoConsole(size, hPipeInRead, hPipeOutWrite, 0, &hPC);
    CloseHandle(hPipeInRead);
    CloseHandle(hPipeOutWrite);
    if (FAILED(hr) || !hPC) {
        CloseHandle(hPipeInWrite);
        CloseHandle(hPipeOutRead);
        if (err_out) *err_out = "CreatePseudoConsole failed";
        return "";
    }

    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<uint8_t> attr_buf(attr_size);
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
        ClosePseudoConsole(hPC);
        CloseHandle(hPipeInWrite);
        CloseHandle(hPipeOutRead);
        if (err_out) *err_out = "InitializeProcThreadAttributeList failed";
        return "";
    }
    if (!UpdateProcThreadAttribute(
            attr_list, 0, PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
            hPC, sizeof(HPCON), nullptr, nullptr)) {
        DeleteProcThreadAttributeList(attr_list);
        ClosePseudoConsole(hPC);
        CloseHandle(hPipeInWrite);
        CloseHandle(hPipeOutRead);
        if (err_out) *err_out = "UpdateProcThreadAttribute failed";
        return "";
    }

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(STARTUPINFOEXW);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput  = nullptr;
    si.StartupInfo.hStdOutput = nullptr;
    si.StartupInfo.hStdError  = nullptr;
    si.lpAttributeList = attr_list;

    std::string shell_low = to_lower(shell);
    bool is_ps = (shell_low.find("powershell") != std::string::npos || shell_low.find("pwsh") != std::string::npos);
    std::wstring wcmd = is_ps
        ? utf8_to_wide(shell + " -NoLogo -NoProfile")
        : utf8_to_wide(shell);
    std::vector<wchar_t> cmd_buf(wcmd.begin(), wcmd.end());
    cmd_buf.push_back(L'\0');

    // Policy: ConPTY hosts an explicitly requested interactive user shell
    // (distinct from the restricted-token CreateProcessAsUserW run_job sandbox).
    std::wstring wdir = utf8_to_wide(working_dir);
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(
        nullptr,
        cmd_buf.data(),
        nullptr,
        nullptr,
        FALSE,
        EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
        nullptr,
        wdir.empty() ? nullptr : wdir.c_str(),
        &si.StartupInfo,
        &pi);

    DeleteProcThreadAttributeList(attr_list);
    if (!ok) {
        ClosePseudoConsole(hPC);
        CloseHandle(hPipeInWrite);
        CloseHandle(hPipeOutRead);
        if (err_out) *err_out = "CreateProcessW failed: " + std::to_string(GetLastError());
        return "";
    }
    CloseHandle(pi.hThread);

    auto sess = std::make_shared<SessionImpl>();
    sess->id = "conpty_" + std::to_string(next_id_.fetch_add(1));
    sess->working_dir = working_dir;
    sess->created_at_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    sess->is_powershell = is_ps;
    sess->hPC = hPC;
    sess->hPipeInWrite = hPipeInWrite;
    sess->hPipeOutRead = hPipeOutRead;
    sess->hProcess = pi.hProcess;
    sess->alive.store(true);

    sess->reader_thread = std::thread([sess]() {
        char buf[4096];
        DWORD n = 0;
        while (sess->alive.load() && ReadFile(sess->hPipeOutRead, buf, sizeof(buf), &n, nullptr) && n > 0) {
            {
                std::lock_guard<std::mutex> lk(sess->out_mu);
                sess->raw_output.append(buf, buf + n);
            }
            sess->out_cv.notify_all();
        }
        sess->alive.store(false);
        sess->out_cv.notify_all();
    });

    {
        std::lock_guard<std::mutex> lock(mu_);
        sessions_[sess->id] = sess;
    }
    return sess->id;
#endif
}

ConPtyExecResult ConPtySessionManager::exec_command(
    const std::string & session_id,
    const std::string & command,
    const std::string & done_marker,
    uint32_t timeout_ms) {
    ConPtyExecResult res;
#if !defined(_WIN32)
    (void) session_id;
    (void) command;
    (void) done_marker;
    (void) timeout_ms;
    res.error = "ConPTY only supported on Windows";
    return res;
#else
    std::shared_ptr<SessionImpl> sess;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) {
            res.error = "unknown session: " + session_id;
            return res;
        }
        sess = it->second;
    }

    std::lock_guard<std::mutex> exec_lk(sess->exec_mu);
    sess->exec_count.fetch_add(1);
    auto t0 = std::chrono::steady_clock::now();

    std::string marker = done_marker.empty()
        ? ("__RDNA2_DONE_" + std::to_string(sess->marker_seq.fetch_add(1)) + "__")
        : done_marker;

    // Split marker so the terminal echo does not accidentally match the output sentinel line.
    std::string echo_stmt;
    if (sess->is_powershell) {
        size_t mid = marker.size() / 2;
        echo_stmt = "Write-Output (\"" + marker.substr(0, mid) + "\" + \"" + marker.substr(mid) + "\")";
    } else {
        size_t mid = marker.size() / 2;
        echo_stmt = "echo " + marker.substr(0, mid) + "^" + marker.substr(mid);
    }

    size_t start_offset = 0;
    {
        std::lock_guard<std::mutex> olk(sess->out_mu);
        start_offset = sess->raw_output.size();
    }

    std::string payload = command + "\r\n" + echo_stmt + "\r\n";
    DWORD written = 0;
    if (!WriteFile(sess->hPipeInWrite, payload.data(), static_cast<DWORD>(payload.size()), &written, nullptr)) {
        res.error = "WriteFile to ConPTY failed";
        return res;
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::string captured_clean;
    bool found = false;

    {
        std::unique_lock<std::mutex> olk(sess->out_mu);
        while (true) {
            std::string slice = sess->raw_output.substr(start_offset);
            std::string clean = strip_vt_sequences(slice);

            // Search for a line whose trimmed text equals `marker` and has no caret/concat echo
            std::istringstream iss(clean);
            std::string line;
            std::ostringstream collected;
            while (std::getline(iss, line)) {
                std::string tr = trim_copy(line);
                if (tr == marker) {
                    found = true;
                    captured_clean = collected.str();
                    break;
                }
                collected << line << "\n";
            }
            if (found || !sess->alive.load()) {
                break;
            }
            if (sess->out_cv.wait_until(olk, deadline) == std::cv_status::timeout) {
                res.timed_out = true;
                captured_clean = clean;
                break;
            }
        }
    }

    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    res.output = captured_clean;
    res.ok = found;
    if (!found && !res.timed_out) {
        res.error = "ConPTY session terminated before marker";
    } else if (res.timed_out) {
        res.error = "ConPTY command timed out";
    }
    return res;
#endif
}

bool ConPtySessionManager::resize(const std::string & session_id, int16_t cols, int16_t rows) {
#if !defined(_WIN32)
    (void) session_id;
    (void) cols;
    (void) rows;
    return false;
#else
    std::shared_ptr<SessionImpl> sess;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return false;
        sess = it->second;
    }
    return SUCCEEDED(ResizePseudoConsole(sess->hPC, COORD{cols, rows}));
#endif
}

bool ConPtySessionManager::close_session(const std::string & session_id) {
    std::shared_ptr<SessionImpl> sess;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return false;
        sess = it->second;
        sessions_.erase(it);
    }
#if defined(_WIN32)
    sess->alive.store(false);
    if (sess->hPC) {
        ClosePseudoConsole(sess->hPC);
        sess->hPC = nullptr;
    }
    if (sess->hPipeInWrite) {
        CloseHandle(sess->hPipeInWrite);
        sess->hPipeInWrite = nullptr;
    }
    if (sess->hPipeOutRead) {
        CloseHandle(sess->hPipeOutRead);
        sess->hPipeOutRead = nullptr;
    }
    if (sess->hProcess) {
        WaitForSingleObject(sess->hProcess, 500);
        TerminateProcess(sess->hProcess, 0);
        CloseHandle(sess->hProcess);
        sess->hProcess = nullptr;
    }
    if (sess->reader_thread.joinable()) {
        sess->reader_thread.join();
    }
#endif
    return true;
}

void ConPtySessionManager::close_all() {
    std::vector<std::string> ids;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto & kv : sessions_) ids.push_back(kv.first);
    }
    for (const auto & id : ids) {
        close_session(id);
    }
}

bool ConPtySessionManager::has_session(const std::string & session_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    return sessions_.count(session_id) > 0;
}

std::vector<ConPtySessionSummary> ConPtySessionManager::list_sessions() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<ConPtySessionSummary> out;
    out.reserve(sessions_.size());
    for (const auto & kv : sessions_) {
        ConPtySessionSummary s;
        s.session_id    = kv.first;
        s.working_dir   = kv.second->working_dir;
        s.is_powershell = kv.second->is_powershell;
        s.created_at_ms = kv.second->created_at_ms;
        s.exec_count    = kv.second->exec_count.load();
        s.alive         = kv.second->alive.load();
        out.push_back(std::move(s));
    }
    return out;
}

// -----------------------------------------------------------------------------
// SharedMemoryIpc
// -----------------------------------------------------------------------------

namespace {
struct IpcControlBlock {
#if defined(_WIN32)
    volatile long req_seq;
    volatile long ack_seq;
#else
    volatile int32_t req_seq;
    volatile int32_t ack_seq;
#endif
    uint32_t      resp_opcode;
    uint32_t      resp_len;
};
static_assert(sizeof(IpcControlBlock) == 16, "IpcControlBlock must be 16 bytes");
} // namespace

uint16_t SharedMemoryIpc::fletcher16(const uint8_t * data, size_t len) {
    uint16_t sum1 = 0;
    uint16_t sum2 = 0;
    for (size_t i = 0; i < len; ++i) {
        sum1 = static_cast<uint16_t>((sum1 + data[i]) % 255u);
        sum2 = static_cast<uint16_t>((sum2 + sum1) % 255u);
    }
    return static_cast<uint16_t>((sum2 << 8) | sum1);
}

SharedMemoryIpc::~SharedMemoryIpc() {
    close();
}

bool SharedMemoryIpc::create_or_open(const std::string & tag, size_t region_bytes, std::string * err_out) {
    close();
    if (region_bytes < 4096) {
        region_bytes = 4096;
    }
    tag_ = tag;
    region_bytes_ = region_bytes;

#if !defined(_WIN32)
    if (err_out) *err_out = "SharedMemoryIpc Win32 mapping requires Windows";
    return false;
#else
    std::wstring map_name = L"Local\\RDNA2_IPC_" + utf8_to_wide(tag);
    std::wstring req_name = L"Local\\RDNA2_IPC_REQ_" + utf8_to_wide(tag);
    std::wstring ack_name = L"Local\\RDNA2_IPC_ACK_" + utf8_to_wide(tag);

    HANDLE hMap = CreateFileMappingW(
        INVALID_HANDLE_VALUE,
        nullptr,
        PAGE_READWRITE,
        0,
        static_cast<DWORD>(region_bytes_),
        map_name.c_str());
    if (!hMap) {
        if (err_out) *err_out = "CreateFileMappingW failed: " + std::to_string(GetLastError());
        return false;
    }
    bool newly_created = (GetLastError() != ERROR_ALREADY_EXISTS);

    void * pView = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, region_bytes_);
    if (!pView) {
        CloseHandle(hMap);
        if (err_out) *err_out = "MapViewOfFile failed";
        return false;
    }

    if (newly_created) {
        std::memset(pView, 0, region_bytes_);
    }

    HANDLE hReq = CreateEventW(nullptr, FALSE, FALSE, req_name.c_str());
    HANDLE hAck = CreateEventW(nullptr, FALSE, FALSE, ack_name.c_str());
    if (!hReq || !hAck) {
        if (hReq) CloseHandle(hReq);
        if (hAck) CloseHandle(hAck);
        UnmapViewOfFile(pView);
        CloseHandle(hMap);
        if (err_out) *err_out = "CreateEventW failed";
        return false;
    }

    map_handle_ = hMap;
    view_       = reinterpret_cast<uint8_t *>(pView);
    req_event_  = hReq;
    ack_event_  = hAck;
    return true;
#endif
}

void SharedMemoryIpc::close() {
    stop_worker();
#if defined(_WIN32)
    if (view_) {
        UnmapViewOfFile(view_);
        view_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (req_event_) {
        CloseHandle(static_cast<HANDLE>(req_event_));
        req_event_ = nullptr;
    }
    if (ack_event_) {
        CloseHandle(static_cast<HANDLE>(ack_event_));
        ack_event_ = nullptr;
    }
#endif
    region_bytes_ = 0;
}

bool SharedMemoryIpc::is_open() const {
    return view_ != nullptr;
}

bool SharedMemoryIpc::start_worker(RequestHandler handler) {
    if (!view_ || !handler) return false;
    stop_worker();
    handler_ = std::move(handler);
    worker_running_.store(true);
    std::atomic<bool> ready{false};
    worker_thread_ = std::thread([this, &ready]() {
        ready.store(true);
        worker_loop();
    });
    while (!ready.load()) {
        std::this_thread::yield();
    }
    return true;
}

void SharedMemoryIpc::stop_worker() {
    if (!worker_running_.exchange(false)) return;
#if defined(_WIN32)
    if (req_event_) {
        SetEvent(static_cast<HANDLE>(req_event_));
    }
#endif
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void SharedMemoryIpc::worker_loop() {
#if defined(_WIN32)
    auto * hdr  = reinterpret_cast<IpcWireHeader *>(view_);
    auto * ctrl = reinterpret_cast<IpcControlBlock *>(view_ + kControlOffset);
    long last_seq = InterlockedCompareExchange(&ctrl->ack_seq, 0, 0);

    while (worker_running_.load()) {
        long cur_seq = InterlockedCompareExchange(&ctrl->req_seq, 0, 0);
        if (cur_seq == last_seq) {
            // Short adaptive spin for sub-50us latency before blocking on Win32 event
            bool woke = false;
            for (int spin = 0; spin < 2000 && worker_running_.load(); ++spin) {
                YieldProcessor();
                cur_seq = InterlockedCompareExchange(&ctrl->req_seq, 0, 0);
                if (cur_seq != last_seq) {
                    woke = true;
                    break;
                }
            }
            if (!woke && worker_running_.load()) {
                WaitForSingleObject(static_cast<HANDLE>(req_event_), 10);
                continue;
            }
        }
        if (!worker_running_.load()) break;
        last_seq = cur_seq;

        IpcWireHeader req_hdr{};
        std::memcpy(&req_hdr, hdr, sizeof(IpcWireHeader));

        std::vector<uint8_t> resp_payload;
        bool ok = false;
        uint16_t resp_flags = kFlagAck;

        constexpr size_t kMaxReqPayload = kControlOffset - kReqPayloadOffset - sizeof(uint16_t);
        if (req_hdr.magic != kMagic || req_hdr.payload_len > kMaxReqPayload) {
            resp_flags |= kFlagError;
        } else {
            uint16_t expected_crc = fletcher16(view_, kReqPayloadOffset + req_hdr.payload_len);
            uint16_t actual_crc = 0;
            std::memcpy(&actual_crc, view_ + kReqPayloadOffset + req_hdr.payload_len, sizeof(uint16_t));
            if (expected_crc != actual_crc) {
                resp_flags |= kFlagError;
            } else {
                std::vector<uint8_t> req_payload(
                    view_ + kReqPayloadOffset,
                    view_ + kReqPayloadOffset + req_hdr.payload_len);
                ok = handler_(req_hdr.opcode, req_payload, resp_payload);
                if (!ok) resp_flags |= kFlagError;
            }
        }

        const size_t max_resp = region_bytes_ - kRespPayloadOffset - sizeof(uint16_t);
        if (resp_payload.size() > max_resp) {
            resp_payload.resize(max_resp);
            resp_flags |= kFlagError;
        }
        if (!resp_payload.empty()) {
            std::memcpy(view_ + kRespPayloadOffset, resp_payload.data(), resp_payload.size());
        }
        uint16_t resp_crc = fletcher16(view_ + kRespPayloadOffset, resp_payload.size());
        std::memcpy(view_ + kRespPayloadOffset + resp_payload.size(), &resp_crc, sizeof(uint16_t));

        ctrl->resp_opcode = req_hdr.opcode;
        ctrl->resp_len    = static_cast<uint32_t>(resp_payload.size());
        hdr->flags        = resp_flags;
        MemoryBarrier();
        InterlockedExchange(&ctrl->ack_seq, cur_seq);
        SetEvent(static_cast<HANDLE>(ack_event_));
    }
#endif
}

IpcResponse SharedMemoryIpc::dispatch(
    uint16_t opcode,
    const std::vector<uint8_t> & payload,
    uint32_t timeout_ms) {
    IpcResponse resp;
#if !defined(_WIN32)
    (void) opcode;
    (void) payload;
    (void) timeout_ms;
    resp.error = "SharedMemoryIpc requires Windows";
    return resp;
#else
    std::lock_guard<std::mutex> lock(dispatch_mu_);
    if (!view_) {
        resp.error = "shared memory not open";
        return resp;
    }

    constexpr size_t kMaxReqPayload = kControlOffset - kReqPayloadOffset - sizeof(uint16_t);
    if (payload.size() > kMaxReqPayload) {
        resp.error = "request payload exceeds 994-byte slot";
        return resp;
    }

    auto t0 = std::chrono::steady_clock::now();

    auto * hdr  = reinterpret_cast<IpcWireHeader *>(view_);
    auto * ctrl = reinterpret_cast<IpcControlBlock *>(view_ + kControlOffset);

    hdr->magic       = kMagic;
    hdr->opcode      = opcode;
    hdr->flags       = kFlagReady;
    hdr->payload_len = static_cast<uint32_t>(payload.size());
    if (!payload.empty()) {
        std::memcpy(view_ + kReqPayloadOffset, payload.data(), payload.size());
    }
    uint16_t req_crc = fletcher16(view_, kReqPayloadOffset + payload.size());
    std::memcpy(view_ + kReqPayloadOffset + payload.size(), &req_crc, sizeof(uint16_t));

    MemoryBarrier();
    long target_seq = InterlockedIncrement(&ctrl->req_seq);
    SetEvent(static_cast<HANDLE>(req_event_));

    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool acked = false;

    for (int spin = 0; spin < 4000; ++spin) {
        if (InterlockedCompareExchange(&ctrl->ack_seq, 0, 0) == target_seq) {
            acked = true;
            break;
        }
        YieldProcessor();
    }
    while (!acked) {
        if (InterlockedCompareExchange(&ctrl->ack_seq, 0, 0) == target_seq) {
            acked = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            resp.timed_out = true;
            resp.error = "IPC dispatch timed out";
            return resp;
        }
        WaitForSingleObject(static_cast<HANDLE>(ack_event_), 1);
    }

    MemoryBarrier();
    auto t1 = std::chrono::steady_clock::now();
    resp.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    resp.opcode = static_cast<uint16_t>(ctrl->resp_opcode);
    resp.flags  = hdr->flags;

    const size_t max_resp = region_bytes_ - kRespPayloadOffset - sizeof(uint16_t);
    if (ctrl->resp_len > max_resp) {
        resp.error = "corrupt response length";
        return resp;
    }

    uint16_t expected_crc = fletcher16(view_ + kRespPayloadOffset, ctrl->resp_len);
    uint16_t stored_crc = 0;
    std::memcpy(&stored_crc, view_ + kRespPayloadOffset + ctrl->resp_len, sizeof(uint16_t));
    resp.crc_ok = (expected_crc == stored_crc);
    if (!resp.crc_ok) {
        resp.error = "response Fletcher-16 checksum mismatch";
        return resp;
    }

    resp.payload.assign(view_ + kRespPayloadOffset, view_ + kRespPayloadOffset + ctrl->resp_len);
    resp.ok = ((resp.flags & kFlagError) == 0);
    if (!resp.ok && resp.error.empty()) {
        resp.error = "worker flagged IPC error";
    }
    return resp;
#endif
}

// -----------------------------------------------------------------------------
// WasmSandbox: genuine MVP WASM parser + stack VM + fuel + bounds checks
// -----------------------------------------------------------------------------

namespace {

struct FuncType {
    std::vector<uint8_t> params;
    std::vector<uint8_t> results;
};

struct ControlMeta {
    uint8_t kind = 0;       // 0x02 block, 0x03 loop, 0x04 if
    size_t  end_pc = 0;
    size_t  else_pc = 0;    // 0 if no else
    size_t  arity = 0;      // result arity on block exit
};

struct FuncBody {
    uint32_t type_idx = 0;
    std::vector<uint8_t> local_types;
    std::vector<uint8_t> code;
    std::map<size_t, ControlMeta> ctrl_map;
};

class ByteReader {
public:
    explicit ByteReader(const std::vector<uint8_t> & buf) : buf_(buf) {}
    size_t pos() const { return pos_; }
    size_t size() const { return buf_.size(); }
    bool eof() const { return pos_ >= buf_.size(); }

    bool read_u8(uint8_t & out) {
        if (pos_ >= buf_.size()) return false;
        out = buf_[pos_++];
        return true;
    }
    bool read_bytes(size_t n, std::vector<uint8_t> & out) {
        if (pos_ + n > buf_.size()) return false;
        out.assign(buf_.begin() + static_cast<std::ptrdiff_t>(pos_),
                   buf_.begin() + static_cast<std::ptrdiff_t>(pos_ + n));
        pos_ += n;
        return true;
    }
    bool read_u32_leb(uint32_t & out) {
        uint64_t val = 0;
        uint32_t shift = 0;
        for (int i = 0; i < 5; ++i) {
            uint8_t b = 0;
            if (!read_u8(b)) return false;
            val |= static_cast<uint64_t>(b & 0x7fu) << shift;
            if ((b & 0x80u) == 0) {
                if (val > 0xFFFFFFFFull) return false;
                out = static_cast<uint32_t>(val);
                return true;
            }
            shift += 7;
        }
        return false;
    }
    bool read_i32_leb(int32_t & out) {
        int64_t val = 0;
        uint32_t shift = 0;
        uint8_t b = 0;
        for (int i = 0; i < 5; ++i) {
            if (!read_u8(b)) return false;
            val |= static_cast<int64_t>(b & 0x7fu) << shift;
            shift += 7;
            if ((b & 0x80u) == 0) {
                if (shift < 32 && (b & 0x40u)) {
                    val |= (~0LL) << shift;
                }
                out = static_cast<int32_t>(val);
                return true;
            }
        }
        return false;
    }
    bool read_i64_leb(int64_t & out) {
        uint64_t val = 0;
        uint32_t shift = 0;
        uint8_t b = 0;
        for (int i = 0; i < 10; ++i) {
            if (!read_u8(b)) return false;
            val |= static_cast<uint64_t>(b & 0x7fu) << shift;
            shift += 7;
            if ((b & 0x80u) == 0) {
                if (shift < 64 && (b & 0x40u)) {
                    val |= (~0ULL) << shift;
                }
                out = static_cast<int64_t>(val);
                return true;
            }
        }
        return false;
    }
    bool read_string(std::string & out) {
        uint32_t len = 0;
        if (!read_u32_leb(len) || pos_ + len > buf_.size()) return false;
        out.assign(reinterpret_cast<const char *>(buf_.data() + pos_), len);
        pos_ += len;
        return true;
    }
    void set_pos(size_t p) { pos_ = p; }

private:
    const std::vector<uint8_t> & buf_;
    size_t pos_ = 0;
};

bool skip_leb_at(const std::vector<uint8_t> & code, size_t & pc, size_t max_bytes) {
    for (size_t i = 0; i < max_bytes; ++i) {
        if (pc >= code.size()) return false;
        uint8_t b = code[pc++];
        if ((b & 0x80u) == 0) return true;
    }
    return false;
}

bool read_u32_leb_at(const std::vector<uint8_t> & code, size_t & pc, uint32_t & out) {
    uint64_t val = 0;
    uint32_t shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (pc >= code.size()) return false;
        uint8_t b = code[pc++];
        val |= static_cast<uint64_t>(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) {
            out = static_cast<uint32_t>(val);
            return true;
        }
        shift += 7;
    }
    return false;
}

bool read_i32_leb_at(const std::vector<uint8_t> & code, size_t & pc, int32_t & out) {
    int64_t val = 0;
    uint32_t shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (pc >= code.size()) return false;
        uint8_t b = code[pc++];
        val |= static_cast<int64_t>(b & 0x7fu) << shift;
        shift += 7;
        if ((b & 0x80u) == 0) {
            if (shift < 32 && (b & 0x40u)) val |= (~0LL) << shift;
            out = static_cast<int32_t>(val);
            return true;
        }
    }
    return false;
}

bool read_i64_leb_at(const std::vector<uint8_t> & code, size_t & pc, int64_t & out) {
    uint64_t val = 0;
    uint32_t shift = 0;
    for (int i = 0; i < 10; ++i) {
        if (pc >= code.size()) return false;
        uint8_t b = code[pc++];
        val |= static_cast<uint64_t>(b & 0x7fu) << shift;
        shift += 7;
        if ((b & 0x80u) == 0) {
            if (shift < 64 && (b & 0x40u)) val |= (~0ULL) << shift;
            out = static_cast<int64_t>(val);
            return true;
        }
    }
    return false;
}

bool precompute_control_map(FuncBody & fn, std::string * err_out) {
    struct Pending {
        size_t start_pc;
        ControlMeta meta;
    };
    std::vector<Pending> stack;
    size_t pc = 0;
    while (pc < fn.code.size()) {
        size_t op_pc = pc;
        uint8_t op = fn.code[pc++];
        if (op == 0x02 || op == 0x03 || op == 0x04) { // block, loop, if
            if (pc >= fn.code.size()) {
                if (err_out) *err_out = "truncated blocktype";
                return false;
            }
            uint8_t bt = fn.code[pc++];
            ControlMeta m;
            m.kind = op;
            m.arity = (bt == 0x40) ? 0 : 1;
            stack.push_back({op_pc, m});
        } else if (op == 0x05) { // else
            if (stack.empty() || stack.back().meta.kind != 0x04) {
                if (err_out) *err_out = "unexpected else opcode";
                return false;
            }
            stack.back().meta.else_pc = op_pc;
        } else if (op == 0x0b) { // end
            if (!stack.empty()) {
                auto p = stack.back();
                stack.pop_back();
                p.meta.end_pc = op_pc;
                fn.ctrl_map[p.start_pc] = p.meta;
            }
        } else if (op == 0x0c || op == 0x0d || op == 0x10 || op == 0x20 || op == 0x21 || op == 0x22 || op == 0x23 || op == 0x24) {
            if (!skip_leb_at(fn.code, pc, 5)) return false;
        } else if (op == 0x0e) { // br_table
            uint32_t cnt = 0;
            if (!read_u32_leb_at(fn.code, pc, cnt)) return false;
            for (uint32_t i = 0; i <= cnt; ++i) {
                if (!skip_leb_at(fn.code, pc, 5)) return false;
            }
        } else if (op == 0x11) { // call_indirect
            if (!skip_leb_at(fn.code, pc, 5) || !skip_leb_at(fn.code, pc, 1)) return false;
        } else if (op >= 0x28 && op <= 0x3e) { // memarg: align + offset
            if (!skip_leb_at(fn.code, pc, 5) || !skip_leb_at(fn.code, pc, 5)) return false;
        } else if (op == 0x3f || op == 0x40) { // memory.size / memory.grow
            if (pc >= fn.code.size()) return false;
            ++pc;
        } else if (op == 0x41) {
            if (!skip_leb_at(fn.code, pc, 5)) return false;
        } else if (op == 0x42) {
            if (!skip_leb_at(fn.code, pc, 10)) return false;
        } else if (op == 0x43) {
            if (pc + 4 > fn.code.size()) return false;
            pc += 4;
        } else if (op == 0x44) {
            if (pc + 8 > fn.code.size()) return false;
            pc += 8;
        }
    }
    return stack.empty();
}

} // namespace

struct WasmSandbox::Impl {
    bool loaded = false;
    std::vector<FuncType> types;
    // Imported functions come before local functions in WASM function index space
    struct ImportFunc {
        std::string module;
        std::string name;
        uint32_t type_idx = 0;
    };
    std::vector<ImportFunc> imported_funcs;
    std::vector<FuncBody> local_funcs;
    std::map<std::string, uint32_t> exported_funcs;
    struct GlobalVar {
        uint8_t val_type = 0x7f;
        bool is_mut = false;
        WasmVal init_val = WasmVal::i32(0);
    };
    std::vector<GlobalVar> init_globals;
    uint32_t init_mem_pages = 0;
    uint32_t max_mem_pages  = 16;
    struct DataSeg {
        uint32_t offset = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<DataSeg> data_segs;
    int32_t start_func = -1;

    // Runtime instance state (reset/maintained per module load)
    std::vector<uint8_t> memory;
    std::vector<WasmVal> globals;
};

WasmSandbox::WasmSandbox(WasmLimits limits)
    : impl_(std::make_unique<Impl>()), limits_(limits) {}

WasmSandbox::~WasmSandbox() = default;

bool WasmSandbox::is_loaded() const {
    return impl_ && impl_->loaded;
}

size_t WasmSandbox::memory_size_bytes() const {
    return impl_ ? impl_->memory.size() : 0;
}

bool WasmSandbox::read_memory(uint32_t addr, size_t len, std::vector<uint8_t> & out) const {
    if (!impl_ || !impl_->loaded) return false;
    uint64_t end = static_cast<uint64_t>(addr) + static_cast<uint64_t>(len);
    if (end > impl_->memory.size()) return false;
    out.assign(impl_->memory.begin() + addr, impl_->memory.begin() + static_cast<size_t>(end));
    return true;
}

bool WasmSandbox::load_module(const std::vector<uint8_t> & wasm_bytes, std::string * err_out) {
    impl_ = std::make_unique<Impl>();
    if (wasm_bytes.size() < 8 ||
        wasm_bytes[0] != 0x00 || wasm_bytes[1] != 0x61 || wasm_bytes[2] != 0x73 || wasm_bytes[3] != 0x6d ||
        wasm_bytes[4] != 0x01 || wasm_bytes[5] != 0x00 || wasm_bytes[6] != 0x00 || wasm_bytes[7] != 0x00) {
        if (err_out) *err_out = "invalid WASM magic or version";
        return false;
    }

    ByteReader r(wasm_bytes);
    r.set_pos(8);

    std::vector<uint32_t> func_type_indices;

    while (!r.eof()) {
        uint8_t sec_id = 0;
        uint32_t sec_size = 0;
        if (!r.read_u8(sec_id) || !r.read_u32_leb(sec_size)) {
            if (err_out) *err_out = "corrupt WASM section header";
            return false;
        }
        size_t sec_end = r.pos() + sec_size;
        if (sec_end > r.size()) {
            if (err_out) *err_out = "WASM section exceeds file bounds";
            return false;
        }

        if (sec_id == 1) { // Type section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                uint8_t form = 0;
                if (!r.read_u8(form) || form != 0x60) {
                    if (err_out) *err_out = "invalid functype form";
                    return false;
                }
                FuncType ft;
                uint32_t np = 0, nr = 0;
                if (!r.read_u32_leb(np) || !r.read_bytes(np, ft.params)) return false;
                if (!r.read_u32_leb(nr) || !r.read_bytes(nr, ft.results)) return false;
                impl_->types.push_back(std::move(ft));
            }
        } else if (sec_id == 2) { // Import section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                std::string mod, name;
                uint8_t kind = 0;
                if (!r.read_string(mod) || !r.read_string(name) || !r.read_u8(kind)) return false;
                if (kind != 0x00) {
                    if (err_out) *err_out = "unsupported non-function import";
                    return false;
                }
                uint32_t type_idx = 0;
                if (!r.read_u32_leb(type_idx)) return false;
                // Strictly allow only safe WASI fd_write and proc_exit (zero FS/net access!)
                bool allowed_wasi = (mod == "wasi_snapshot_preview1" || mod == "wasi_unstable") &&
                                    (name == "fd_write" || name == "proc_exit");
                if (!allowed_wasi) {
                    if (err_out) *err_out = "sandbox rejected unauthorized import: " + mod + "::" + name;
                    return false;
                }
                impl_->imported_funcs.push_back({mod, name, type_idx});
            }
        } else if (sec_id == 3) { // Function section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t tidx = 0;
                if (!r.read_u32_leb(tidx) || tidx >= impl_->types.size()) return false;
                func_type_indices.push_back(tidx);
            }
        } else if (sec_id == 5) { // Memory section
            uint32_t count = 0;
            if (!r.read_u32_leb(count) || count > 1) {
                if (err_out) *err_out = "only 0 or 1 memory supported";
                return false;
            }
            if (count == 1) {
                uint8_t flags = 0;
                uint32_t initial = 0, maximum = limits_.max_memory_pages;
                if (!r.read_u8(flags) || !r.read_u32_leb(initial)) return false;
                if (flags & 0x01) {
                    if (!r.read_u32_leb(maximum)) return false;
                }
                if (initial > limits_.max_memory_pages) {
                    if (err_out) *err_out = "WASM initial memory exceeds sandbox page cap";
                    return false;
                }
                impl_->init_mem_pages = initial;
                impl_->max_mem_pages = std::min(maximum, limits_.max_memory_pages);
            }
        } else if (sec_id == 6) { // Global section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                uint8_t vtype = 0, mut = 0;
                if (!r.read_u8(vtype) || !r.read_u8(mut)) return false;
                uint8_t op = 0;
                if (!r.read_u8(op)) return false;
                WasmVal val = WasmVal::i32(0);
                if (op == 0x41) {
                    int32_t iv = 0;
                    if (!r.read_i32_leb(iv)) return false;
                    val = WasmVal::i32(iv);
                } else if (op == 0x42) {
                    int64_t lv = 0;
                    if (!r.read_i64_leb(lv)) return false;
                    val = WasmVal::i64(lv);
                } else {
                    if (err_out) *err_out = "unsupported global init expr";
                    return false;
                }
                uint8_t end_op = 0;
                if (!r.read_u8(end_op) || end_op != 0x0b) return false;
                impl_->init_globals.push_back({vtype, mut != 0, val});
            }
        } else if (sec_id == 7) { // Export section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                std::string name;
                uint8_t kind = 0;
                uint32_t idx = 0;
                if (!r.read_string(name) || !r.read_u8(kind) || !r.read_u32_leb(idx)) return false;
                if (kind == 0x00) {
                    impl_->exported_funcs[name] = idx;
                }
            }
        } else if (sec_id == 8) { // Start section
            uint32_t idx = 0;
            if (!r.read_u32_leb(idx)) return false;
            impl_->start_func = static_cast<int32_t>(idx);
        } else if (sec_id == 10) { // Code section
            uint32_t count = 0;
            if (!r.read_u32_leb(count) || count != func_type_indices.size()) {
                if (err_out) *err_out = "code count mismatch";
                return false;
            }
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t body_sz = 0;
                if (!r.read_u32_leb(body_sz)) return false;
                size_t body_end = r.pos() + body_sz;
                if (body_end > sec_end) return false;

                FuncBody fb;
                fb.type_idx = func_type_indices[i];
                uint32_t local_decl_cnt = 0;
                if (!r.read_u32_leb(local_decl_cnt)) return false;
                for (uint32_t d = 0; d < local_decl_cnt; ++d) {
                    uint32_t n = 0;
                    uint8_t t = 0;
                    if (!r.read_u32_leb(n) || !r.read_u8(t)) return false;
                    if (n > 4096) return false;
                    fb.local_types.insert(fb.local_types.end(), n, t);
                }
                size_t code_len = body_end - r.pos();
                if (!r.read_bytes(code_len, fb.code)) return false;
                if (!precompute_control_map(fb, err_out)) return false;
                impl_->local_funcs.push_back(std::move(fb));
            }
        } else if (sec_id == 11) { // Data section
            uint32_t count = 0;
            if (!r.read_u32_leb(count)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t mem_idx = 0;
                if (!r.read_u32_leb(mem_idx) || mem_idx != 0) {
                    if (err_out) *err_out = "unsupported passive or non-zero memory data segment";
                    return false;
                }
                uint8_t op = 0;
                int32_t offset = 0;
                uint8_t end_op = 0;
                if (!r.read_u8(op) || op != 0x41 || !r.read_i32_leb(offset) || !r.read_u8(end_op) || end_op != 0x0b) {
                    if (err_out) *err_out = "unsupported data offset expr";
                    return false;
                }
                uint32_t len = 0;
                if (!r.read_u32_leb(len)) return false;
                Impl::DataSeg seg;
                seg.offset = static_cast<uint32_t>(offset);
                if (!r.read_bytes(len, seg.bytes)) return false;
                impl_->data_segs.push_back(std::move(seg));
            }
        }
        r.set_pos(sec_end);
    }

    // Initialize linear memory & data segments & globals
    impl_->memory.assign(static_cast<size_t>(impl_->init_mem_pages) * 65536u, 0);
    for (const auto & seg : impl_->data_segs) {
        uint64_t end = static_cast<uint64_t>(seg.offset) + seg.bytes.size();
        if (end > impl_->memory.size()) {
            if (err_out) *err_out = "data segment out of initial memory bounds";
            return false;
        }
        std::memcpy(impl_->memory.data() + seg.offset, seg.bytes.data(), seg.bytes.size());
    }
    impl_->globals.clear();
    for (const auto & g : impl_->init_globals) {
        impl_->globals.push_back(g.init_val);
    }

    impl_->loaded = true;
    if (impl_->start_func >= 0) {
        // Run start function if present
        uint32_t sf = static_cast<uint32_t>(impl_->start_func);
        impl_->exported_funcs["__wasm_start_internal"] = sf;
        auto res = call_export("__wasm_start_internal", {});
        impl_->exported_funcs.erase("__wasm_start_internal");
        if (!res.ok) {
            if (err_out) *err_out = res.trap_reason;
            impl_->loaded = false;
            return false;
        }
    }
    return true;
}

WasmExecResult WasmSandbox::call_export(const std::string & export_name, const std::vector<WasmVal> & args) {
    WasmExecResult res;
    if (!impl_ || !impl_->loaded) {
        res.trapped = true;
        res.trap_reason = "module not loaded";
        return res;
    }
    auto eit = impl_->exported_funcs.find(export_name);
    if (eit == impl_->exported_funcs.end()) {
        res.trapped = true;
        res.trap_reason = "export not found: " + export_name;
        return res;
    }

    struct LabelFrame {
        uint8_t kind = 0;      // 0x02 block, 0x03 loop, 0x04 if
        size_t  start_pc = 0;  // body start (after blocktype) for loop
        size_t  end_pc = 0;
        size_t  stack_height = 0;
        size_t  arity = 0;
    };

    struct CallFrame {
        uint32_t func_idx = 0;
        size_t   pc = 0;
        size_t   stack_base = 0;
        size_t   result_arity = 0;
        std::vector<WasmVal> locals;
        std::vector<LabelFrame> labels;
    };

    std::vector<WasmVal> stack = args;
    std::vector<CallFrame> frames;

    auto push_call = [&](uint32_t fidx) -> bool {
        if (fidx < impl_->imported_funcs.size()) {
            const auto & imp = impl_->imported_funcs[fidx];
            if (imp.name == "fd_write") {
                if (stack.size() < 4) {
                    res.trapped = true;
                    res.trap_reason = "stack underflow in fd_write";
                    return false;
                }
                uint32_t nwritten_ptr = static_cast<uint32_t>(stack.back().v); stack.pop_back();
                uint32_t iovs_len     = static_cast<uint32_t>(stack.back().v); stack.pop_back();
                uint32_t iovs_ptr     = static_cast<uint32_t>(stack.back().v); stack.pop_back();
                int32_t  fd           = static_cast<int32_t>(stack.back().v);  stack.pop_back();

                if (fd != 1 && fd != 2) {
                    stack.push_back(WasmVal::i32(8)); // EBADF (zero host FS access!)
                    return true;
                }
                uint32_t total_written = 0;
                for (uint32_t i = 0; i < iovs_len; ++i) {
                    uint64_t entry_addr = static_cast<uint64_t>(iovs_ptr) + static_cast<uint64_t>(i) * 8ull;
                    if (entry_addr + 8ull > impl_->memory.size()) {
                        res.trapped = true;
                        res.trap_reason = "out of bounds memory access in fd_write iov";
                        return false;
                    }
                    uint32_t buf_ptr = 0, buf_len = 0;
                    std::memcpy(&buf_ptr, impl_->memory.data() + entry_addr, 4);
                    std::memcpy(&buf_len, impl_->memory.data() + entry_addr + 4, 4);
                    uint64_t buf_end = static_cast<uint64_t>(buf_ptr) + static_cast<uint64_t>(buf_len);
                    if (buf_end > impl_->memory.size()) {
                        res.trapped = true;
                        res.trap_reason = "out of bounds memory access in fd_write buffer";
                        return false;
                    }
                    std::string & dst = (fd == 1) ? res.stdout_text : res.stderr_text;
                    size_t avail = (dst.size() < limits_.max_stdout_bytes) ? (limits_.max_stdout_bytes - dst.size()) : 0;
                    size_t take = std::min<size_t>(buf_len, avail);
                    dst.append(reinterpret_cast<const char *>(impl_->memory.data() + buf_ptr), take);
                    total_written += buf_len;
                }
                if (static_cast<uint64_t>(nwritten_ptr) + 4ull > impl_->memory.size()) {
                    res.trapped = true;
                    res.trap_reason = "out of bounds memory access in fd_write nwritten";
                    return false;
                }
                std::memcpy(impl_->memory.data() + nwritten_ptr, &total_written, 4);
                stack.push_back(WasmVal::i32(0)); // ESUCCESS
                return true;
            }
            if (imp.name == "proc_exit") {
                if (!stack.empty()) {
                    res.exit_code = static_cast<int32_t>(stack.back().v);
                    stack.pop_back();
                }
                frames.clear();
                return true;
            }
            res.trapped = true;
            res.trap_reason = "unknown import";
            return false;
        }

        uint32_t local_idx = fidx - static_cast<uint32_t>(impl_->imported_funcs.size());
        if (local_idx >= impl_->local_funcs.size()) {
            res.trapped = true;
            res.trap_reason = "invalid function index";
            return false;
        }
        if (frames.size() >= limits_.max_call_depth) {
            res.trapped = true;
            res.trap_reason = "call stack exhausted";
            return false;
        }
        const auto & fb = impl_->local_funcs[local_idx];
        const auto & ft = impl_->types[fb.type_idx];
        if (stack.size() < ft.params.size()) {
            res.trapped = true;
            res.trap_reason = "argument stack underflow";
            return false;
        }

        CallFrame cf;
        cf.func_idx = fidx;
        cf.pc = 0;
        cf.stack_base = stack.size() - ft.params.size();
        cf.result_arity = ft.results.size();
        cf.locals.resize(ft.params.size() + fb.local_types.size(), WasmVal::i32(0));
        for (size_t i = 0; i < ft.params.size(); ++i) {
            cf.locals[i] = stack[cf.stack_base + i];
        }
        stack.resize(cf.stack_base);
        frames.push_back(std::move(cf));
        return true;
    };

    if (!push_call(eit->second)) {
        return res;
    }

    uint64_t fuel = limits_.fuel_limit;

    auto trap = [&](const std::string & msg) -> WasmExecResult {
        res.ok = false;
        res.trapped = true;
        res.trap_reason = msg;
        res.fuel_used = limits_.fuel_limit - fuel;
        return res;
    };

    auto pop_val = [&](WasmVal & out) -> bool {
        if (stack.empty()) return false;
        out = stack.back();
        stack.pop_back();
        return true;
    };

    auto mem_check = [&](uint32_t base, uint32_t offset, size_t width, uint64_t & eff_out) -> bool {
        eff_out = static_cast<uint64_t>(base) + static_cast<uint64_t>(offset);
        return eff_out + width <= impl_->memory.size();
    };

    auto do_branch = [&](CallFrame & cf, uint32_t depth, bool & fn_returned) -> bool {
        if (depth == cf.labels.size()) {
            // Return from function
            std::vector<WasmVal> rvals;
            if (stack.size() < cf.stack_base + cf.result_arity) return false;
            rvals.assign(stack.end() - static_cast<std::ptrdiff_t>(cf.result_arity), stack.end());
            stack.resize(cf.stack_base);
            for (auto & rv : rvals) stack.push_back(rv);
            frames.pop_back();
            fn_returned = true;
            return true;
        }
        if (depth > cf.labels.size()) return false;

        size_t target_idx = cf.labels.size() - 1 - depth;
        LabelFrame target = cf.labels[target_idx];
        if (target.kind == 0x03) {
            // loop: branch back to start_pc, retain target label
            cf.labels.resize(target_idx + 1);
            stack.resize(target.stack_height);
            cf.pc = target.start_pc;
        } else {
            // block / if: branch forward to end_pc + 1, pop target label, keep arity
            std::vector<WasmVal> keep;
            if (target.arity > 0) {
                if (stack.size() < target.stack_height + target.arity) return false;
                keep.assign(stack.end() - static_cast<std::ptrdiff_t>(target.arity), stack.end());
            }
            cf.labels.resize(target_idx);
            stack.resize(target.stack_height);
            for (auto & kv : keep) stack.push_back(kv);
            cf.pc = target.end_pc + 1;
        }
        fn_returned = false;
        return true;
    };

    while (!frames.empty()) {
        if (fuel == 0) {
            return trap("fuel exhausted");
        }
        --fuel;

        CallFrame & cf = frames.back();
        const auto & fb = impl_->local_funcs[cf.func_idx - static_cast<uint32_t>(impl_->imported_funcs.size())];
        if (cf.pc >= fb.code.size()) {
            return trap("unexpected end of function code");
        }

        size_t op_pc = cf.pc;
        uint8_t op = fb.code[cf.pc++];

        switch (op) {
            case 0x00: // unreachable
                return trap("unreachable executed");
            case 0x01: // nop
                break;
            case 0x02: // block
            case 0x03: // loop
            case 0x04: { // if
                if (cf.pc >= fb.code.size()) return trap("truncated blocktype");
                ++cf.pc;
                auto mit = fb.ctrl_map.find(op_pc);
                if (mit == fb.ctrl_map.end()) return trap("missing control metadata");
                const auto & meta = mit->second;
                if (op == 0x04) {
                    WasmVal cond{};
                    if (!pop_val(cond)) return trap("stack underflow on if");
                    if (cond.v == 0) {
                        if (meta.else_pc != 0) {
                            LabelFrame lf{op, cf.pc, meta.end_pc, stack.size(), meta.arity};
                            cf.labels.push_back(lf);
                            cf.pc = meta.else_pc + 1;
                        } else {
                            cf.pc = meta.end_pc + 1;
                        }
                        break;
                    }
                }
                LabelFrame lf{op, cf.pc, meta.end_pc, stack.size(), meta.arity};
                cf.labels.push_back(lf);
                break;
            }
            case 0x05: { // else (reached at end of then branch)
                if (cf.labels.empty()) return trap("unexpected else");
                auto lf = cf.labels.back();
                cf.labels.pop_back();
                cf.pc = lf.end_pc + 1;
                break;
            }
            case 0x0b: { // end
                if (!cf.labels.empty()) {
                    cf.labels.pop_back();
                } else {
                    std::vector<WasmVal> rvals;
                    if (stack.size() < cf.stack_base + cf.result_arity) return trap("missing return values");
                    rvals.assign(stack.end() - static_cast<std::ptrdiff_t>(cf.result_arity), stack.end());
                    stack.resize(cf.stack_base);
                    for (auto & rv : rvals) stack.push_back(rv);
                    frames.pop_back();
                }
                break;
            }
            case 0x0c: { // br
                uint32_t d = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, d)) return trap("bad br depth");
                bool ret = false;
                if (!do_branch(cf, d, ret)) return trap("invalid br");
                break;
            }
            case 0x0d: { // br_if
                uint32_t d = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, d)) return trap("bad br_if depth");
                WasmVal cond{};
                if (!pop_val(cond)) return trap("stack underflow");
                if (cond.v != 0) {
                    bool ret = false;
                    if (!do_branch(cf, d, ret)) return trap("invalid br_if");
                }
                break;
            }
            case 0x0e: { // br_table
                uint32_t cnt = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, cnt)) return trap("bad br_table");
                std::vector<uint32_t> targets(cnt + 1);
                for (uint32_t i = 0; i <= cnt; ++i) {
                    if (!read_u32_leb_at(fb.code, cf.pc, targets[i])) return trap("bad br_table target");
                }
                WasmVal idx{};
                if (!pop_val(idx)) return trap("stack underflow");
                uint32_t uidx = static_cast<uint32_t>(idx.v);
                uint32_t chosen = (uidx < cnt) ? targets[uidx] : targets[cnt];
                bool ret = false;
                if (!do_branch(cf, chosen, ret)) return trap("invalid br_table");
                break;
            }
            case 0x0f: { // return
                uint32_t d = static_cast<uint32_t>(cf.labels.size());
                bool ret = false;
                if (!do_branch(cf, d, ret)) return trap("invalid return");
                break;
            }
            case 0x10: { // call
                uint32_t target_fn = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, target_fn)) return trap("bad call idx");
                if (!push_call(target_fn)) return res;
                break;
            }
            case 0x1a: { // drop
                WasmVal tmp{};
                if (!pop_val(tmp)) return trap("stack underflow");
                break;
            }
            case 0x1b: { // select
                WasmVal c{}, v2{}, v1{};
                if (!pop_val(c) || !pop_val(v2) || !pop_val(v1)) return trap("stack underflow");
                stack.push_back(c.v != 0 ? v1 : v2);
                break;
            }
            case 0x20: { // local.get
                uint32_t idx = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, idx) || idx >= cf.locals.size()) return trap("bad local.get");
                stack.push_back(cf.locals[idx]);
                break;
            }
            case 0x21: { // local.set
                uint32_t idx = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, idx) || idx >= cf.locals.size()) return trap("bad local.set");
                if (!pop_val(cf.locals[idx])) return trap("stack underflow");
                break;
            }
            case 0x22: { // local.tee
                uint32_t idx = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, idx) || idx >= cf.locals.size()) return trap("bad local.tee");
                if (stack.empty()) return trap("stack underflow");
                cf.locals[idx] = stack.back();
                break;
            }
            case 0x23: { // global.get
                uint32_t idx = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, idx) || idx >= impl_->globals.size()) return trap("bad global.get");
                stack.push_back(impl_->globals[idx]);
                break;
            }
            case 0x24: { // global.set
                uint32_t idx = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, idx) || idx >= impl_->globals.size()) return trap("bad global.set");
                if (!pop_val(impl_->globals[idx])) return trap("stack underflow");
                break;
            }
            case 0x28: case 0x29: case 0x2c: case 0x2d: case 0x2e: case 0x2f: { // loads
                uint32_t align = 0, offset = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, align) || !read_u32_leb_at(fb.code, cf.pc, offset)) return trap("bad memarg");
                WasmVal base{};
                if (!pop_val(base)) return trap("stack underflow");
                uint64_t eff = 0;
                size_t width = (op == 0x29) ? 8 : (op == 0x28 ? 4 : ((op == 0x2e || op == 0x2f) ? 2 : 1));
                if (!mem_check(static_cast<uint32_t>(base.v), offset, width, eff)) {
                    return trap("out of bounds memory access");
                }
                if (op == 0x28) {
                    int32_t v = 0;
                    std::memcpy(&v, impl_->memory.data() + eff, 4);
                    stack.push_back(WasmVal::i32(v));
                } else if (op == 0x29) {
                    int64_t v = 0;
                    std::memcpy(&v, impl_->memory.data() + eff, 8);
                    stack.push_back(WasmVal::i64(v));
                } else if (op == 0x2c) {
                    int8_t v = static_cast<int8_t>(impl_->memory[eff]);
                    stack.push_back(WasmVal::i32(v));
                } else if (op == 0x2d) {
                    uint8_t v = impl_->memory[eff];
                    stack.push_back(WasmVal::i32(v));
                } else if (op == 0x2e) {
                    int16_t v = 0;
                    std::memcpy(&v, impl_->memory.data() + eff, 2);
                    stack.push_back(WasmVal::i32(v));
                } else {
                    uint16_t v = 0;
                    std::memcpy(&v, impl_->memory.data() + eff, 2);
                    stack.push_back(WasmVal::i32(v));
                }
                break;
            }
            case 0x36: case 0x37: case 0x3a: case 0x3b: { // stores
                uint32_t align = 0, offset = 0;
                if (!read_u32_leb_at(fb.code, cf.pc, align) || !read_u32_leb_at(fb.code, cf.pc, offset)) return trap("bad memarg");
                WasmVal val{}, base{};
                if (!pop_val(val) || !pop_val(base)) return trap("stack underflow");
                uint64_t eff = 0;
                size_t width = (op == 0x37) ? 8 : (op == 0x36 ? 4 : (op == 0x3b ? 2 : 1));
                if (!mem_check(static_cast<uint32_t>(base.v), offset, width, eff)) {
                    return trap("out of bounds memory access");
                }
                if (op == 0x36) {
                    int32_t v = static_cast<int32_t>(val.v);
                    std::memcpy(impl_->memory.data() + eff, &v, 4);
                } else if (op == 0x37) {
                    std::memcpy(impl_->memory.data() + eff, &val.v, 8);
                } else if (op == 0x3a) {
                    impl_->memory[eff] = static_cast<uint8_t>(val.v & 0xff);
                } else {
                    uint16_t v = static_cast<uint16_t>(val.v & 0xffff);
                    std::memcpy(impl_->memory.data() + eff, &v, 2);
                }
                break;
            }
            case 0x3f: { // memory.size
                if (cf.pc >= fb.code.size()) return trap("truncated memory.size");
                ++cf.pc;
                stack.push_back(WasmVal::i32(static_cast<int32_t>(impl_->memory.size() / 65536u)));
                break;
            }
            case 0x40: { // memory.grow
                if (cf.pc >= fb.code.size()) return trap("truncated memory.grow");
                ++cf.pc;
                WasmVal delta{};
                if (!pop_val(delta)) return trap("stack underflow");
                uint32_t old_pages = static_cast<uint32_t>(impl_->memory.size() / 65536u);
                uint32_t add = static_cast<uint32_t>(delta.v);
                if (add > impl_->max_mem_pages || old_pages + add > impl_->max_mem_pages) {
                    stack.push_back(WasmVal::i32(-1));
                } else {
                    impl_->memory.resize(static_cast<size_t>(old_pages + add) * 65536u, 0);
                    stack.push_back(WasmVal::i32(static_cast<int32_t>(old_pages)));
                }
                break;
            }
            case 0x41: { // i32.const
                int32_t v = 0;
                if (!read_i32_leb_at(fb.code, cf.pc, v)) return trap("bad i32.const");
                stack.push_back(WasmVal::i32(v));
                break;
            }
            case 0x42: { // i64.const
                int64_t v = 0;
                if (!read_i64_leb_at(fb.code, cf.pc, v)) return trap("bad i64.const");
                stack.push_back(WasmVal::i64(v));
                break;
            }
            case 0x45: { // i32.eqz
                WasmVal a{};
                if (!pop_val(a)) return trap("stack underflow");
                stack.push_back(WasmVal::i32(static_cast<int32_t>(a.v) == 0 ? 1 : 0));
                break;
            }
            case 0x46: case 0x47: case 0x48: case 0x49: case 0x4a:
            case 0x4b: case 0x4c: case 0x4d: case 0x4e: case 0x4f: { // i32 relops
                WasmVal b{}, a{};
                if (!pop_val(b) || !pop_val(a)) return trap("stack underflow");
                int32_t sa = static_cast<int32_t>(a.v), sb = static_cast<int32_t>(b.v);
                uint32_t ua = static_cast<uint32_t>(sa), ub = static_cast<uint32_t>(sb);
                bool r = false;
                if (op == 0x46) r = (sa == sb);
                else if (op == 0x47) r = (sa != sb);
                else if (op == 0x48) r = (sa < sb);
                else if (op == 0x49) r = (ua < ub);
                else if (op == 0x4a) r = (sa > sb);
                else if (op == 0x4b) r = (ua > ub);
                else if (op == 0x4c) r = (sa <= sb);
                else if (op == 0x4d) r = (ua <= ub);
                else if (op == 0x4e) r = (sa >= sb);
                else r = (ua >= ub);
                stack.push_back(WasmVal::i32(r ? 1 : 0));
                break;
            }
            case 0x50: { // i64.eqz
                WasmVal a{};
                if (!pop_val(a)) return trap("stack underflow");
                stack.push_back(WasmVal::i32(a.v == 0 ? 1 : 0));
                break;
            }
            case 0x51: case 0x52: case 0x53: case 0x54: case 0x55:
            case 0x56: case 0x57: case 0x58: case 0x59: case 0x5a: { // i64 relops
                WasmVal b{}, a{};
                if (!pop_val(b) || !pop_val(a)) return trap("stack underflow");
                int64_t sa = a.v, sb = b.v;
                uint64_t ua = static_cast<uint64_t>(sa), ub = static_cast<uint64_t>(sb);
                bool r = false;
                if (op == 0x51) r = (sa == sb);
                else if (op == 0x52) r = (sa != sb);
                else if (op == 0x53) r = (sa < sb);
                else if (op == 0x54) r = (ua < ub);
                else if (op == 0x55) r = (sa > sb);
                else if (op == 0x56) r = (ua > ub);
                else if (op == 0x57) r = (sa <= sb);
                else if (op == 0x58) r = (ua <= ub);
                else if (op == 0x59) r = (sa >= sb);
                else r = (ua >= ub);
                stack.push_back(WasmVal::i32(r ? 1 : 0));
                break;
            }
            case 0x6a: case 0x6b: case 0x6c: case 0x6d: case 0x6e:
            case 0x6f: case 0x70: case 0x71: case 0x72: case 0x73:
            case 0x74: case 0x75: case 0x76: { // i32 binops
                WasmVal b{}, a{};
                if (!pop_val(b) || !pop_val(a)) return trap("stack underflow");
                int32_t sa = static_cast<int32_t>(a.v), sb = static_cast<int32_t>(b.v);
                uint32_t ua = static_cast<uint32_t>(sa), ub = static_cast<uint32_t>(sb);
                int32_t out = 0;
                if (op == 0x6a) out = static_cast<int32_t>(ua + ub);
                else if (op == 0x6b) out = static_cast<int32_t>(ua - ub);
                else if (op == 0x6c) out = static_cast<int32_t>(ua * ub);
                else if (op == 0x6d) {
                    if (sb == 0) return trap("integer divide by zero");
                    if (sa == INT32_MIN && sb == -1) return trap("integer overflow");
                    out = sa / sb;
                } else if (op == 0x6e) {
                    if (ub == 0) return trap("integer divide by zero");
                    out = static_cast<int32_t>(ua / ub);
                } else if (op == 0x6f) {
                    if (sb == 0) return trap("integer divide by zero");
                    out = (sa == INT32_MIN && sb == -1) ? 0 : (sa % sb);
                } else if (op == 0x70) {
                    if (ub == 0) return trap("integer divide by zero");
                    out = static_cast<int32_t>(ua % ub);
                } else if (op == 0x71) out = static_cast<int32_t>(ua & ub);
                else if (op == 0x72) out = static_cast<int32_t>(ua | ub);
                else if (op == 0x73) out = static_cast<int32_t>(ua ^ ub);
                else if (op == 0x74) out = static_cast<int32_t>(ua << (ub & 31u));
                else if (op == 0x75) out = sa >> (ub & 31u);
                else out = static_cast<int32_t>(ua >> (ub & 31u));
                stack.push_back(WasmVal::i32(out));
                break;
            }
            case 0x7c: case 0x7d: case 0x7e: case 0x83: case 0x84: case 0x85:
            case 0x86: case 0x87: case 0x88: { // i64 binops
                WasmVal b{}, a{};
                if (!pop_val(b) || !pop_val(a)) return trap("stack underflow");
                uint64_t ua = static_cast<uint64_t>(a.v), ub = static_cast<uint64_t>(b.v);
                int64_t out = 0;
                if (op == 0x7c) out = static_cast<int64_t>(ua + ub);
                else if (op == 0x7d) out = static_cast<int64_t>(ua - ub);
                else if (op == 0x7e) out = static_cast<int64_t>(ua * ub);
                else if (op == 0x83) out = static_cast<int64_t>(ua & ub);
                else if (op == 0x84) out = static_cast<int64_t>(ua | ub);
                else if (op == 0x85) out = static_cast<int64_t>(ua ^ ub);
                else if (op == 0x86) out = static_cast<int64_t>(ua << (ub & 63u));
                else if (op == 0x87) out = a.v >> (ub & 63u);
                else out = static_cast<int64_t>(ua >> (ub & 63u));
                stack.push_back(WasmVal::i64(out));
                break;
            }
            case 0xa7: { // i32.wrap_i64
                WasmVal a{};
                if (!pop_val(a)) return trap("stack underflow");
                stack.push_back(WasmVal::i32(static_cast<int32_t>(a.v)));
                break;
            }
            case 0xac: { // i64.extend_i32_s
                WasmVal a{};
                if (!pop_val(a)) return trap("stack underflow");
                stack.push_back(WasmVal::i64(static_cast<int64_t>(static_cast<int32_t>(a.v))));
                break;
            }
            case 0xad: { // i64.extend_i32_u
                WasmVal a{};
                if (!pop_val(a)) return trap("stack underflow");
                stack.push_back(WasmVal::i64(static_cast<int64_t>(static_cast<uint32_t>(a.v))));
                break;
            }
            default:
                return trap("unsupported WASM opcode: " + std::to_string(op));
        }
    }

    res.ok = true;
    res.fuel_used = limits_.fuel_limit - fuel;
    res.results = std::move(stack);
    return res;
}

// -----------------------------------------------------------------------------
// MmapFilePager
// -----------------------------------------------------------------------------

MmapFilePager::~MmapFilePager() {
    close();
}

bool MmapFilePager::open(const std::string & path, std::string * err_out) {
    close();
#if !defined(_WIN32)
    (void) path;
    if (err_out) *err_out = "MmapFilePager Win32 APIs require Windows";
    return false;
#else
    SYSTEM_INFO sys{};
    GetSystemInfo(&sys);
    alloc_granularity_ = sys.dwAllocationGranularity ? sys.dwAllocationGranularity : 65536u;

    std::wstring wpath = utf8_to_wide(path);
    HANDLE hFile = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = "CreateFileW failed: " + std::to_string(GetLastError());
        return false;
    }

    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hFile, &sz)) {
        CloseHandle(hFile);
        if (err_out) *err_out = "GetFileSizeEx failed";
        return false;
    }
    file_size_ = static_cast<uint64_t>(sz.QuadPart);

    if (file_size_ == 0) {
        file_handle_ = hFile;
        return true;
    }

    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        if (err_out) *err_out = "CreateFileMappingW failed: " + std::to_string(GetLastError());
        return false;
    }

    file_handle_ = hFile;
    map_handle_  = hMap;
    return true;
#endif
}

void MmapFilePager::close() {
#if defined(_WIN32)
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#endif
    file_size_ = 0;
}

bool MmapFilePager::is_open() const {
#if defined(_WIN32)
    return file_handle_ != nullptr;
#else
    return false;
#endif
}

MmapSlice MmapFilePager::read_slice(uint64_t offset, size_t length) const {
    MmapSlice slice;
    slice.file_offset = offset;
    slice.file_size = file_size_;
#if !defined(_WIN32)
    (void) length;
    slice.error = "MmapFilePager requires Windows";
    return slice;
#else
    if (!file_handle_) {
        slice.error = "pager not open";
        return slice;
    }
    if (file_size_ == 0 || offset >= file_size_ || length == 0) {
        slice.ok = true;
        slice.sha256_hex = hash_sha256_hex("", 0);
        return slice;
    }

    size_t actual_len = static_cast<size_t>(std::min<uint64_t>(length, file_size_ - offset));
    uint64_t aligned_off = (offset / alloc_granularity_) * alloc_granularity_;
    size_t delta = static_cast<size_t>(offset - aligned_off);
    size_t map_bytes = delta + actual_len;

    DWORD off_hi = static_cast<DWORD>(aligned_off >> 32);
    DWORD off_lo = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
    const void * view = MapViewOfFile(static_cast<HANDLE>(map_handle_), FILE_MAP_READ, off_hi, off_lo, map_bytes);
    if (!view) {
        slice.error = "MapViewOfFile failed: " + std::to_string(GetLastError());
        return slice;
    }

    const uint8_t * ptr = reinterpret_cast<const uint8_t *>(view) + delta;
    slice.data.assign(ptr, ptr + actual_len);
    slice.sha256_hex = hash_sha256_hex(slice.data.data(), slice.data.size());
    UnmapViewOfFile(view);
    slice.ok = true;
    return slice;
#endif
}

// -----------------------------------------------------------------------------
// EdgeCdpClient & AudioCaptureProbe & PhysicalController
// -----------------------------------------------------------------------------

EdgeCdpClient::EdgeCdpClient(CapabilityBroker * broker)
    : broker_(broker) {}

nlohmann::json EdgeCdpClient::list_targets(uint16_t port, uint32_t timeout_ms, std::string * err_out) const {
    if (broker_) {
        auto dec = broker_->authorize(ActionClass::NetworkLocal, "http://127.0.0.1:" + std::to_string(port) + "/json");
        if (!dec.allowed) {
            if (err_out) *err_out = dec.reason;
            return nlohmann::json();
        }
    }
#if !defined(_WIN32)
    if (err_out) *err_out = "WinHTTP requires Windows";
    return nlohmann::json();
#else
    HINTERNET hSession = WinHttpOpen(L"RDNA2-EdgeCDP/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    if (!hSession) {
        if (err_out) *err_out = "WinHttpOpen failed";
        return nlohmann::json();
    }
    WinHttpSetTimeouts(hSession, timeout_ms, timeout_ms, timeout_ms, timeout_ms);

    HINTERNET hConnect = WinHttpConnect(hSession, L"127.0.0.1", port, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        if (err_out) *err_out = "WinHttpConnect failed";
        return nlohmann::json();
    }

    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"GET", L"/json", nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hReq) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        if (err_out) *err_out = "WinHttpOpenRequest failed";
        return nlohmann::json();
    }

    std::string body;
    bool ok = WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, nullptr, 0, 0, 0) &&
              WinHttpReceiveResponse(hReq, nullptr);
    if (ok) {
        DWORD avail = 0;
        while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
            std::string chunk(avail, '\0');
            DWORD read = 0;
            if (WinHttpReadData(hReq, &chunk[0], avail, &read)) {
                chunk.resize(read);
                body += chunk;
            }
        }
    } else if (err_out) {
        *err_out = "CDP endpoint unreachable on 127.0.0.1:" + std::to_string(port);
    }

    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);

    if (!ok || body.empty()) return nlohmann::json();
    try {
        return nlohmann::json::parse(body);
    } catch (const std::exception & e) {
        if (err_out) *err_out = e.what();
        return nlohmann::json();
    }
#endif
}

nlohmann::json EdgeCdpClient::send_cdp_command(
    const std::string & ws_path,
    const std::string & method,
    const nlohmann::json & params,
    uint16_t port,
    uint32_t timeout_ms,
    std::string * err_out) const {
    if (!ws_path.empty()) {
        if (ws_path.front() != '/' || ws_path.find("..") != std::string::npos ||
                ws_path.find('@') != std::string::npos || ws_path.find_first_of(" \t\r\n") != std::string::npos) {
            if (err_out) *err_out = "invalid CDP WebSocket path";
            return nlohmann::json();
        }
    }
    if (broker_) {
        auto dec = broker_->authorize(ActionClass::NetworkLocal, "ws://127.0.0.1:" + std::to_string(port) + ws_path);
        if (!dec.allowed) {
            if (err_out) *err_out = dec.reason;
            return nlohmann::json();
        }
    }
#if !defined(_WIN32)
    (void) ws_path;
    (void) method;
    (void) params;
    (void) port;
    (void) timeout_ms;
    if (err_out) *err_out = "WinHTTP requires Windows";
    return nlohmann::json();
#else
    HINTERNET hSession = WinHttpOpen(L"RDNA2-EdgeCDP/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    if (!hSession) {
        if (err_out) *err_out = "WinHttpOpen failed";
        return nlohmann::json();
    }
    WinHttpSetTimeouts(hSession, timeout_ms, timeout_ms, timeout_ms, timeout_ms);
    HINTERNET hConnect = WinHttpConnect(hSession, L"127.0.0.1", port, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        if (err_out) *err_out = "WinHttpConnect failed";
        return nlohmann::json();
    }

    std::wstring wpath = utf8_to_wide(ws_path.empty() ? "/devtools/browser" : ws_path);
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"GET", wpath.c_str(), nullptr, nullptr, nullptr, 0);
    if (!hReq) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        if (err_out) *err_out = "WinHttpOpenRequest failed";
        return nlohmann::json();
    }

    WinHttpSetOption(hReq, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, nullptr, 0);
    nlohmann::json out;
    if (WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, nullptr, 0, 0, 0) &&
        WinHttpReceiveResponse(hReq, nullptr)) {
        HINTERNET hWs = WinHttpWebSocketCompleteUpgrade(hReq, 0);
        WinHttpCloseHandle(hReq);
        hReq = nullptr;
        if (hWs) {
            nlohmann::json payload = {{"id", 1}, {"method", method}, {"params", params}};
            std::string msg = payload.dump();
            DWORD err = WinHttpWebSocketSend(hWs, WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE,
                                             const_cast<char *>(msg.data()), static_cast<DWORD>(msg.size()));
            if (err == NO_ERROR) {
                constexpr size_t kMaxCdpResponseBytes = 2u * 1024u * 1024u;
                std::string resp_buf;
                BYTE rbuf[8192];
                DWORD rlen = 0;
                WINHTTP_WEB_SOCKET_BUFFER_TYPE btype{};
                bool response_oversized = false;
                while (WinHttpWebSocketReceive(hWs, rbuf, sizeof(rbuf), &rlen, &btype) == NO_ERROR) {
                    if (resp_buf.size() + static_cast<size_t>(rlen) > kMaxCdpResponseBytes) {
                        response_oversized = true;
                        break;
                    }
                    resp_buf.append(reinterpret_cast<const char *>(rbuf), rlen);
                    if (btype == WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE ||
                        btype == WINHTTP_WEB_SOCKET_CLOSE_BUFFER_TYPE) {
                        break;
                    }
                }
                if (response_oversized) {
                    if (err_out) *err_out = "CDP WebSocket response exceeded 2 MiB safety limit";
                } else if (!resp_buf.empty()) {
                    try {
                        out = nlohmann::json::parse(resp_buf);
                    } catch (...) {}
                }
            } else if (err_out) {
                *err_out = "WinHttpWebSocketSend failed";
            }
            WinHttpWebSocketClose(hWs, WINHTTP_WEB_SOCKET_SUCCESS_CLOSE_STATUS, nullptr, 0);
            WinHttpCloseHandle(hWs);
        } else if (err_out) {
            *err_out = "WinHttpWebSocketCompleteUpgrade failed";
        }
    } else if (err_out) {
        *err_out = "CDP WebSocket handshake failed";
    }

    if (hReq) WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return out;
#endif
}

AudioCaptureProbe::AudioCaptureProbe(CapabilityBroker * broker)
    : broker_(broker) {}

std::vector<AudioDeviceInfo> AudioCaptureProbe::enumerate_capture_devices(std::string * err_out) const {
    std::vector<AudioDeviceInfo> out;
    if (broker_) {
        auto dec = broker_->authorize(ActionClass::AudioCapture);
        if (!dec.allowed) {
            if (err_out) *err_out = dec.reason;
            return out;
        }
    }

    ma_context ctx{};
    if (ma_context_init(nullptr, 0, nullptr, &ctx) != MA_SUCCESS) {
        if (err_out) *err_out = "ma_context_init failed";
        return out;
    }

    ma_device_info * pPlayback = nullptr;
    ma_uint32 playbackCount = 0;
    ma_device_info * pCapture = nullptr;
    ma_uint32 captureCount = 0;

    if (ma_context_get_devices(&ctx, &pPlayback, &playbackCount, &pCapture, &captureCount) == MA_SUCCESS) {
        for (ma_uint32 i = 0; i < captureCount; ++i) {
            AudioDeviceInfo info;
            info.index = i;
            info.name = pCapture[i].name;
            info.is_default = (pCapture[i].isDefault != MA_FALSE);
            out.push_back(std::move(info));
        }
    } else if (err_out) {
        *err_out = "ma_context_get_devices failed";
    }

    ma_context_uninit(&ctx);
    return out;
}

AudioCaptureResult AudioCaptureProbe::record_audio_ms(uint32_t duration_ms, uint32_t sample_rate, uint16_t channels) const {
    AudioCaptureResult res;
    res.sample_rate = sample_rate;
    res.channels = channels;
    if (broker_) {
        auto dec = broker_->authorize(ActionClass::AudioCapture);
        if (!dec.allowed) {
            res.error = dec.reason;
            return res;
        }
    }
    if (duration_ms == 0 || duration_ms > 30000) {
        res.error = "duration_ms must be in [1, 30000]";
        return res;
    }

    struct CaptureState {
        std::mutex mu;
        std::vector<int16_t> samples;
        size_t max_samples = 0;
    } state;
    state.max_samples = static_cast<size_t>((static_cast<uint64_t>(sample_rate) * channels * duration_ms) / 1000ull + sample_rate);

    auto data_cb = [](ma_device * pDevice, void * pOutput, const void * pInput, ma_uint32 frameCount) {
        (void) pOutput;
        if (!pInput || !pDevice || !pDevice->pUserData) return;
        auto * st = reinterpret_cast<CaptureState *>(pDevice->pUserData);
        const int16_t * pcm = reinterpret_cast<const int16_t *>(pInput);
        size_t count = static_cast<size_t>(frameCount) * pDevice->capture.channels;
        std::lock_guard<std::mutex> lk(st->mu);
        if (st->samples.size() < st->max_samples) {
            size_t take = std::min(count, st->max_samples - st->samples.size());
            st->samples.insert(st->samples.end(), pcm, pcm + take);
        }
    };

    ma_device_config cfg = ma_device_config_init(ma_device_type_capture);
    cfg.capture.format   = ma_format_s16;
    cfg.capture.channels = channels;
    cfg.sampleRate       = sample_rate;
    cfg.dataCallback     = data_cb;
    cfg.pUserData        = &state;

    ma_device dev{};
    if (ma_device_init(nullptr, &cfg, &dev) != MA_SUCCESS) {
        res.error = "no audio capture device available or ma_device_init failed";
        return res;
    }
    if (ma_device_start(&dev) != MA_SUCCESS) {
        ma_device_uninit(&dev);
        res.error = "ma_device_start failed";
        return res;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(duration_ms));
    ma_device_stop(&dev);
    ma_device_uninit(&dev);

    {
        std::lock_guard<std::mutex> lk(state.mu);
        res.pcm_s16 = std::move(state.samples);
    }
    res.ok = true;
    return res;
}

PhysicalController::PhysicalController(CapabilityBroker & broker)
    : broker_(broker), cdp_(&broker), audio_(&broker) {}

PhysicalController::~PhysicalController() {
#if defined(_WIN32)
    release_retained_capture();
#endif
}

#if defined(_WIN32)
void PhysicalController::release_retained_capture() {
    if (retained_duplication_) {
        static_cast<IDXGIOutputDuplication *>(retained_duplication_)->Release();
        retained_duplication_ = nullptr;
    }
    if (retained_context_) {
        static_cast<ID3D11DeviceContext *>(retained_context_)->Release();
        retained_context_ = nullptr;
    }
    if (retained_device_) {
        static_cast<ID3D11Device *>(retained_device_)->Release();
        retained_device_ = nullptr;
    }
}
#endif

// --- 9.2 ObservationService -------------------------------------------------

namespace {
int64_t observation_now_unix_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
std::string framed_visual_hash(const ScreenFrame & frame) {
    const std::string header = std::to_string(frame.width) + "x" + std::to_string(frame.height) +
            ":" + frame.pixel_format + ":";
    const std::string pixels = hash_sha256_hex(frame.rgb.data(), frame.rgb.size());
    return hash_sha256_hex((header + pixels).data(), header.size() + pixels.size());
}
} // namespace

std::string ObservationSnapshot::observation_id() const {
    return source_id + ":" + std::to_string(source_epoch) + ":v" + std::to_string(visual_version);
}

nlohmann::json ObservationSnapshot::to_json() const {
    return {
        {"source_id", source_id},
        {"source_epoch", source_epoch},
        {"observation_id", observation_id()},
        {"visual_version", visual_version},
        {"uia_version", uia_version},
        {"action_state_version", action_state_version},
        {"observation_seq", observation_seq},
        {"visual_sha256", visual_hash},
        {"uia_sha256", uia_hash},
        {"width", width},
        {"height", height},
        {"pixel_format", pixel_format},
        {"backend", backend},
        {"healthy", healthy},
        {"available", available},
        {"unchanged", unchanged},
        {"error", error},
        {"observed_unix_ms", observed_unix_ms},
    };
}

ObservationSnapshot ObservationService::update_visual(const ScreenFrame & frame) {
    if (!frame.ok) return mark_unavailable(frame.source_id, frame.error);
    std::lock_guard<std::mutex> lock(mu_);
    auto & state = sources_[frame.source_id];
    auto & snap = state.snapshot;
    const std::string hash = framed_visual_hash(frame);
    const bool changed = !state.have_frame || snap.visual_hash != hash ||
            snap.width != frame.width || snap.height != frame.height ||
            snap.pixel_format != frame.pixel_format || snap.source_epoch != frame.source_epoch;
    snap.source_id = frame.source_id;
    snap.source_epoch = frame.source_epoch != 0 ? frame.source_epoch : snap.source_epoch;
    if (changed) {
        ++snap.visual_version;
        ++snap.action_state_version;
    }
    snap.visual_hash = hash;
    snap.width = frame.width;
    snap.height = frame.height;
    snap.pixel_format = frame.pixel_format;
    snap.backend = frame.backend;
    snap.healthy = true;
    snap.available = true;
    snap.unchanged = !changed;
    snap.error.clear();
    snap.observation_seq = frame.observation_seq;
    snap.observed_unix_ms = frame.captured_unix_ms != 0 ? frame.captured_unix_ms : observation_now_unix_ms();
    state.frame = frame;
    state.have_frame = true;
    const ObservationSnapshot out = snap;
    cv_.notify_all();
    return out;
}

ObservationSnapshot ObservationService::update_uia(const std::string & source_id, const std::string & uia_hash,
                                                   bool ok, const std::string & error) {
    std::lock_guard<std::mutex> lock(mu_);
    auto & state = sources_[source_id];
    auto & snap = state.snapshot;
    snap.source_id = source_id;
    if (!ok) {
        // A failed probe is unavailability, never "unchanged".
        snap.healthy = false;
        snap.error = error;
        snap.unchanged = false;
        const ObservationSnapshot out = snap;
        cv_.notify_all();
        return out;
    }
    if (snap.uia_hash != uia_hash) {
        snap.uia_hash = uia_hash;
        ++snap.uia_version;
        ++snap.action_state_version;
        snap.unchanged = false;
    }
    snap.healthy = true;
    snap.error.clear();
    snap.observed_unix_ms = observation_now_unix_ms();
    const ObservationSnapshot out = snap;
    cv_.notify_all();
    return out;
}

ObservationSnapshot ObservationService::mark_unavailable(const std::string & source_id, const std::string & error) {
    std::lock_guard<std::mutex> lock(mu_);
    auto & state = sources_[source_id];
    auto & snap = state.snapshot;
    snap.source_id = source_id;
    ++snap.source_epoch;
    snap.healthy = false;
    snap.available = false;
    snap.unchanged = false;
    snap.error = error;
    snap.observed_unix_ms = observation_now_unix_ms();
    const ObservationSnapshot out = snap;
    cv_.notify_all();
    return out;
}

bool ObservationService::latest(const std::string & source_id, ObservationSnapshot & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = sources_.find(source_id);
    if (it == sources_.end()) return false;
    out = it->second.snapshot;
    return true;
}

bool ObservationService::retained_frame(const std::string & source_id, ScreenFrame & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = sources_.find(source_id);
    if (it == sources_.end() || !it->second.have_frame) return false;
    out = it->second.frame;
    return true;
}

bool ObservationService::wait_for_change(const std::string & source_id, uint64_t after_visual_version,
                                         uint64_t after_uia_version, int64_t timeout_ms,
                                         ObservationSnapshot & out) {
    std::unique_lock<std::mutex> lock(mu_);
    const auto changed = [&]() {
        const auto it = sources_.find(source_id);
        if (it == sources_.end()) return false;
        const auto & snap = it->second.snapshot;
        return snap.visual_version > after_visual_version ||
               snap.uia_version > after_uia_version || !snap.healthy;
    };
    if (timeout_ms > 0) cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), changed);
    else cv_.wait(lock, changed);
    const auto it = sources_.find(source_id);
    if (it == sources_.end()) return false;
    out = it->second.snapshot;
    return changed();
}

void ObservationService::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    sources_.clear();
    cv_.notify_all();
}

ScreenFrame PhysicalController::capture_screen_rgb() {
    ScreenFrame frame;
    auto dec = broker_.authorize(ActionClass::ScreenCapture);
    if (!dec.allowed) {
        frame.error = dec.reason;
        return frame;
    }

#if !defined(_WIN32)
    frame.error = "DXGI/D3D11 screen capture requires Windows";
    return frame;
#else
    auto t0 = std::chrono::steady_clock::now();

    // 9.2 - retained DXGI capture: the D3D11 device/context and the desktop
    // duplication are created ONCE and reused across captures (previously a
    // fresh device + duplication per request). Resources are recreated only
    // on loss (access lost / device removed / session change), which bumps
    // the source epoch and is reported through the observation service -
    // never as a healthy "unchanged". A 100 ms acquire timeout on a
    // known-healthy source re-reports the retained frame as unchanged.
    std::lock_guard<std::recursive_mutex> io_lock(io_mu_);
    bool try_gdi_fallback = false;
    auto now_unix_ms_now = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    auto ensure_retained = [&]() -> bool {
        if (retained_device_ && retained_context_ && retained_duplication_) return true;
        release_retained_capture();
        ID3D11Device * dev = nullptr;
        ID3D11DeviceContext * ctx = nullptr;
        D3D_FEATURE_LEVEL fl{};
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
                                       nullptr, 0, D3D11_SDK_VERSION, &dev, &fl, &ctx);
        if (FAILED(hr) || !dev || !ctx) {
            if (ctx) ctx->Release();
            if (dev) dev->Release();
            return false;
        }
        IDXGIDevice * dxgi_dev = nullptr;
        IDXGIAdapter * adapter = nullptr;
        IDXGIOutput * output = nullptr;
        IDXGIOutput1 * output1 = nullptr;
        IDXGIOutputDuplication * dup = nullptr;
        const bool chained =
            SUCCEEDED(dev->QueryInterface(__uuidof(IDXGIDevice), reinterpret_cast<void **>(&dxgi_dev))) &&
            dxgi_dev && SUCCEEDED(dxgi_dev->GetAdapter(&adapter)) && adapter &&
            SUCCEEDED(adapter->EnumOutputs(0, &output)) && output &&
            SUCCEEDED(output->QueryInterface(__uuidof(IDXGIOutput1), reinterpret_cast<void **>(&output1))) && output1 &&
            SUCCEEDED(output1->DuplicateOutput(dev, &dup)) && dup;
        if (output1) output1->Release();
        if (output) output->Release();
        if (adapter) adapter->Release();
        if (dxgi_dev) dxgi_dev->Release();
        if (!chained) {
            if (dup) dup->Release();
            ctx->Release();
            dev->Release();
            return false;
        }
        retained_device_ = dev;
        retained_context_ = ctx;
        retained_duplication_ = dup;
        return true;
    };
    auto acquire_into_frame = [&]() -> HRESULT {
        auto * dev = static_cast<ID3D11Device *>(retained_device_);
        auto * ctx = static_cast<ID3D11DeviceContext *>(retained_context_);
        auto * dup = static_cast<IDXGIOutputDuplication *>(retained_duplication_);
        DXGI_OUTDUPL_FRAME_INFO finfo{};
        IDXGIResource * desktop_res = nullptr;
        HRESULT hr = dup->AcquireNextFrame(100, &finfo, &desktop_res);
        if (SUCCEEDED(hr) && desktop_res) {
            ID3D11Texture2D * tex = nullptr;
            if (SUCCEEDED(desktop_res->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void **>(&tex))) && tex) {
                D3D11_TEXTURE2D_DESC desc{};
                tex->GetDesc(&desc);
                desc.Usage = D3D11_USAGE_STAGING;
                desc.BindFlags = 0;
                desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                desc.MiscFlags = 0;
                ID3D11Texture2D * staging = nullptr;
                if (SUCCEEDED(dev->CreateTexture2D(&desc, nullptr, &staging)) && staging) {
                    ctx->CopyResource(staging, tex);
                    D3D11_MAPPED_SUBRESOURCE mapped{};
                    if (SUCCEEDED(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &mapped))) {
                        const bool valid_dims = desc.Width > 0 && desc.Height > 0 &&
                                desc.Width <= 16384u && desc.Height <= 16384u &&
                                mapped.RowPitch >= desc.Width * 4u;
                        if (valid_dims && mapped.pData) {
                            frame.width  = desc.Width;
                            frame.height = desc.Height;
                            frame.rgb.resize(static_cast<size_t>(frame.width) * frame.height * 3u);
                            for (uint32_t y = 0; y < frame.height; ++y) {
                                const uint8_t * src = reinterpret_cast<const uint8_t *>(mapped.pData) + size_t(y) * mapped.RowPitch;
                                uint8_t * dst = frame.rgb.data() + static_cast<size_t>(y) * frame.width * 3u;
                                for (uint32_t x = 0; x < frame.width; ++x) {
                                    dst[x * 3 + 0] = src[x * 4 + 2]; // R
                                    dst[x * 3 + 1] = src[x * 4 + 1]; // G
                                    dst[x * 3 + 2] = src[x * 4 + 0]; // B
                                }
                            }
                            frame.ok = true;
                            frame.backend = "dxgi_desktop_duplication_retained";
                        }
                        ctx->Unmap(staging, 0);
                    }
                    staging->Release();
                }
                tex->Release();
            }
            desktop_res->Release();
            dup->ReleaseFrame();
        }
        return hr;
    };
    ScreenFrame retained_before;
    const bool have_retained_before = observations_.retained_frame(frame.source_id, retained_before);
    ObservationSnapshot before_snap;
    const bool have_before_snap = observations_.latest(frame.source_id, before_snap);
    if (ensure_retained()) {
        const HRESULT hr = acquire_into_frame();
        if (!frame.ok && hr == WAIT_TIMEOUT && have_retained_before && have_before_snap && before_snap.healthy) {
            // Timeout = "no new frame" ONLY while the source is known healthy.
            frame = retained_before;
            frame.unchanged = true;
        } else if (!frame.ok && (hr == DXGI_ERROR_ACCESS_LOST || hr == DXGI_ERROR_DEVICE_REMOVED ||
                                 hr == DXGI_ERROR_DEVICE_RESET || hr == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE)) {
            release_retained_capture();
            ++capture_epoch_;
            observations_.mark_unavailable(frame.source_id,
                    "DXGI desktop duplication lost (display/session/device change); recreating capture resources");
            if (ensure_retained()) {
                acquire_into_frame();
            }
            if (!frame.ok) try_gdi_fallback = true;
        } else if (!frame.ok) {
            try_gdi_fallback = true;
        }
    } else {
        try_gdi_fallback = true;
    }
    if (frame.ok) {
        if (frame.source_epoch == 0) frame.source_epoch = capture_epoch_;
        if (frame.captured_unix_ms == 0) frame.captured_unix_ms = now_unix_ms_now();
        frame.observation_seq = ++capture_seq_;
    }

    // 2. Graceful GDI BitBlt fallback ONLY if DXGI Desktop Duplication failed/unsupported
    if (!frame.ok && try_gdi_fallback) {
        int w = GetSystemMetrics(SM_CXSCREEN);
        int h = GetSystemMetrics(SM_CYSCREEN);
        if (w > 0 && h > 0) {
            HDC hdc_scr = GetDC(nullptr);
            HDC hdc_mem = hdc_scr ? CreateCompatibleDC(hdc_scr) : nullptr;
            HBITMAP hbmp = (hdc_scr && hdc_mem) ? CreateCompatibleBitmap(hdc_scr, w, h) : nullptr;
            if (hdc_scr && hdc_mem && hbmp) {
                HGDIOBJ old = SelectObject(hdc_mem, hbmp);
                if (BitBlt(hdc_mem, 0, 0, w, h, hdc_scr, 0, 0, SRCCOPY)) {
                    BITMAPINFO bmi{};
                    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                    bmi.bmiHeader.biWidth = w;
                    bmi.bmiHeader.biHeight = -h; // top-down
                    bmi.bmiHeader.biPlanes = 1;
                    bmi.bmiHeader.biBitCount = 32;
                    bmi.bmiHeader.biCompression = BI_RGB;
                    std::vector<uint8_t> bgra(static_cast<size_t>(w) * h * 4u);
                    if (GetDIBits(hdc_mem, hbmp, 0, static_cast<UINT>(h), bgra.data(), &bmi, DIB_RGB_COLORS)) {
                        frame.width  = static_cast<uint32_t>(w);
                        frame.height = static_cast<uint32_t>(h);
                        frame.rgb.resize(static_cast<size_t>(w) * h * 3u);
                        for (size_t i = 0, p = 0; i < static_cast<size_t>(w) * h; ++i, p += 4) {
                            frame.rgb[i * 3 + 0] = bgra[p + 2];
                            frame.rgb[i * 3 + 1] = bgra[p + 1];
                            frame.rgb[i * 3 + 2] = bgra[p + 0];
                        }
                        frame.ok = true;
                        frame.used_gdi_fallback = true;
                        frame.backend = "gdi_bitblt_fallback";
                    }
                }
                SelectObject(hdc_mem, old);
            }
            if (hbmp) DeleteObject(hbmp);
            if (hdc_mem) DeleteDC(hdc_mem);
            if (hdc_scr) ReleaseDC(nullptr, hdc_scr);
        }
    }

    if (!frame.ok && frame.error.empty()) {
        frame.error = "screen capture unavailable (headless or locked session)";
    }
    if (frame.ok) {
        if (frame.source_epoch == 0) frame.source_epoch = capture_epoch_;
        if (frame.captured_unix_ms == 0) {
            frame.captured_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        }
        if (frame.observation_seq == 0) frame.observation_seq = ++capture_seq_;
        observations_.update_visual(frame);
    } else {
        observations_.mark_unavailable(frame.source_id, frame.error);
    }

    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (frame.ok) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.frames_captured;
        stats_.last_capture_us = us;
        total_capture_us_ += us;
        stats_.avg_fps = (total_capture_us_ > 0.0) ? (stats_.frames_captured * 1e6 / total_capture_us_) : 0.0;
        frame.captures_total = stats_.frames_captured;
    }
    return frame;
#endif
}

ScreenFrame PhysicalController::capture_window_rgb(const WindowSelector & selector) {
    ScreenFrame frame;
    auto dec = broker_.authorize(ActionClass::ScreenCapture);
    if (!dec.allowed) {
        frame.error = dec.reason;
        return frame;
    }
#if !defined(_WIN32)
    (void) selector;
    frame.error = "window capture requires Windows";
    return frame;
#else
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::recursive_mutex> io_lock(io_mu_);

    // Resolve the target HWND: explicit handle first, else the first visible
    // top-level window matching the selector (pid/title via the pure matcher).
    HWND hwnd = nullptr;
    if (!selector.hwnd.empty()) {
        try {
            const long long parsed = std::stoll(selector.hwnd);
            HWND candidate = reinterpret_cast<HWND>(static_cast<intptr_t>(parsed));
            if (candidate && IsWindow(candidate)) hwnd = candidate;
        } catch (...) {
            hwnd = nullptr;
        }
    }
    if (!hwnd) {
        struct EnumCtx {
            const WindowSelector * selector;
            HWND found = nullptr;
        } ctx{&selector, nullptr};
        const BOOL enumerated = EnumWindows(
            [](HWND wnd, LPARAM lp) -> BOOL {
                auto * ctx = reinterpret_cast<EnumCtx *>(lp);
                if (!IsWindowVisible(wnd)) return TRUE;
                const int len = GetWindowTextLengthW(wnd);
                if (len <= 0) return TRUE;
                std::wstring title(static_cast<size_t>(len) + 1, L'\0');
                GetWindowTextW(wnd, title.data(), len + 1);
                title.resize(static_cast<size_t>(len));
                DWORD pid = 0;
                GetWindowThreadProcessId(wnd, &pid);
                const std::string hwnd_str =
                    std::to_string(static_cast<long long>(reinterpret_cast<intptr_t>(wnd)));
                if (uia_window_selector_matches(*ctx->selector, wide_to_utf8(title),
                                                static_cast<int>(pid), hwnd_str)) {
                    ctx->found = wnd;
                    return FALSE;
                }
                return TRUE;
            },
            reinterpret_cast<LPARAM>(&ctx));
        (void) enumerated;
        hwnd = ctx.found;
    }
    if (!hwnd) {
        frame.error = "window_target_not_found: " + window_selector_describe(selector);
        return frame;
    }
    if (IsIconic(hwnd)) {
        frame.error = "window is minimized: " + window_selector_describe(selector);
        return frame;
    }
    RECT rect{};
    if (!GetWindowRect(hwnd, &rect)) {
        frame.error = "GetWindowRect failed for target window";
        return frame;
    }
    const int w = rect.right - rect.left;
    const int h = rect.bottom - rect.top;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) {
        frame.error = "target window has invalid geometry";
        return frame;
    }
    const std::string hwnd_str =
        std::to_string(static_cast<long long>(reinterpret_cast<intptr_t>(hwnd)));
    {
        std::wstring title(static_cast<size_t>(GetWindowTextLengthW(hwnd)) + 1, L'\0');
        const int len = GetWindowTextW(hwnd, title.data(), static_cast<int>(title.size()));
        if (len > 0) title.resize(static_cast<size_t>(len));
        frame.window_title = wide_to_utf8(title);
    }
    {
        DWORD pid = 0;
        GetWindowThreadProcessId(hwnd, &pid);
        frame.window_pid = static_cast<int>(pid);
    }
    frame.window_hwnd = hwnd_str;
    frame.source_id = "window:" + hwnd_str;

    HDC screen_dc = GetDC(nullptr);
    HDC mem_dc = screen_dc ? CreateCompatibleDC(screen_dc) : nullptr;
    HBITMAP bitmap = (screen_dc && mem_dc) ? CreateCompatibleBitmap(screen_dc, w, h) : nullptr;
    bool painted = false;
    const char * backend_name = "printwindow_window_capture";
    if (screen_dc && mem_dc && bitmap) {
        HGDIOBJ old = SelectObject(mem_dc, bitmap);
        // PW_RENDERFULLCONTENT (0x00000002): ask the window to paint its
        // full client content (works for layered/DirectComposition windows
        // such as modern Notepad where a plain BitBlt sees only the frame).
        painted = PrintWindow(hwnd, mem_dc, 0x00000002) != FALSE;
        if (!painted) {
            painted = BitBlt(mem_dc, 0, 0, w, h, screen_dc, rect.left, rect.top, SRCCOPY) != FALSE;
            backend_name = "bitblt_window_capture";
        }
        if (painted) {
            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = w;
            bmi.bmiHeader.biHeight = -h; // top-down
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            std::vector<uint8_t> bgra(static_cast<size_t>(w) * h * 4u);
            if (GetDIBits(mem_dc, bitmap, 0, static_cast<UINT>(h), bgra.data(), &bmi, DIB_RGB_COLORS)) {
                frame.width = static_cast<uint32_t>(w);
                frame.height = static_cast<uint32_t>(h);
                frame.rgb.resize(static_cast<size_t>(w) * h * 3u);
                for (size_t i = 0, p = 0; i < static_cast<size_t>(w) * h; ++i, p += 4) {
                    frame.rgb[i * 3 + 0] = bgra[p + 2];
                    frame.rgb[i * 3 + 1] = bgra[p + 1];
                    frame.rgb[i * 3 + 2] = bgra[p + 0];
                }
                frame.ok = true;
                frame.backend = backend_name;
            }
        }
        SelectObject(mem_dc, old);
    }
    if (bitmap) DeleteObject(bitmap);
    if (mem_dc) DeleteDC(mem_dc);
    if (screen_dc) ReleaseDC(nullptr, screen_dc);

    if (!frame.ok) {
        if (frame.error.empty()) frame.error = "window capture failed (PrintWindow/BitBlt unavailable)";
        observations_.mark_unavailable(frame.source_id, frame.error);
        return frame;
    }
    frame.source_epoch = capture_epoch_;
    frame.captured_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    frame.observation_seq = ++capture_seq_;
    observations_.update_visual(frame);

    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ++stats_.frames_captured;
        stats_.last_capture_us = us;
        total_capture_us_ += us;
        stats_.avg_fps = (total_capture_us_ > 0.0) ? (stats_.frames_captured * 1e6 / total_capture_us_) : 0.0;
        frame.captures_total = stats_.frames_captured;
    }
    return frame;
#endif
}

CaptureStats PhysicalController::capture_stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

bool PhysicalController::encode_rgb_to_png(
    uint32_t width,
    uint32_t height,
    const uint8_t * rgb,
    std::vector<uint8_t> & png_out,
    std::string * err_out) {
    if (!rgb || width == 0 || height == 0) {
        if (err_out) *err_out = "invalid image dimensions or null RGB buffer";
        return false;
    }

    // Build unfiltered scanlines: [filter=0, R, G, B, ...] per row
    const size_t stride = static_cast<size_t>(width) * 3u;
    std::vector<uint8_t> raw((stride + 1u) * height);
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t * row = raw.data() + static_cast<size_t>(y) * (stride + 1u);
        row[0] = 0; // filter None
        std::memcpy(row + 1, rgb + static_cast<size_t>(y) * stride, stride);
    }

    mz_ulong comp_cap = mz_compressBound(static_cast<mz_ulong>(raw.size()));
    std::vector<uint8_t> comp(comp_cap);
    mz_ulong comp_len = comp_cap;
    if (mz_compress(comp.data(), &comp_len, raw.data(), static_cast<mz_ulong>(raw.size())) != MZ_OK) {
        if (err_out) *err_out = "miniz mz_compress failed";
        return false;
    }
    comp.resize(comp_len);

    auto append_u32_be = [&](uint32_t v) {
        png_out.push_back(static_cast<uint8_t>((v >> 24) & 0xff));
        png_out.push_back(static_cast<uint8_t>((v >> 16) & 0xff));
        png_out.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
        png_out.push_back(static_cast<uint8_t>(v & 0xff));
    };

    auto append_chunk = [&](const char tag[4], const uint8_t * data, uint32_t len) {
        append_u32_be(len);
        size_t type_pos = png_out.size();
        png_out.insert(png_out.end(), tag, tag + 4);
        if (len > 0 && data) {
            png_out.insert(png_out.end(), data, data + len);
        }
        mz_ulong crc = mz_crc32(MZ_CRC32_INIT, png_out.data() + type_pos, 4u + len);
        append_u32_be(static_cast<uint32_t>(crc));
    };

    png_out.clear();
    static const uint8_t kPngSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    png_out.insert(png_out.end(), kPngSig, kPngSig + 8);

    uint8_t ihdr[13]{};
    ihdr[0] = static_cast<uint8_t>((width >> 24) & 0xff);
    ihdr[1] = static_cast<uint8_t>((width >> 16) & 0xff);
    ihdr[2] = static_cast<uint8_t>((width >> 8) & 0xff);
    ihdr[3] = static_cast<uint8_t>(width & 0xff);
    ihdr[4] = static_cast<uint8_t>((height >> 24) & 0xff);
    ihdr[5] = static_cast<uint8_t>((height >> 16) & 0xff);
    ihdr[6] = static_cast<uint8_t>((height >> 8) & 0xff);
    ihdr[7] = static_cast<uint8_t>(height & 0xff);
    ihdr[8]  = 8; // bit depth
    ihdr[9]  = 2; // color type RGB
    ihdr[10] = 0; // compression deflate
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    append_chunk("IHDR", ihdr, 13);
    append_chunk("IDAT", comp.data(), static_cast<uint32_t>(comp.size()));
    append_chunk("IEND", nullptr, 0);
    return true;
}

#if defined(_WIN32)
namespace {
// Moves the real pointer to a virtual-screen coordinate. Callers save and
// restore the human cursor around it: the agent's own position is shown by the
// computer-use overlay, never by leaving the human pointer hijacked.
bool send_absolute_move(int32_t x, int32_t y) {
    const int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    const int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    const int vw = std::max(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    const int vh = std::max(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));
    if (x < vx || y < vy || x >= vx + vw || y >= vy + vh) return false;
    INPUT in{};
    in.type = INPUT_MOUSE;
    in.mi.dx = static_cast<LONG>(((x - vx) * 65535LL) / std::max(1, vw - 1));
    in.mi.dy = static_cast<LONG>(((y - vy) * 65535LL) / std::max(1, vh - 1));
    in.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
    return SendInput(1, &in, sizeof(INPUT)) == 1;
}
} // namespace
#endif

HidActionResult PhysicalController::inject_mouse_move(int32_t x, int32_t y, bool dry_run) {
    HidActionResult res;
    res.dry_run = dry_run;
    auto dec = broker_.authorize(ActionClass::HidInput);
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) x;
    (void) y;
    res.error = "SendInput requires Windows";
    return res;
#else
    int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    int vw = std::max(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    int vh = std::max(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));
    if (x < vx || y < vy || x >= vx + vw || y >= vy + vh) {
        res.error = "coordinates outside virtual screen bounds";
        return res;
    }
    res.events_planned_or_sent = 1;
    if (dry_run) {
        res.ok = true;
        return res;
    }
    POINT human{};
    const bool have_human = GetCursorPos(&human) != 0;
    const bool sent = send_absolute_move(x, y);
    if (have_human) SetCursorPos(human.x, human.y);
    res.ok = sent;
    res.events_planned_or_sent = sent ? 1 : 0;
    if (!res.ok) res.error = "SendInput failed";
    return res;
#endif
}

HidActionResult PhysicalController::inject_mouse_click(int32_t x, int32_t y, MouseButton button, bool dry_run) {
    auto dec = broker_.authorize(ActionClass::HidInput);
    if (!dec.allowed) {
        return {false, dry_run, 0, dec.reason};
    }
#if !defined(_WIN32)
    (void) x;
    (void) y;
    (void) button;
    return {false, dry_run, 0, "SendInput requires Windows"};
#else
    const int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    const int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    const int vw = std::max(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    const int vh = std::max(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));
    if (x < vx || y < vy || x >= vx + vw || y >= vy + vh) {
        return {false, dry_run, 0, "coordinates outside virtual screen bounds"};
    }
    if (dry_run) {
        return {true, true, 3, ""};
    }
    // The pointer has to be at the target for the down/up events to land there,
    // so the human cursor is saved before and restored after the whole click.
    POINT human{};
    const bool have_human = GetCursorPos(&human) != 0;
    if (!send_absolute_move(x, y)) {
        if (have_human) SetCursorPos(human.x, human.y);
        return {false, false, 0, "SendInput failed"};
    }
    DWORD down_f = MOUSEEVENTF_LEFTDOWN, up_f = MOUSEEVENTF_LEFTUP;
    if (button == MouseButton::Right) {
        down_f = MOUSEEVENTF_RIGHTDOWN;
        up_f   = MOUSEEVENTF_RIGHTUP;
    } else if (button == MouseButton::Middle) {
        down_f = MOUSEEVENTF_MIDDLEDOWN;
        up_f   = MOUSEEVENTF_MIDDLEUP;
    }
    INPUT ins[2]{};
    ins[0].type = INPUT_MOUSE;
    ins[0].mi.dwFlags = down_f;
    ins[1].type = INPUT_MOUSE;
    ins[1].mi.dwFlags = up_f;
    UINT sent = SendInput(2, ins, sizeof(INPUT));
    if (have_human) SetCursorPos(human.x, human.y);
    return {sent == 2, false, 1 + sent, sent == 2 ? "" : "SendInput click failed"};
#endif
}

HidActionResult PhysicalController::inject_key_text(const std::string & utf8_text, bool dry_run) {
    HidActionResult res;
    res.dry_run = dry_run;
    auto dec = broker_.authorize(ActionClass::HidInput);
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) utf8_text;
    res.error = "SendInput requires Windows";
    return res;
#else
    std::wstring w = utf8_to_wide(utf8_text);
    std::vector<INPUT> inputs;
    inputs.reserve(w.size() * 2);
    for (wchar_t ch : w) {
        INPUT dn{};
        dn.type = INPUT_KEYBOARD;
        dn.ki.wScan = static_cast<WORD>(ch);
        dn.ki.dwFlags = KEYEVENTF_UNICODE;
        INPUT up = dn;
        up.ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
        inputs.push_back(dn);
        inputs.push_back(up);
    }
    res.events_planned_or_sent = static_cast<uint32_t>(inputs.size());
    if (dry_run || inputs.empty()) {
        res.ok = true;
        return res;
    }
    UINT sent = SendInput(static_cast<UINT>(inputs.size()), inputs.data(), sizeof(INPUT));
    res.ok = (sent == inputs.size());
    res.events_planned_or_sent = sent;
    if (!res.ok) res.error = "SendInput key_text failed";
    return res;
#endif
}

#if defined(_WIN32)
namespace {
// Lane D - paged bounded recursive control-view walk shared by the UIA
// observations. Nodes are indexed in DFS pre-order; only indices in
// [offset, offset+page_size) are materialized into JSON, but the walk
// continues (to hard_cap) so callers learn the true total and never
// silently truncate. Emitted descendants of non-emitted ancestors are
// collected into `orphans` in DFS order (the page is then a flat array
// when the root itself is outside the page).
struct UiaWalkPage {
    size_t offset = 0;
    size_t page_size = 0;
    size_t hard_cap = 0;
};

nlohmann::json uia_walk_tree_paged(IUIAutomationTreeWalker * walker, IUIAutomationElement * el,
        int depth, int max_depth, const UiaWalkPage & page,
        size_t & visited_total, bool & capped, size_t & emitted, nlohmann::json & orphans) {
    if (!el) return nlohmann::json();
    const size_t my_index = visited_total++;
    if (my_index >= page.hard_cap) {
        capped = true;
        return nlohmann::json();
    }
    const bool emit = my_index >= page.offset && my_index < page.offset + page.page_size;

    nlohmann::json node;
    if (emit) {
        ++emitted;
        BSTR b_name = nullptr, b_aid = nullptr;
        CONTROLTYPEID ctype = 0;
        RECT rect{};
        el->get_CurrentName(&b_name);
        el->get_CurrentAutomationId(&b_aid);
        el->get_CurrentControlType(&ctype);
        el->get_CurrentBoundingRectangle(&rect);
        node = {
            {"name", wide_bstr_to_utf8(b_name)},
            {"automation_id", wide_bstr_to_utf8(b_aid)},
            {"control_type", static_cast<int>(ctype)},
            {"bounding_rect", {{"left", rect.left}, {"top", rect.top}, {"right", rect.right}, {"bottom", rect.bottom}}}
        };
        if (b_name) SysFreeString(b_name);
        if (b_aid) SysFreeString(b_aid);
    }

    if (depth < max_depth && !capped) {
        nlohmann::json children = nlohmann::json::array();
        IUIAutomationElement * child = nullptr;
        if (SUCCEEDED(walker->GetFirstChildElement(el, &child)) && child) {
            while (child && !capped) {
                nlohmann::json cnode = uia_walk_tree_paged(walker, child, depth + 1, max_depth, page,
                                                           visited_total, capped, emitted, orphans);
                if (!cnode.is_null()) {
                    if (emit) {
                        children.push_back(std::move(cnode));
                    } else {
                        orphans.push_back(std::move(cnode));
                    }
                }
                IUIAutomationElement * next = nullptr;
                walker->GetNextSiblingElement(child, &next);
                child->Release();
                child = next;
            }
            if (child) child->Release();
        }
        if (emit && !children.empty()) node["children"] = std::move(children);
    }
    return emit ? node : nlohmann::json();
}

// Bounded recursive control-view walk shared by the UIA observations
// (legacy first-page form: offset 0, page = hard cap = max_nodes).
nlohmann::json uia_walk_tree(IUIAutomationTreeWalker * walker, IUIAutomationElement * el,
        int depth, int max_depth, int max_nodes, size_t & visited) {
    UiaWalkPage page;
    page.offset = 0;
    page.page_size = static_cast<size_t>(std::max(max_nodes, 0));
    page.hard_cap = page.page_size;
    bool capped = false;
    size_t emitted = 0;
    nlohmann::json orphans = nlohmann::json::array();
    nlohmann::json node = uia_walk_tree_paged(walker, el, depth, max_depth, page, visited, capped, emitted, orphans);
    return node;
}

// Lane D - resolve one named top-level window element among the desktop
// root's control-view children. On success `out.el` holds a referenced
// element and the identity fields describe the ACTUAL window matched.
struct ResolvedUiaWindow {
    IUIAutomationElement * el = nullptr; // referenced; caller releases
    std::string title;
    std::string hwnd;
    int         pid = 0;
};

bool resolve_uia_window_element(IUIAutomationTreeWalker * walker, IUIAutomationElement * desktop_root,
                                const WindowSelector & selector, ResolvedUiaWindow & out,
                                std::string & error) {
    out = ResolvedUiaWindow{};
    IUIAutomationElement * child = nullptr;
    if (!desktop_root || FAILED(walker->GetFirstChildElement(desktop_root, &child)) || !child) {
        error = "window_target_not_found: no top-level windows enumerated for " + window_selector_describe(selector);
        return false;
    }
    while (child) {
        BSTR b_name = nullptr;
        int pid = 0;
        UIA_HWND native_handle = nullptr;
        child->get_CurrentName(&b_name);
        child->get_CurrentProcessId(&pid);
        child->get_CurrentNativeWindowHandle(&native_handle);
        const std::string name = wide_bstr_to_utf8(b_name);
        if (b_name) SysFreeString(b_name);
        const std::string hwnd = std::to_string(reinterpret_cast<intptr_t>(native_handle));
        IUIAutomationElement * next = nullptr;
        walker->GetNextSiblingElement(child, &next);
        if (uia_window_selector_matches(selector, name, pid, hwnd)) {
            out.el = child; // reference retained
            out.title = name;
            out.hwnd = hwnd;
            out.pid = pid;
            if (next) next->Release();
            return true;
        }
        child->Release();
        child = next;
    }
    error = "window_target_not_found: no top-level window matches " + window_selector_describe(selector);
    return false;
}
} // namespace
#endif

UiaTreeResult PhysicalController::capture_uia_tree(int max_depth, int max_nodes) {
    UiaTreeResult res;
    max_depth = std::clamp(max_depth, 0, 12);
    max_nodes = std::clamp(max_nodes, 1, 1024);
    auto dec = broker_.authorize(ActionClass::ScreenCapture);
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) max_depth;
    (void) max_nodes;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    bool should_uninit = (hr_com == S_OK || hr_com == S_FALSE);

    IUIAutomation * uia = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
        IID_IUIAutomation, reinterpret_cast<void **>(&uia));
    if (FAILED(hr) || !uia) {
        if (should_uninit) CoUninitialize();
        res.error = "CoCreateInstance(CUIAutomation) failed";
        return res;
    }

    IUIAutomationElement * root = nullptr;
    IUIAutomationTreeWalker * walker = nullptr;
    if (SUCCEEDED(uia->GetRootElement(&root)) && root &&
        SUCCEEDED(uia->get_ControlViewWalker(&walker)) && walker) {
        res.context = "desktop";
        UiaWalkPage page;
        page.offset = 0;
        page.page_size = static_cast<size_t>(max_nodes);
        page.hard_cap = page.page_size;
        size_t visited = 0, emitted = 0;
        bool capped = false;
        nlohmann::json orphans = nlohmann::json::array();
        res.tree = uia_walk_tree_paged(walker, root, 0, max_depth, page, visited, capped, emitted, orphans);
        res.node_count = emitted;
        res.returned_nodes = emitted;
        res.total_nodes = visited;
        res.truncated = capped;
        res.next_offset = capped ? emitted : 0;
        res.ok = !res.tree.is_null();
    } else {
        res.error = "UIA GetRootElement / ControlViewWalker failed";
    }

    if (walker) walker->Release();
    if (root) root->Release();
    uia->Release();
    if (should_uninit) CoUninitialize();
    return res;
#endif
}

UiaTreeResult PhysicalController::capture_uia_tree_focused(int max_depth, int max_nodes) {
    UiaTreeResult res;
    max_depth = std::clamp(max_depth, 0, 12);
    max_nodes = std::clamp(max_nodes, 1, 1024);
    auto dec = broker_.authorize(ActionClass::ScreenCapture);
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) max_depth;
    (void) max_nodes;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    bool should_uninit = (hr_com == S_OK || hr_com == S_FALSE);

    IUIAutomation * uia = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
        IID_IUIAutomation, reinterpret_cast<void **>(&uia));
    if (FAILED(hr) || !uia) {
        if (should_uninit) CoUninitialize();
        res.error = "CoCreateInstance(CUIAutomation) failed";
        return res;
    }

    IUIAutomationElement * root = nullptr;
    IUIAutomationTreeWalker * walker = nullptr;
    if (SUCCEEDED(uia->GetFocusedElement(&root)) && root &&
        SUCCEEDED(uia->get_ControlViewWalker(&walker)) && walker) {
        // context of the key: the owning app plus the top-level window title
        {
            IUIAutomationElement * top = root;
            top->AddRef();
            IUIAutomationElement * desktop = nullptr;
            uia->GetRootElement(&desktop);
            for (int i = 0; i < 64; ++i) {
                IUIAutomationElement * parent = nullptr;
                if (FAILED(walker->GetParentElement(top, &parent)) || !parent) {
                    break;
                }
                BOOL is_root = FALSE;
                if (desktop) {
                    uia->CompareElements(parent, desktop, &is_root);
                }
                if (is_root) {
                    parent->Release();
                    break;
                }
                top->Release();
                top = parent;
            }
            if (desktop) desktop->Release();
            if (top) {
                BSTR b_name = nullptr;
                int pid = 0;
                UIA_HWND native_handle = nullptr;
                top->get_CurrentName(&b_name);
                top->get_CurrentProcessId(&pid);
                top->get_CurrentNativeWindowHandle(&native_handle);
                res.window_title = wide_bstr_to_utf8(b_name);
                res.window_pid = pid;
                res.window_hwnd = std::to_string(reinterpret_cast<intptr_t>(native_handle));
                // Lane F - structural identity is stable proc|title only:
                // a recreated window (new HWND/pid, same title/text) must
                // hit the same structural key. HWND/pid stay in the
                // reported window_* fields, never in the cache key.
                res.context = process_name_for_pid(uint32_t(pid)) + "|" + res.window_title;
                if (b_name) SysFreeString(b_name);
                top->Release();
            }
        }

        UiaWalkPage page;
        page.offset = 0;
        page.page_size = static_cast<size_t>(max_nodes);
        page.hard_cap = page.page_size;
        size_t visited = 0, emitted = 0;
        bool capped = false;
        nlohmann::json orphans = nlohmann::json::array();
        res.tree = uia_walk_tree_paged(walker, root, 0, max_depth, page, visited, capped, emitted, orphans);
        res.node_count = emitted;
        res.returned_nodes = emitted;
        res.total_nodes = visited;
        res.truncated = capped;
        res.next_offset = capped ? emitted : 0;
        res.ok = !res.tree.is_null();
    } else {
        res.error = "UIA GetFocusedElement / ControlViewWalker failed";
    }

    if (walker) walker->Release();
    if (root) root->Release();
    uia->Release();
    if (should_uninit) CoUninitialize();
    return res;
#endif
}

UiaTreeResult PhysicalController::capture_uia_tree_window(const WindowSelector & selector,
                                                          int max_depth, int max_nodes, size_t offset) {
    UiaTreeResult res;
    max_depth = std::clamp(max_depth, 0, 12);
    max_nodes = std::clamp(max_nodes, 1, 8192);
    offset = std::min(offset, size_t(1) << 20);
    auto dec = broker_.authorize(ActionClass::ScreenCapture);
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) selector;
    (void) offset;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    bool should_uninit = (hr_com == S_OK || hr_com == S_FALSE);

    IUIAutomation * uia = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
        IID_IUIAutomation, reinterpret_cast<void **>(&uia));
    if (FAILED(hr) || !uia) {
        if (should_uninit) CoUninitialize();
        res.error = "CoCreateInstance(CUIAutomation) failed";
        return res;
    }

    IUIAutomationElement * root = nullptr;
    IUIAutomationTreeWalker * walker = nullptr;
    ResolvedUiaWindow resolved;
    if (SUCCEEDED(uia->GetRootElement(&root)) && root &&
        SUCCEEDED(uia->get_ControlViewWalker(&walker)) && walker &&
        resolve_uia_window_element(walker, root, selector, resolved, res.error)) {
        res.window_title = resolved.title;
        res.window_hwnd = resolved.hwnd;
        res.window_pid = resolved.pid;
        // Lane F - stable proc|title structural identity (see focused path).
        res.context = process_name_for_pid(uint32_t(resolved.pid)) + "|" + resolved.title;
        UiaWalkPage page;
        page.offset = offset;
        page.page_size = static_cast<size_t>(max_nodes);
        page.hard_cap = std::max<size_t>(8192, offset + page.page_size);
        size_t visited = 0, emitted = 0;
        bool capped = false;
        nlohmann::json orphans = nlohmann::json::array();
        nlohmann::json node = uia_walk_tree_paged(walker, resolved.el, 0, max_depth, page,
                                                  visited, capped, emitted, orphans);
        res.tree = !node.is_null() ? node : orphans;
        res.node_count = emitted;
        res.returned_nodes = emitted;
        res.total_nodes = visited;
        res.truncated = capped;
        res.next_offset = capped ? (offset + emitted) : 0;
        res.ok = !res.tree.is_null() && emitted > 0;
        if (!res.ok && res.error.empty()) {
            res.error = "targeted window UIA walk produced no nodes";
        }
        resolved.el->Release();
    } else if (res.error.empty()) {
        res.error = "window_target_not_found: " + window_selector_describe(selector);
    }

    if (walker) walker->Release();
    if (root) root->Release();
    uia->Release();
    if (should_uninit) CoUninitialize();
    return res;
#endif
}

std::string canonicalize_structural_text(const std::string & text) {
    // Replace fragments that change without changing the structure. Order
    // matters: the compound patterns run before the generic ones.
    static const std::vector<std::pair<std::regex, std::string>> rules = {
        // attributes that only carry a per-render identity
        { std::regex("nonce=\"[^\"]*\""),        "nonce=\"\"" },
        { std::regex("data-reactid=\"[^\"]*\""), "" },
        // styled-components / emotion class hashes
        { std::regex("\\b(?:sc|css|jsx|emotion)-[a-z0-9]{4,}"), "<sc>" },
        // uuids
        { std::regex("\\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\\b"), "<uuid>" },
        // ISO-8601 timestamps
        { std::regex("\\b\\d{4}-\\d{2}-\\d{2}[T ]\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?Z?\\b"), "<ts>" },
        // clock values
        { std::regex("\\b\\d{2}:\\d{2}(?::\\d{2})?\\b"), "<time>" },
        // epoch milliseconds, then seconds
        { std::regex("\\b1[6-9]\\d{11}\\b"), "<epoch_ms>" },
        { std::regex("\\b1[6-9]\\d{8}\\b"),  "<epoch>" },
        // long hex ids and nonces
        { std::regex("\\b[0-9a-fA-F]{12,}\\b"), "<hex>" },
    };

    std::string out = text;
    for (const auto & [re, replacement] : rules) {
        out = std::regex_replace(out, re, replacement);
    }
    return out;
}

std::string GlanceStructuralCache::make_key(const std::string & source, const std::string & context, const std::string & text) {
    const std::string canonical = "glance-structural-v2\n" + source + "\n" + context + "\n" +
            canonicalize_structural_text(text);
    return hash_sha256_hex(canonical.data(), canonical.size());
}

bool GlanceStructuralCache::lookup(const std::string & key, GlanceObservation & out) {
    for (auto & e : entries_) {
        if (e.key == key) {
            e.last_use = ++clock_;
            out = e.obs;
            return true;
        }
    }
    return false;
}

void GlanceStructuralCache::store(const std::string & key, const GlanceObservation & obs) {
    // bounded: an entry that does not fit the memory is still usable, but the
    // map never grows past max_entries_ (the least recently used is dropped)
    for (auto & e : entries_) {
        if (e.key == key) {
            e.obs = obs;
            e.last_use = ++clock_;
            return;
        }
    }
    if (entries_.size() >= max_entries_) {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_use < entries_[victim].last_use) victim = i;
        }
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
    }
    entries_.push_back({ key, obs, ++clock_ });
}

GlanceResult glance_collect(const GlanceSources & sources, size_t max_chars, GlanceStructuralCache * cache) {
    GlanceResult res;
    if (max_chars == 0) {
        max_chars = 1;
    }
    res.structural = cache != nullptr ? "miss" : "off";

    const auto attempt = [&](const char * name, const std::function<GlanceObservation()> & fn) {
        if (!fn) {
            return false;
        }
        // receipt: was the screenshot capture call made at all?
        if (std::strcmp(name, "screenshot") == 0) {
            res.capture_called = true;
        }
        GlanceObservation obs = fn();
        if (!obs.ok) {
            if (!res.error.empty()) {
                res.error += " | ";
            }
            res.error += std::string(name) + ": " + (obs.error.empty() ? "unavailable" : obs.error);
            return false;
        }

        // 127 - structural tier: only the text sources are keyed (the
        // screenshot has no stable structure to key on). A hit serves the
        // stored observation and skips every further capture.
        if (cache != nullptr && obs.png.empty() && !obs.text.empty()) {
            // the key carries the source identity so different pages/windows
            // with the same structure do not collide
            const std::string key = GlanceStructuralCache::make_key(name, obs.context, obs.text);
            res.structural_key     = key;
            res.structural_context = obs.context;
            GlanceObservation cached;
            if (cache->lookup(key, cached)) {
                obs = std::move(cached);
                obs.cache_hit = true;
                res.structural = "hit";
            } else {
                cache->store(key, obs);
                res.structural = "miss";
            }
        }

        res.ok         = true;
        res.source     = name;
        res.text       = obs.text.substr(0, max_chars);
        res.text_chars = res.text.size();
        res.truncated  = obs.text.size() > max_chars;
        res.node_count = obs.node_count;
        // Lane D - actual observed window identity (uia source only).
        res.window_title  = obs.window_title;
        res.window_hwnd   = obs.window_hwnd;
        res.window_pid    = obs.window_pid;
        res.window_source = obs.window_source;
        res.png        = std::move(obs.png);
        res.width      = obs.width;
        res.height     = obs.height;
        res.cache_hit  = res.cache_hit || obs.cache_hit;
        // 128 - "text worked but may not be sufficient": the caller may still
        // call the screenshot tool, so say so instead of implying completeness.
        res.sparse     = std::strcmp(name, "screenshot") != 0 && obs.node_count < 5;
        return true;
    };

    // Strict order: a source is only invoked when every cheaper one failed,
    // so a successful text path never reaches the screenshot capture.
    if (attempt("uia", sources.uia)) {
        return res;
    }
    if (attempt("dom", sources.dom)) {
        return res;
    }
    if (attempt("screenshot", sources.screenshot)) {
        return res;
    }
    return res;
}

GlanceResult PhysicalController::glance(const GlanceQuery & query) {
    std::lock_guard<std::recursive_mutex> io_lock(io_mu_);
    const size_t max_chars = std::clamp<size_t>(query.max_chars, 64, 262144);
    const int    max_depth = std::clamp(query.max_depth, 0, 12);
    const bool   targeted = query.window.has_any();
    const int    max_nodes = std::clamp(query.max_nodes, 1, targeted ? 8192 : 1024);
    const uint16_t port    = query.cdp_port;

    GlanceSources sources;

    // 1. UIA compact text of the focused window; when the focused element has
    // no meaningful subtree (a bare edit control, a top-level shell), the
    // bounded desktop tree is still cheaper than the screenshot.
    // Lane D - with an explicit window selector the NAMED window is observed
    // regardless of focus, and resolution/text failure is explicit: the
    // dom/screenshot sources below stay unset, so no other window (or the
    // full desktop) is ever substituted for the requested target.
    sources.uia = [this, max_chars, max_depth, max_nodes, targeted, selector = query.window]() {
        GlanceObservation obs;
        if (targeted) {
            UiaTreeResult tree = capture_uia_tree_window(selector, max_depth, max_nodes, 0);
            if (!tree.ok) {
                obs.error = tree.error;
                return obs;
            }
            obs.text       = uia_tree_to_compact_text(tree.tree, max_chars);
            obs.node_count = tree.node_count;
            obs.context    = tree.context;
            obs.window_title  = tree.window_title;
            obs.window_hwnd   = tree.window_hwnd;
            obs.window_pid    = tree.window_pid;
            obs.window_source = tree.context;
            std::string uia_hash;
            if (!obs.text.empty()) {
                uia_hash = GlanceStructuralCache::make_key("uia", obs.context, obs.text);
                GlanceObservation cached;
                glance_windows_.resolve(obs.context, uia_hash, [&obs]() { return obs; }, cached);
                obs = std::move(cached);
            }
            obs.ok = !obs.text.empty();
            if (!obs.ok) obs.error = "the targeted window UIA tree has no compact text";
            observations_.update_uia("uia:window:" + obs.window_hwnd, uia_hash, obs.ok, obs.error);
            return obs;
        }
        UiaTreeResult tree = capture_uia_tree_focused(max_depth, max_nodes);
        if (!tree.ok) {
            obs.error = tree.error;
            return obs;
        }
        obs.text       = uia_tree_to_compact_text(tree.tree, max_chars);
        obs.node_count = tree.node_count;
        obs.context    = tree.context;
        obs.window_title  = tree.window_title;
        obs.window_hwnd   = tree.window_hwnd;
        obs.window_pid    = tree.window_pid;
        obs.window_source = tree.context;
        if (obs.text.empty()) {
            tree = capture_uia_tree(max_depth, max_nodes);
            if (!tree.ok) {
                obs.error = tree.error;
                return obs;
            }
            obs.text       = uia_tree_to_compact_text(tree.tree, max_chars);
            obs.node_count = tree.node_count;
            obs.context    = tree.context;
            obs.window_title.clear();
            obs.window_hwnd.clear();
            obs.window_pid = 0;
            obs.window_source = tree.context;
        }
        // 132 - per-window cache: a focus change back to a known window with the
        // same structural hash reuses its observation, and only the window that
        // missed is refreshed.
        std::string uia_hash;
        if (!obs.text.empty()) {
            uia_hash = GlanceStructuralCache::make_key("uia", obs.context, obs.text);
            GlanceObservation cached;
            glance_windows_.resolve(obs.context, uia_hash, [&obs]() { return obs; }, cached);
            obs = std::move(cached);
        }
        obs.ok = !obs.text.empty();
        if (!obs.ok) obs.error = "the UIA trees have no compact text";
        // 9.2 - feed the observation service: a failed UIA probe is
        // unavailability (never "unchanged"); a changed hash bumps the
        // independent UIA/action-state versions.
        observations_.update_uia("uia:focused", uia_hash, obs.ok, obs.error);
        return obs;
    };

    // 2. browser DOM markdown when a CDP page target exists. Lane D -
    // untargeted glances only: a window-targeted glance must never
    // substitute another source's window.
    if (!targeted) {
    sources.dom = [this, max_chars, port]() {
        GlanceObservation obs;
        std::string err;
        auto & cdp = edge_cdp();
        const auto targets = cdp.list_targets(port, 1000, &err);
        std::string ws_path;
        if (targets.is_array()) {
            for (const auto & t : targets) {
                if (t.is_object() && t.value("type", std::string()) == "page" &&
                        !t.value("ws_path", std::string()).empty()) {
                    ws_path = t.value("ws_path", std::string());
                    break;
                }
            }
        }
        if (ws_path.empty()) {
            obs.error = err.empty() ? "no Edge page target" : err;
            return obs;
        }
        const auto resp = cdp.send_cdp_command(ws_path, "Runtime.evaluate",
                {{"expression", "JSON.stringify({url: location.href, html: document.documentElement.outerHTML})"},
                 {"returnByValue", true}}, port, 3000, &err);
        std::string value;
        if (resp.is_object() && resp.contains("result") && resp.at("result").is_object() &&
                resp.at("result").contains("result") && resp.at("result").at("result").is_object()) {
            const auto & inner = resp.at("result").at("result");
            if (inner.value("type", std::string()) == "string") {
                value = inner.value("value", std::string());
            }
        }
        // the URL identifies the page in the structural key, the HTML is projected
        std::string html;
        std::string url;
        if (!value.empty()) {
            try {
                const auto parsed = nlohmann::json::parse(value);
                url  = parsed.value("url", std::string());
                html = parsed.value("html", std::string());
            } catch (const std::exception &) {
            }
        }
        if (html.empty()) {
            obs.error = err.empty() ? "the CDP evaluate returned no DOM" : err;
            return obs;
        }
        obs.context = url;
        obs.text = html_to_markdown(html, max_chars);
        // node proxy for the sparse hint: the projected markdown rows
        obs.node_count = size_t(std::count(obs.text.begin(), obs.text.end(), '\n')) + (obs.text.empty() ? 0 : 1);
        obs.ok   = !obs.text.empty();
        if (!obs.ok) obs.error = "the DOM projected to empty markdown";
        return obs;
    };

    // 3. last resort: the screenshot.
    sources.screenshot = [this, allow = query.allow_screenshot]() {
        GlanceObservation obs;
        if (!allow) {
            obs.error = "the screenshot fallback is disabled";
            return obs;
        }
        const ScreenFrame frame = capture_screen_rgb();
        if (!frame.ok) {
            obs.error = frame.error;
            return obs;
        }
        obs.width  = frame.width;
        obs.height = frame.height;
        // Unchanged-screen fast path: hash the raw frame framed by its
        // geometry/format (9.3 - same bytes under different dimensions can
        // never reuse the wrong PNG); on an identical hash reuse the
        // cached PNG instead of re-encoding.
        const std::string framed = frame_identity_header(frame.source_id, frame.width,
                                                         frame.height, frame.pixel_format);
        const std::string frame_hash = hash_sha256_hex(
                (framed + hash_sha256_hex(frame.rgb.data(), frame.rgb.size())).data(),
                framed.size() + 64);
        if (frame_hash == frame_cache_hash_ && !frame_cache_png_.empty()) {
            obs.png = frame_cache_png_;
            obs.ok = true;
            obs.cache_hit = true;
            return obs;
        }
        obs.ok = encode_rgb_to_png(frame.width, frame.height, frame.rgb.data(), obs.png);
        if (!obs.ok) {
            obs.error = "PNG encoding failed";
            return obs;
        }
        frame_cache_hash_ = frame_hash;
        frame_cache_png_ = obs.png;
        return obs;
    };

    } // if (!targeted): dom + screenshot sources

    GlanceResult result = glance_collect(sources, max_chars, &glance_cache_);
    if (targeted) {
        result.requested_window = window_selector_describe(query.window);
    }
    return result;
}

nlohmann::json GuiActionDraft::to_json() const {
    return {
        {"offered", offered},
        {"memo_key", memo_key},
        {"action", {{"tool", action.tool}, {"args", action.args}}},
        {"reason", reason},
        // 129 - a memo only drafts; nothing is ever executed by it
        {"auto_executed", false},
    };
}

GuiActionMemo::GuiActionMemo(size_t max_entries)
    : max_entries_(max_entries == 0 ? 1 : max_entries) {}

std::string GuiActionMemo::make_key(const std::string & ui_state_sha256, const std::string & history_sha256) {
    const std::string canonical = "gui-action-memo-v1\n" + ui_state_sha256 + "\n" + history_sha256;
    return hash_sha256_hex(canonical.data(), canonical.size());
}

std::string GuiActionMemo::hash_history(const std::vector<GuiActionSpec> & history) {
    nlohmann::json rows = nlohmann::json::array();
    for (const auto & h : history) {
        rows.push_back({{"tool", h.tool}, {"args", h.args}});
    }
    // nlohmann objects keep their keys sorted, so the dump is canonical
    const std::string canonical = "gui-action-history-v1\n" + rows.dump();
    return hash_sha256_hex(canonical.data(), canonical.size());
}

void GuiActionMemo::store(const GuiActionMemoEntry & entry) {
    std::lock_guard<std::mutex> lock(mu_);
    if (entry.ui_state_sha256.empty() || entry.history_sha256.empty() || entry.action.tool.empty()) {
        return;
    }
    const std::string key = make_key(entry.ui_state_sha256, entry.history_sha256);
    for (auto & e : entries_) {
        if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) == key) {
            const bool action_changed = e.memo.action.tool != entry.action.tool ||
                    e.memo.action.args.dump() != entry.action.args.dump();
            e.memo.action         = entry.action;
            e.memo.binding        = entry.binding;
            if (action_changed) e.memo.state = GuiActionState::Planned;
            e.memo.verified_count += entry.verified_count;
            e.last_use = ++clock_;
            return;
        }
    }
    if (entries_.size() >= max_entries_) {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_use < entries_[victim].last_use) victim = i;
        }
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
    }
    entries_.push_back({ entry, ++clock_ });
}

GuiActionDraft GuiActionMemo::offer(const std::string & ui_state_sha256, const std::string & history_sha256) const {
    std::lock_guard<std::mutex> lock(mu_);
    GuiActionDraft draft;
    if (ui_state_sha256.empty() || history_sha256.empty()) {
        draft.reason = "missing UI state or history hash";
        return draft;
    }
    const std::string key = make_key(ui_state_sha256, history_sha256);
    for (const auto & e : entries_) {
        if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) == key) {
            draft.offered  = true;
            draft.memo_key = key;
            draft.action   = e.memo.action;
            draft.reason   = "memo recurrence: verify the draft before acting";
            return draft;
        }
    }
    draft.reason = "no memo for this UI state and history";
    return draft;
}

bool GuiActionMemo::invalidate(const std::string & ui_state_sha256, const std::string & history_sha256) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string key = make_key(ui_state_sha256, history_sha256);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (make_key(it->memo.ui_state_sha256, it->memo.history_sha256) == key) {
            entries_.erase(it);
            return true;
        }
    }
    return false;
}

const char * gui_action_state_name(GuiActionState state) {
    switch (state) {
        case GuiActionState::Planned:         return "planned";
        case GuiActionState::IntentRecorded:  return "intent_recorded";
        case GuiActionState::Dispatched:      return "dispatched";
        case GuiActionState::Verified:        return "verified";
        case GuiActionState::Failed:          return "failed";
        case GuiActionState::Stale:           return "stale";
        case GuiActionState::NeedsReconcile:  return "needs_reconcile";
    }
    return "unknown";
}

nlohmann::json GuiActionReceipt::to_json() const {
    return {
        {"memo_key", memo_key},
        {"state", gui_action_state_name(state)},
        {"dispatched", dispatched},
        {"detail", detail},
    };
}

namespace {
bool gui_binding_matches(const GuiActionBinding & recorded, const GuiActionBinding & current, std::string & why) {
    if (!recorded.source_id.empty() && recorded.source_id != current.source_id) {
        why = "source changed";
        return false;
    }
    if (recorded.action_state_version != 0 && recorded.action_state_version != current.action_state_version) {
        why = "action-state version changed";
        return false;
    }
    if (recorded.visual_version != 0 && recorded.visual_version != current.visual_version) {
        why = "visual version changed";
        return false;
    }
    if (recorded.uia_version != 0 && recorded.uia_version != current.uia_version) {
        why = "UIA version changed";
        return false;
    }
    if (!recorded.transform.empty() && recorded.transform != current.transform) {
        why = "coordinate transform changed";
        return false;
    }
    return true;
}
} // namespace

bool GuiActionMemo::execute(const std::string & ui_state_sha256, const std::string & history_sha256,
        const GuiActionBinding & current,
        const std::function<bool(const GuiActionSpec &, std::string &)> & dispatch,
        GuiActionReceipt & receipt) {
    receipt = {};
    receipt.memo_key = make_key(ui_state_sha256, history_sha256);
    GuiActionSpec action;
    {
        std::lock_guard<std::mutex> lock(mu_);
        entry * found = nullptr;
        for (auto & e : entries_) {
            if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) == receipt.memo_key) {
                found = &e;
                break;
            }
        }
        if (!found) {
            receipt.state = GuiActionState::Stale;
            receipt.detail = "no memo entry for this UI state and history";
            return false;
        }
        found->last_use = ++clock_;
        std::string why;
        if (!gui_binding_matches(found->memo.binding, current, why)) {
            found->memo.state = GuiActionState::Stale;
            receipt.state = GuiActionState::Stale;
            receipt.detail = "memo binding is stale (" + why + "); refresh/replan before dispatch";
            return false;
        }
        if (found->memo.state == GuiActionState::Dispatched ||
            found->memo.state == GuiActionState::Verified) {
            receipt.state = GuiActionState::NeedsReconcile;
            receipt.detail = "action was already dispatched; reconcile its observed effect before any repeat";
            return false;
        }
        if (found->memo.state == GuiActionState::NeedsReconcile) {
            receipt.state = GuiActionState::NeedsReconcile;
            receipt.detail = "a previous dispatch outcome is unknown; reconcile before retrying";
            return false;
        }
        if (found->memo.state == GuiActionState::Failed) {
            receipt.state = GuiActionState::Failed;
            receipt.detail = "action previously failed; not blindly retried";
            return false;
        }
        // Intent is recorded BEFORE dispatch, so a crash/throw during
        // dispatch is reconcilable instead of an invisible side effect.
        found->memo.state = GuiActionState::IntentRecorded;
        action = found->memo.action;
    }
    std::string detail;
    bool dispatched_ok = false;
    bool threw = false;
    try {
        dispatched_ok = dispatch && dispatch(action, detail);
    } catch (const std::exception & e) {
        threw = true;
        detail = e.what();
    } catch (...) {
        threw = true;
        detail = "executor threw";
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto & e : entries_) {
            if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) != receipt.memo_key) continue;
            if (threw) {
                e.memo.state = GuiActionState::NeedsReconcile;
                receipt.state = GuiActionState::NeedsReconcile;
                receipt.dispatched = false;
                receipt.detail = "dispatch outcome unknown after executor failure: " + detail +
                        "; reconcile the observed UI state before retrying";
            } else if (dispatched_ok) {
                e.memo.state = GuiActionState::Dispatched;
                receipt.state = GuiActionState::Dispatched;
                receipt.dispatched = true;
                receipt.detail = detail.empty() ? "dispatched; awaiting verification" : detail;
            } else {
                e.memo.state = GuiActionState::Failed;
                receipt.state = GuiActionState::Failed;
                receipt.dispatched = false;
                receipt.detail = detail.empty() ? "dispatch reported failure" : detail;
            }
            break;
        }
    }
    return receipt.state == GuiActionState::Dispatched;
}

bool GuiActionMemo::complete_verification(const std::string & ui_state_sha256, const std::string & history_sha256,
        bool verified, const std::string & detail, GuiActionReceipt & receipt) {
    std::lock_guard<std::mutex> lock(mu_);
    receipt = {};
    receipt.memo_key = make_key(ui_state_sha256, history_sha256);
    for (auto & e : entries_) {
        if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) != receipt.memo_key) continue;
        e.memo.state = verified ? GuiActionState::Verified : GuiActionState::Failed;
        if (verified) ++e.memo.verified_count;
        receipt.state = e.memo.state;
        receipt.dispatched = true;
        receipt.detail = detail;
        return true;
    }
    receipt.state = GuiActionState::Stale;
    receipt.detail = "no memo entry to verify";
    return false;
}

bool GuiActionMemo::entry_of(const std::string & ui_state_sha256, const std::string & history_sha256,
                             GuiActionMemoEntry & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string key = make_key(ui_state_sha256, history_sha256);
    for (const auto & e : entries_) {
        if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) == key) {
            out = e.memo;
            return true;
        }
    }
    return false;
}

GuiActionState GuiActionMemo::state_of(const std::string & ui_state_sha256, const std::string & history_sha256) const {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string key = make_key(ui_state_sha256, history_sha256);
    for (const auto & e : entries_) {
        if (make_key(e.memo.ui_state_sha256, e.memo.history_sha256) == key) return e.memo.state;
    }
    return GuiActionState::Stale;
}

size_t GuiActionMemo::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

void GuiActionMemo::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
}

UiaSelectorCache::UiaSelectorCache(size_t max_entries)
    : max_entries_(max_entries == 0 ? 1 : max_entries) {}

std::string UiaSelectorCache::make_key(const UiaSelectorKey & key) {
    const std::string canonical = "uia-selector-cache-v1\n" + key.app + "\n" + key.label + "\n" + key.ui_hash;
    return hash_sha256_hex(canonical.data(), canonical.size());
}

bool UiaSelectorCache::lookup(const UiaSelectorKey & key, UiaSelector & out) {
    const std::string k = make_key(key);
    for (auto & e : entries_) {
        if (e.key == k) {
            e.last_use = ++clock_;
            out = e.selector;
            ++stats_.hits;
            return true;
        }
    }
    ++stats_.misses;
    return false;
}

void UiaSelectorCache::store(const UiaSelectorKey & key, const UiaSelector & selector) {
    if (selector.empty()) {
        return;
    }
    const std::string k = make_key(key);
    for (auto & e : entries_) {
        if (e.key == k) {
            e.selector = selector;
            e.last_use = ++clock_;
            return;
        }
    }
    if (entries_.size() >= max_entries_) {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_use < entries_[victim].last_use) victim = i;
        }
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
    }
    entries_.push_back({ k, selector, ++clock_ });
}

bool UiaSelectorCache::invalidate(const UiaSelectorKey & key, bool stale) {
    const std::string k = make_key(key);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->key == k) {
            entries_.erase(it);
            if (stale) ++stats_.stale;
            return true;
        }
    }
    return false;
}

void UiaSelectorCache::clear() {
    entries_.clear();
    stats_ = {};
}

UiaResolveResult resolve_uia_selector(UiaSelectorCache & cache, const UiaSelectorKey & key,
        const UiaElementQuery & query, const UiaResolver & resolver) {
    UiaResolveResult res;

    UiaSelector cached;
    if (cache.lookup(key, cached)) {
        size_t nodes = 0;
        if (resolver.verify && resolver.verify(cached, nodes)) {
            res.ok            = true;
            res.cache_hit     = true;
            res.selector      = cached;
            res.nodes_visited = nodes;
            return res;
        }
        // Stale: the cached element is no longer found or no longer matches.
        // Drop it and run the full lookup, which refreshes the entry.
        res.stale = true;
        cache.invalidate(key, true);
    }

    size_t nodes = 0;
    UiaSelector fresh;
    cache.record_full_lookup();
    if (!resolver.full || !resolver.full(query, fresh, nodes)) {
        res.error = "element not found";
        return res;
    }
    res.ok            = true;
    res.selector      = fresh;
    res.nodes_visited = nodes;
    cache.store(key, fresh);
    return res;
}

const char * probe_outcome_name(ProbeOutcome outcome) {
    switch (outcome) {
        case ProbeOutcome::Success:     return "success";
        case ProbeOutcome::Failure:     return "failure";
        case ProbeOutcome::Unavailable: return "unavailable";
    }
    return "unknown";
}

const char * action_verdict_name(ActionVerdict verdict) {
    switch (verdict) {
        case ActionVerdict::Pending:          return "pending";
        case ActionVerdict::Verified:         return "verified";
        case ActionVerdict::Unverified:       return "unverified";
        case ActionVerdict::UnexpectedChange: return "unexpected";
        case ActionVerdict::TimedOut:         return "timed-out";
    }
    return "unknown";
}

nlohmann::json ActionVerifyOutcome::to_json() const {
    return {
        {"verdict", action_verdict_name(verdict)},
        {"probe", probe},
        {"before_hash", before_hash},
        {"after_hash", after_hash},
        {"before_text", before_text},
        {"after_text", after_text},
        {"elapsed_ms", elapsed_ms},
        {"detail", detail},
    };
}

ActionVerifier::ActionVerifier(size_t max_entries)
    : max_entries_(max_entries == 0 ? 1 : max_entries) {}

ActionVerifier::~ActionVerifier() {
    clear();
}

uint64_t ActionVerifier::start(const ActionVerifyRequest & request,
        std::function<ProbeResult()> sample_after,
        std::function<ProbeResult()> sample_before) {
    if (!sample_after) {
        return 0;
    }
    const bool need_baseline = request.before_hash.empty() && static_cast<bool>(sample_before);
    if (request.before_hash.empty() && !need_baseline && request.expected != ActionExpectedEffect::NoChange) {
        // No baseline and no way to obtain one: a Change/TextChange verdict
        // would be meaningless. Fail closed instead of guessing.
        return 0;
    }
    if (request.before_hash.empty() && !need_baseline) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    if (entries_.size() >= max_entries_) {
        // drop the oldest final entry; refuse when every entry is still pending
        size_t victim = entries_.size();
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].outcome.verdict != ActionVerdict::Pending && entries_[i].handle < oldest) {
                oldest = entries_[i].handle;
                victim = i;
            }
        }
        if (victim == entries_.size()) {
            return 0;
        }
        // Owned worker: join before dropping the entry (probe already done
        // because the evicted verdict is final).
        if (entries_[victim].worker.joinable()) entries_[victim].worker.join();
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
    }

    entry e;
    e.handle  = next_handle_++;
    e.request = request;
    e.outcome.before_hash = request.before_hash;
    e.outcome.before_text = request.before_text;
    e.outcome.probe = "pending";
    e.sample  = std::make_shared<shared_sample>();
    e.started = std::chrono::steady_clock::now();

    auto sample = e.sample;
    // Owned worker thread (stored in the entry and joined below): runs the
    // optional baseline probe first (asynchronously, so callers never block
    // on baseline sampling), then the after-state probe. Every probe call is
    // exception-guarded - a throwing probe is a failed probe, not a crash.
    e.worker = std::thread([sample, sample_before = std::move(sample_before),
                            sample_after = std::move(sample_after), need_baseline]() {
        const auto run_probe = [](const std::function<ProbeResult()> & probe) {
            ProbeResult result;
            result.outcome = ProbeOutcome::Unavailable;
            result.detail = "probe unavailable";
            try {
                if (probe) result = probe();
            } catch (const std::exception & ex) {
                result = {};
                result.outcome = ProbeOutcome::Failure;
                result.detail = ex.what();
            } catch (...) {
                result = {};
                result.outcome = ProbeOutcome::Failure;
                result.detail = "probe threw an unknown exception";
            }
            return result;
        };
        if (need_baseline) {
            ProbeResult baseline = run_probe(sample_before);
            {
                std::lock_guard<std::mutex> lk(sample->mu);
                sample->baseline = baseline;
                sample->baseline_done = true;
            }
            if (baseline.outcome != ProbeOutcome::Success || baseline.hash.empty()) {
                std::lock_guard<std::mutex> lk(sample->mu);
                sample->after = baseline.outcome == ProbeOutcome::Success
                        ? ProbeResult{ProbeOutcome::Unavailable, "", "", "baseline probe returned no hash"}
                        : baseline;
                sample->done = true;
                return;
            }
        }
        ProbeResult after = run_probe(sample_after);
        std::lock_guard<std::mutex> lk(sample->mu);
        sample->after = std::move(after);
        sample->done = true;
    });

    entries_.push_back(std::move(e));
    return entries_.back().handle;
}

uint64_t ActionVerifier::start(const ActionVerifyRequest & request, std::function<std::string()> sample_after) {
    if (!sample_after) return 0;
    return start(request, [sample_after = std::move(sample_after)]() {
        ProbeResult result;
        const std::string hash = sample_after();
        if (hash.empty()) {
            // Legacy empty-string probe: unavailable, never "no change".
            result.outcome = ProbeOutcome::Unavailable;
            result.detail = "probe returned no sample";
            return result;
        }
        result.outcome = ProbeOutcome::Success;
        result.hash = hash;
        return result;
    });
}

ActionVerifyOutcome ActionVerifier::poll(uint64_t handle) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & e : entries_) {
        if (e.handle != handle) {
            continue;
        }
        if (e.outcome.verdict != ActionVerdict::Pending) {
            return e.outcome;
        }

        e.outcome.elapsed_ms = uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - e.started).count());

        ProbeResult baseline;
        ProbeResult after;
        bool baseline_done = false;
        bool done = false;
        {
            std::lock_guard<std::mutex> lk(e.sample->mu);
            baseline = e.sample->baseline;
            baseline_done = e.sample->baseline_done;
            after = e.sample->after;
            done = e.sample->done;
        }
        if (baseline_done && baseline.outcome == ProbeOutcome::Success && !baseline.hash.empty()) {
            e.outcome.before_hash = baseline.hash;
            e.outcome.before_text = baseline.text;
        }

        if (done) {
            if (e.worker.joinable()) {
                e.worker.join();
                e.worker_joined = true;
            }
            e.outcome.after_hash = after.hash;
            e.outcome.after_text = after.text;
            e.outcome.probe = probe_outcome_name(after.outcome);
            if (baseline_done && (baseline.outcome != ProbeOutcome::Success || baseline.hash.empty())) {
                e.outcome.verdict = ActionVerdict::Unverified;
                e.outcome.detail = "baseline probe " + std::string(probe_outcome_name(baseline.outcome)) +
                        (baseline.detail.empty() ? std::string() : ": " + baseline.detail);
                return e.outcome;
            }
            if (after.outcome != ProbeOutcome::Success || after.hash.empty()) {
                // 9.5 - a failed/unavailable/empty probe never verifies,
                // for any expected effect (including NoChange).
                e.outcome.verdict = ActionVerdict::Unverified;
                e.outcome.detail = "probe " + std::string(probe_outcome_name(after.outcome)) +
                        (after.detail.empty() ? std::string() : ": " + after.detail);
                return e.outcome;
            }
            const bool changed = after.hash != e.outcome.before_hash;
            switch (e.request.expected) {
                case ActionExpectedEffect::NoChange:
                    e.outcome.verdict = changed ? ActionVerdict::UnexpectedChange : ActionVerdict::Verified;
                    e.outcome.detail  = changed ? "the UI changed but the action expected none"
                                               : "the UI state is unchanged as expected";
                    break;
                case ActionExpectedEffect::Change:
                    e.outcome.verdict = changed ? ActionVerdict::Verified : ActionVerdict::Unverified;
                    e.outcome.detail  = changed ? "the UI state changed as expected"
                                               : "the UI state did not change";
                    break;
                case ActionExpectedEffect::TextChange: {
                    // Target-specific: the sampled text must have changed
                    // AND (when a target is given) contain it. A generic
                    // structural change elsewhere never satisfies this.
                    const bool text_changed = after.text != e.outcome.before_text;
                    const bool target_ok = e.request.target_text.empty() ||
                            after.text.find(e.request.target_text) != std::string::npos;
                    const bool verified = changed && text_changed && target_ok;
                    e.outcome.verdict = verified ? ActionVerdict::Verified : ActionVerdict::Unverified;
                    e.outcome.detail  = verified ? "the target text change was observed"
                            : !text_changed ? "the sampled text did not change"
                            : !target_ok ? "the target text is absent from the sampled text"
                                         : "the UI state did not change";
                    break;
                }
            }
            return e.outcome;
        }

        if (e.outcome.elapsed_ms >= e.request.timeout_ms) {
            e.outcome.verdict = ActionVerdict::TimedOut;
            e.outcome.probe = "timeout";
            e.outcome.detail = "no verdict before the deadline; the owned probe thread is still tracked";
        }
        return e.outcome;
    }

    ActionVerifyOutcome missing;
    missing.probe = "unavailable";
    missing.detail = "unknown handle";
    return missing;
}

size_t ActionVerifier::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

size_t ActionVerifier::pending() const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t res = 0;
    for (const auto & e : entries_) {
        res += e.outcome.verdict == ActionVerdict::Pending ? 1 : 0;
    }
    return res;
}

void ActionVerifier::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto & e : entries_) {
        if (e.worker.joinable()) e.worker.join();
        e.worker_joined = true;
    }
    entries_.clear();
}

WindowObservationCache::WindowObservationCache(size_t max_windows)
    : max_windows_(max_windows == 0 ? 1 : max_windows) {}

bool WindowObservationCache::resolve(const std::string & window_id, const std::string & current_hash,
        const std::function<GlanceObservation()> & capture, GlanceObservation & out) {
    if (window_id.empty() || current_hash.empty() || !capture) {
        out = capture ? capture() : GlanceObservation{};
        return false;
    }

    for (auto & e : entries_) {
        if (e.window_id != window_id) {
            continue;
        }
        if (e.hash == current_hash) {
            // same window, same structure: reuse the cached observation
            e.last_use = ++clock_;
            out = e.obs;
            return true;
        }
        // the window changed: refresh only this window's entry
        e.hash = current_hash;
        e.obs  = capture();
        e.last_use = ++clock_;
        out = e.obs;
        return false;
    }

    // a new window: bounded LRU over windows
    if (entries_.size() >= max_windows_) {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_use < entries_[victim].last_use) victim = i;
        }
        entries_.erase(entries_.begin() + ptrdiff_t(victim));
    }
    entries_.push_back({ window_id, current_hash, capture(), ++clock_ });
    out = entries_.back().obs;
    return false;
}

bool WindowObservationCache::contains(const std::string & window_id) const {
    for (const auto & e : entries_) {
        if (e.window_id == window_id) return true;
    }
    return false;
}

bool uia_element_matches(const UiaElementQuery & query, const UiaElementInfo & info) {
    if (!query.name.empty()) {
        const bool hit = query.name_exact ? info.name == query.name
                                          : info.name.find(query.name) != std::string::npos;
        if (!hit) return false;
    }
    if (!query.automation_id.empty() && info.automation_id != query.automation_id) {
        return false;
    }
    if (query.control_type != 0 && info.control_type != query.control_type) {
        return false;
    }
    return true;
}

// Lane D - explicit window targeting (pure; shared by UIA resolution, the
// unit test, and HWND capture resolution).
bool uia_window_selector_matches(const WindowSelector & selector, const std::string & name,
                                 int pid, const std::string & hwnd) {
    if (!selector.title.empty()) {
        const auto lowered = [](const std::string & s) {
            std::string out = s;
            for (char & c : out) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return out;
        };
        if (lowered(name).find(lowered(selector.title)) == std::string::npos) {
            return false;
        }
    }
    if (selector.pid != 0 && selector.pid != pid) {
        return false;
    }
    if (!selector.hwnd.empty() && selector.hwnd != hwnd) {
        return false;
    }
    return true;
}

std::string window_selector_describe(const WindowSelector & selector) {
    std::string out;
    if (!selector.title.empty()) {
        out += "window_title~" + selector.title;
    }
    if (selector.pid != 0) {
        if (!out.empty()) out += " ";
        out += "window_pid=" + std::to_string(selector.pid);
    }
    if (!selector.hwnd.empty()) {
        if (!out.empty()) out += " ";
        out += "window_hwnd=" + selector.hwnd;
    }
    return out;
}

// Lane D - frame identity header: source | geometry | pixel format framed
// before the pixel hash. Identical bytes from a different source (desktop
// vs a named window) or at different dimensions can never collide.
std::string frame_identity_header(const std::string & source_id, uint32_t width,
                                  uint32_t height, const std::string & pixel_format) {
    return source_id + "|" + std::to_string(width) + "x" + std::to_string(height) +
           ":" + pixel_format + ":";
}

#if defined(_WIN32)
namespace {

// Balances CoInitializeEx for the duration of one UIA call.
struct UiaComScope {
    bool uninit = false;
    bool ok     = false;
    UiaComScope() {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        uninit = hr == S_OK || hr == S_FALSE;
        ok     = SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE;
    }
    ~UiaComScope() { if (uninit) CoUninitialize(); }
};

UiaElementInfo uia_read_info(IUIAutomationElement * el) {
    UiaElementInfo info;
    BSTR b_name = nullptr;
    BSTR b_aid  = nullptr;
    CONTROLTYPEID ctype = 0;
    BOOL enabled = FALSE;
    BOOL offscreen = FALSE;
    el->get_CurrentName(&b_name);
    el->get_CurrentAutomationId(&b_aid);
    el->get_CurrentControlType(&ctype);
    el->get_CurrentIsEnabled(&enabled);
    el->get_CurrentIsOffscreen(&offscreen);
    info.name          = wide_bstr_to_utf8(b_name);
    info.automation_id = wide_bstr_to_utf8(b_aid);
    info.control_type  = static_cast<int>(ctype);
    info.enabled       = enabled != FALSE;
    info.offscreen     = offscreen != FALSE;
    if (b_name) SysFreeString(b_name);
    if (b_aid)  SysFreeString(b_aid);
    return info;
}

nlohmann::json uia_describe_element(IUIAutomationElement * el) {
    const UiaElementInfo info = uia_read_info(el);
    RECT rect{};
    el->get_CurrentBoundingRectangle(&rect);
    const auto supports = [el](PATTERNID id) {
        IUnknown * pattern = nullptr;
        const bool ok = SUCCEEDED(el->GetCurrentPattern(id, &pattern)) && pattern != nullptr;
        if (pattern) pattern->Release();
        return ok;
    };
    // The edit control's value is what a computer-use loop reads back after
    // typing; expose it bounded instead of only the pattern availability.
    nlohmann::json value = nullptr;
    bool value_truncated = false;
    if (supports(UIA_ValuePatternId)) {
        IUnknown * pattern = nullptr;
        if (SUCCEEDED(el->GetCurrentPattern(UIA_ValuePatternId, &pattern)) && pattern) {
            IUIAutomationValuePattern * value_pattern = nullptr;
            if (SUCCEEDED(pattern->QueryInterface(IID_PPV_ARGS(&value_pattern))) && value_pattern) {
                BSTR b_value = nullptr;
                if (SUCCEEDED(value_pattern->get_CurrentValue(&b_value)) && b_value) {
                    std::string text = wide_bstr_to_utf8(b_value);
                    constexpr size_t max_value_chars = 64 * 1024;
                    if (text.size() > max_value_chars) { text.resize(max_value_chars); value_truncated = true; }
                    value = std::move(text);
                }
                if (b_value) SysFreeString(b_value);
                value_pattern->Release();
            }
            pattern->Release();
        }
    }
    return {
        {"name", info.name},
        {"automation_id", info.automation_id},
        {"control_type", info.control_type},
        {"control_type_name", uia_control_type_name(info.control_type)},
        {"bounding_rect", {{"left", rect.left}, {"top", rect.top}, {"right", rect.right}, {"bottom", rect.bottom}}},
        {"enabled", info.enabled},
        {"offscreen", info.offscreen},
        {"invoke_pattern", supports(UIA_InvokePatternId)},
        {"value_pattern", supports(UIA_ValuePatternId)},
        {"value", std::move(value)},
        {"value_truncated", value_truncated},
    };
}

// Bounded depth-first walk over the control view. Returns a referenced
// element or nullptr; `visited` counts the elements inspected.
IUIAutomationElement * uia_find_matching(IUIAutomationTreeWalker * walker,
        IUIAutomationElement * root, const UiaElementQuery & query,
        int max_depth, int max_nodes, int & visited) {
    struct pending {
        IUIAutomationElement * el;
        int depth;
    };
    std::vector<pending> stack;
    root->AddRef();
    stack.push_back({root, 0});

    IUIAutomationElement * found = nullptr;
    while (!stack.empty() && visited < max_nodes) {
        pending cur = stack.back();
        stack.pop_back();
        ++visited;

        if (uia_element_matches(query, uia_read_info(cur.el))) {
            found = cur.el;
            cur.el = nullptr;
        } else if (cur.depth < max_depth) {
            std::vector<IUIAutomationElement *> children;
            IUIAutomationElement * child = nullptr;
            if (SUCCEEDED(walker->GetFirstChildElement(cur.el, &child)) && child) {
                while (child && visited + static_cast<int>(stack.size()) + static_cast<int>(children.size()) < max_nodes) {
                    children.push_back(child);
                    IUIAutomationElement * next = nullptr;
                    walker->GetNextSiblingElement(child, &next);
                    child = next;
                }
                if (child) child->Release();
            }
            // reversed so the walk is in document order
            for (auto it = children.rbegin(); it != children.rend(); ++it) {
                stack.push_back({*it, cur.depth + 1});
            }
        }
        if (cur.el) cur.el->Release();
    }
    for (auto & entry : stack) {
        if (entry.el) entry.el->Release();
    }
    return found;
}

// Owns one UIA client + root + walker for the duration of a call.
struct UiaSession {
    UiaComScope com;
    IUIAutomation *           uia    = nullptr;
    IUIAutomationTreeWalker * walker = nullptr;
    IUIAutomationElement *    root   = nullptr;
    std::string               error;

    ~UiaSession() {
        if (root)   root->Release();
        if (walker) walker->Release();
        if (uia)    uia->Release();
    }

    bool open() {
        if (!com.ok) {
            error = "CoInitializeEx failed";
            return false;
        }
        if (FAILED(CoCreateInstance(CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
                IID_IUIAutomation, reinterpret_cast<void **>(&uia))) || !uia) {
            error = "CoCreateInstance(CUIAutomation) failed";
            return false;
        }
        if (FAILED(uia->GetRootElement(&root)) || !root) {
            error = "UIA GetRootElement failed";
            return false;
        }
        if (FAILED(uia->get_ControlViewWalker(&walker)) || !walker) {
            error = "UIA get_ControlViewWalker failed";
            return false;
        }
        return true;
    }

    // Lane D - identity of the scoped window actually walked (empty when
    // unscoped); filled by find() when a window selector resolves.
    std::string scoped_title;
    std::string scoped_hwnd;
    int         scoped_pid = 0;

    IUIAutomationElement * find(const UiaElementQuery & query, int & visited, std::string & find_error) {
        find_error.clear();
        scoped_title.clear();
        scoped_hwnd.clear();
        scoped_pid = 0;
        IUIAutomationElement * walk_root = root;
        ResolvedUiaWindow resolved;
        std::string resolve_error;
        const bool scoped = query.window.has_any();
        if (scoped && !resolve_uia_window_element(walker, root, query.window, resolved, resolve_error)) {
            find_error = resolve_error;
            return nullptr;
        }
        if (scoped) {
            walk_root = resolved.el;
            scoped_title = resolved.title;
            scoped_hwnd = resolved.hwnd;
            scoped_pid = resolved.pid;
        }
        IUIAutomationElement * found = uia_find_matching(
            walker, walk_root, query,
            std::clamp(query.max_depth, 0, 12),
            std::clamp(query.max_nodes, 1, scoped ? 8192 : 1024), visited);
        if (scoped && resolved.el) resolved.el->Release();
        return found;
    }
};

} // namespace
#endif

UiaElementResult PhysicalController::find_uia_element(const UiaElementQuery & query) {
    UiaElementResult res;
    const auto dec = broker_.authorize(ActionClass::ScreenCapture, "uia_find");
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) query;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    UiaSession session;
    if (!session.open()) {
        res.error = session.error;
        return res;
    }
    int visited = 0;
    std::string find_error;
    IUIAutomationElement * el = session.find(query, visited, find_error);
    res.nodes_visited = size_t(visited);
    res.window_title = session.scoped_title;
    res.window_hwnd = session.scoped_hwnd;
    res.window_pid = session.scoped_pid;
    res.ok = find_error.empty();
    if (!el) {
        res.error = find_error.empty() ? "no element matched" : find_error;
        return res;
    }
    res.found   = true;
    res.element = uia_describe_element(el);
    el->Release();
    return res;
#endif
}

HidActionResult PhysicalController::invoke_uia_element(const UiaElementQuery & query) {
    HidActionResult res;
    const auto dec = broker_.authorize(ActionClass::HidInput, "uia_invoke");
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) query;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    UiaSession session;
    if (!session.open()) {
        res.error = session.error;
        return res;
    }
    int visited = 0;
    std::string find_error;
    IUIAutomationElement * el = session.find(query, visited, find_error);
    if (!el) {
        res.error = find_error.empty() ? "no element matched" : find_error;
        return res;
    }
    IUIAutomationInvokePattern * invoke = nullptr;
    if (FAILED(el->GetCurrentPatternAs(UIA_InvokePatternId, IID_IUIAutomationInvokePattern,
            reinterpret_cast<void **>(&invoke))) || !invoke) {
        res.error = "element does not support the Invoke pattern";
        el->Release();
        return res;
    }
    const HRESULT hr = invoke->Invoke();
    res.ok = SUCCEEDED(hr);
    res.events_planned_or_sent = res.ok ? 1 : 0;
    if (!res.ok) res.error = "IInvokePattern::Invoke failed";
    invoke->Release();
    el->Release();
    return res;
#endif
}

HidActionResult PhysicalController::set_uia_element_value(const UiaElementQuery & query, const std::string & value) {
    HidActionResult res;
    const auto dec = broker_.authorize(ActionClass::HidInput, "uia_set_value");
    if (!dec.allowed) {
        res.error = dec.reason;
        return res;
    }
#if !defined(_WIN32)
    (void) query;
    (void) value;
    res.error = "Windows UI Automation requires Windows";
    return res;
#else
    UiaSession session;
    if (!session.open()) {
        res.error = session.error;
        return res;
    }
    int visited = 0;
    std::string find_error;
    IUIAutomationElement * el = session.find(query, visited, find_error);
    if (!el) {
        res.error = find_error.empty() ? "no element matched" : find_error;
        return res;
    }
    IUIAutomationValuePattern * vp = nullptr;
    if (FAILED(el->GetCurrentPatternAs(UIA_ValuePatternId, IID_IUIAutomationValuePattern,
            reinterpret_cast<void **>(&vp))) || !vp) {
        res.error = "element does not support the Value pattern";
        el->Release();
        return res;
    }
    const std::wstring wide = utf8_to_wide(value);
    BSTR bstr = SysAllocStringLen(wide.data(), static_cast<UINT>(wide.size()));
    const HRESULT hr = vp->SetValue(bstr);
    SysFreeString(bstr);
    res.ok = SUCCEEDED(hr);
    res.events_planned_or_sent = res.ok ? 1 : 0;
    if (!res.ok) res.error = "IValuePattern::SetValue failed";
    vp->Release();
    el->Release();
    return res;
#endif
}

std::string uia_control_type_name(int control_type) {
    switch (control_type) {
        case 50000: return "Button";
        case 50001: return "Calendar";
        case 50002: return "CheckBox";
        case 50003: return "ComboBox";
        case 50004: return "Edit";
        case 50005: return "Hyperlink";
        case 50006: return "Image";
        case 50007: return "ListItem";
        case 50008: return "List";
        case 50009: return "Menu";
        case 50010: return "MenuBar";
        case 50011: return "MenuItem";
        case 50012: return "ProgressBar";
        case 50013: return "RadioButton";
        case 50014: return "ScrollBar";
        case 50015: return "Slider";
        case 50016: return "Spinner";
        case 50017: return "StatusBar";
        case 50018: return "Tab";
        case 50019: return "TabItem";
        case 50020: return "Text";
        case 50021: return "ToolBar";
        case 50022: return "ToolTip";
        case 50023: return "Tree";
        case 50024: return "TreeItem";
        case 50025: return "Custom";
        case 50026: return "Group";
        case 50027: return "Thumb";
        case 50028: return "DataGrid";
        case 50029: return "DataItem";
        case 50030: return "Document";
        case 50031: return "SplitButton";
        case 50032: return "Window";
        case 50033: return "Pane";
        case 50034: return "Header";
        case 50035: return "HeaderItem";
        case 50036: return "Table";
        case 50037: return "TitleBar";
        case 50038: return "Separator";
        case 50039: return "SemanticZoom";
        case 50040: return "AppBar";
        default: return control_type > 0 ? "Control" + std::to_string(control_type) : "Unknown";
    }
}

namespace {

bool uia_role_is_interactive(const std::string & role) {
    static const char * kRoles[] = {
        "Button", "CheckBox", "ComboBox", "Edit", "Hyperlink", "ListItem",
        "MenuItem", "RadioButton", "ScrollBar", "Slider", "Spinner", "TabItem",
        "TreeItem", "DataItem", "SplitButton", "HeaderItem", "Thumb",
    };
    for (const char * r : kRoles) {
        if (role == r) return true;
    }
    return false;
}

std::string uia_escape_field(const std::string & s, size_t max_len = 120) {
    std::string clipped = s.size() > max_len ? s.substr(0, max_len - 3) + "..." : s;
    std::string out;
    out.reserve(clipped.size());
    for (char c : clipped) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n' || c == '\r' || c == '\t') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void uia_append_compact(const nlohmann::json & node, int depth, size_t & emitted, std::string & out) {
    if (!node.is_object()) return;
    const std::string role = uia_control_type_name(node.value("control_type", 0));
    const std::string name = node.value("name", std::string());
    const std::string aid  = node.value("automation_id", std::string());
    const bool interactive = uia_role_is_interactive(role);
    const bool has_children = node.contains("children") && node["children"].is_array() && !node["children"].empty();

    // Anonymous structural leaves carry no information for the model.
    const bool skip_line = name.empty() && !interactive && !has_children;
    if (!skip_line) {
        std::string line(static_cast<size_t>(depth) * 2, ' ');
        line += role;
        if (!name.empty()) line += " \"" + uia_escape_field(name) + "\"";
        if (!aid.empty()) line += " #" + uia_escape_field(aid, 64);
        if (interactive && node.contains("bounding_rect") && node["bounding_rect"].is_object()) {
            const auto & r = node["bounding_rect"];
            const int64_t left = r.value("left", 0), top = r.value("top", 0);
            const int64_t right = r.value("right", 0), bottom = r.value("bottom", 0);
            if (right > left && bottom > top) {
                line += " @" + std::to_string(left) + "," + std::to_string(top) +
                        " " + std::to_string(right - left) + "x" + std::to_string(bottom - top);
            }
        }
        out += line;
        out += '\n';
        ++emitted;
    }
    if (has_children) {
        for (const auto & child : node["children"]) {
            uia_append_compact(child, depth + 1, emitted, out);
        }
    }
}

} // namespace

std::string uia_tree_to_compact_text(const nlohmann::json & tree, size_t max_chars) {
    std::string out;
    if (tree.is_null() || !tree.is_object()) return out;
    size_t emitted = 0;
    uia_append_compact(tree, 0, emitted, out);
    if (out.size() <= max_chars) return out;
    const std::string marker = "\n... [uia text truncated]";
    if (max_chars <= marker.size()) return marker.substr(0, max_chars);
    return out.substr(0, max_chars - marker.size()) + marker;
}

namespace {

std::string html_decode_entities(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] != '&') {
            out.push_back(in[i]);
            continue;
        }
        const size_t semi = in.find(';', i + 1);
        if (semi == std::string::npos || semi - i > 10) {
            out.push_back('&');
            continue;
        }
        const std::string ent = in.substr(i + 1, semi - i - 1);
        if (ent == "amp") out.push_back('&');
        else if (ent == "lt") out.push_back('<');
        else if (ent == "gt") out.push_back('>');
        else if (ent == "quot") out.push_back('"');
        else if (ent == "apos" || ent == "#39") out.push_back('\'');
        else if (ent == "nbsp") out.push_back(' ');
        else if (ent == "#x2F" || ent == "#47") out.push_back('/');
        else out += in.substr(i, semi - i + 1);
        i = semi;
    }
    return out;
}

std::string html_attribute(const std::string & tag_body, const std::string & name) {
    const std::string lower = to_lower(tag_body);
    size_t pos = 0;
    while ((pos = lower.find(name, pos)) != std::string::npos) {
        const bool boundary = pos == 0 || std::isspace(static_cast<unsigned char>(lower[pos - 1]));
        size_t after = pos + name.size();
        while (after < lower.size() && std::isspace(static_cast<unsigned char>(lower[after]))) ++after;
        if (boundary && after < lower.size() && lower[after] == '=') {
            ++after;
            while (after < lower.size() && std::isspace(static_cast<unsigned char>(lower[after]))) ++after;
            if (after < lower.size() && (lower[after] == '"' || lower[after] == '\'')) {
                const char quote = lower[after];
                const size_t close = tag_body.find(quote, after + 1);
                if (close != std::string::npos) return tag_body.substr(after + 1, close - after - 1);
            } else {
                size_t close = after;
                while (close < tag_body.size() && !std::isspace(static_cast<unsigned char>(tag_body[close])) &&
                        tag_body[close] != '/') {
                    ++close;
                }
                return tag_body.substr(after, close - after);
            }
        }
        pos = after;
    }
    return {};
}

} // namespace

std::string html_to_markdown(const std::string & html, size_t max_chars) {
    std::string out;
    int pending_break = 0; // 0 none, 1 newline, 2 blank line
    int list_depth = 0;
    bool in_pre = false;
    bool need_space = false;
    std::string link_href;

    auto flush_break = [&]() {
        if (pending_break <= 0) return;
        if (!out.empty()) {
            if (out.back() != '\n') out.push_back('\n');
            if (pending_break > 1 && (out.size() < 2 || out[out.size() - 2] != '\n')) out.push_back('\n');
        }
        pending_break = 0;
    };
    auto block = [&](int level) {
        if (level > pending_break) pending_break = level;
    };
    auto append_text = [&](const std::string & raw) {
        if (in_pre) {
            out += raw;
            return;
        }
        std::string collapsed;
        bool ws = need_space;
        for (char c : raw) {
            if (std::isspace(static_cast<unsigned char>(c))) {
                ws = true;
                continue;
            }
            if (ws) {
                collapsed.push_back(' ');
                ws = false;
            }
            collapsed.push_back(c);
        }
        need_space = ws;
        if (collapsed.empty()) return;
        flush_break();
        if (!collapsed.empty() && collapsed.front() == ' ' &&
                (out.empty() || out.back() == '\n' || out.back() == ' ')) {
            collapsed.erase(collapsed.begin());
        }
        out += collapsed;
    };
    // Inline markdown markers keep a pending inter-word space in front of them.
    auto emit_marker = [&](const std::string & marker) {
        flush_break();
        if (need_space && !out.empty() && out.back() != '\n' && out.back() != ' ') out.push_back(' ');
        need_space = false;
        out += marker;
    };

    size_t i = 0;
    while (i < html.size()) {
        const char c = html[i];
        if (c != '<') {
            const size_t next = html.find('<', i);
            append_text(html_decode_entities(html.substr(i, next == std::string::npos ? std::string::npos : next - i)));
            i = next == std::string::npos ? html.size() : next;
            continue;
        }
        const size_t end = html.find('>', i);
        if (end == std::string::npos) break;
        std::string body = html.substr(i + 1, end - i - 1);
        i = end + 1;

        if (body.rfind("!--", 0) == 0) {
            const size_t close = html.find("-->", i);
            i = close == std::string::npos ? html.size() : close + 3;
            continue;
        }
        const bool closing = !body.empty() && body.front() == '/';
        if (closing) body.erase(0, 1);
        if (!body.empty() && body.back() == '/') body.pop_back();
        size_t name_end = 0;
        while (name_end < body.size() &&
                (std::isalnum(static_cast<unsigned char>(body[name_end])) || body[name_end] == '!')) {
            ++name_end;
        }
        const std::string name = to_lower(body.substr(0, name_end));
        if (name.empty() || name[0] == '!') continue;

        if (!closing && (name == "script" || name == "style" || name == "noscript" || name == "svg" || name == "template")) {
            const std::string lower_rest = to_lower(html.substr(i));
            const size_t close = lower_rest.find("</" + name);
            if (close == std::string::npos) {
                i = html.size();
            } else {
                const size_t gt = html.find('>', i + close);
                i = gt == std::string::npos ? html.size() : gt + 1;
            }
            continue;
        }

        if (name == "br") {
            block(1);
        } else if (name == "hr") {
            block(2);
            flush_break();
            out += "---";
            block(2);
        } else if (name.size() == 2 && name[0] == 'h' && name[1] >= '1' && name[1] <= '6') {
            if (closing) {
                block(2);
            } else {
                block(2);
                flush_break();
                out.append(static_cast<size_t>(name[1] - '0'), '#');
                out.push_back(' ');
                need_space = false;
            }
        } else if (name == "p" || name == "div" || name == "section" || name == "article" ||
                name == "header" || name == "footer" || name == "main" || name == "nav" ||
                name == "aside" || name == "blockquote" || name == "table" || name == "dl" ||
                name == "figure" || name == "form" || name == "body" || name == "html") {
            block(2);
        } else if (name == "tr") {
            if (closing) {
                out += " |";
                block(1);
            } else {
                block(1);
            }
        } else if (name == "td" || name == "th") {
            if (!closing) {
                flush_break();
                out += "| ";
                need_space = false;
            }
        } else if (name == "ul" || name == "ol") {
            if (closing) {
                if (list_depth > 0) --list_depth;
                block(2);
            } else {
                block(2);
                ++list_depth;
            }
        } else if (name == "li") {
            if (closing) {
                block(1);
            } else {
                block(1);
                flush_break();
                out.append(static_cast<size_t>(list_depth > 0 ? list_depth - 1 : 0) * 2, ' ');
                out += "- ";
                need_space = false;
            }
        } else if (name == "pre") {
            if (closing) {
                out += "\n```";
                in_pre = false;
                block(2);
            } else {
                block(2);
                flush_break();
                out += "```\n";
                in_pre = true;
            }
        } else if (name == "code") {
            if (!in_pre) {
                emit_marker("`");
            }
        } else if (name == "a") {
            if (closing) {
                if (!link_href.empty()) out += "](" + link_href + ")";
                link_href.clear();
            } else {
                link_href = html_attribute(body, "href");
                if (!link_href.empty()) emit_marker("[");
            }
        } else if (name == "strong" || name == "b") {
            if (!in_pre) emit_marker("**");
        } else if (name == "em" || name == "i") {
            if (!in_pre) emit_marker("*");
        } else if (name == "img" && !closing) {
            const std::string alt = html_attribute(body, "alt");
            const std::string src = html_attribute(body, "src");
            append_text("![" + alt + "]");
            if (!src.empty()) {
                flush_break();
                out += "(" + src + ")";
            }
        }
    }

    // Normalize: rtrim every line, collapse blank runs, trim the ends.
    std::string cleaned;
    {
        size_t line_start = 0;
        int blank_run = 0;
        while (line_start <= out.size()) {
            size_t line_end = out.find('\n', line_start);
            if (line_end == std::string::npos) line_end = out.size();
            std::string line = out.substr(line_start, line_end - line_start);
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.pop_back();
            if (line.empty()) {
                if (!cleaned.empty() && ++blank_run <= 1) cleaned.push_back('\n');
            } else {
                blank_run = 0;
                cleaned += line;
                cleaned.push_back('\n');
            }
            if (line_end == out.size()) break;
            line_start = line_end + 1;
        }
        while (!cleaned.empty() && cleaned.back() == '\n') cleaned.pop_back();
    }
    if (cleaned.size() <= max_chars) return cleaned;
    const std::string marker = "\n... [dom truncated]";
    if (max_chars <= marker.size()) return marker.substr(0, max_chars);
    return cleaned.substr(0, max_chars - marker.size()) + marker;
}

// -----------------------------------------------------------------------------
// TrainingFlywheel & AdaptiveCascadeRouter
// -----------------------------------------------------------------------------

bool TrainingFlywheel::log_sharegpt(const std::string & jsonl_path, const TrajectoryRecord & rec, std::string * err_out) {
    nlohmann::json conv = nlohmann::json::array();
    conv.push_back({{"from", "human"}, {"value", rec.prompt}});
    if (!rec.tool_calls.empty()) {
        conv.push_back({{"from", "function_call"}, {"value", rec.tool_calls.dump()}});
    }
    if (!rec.tool_results.empty()) {
        conv.push_back({{"from", "observation"}, {"value", rec.tool_results.dump()}});
    }
    conv.push_back({{"from", "gpt"}, {"value", rec.chosen_output}});

    nlohmann::json row = {
        {"task_id", rec.task_id},
        {"verified", rec.verified},
        {"timestamp_ms", rec.timestamp_ms ? rec.timestamp_ms : now_epoch_ms()},
        {"conversations", conv}
    };

    std::ofstream ofs(jsonl_path, std::ios::app | std::ios::binary);
    if (!ofs) {
        if (err_out) *err_out = "failed opening ShareGPT JSONL: " + jsonl_path;
        return false;
    }
    ofs << row.dump() << "\n";
    return static_cast<bool>(ofs);
}

bool TrainingFlywheel::log_dpo(const std::string & jsonl_path, const TrajectoryRecord & rec, std::string * err_out) {
    if (!rec.verified || rec.chosen_output.empty() || rec.rejected_output.empty()) {
        if (err_out) *err_out = "DPO record requires verified=true and non-empty chosen/rejected";
        return false;
    }
    nlohmann::json row = {
        {"task_id", rec.task_id},
        {"prompt", rec.prompt},
        {"chosen", rec.chosen_output},
        {"rejected", rec.rejected_output},
        {"timestamp_ms", rec.timestamp_ms ? rec.timestamp_ms : now_epoch_ms()}
    };
    std::ofstream ofs(jsonl_path, std::ios::app | std::ios::binary);
    if (!ofs) {
        if (err_out) *err_out = "failed opening DPO JSONL: " + jsonl_path;
        return false;
    }
    ofs << row.dump() << "\n";
    return static_cast<bool>(ofs);
}

void AdaptiveCascadeRouter::record_observation(
    const std::string & task_class,
    const std::string & model_tier,
    double latency_ms,
    double accuracy_score) {
    std::lock_guard<std::mutex> lock(mu_);
    auto & st = table_[{task_class, model_tier}];
    if (st.sample_count == 0) {
        st.ema_latency_ms = latency_ms;
        st.ema_accuracy = accuracy_score;
    } else {
        constexpr double alpha = 0.25;
        st.ema_latency_ms = alpha * latency_ms + (1.0 - alpha) * st.ema_latency_ms;
        st.ema_accuracy   = alpha * accuracy_score + (1.0 - alpha) * st.ema_accuracy;
    }
    ++st.sample_count;
}

void AdaptiveCascadeRouter::record_latency(
    const std::string & task_class,
    const std::string & model_tier,
    double latency_ms) {
    std::lock_guard<std::mutex> lock(mu_);
    auto & st = table_[{task_class, model_tier}];
    if (st.sample_count == 0) {
        st.ema_latency_ms = latency_ms;
    } else {
        constexpr double alpha = 0.25;
        st.ema_latency_ms = alpha * latency_ms + (1.0 - alpha) * st.ema_latency_ms;
    }
    ++st.sample_count;
}

std::string AdaptiveCascadeRouter::select_tier(
    const std::string & task_class,
    double min_accuracy,
    double max_latency_ms) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string best_tier;
    double best_lat = 1e18;
    std::string fallback_tier;
    double fallback_acc = -1.0;

    for (const auto & kv : table_) {
        if (kv.first.first != task_class) continue;
        const auto & st = kv.second;
        if (st.ema_accuracy >= min_accuracy && st.ema_latency_ms <= max_latency_ms) {
            if (st.ema_latency_ms < best_lat) {
                best_lat = st.ema_latency_ms;
                best_tier = kv.first.second;
            }
        }
        if (st.ema_accuracy > fallback_acc) {
            fallback_acc = st.ema_accuracy;
            fallback_tier = kv.first.second;
        }
    }
    return best_tier.empty() ? fallback_tier : best_tier;
}

CascadeStats AdaptiveCascadeRouter::get_stats(const std::string & task_class, const std::string & model_tier) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = table_.find({task_class, model_tier});
    return (it == table_.end()) ? CascadeStats{} : it->second;
}

GreenLlmAdvice AdaptiveCascadeRouter::advise_green_llm(const GreenLlmTelemetry & t) {
    GreenLlmAdvice adv;
    double vram_ratio = (t.vram_budget_mb > 0)
        ? (static_cast<double>(t.vram_used_mb) / static_cast<double>(t.vram_budget_mb))
        : 0.0;

    if (t.gpu_temp_c >= 88.0 || vram_ratio > 0.94) {
        adv.recommended_batch_cap = 128;
        adv.clock_profile = "eco_thermal_cap";
        adv.throttle_recommended = true;
        adv.reason = "thermal or VRAM headroom critical";
        return adv;
    }
    if (t.phase == InferencePhase::Prefill) {
        adv.recommended_batch_cap = (t.gpu_temp_c < 78.0) ? 512 : 256;
        adv.clock_profile = "compute_prefill_peak";
        adv.throttle_recommended = false;
        adv.reason = "prefill phase favors compute throughput";
    } else if (t.phase == InferencePhase::Decode) {
        adv.recommended_batch_cap = 64;
        adv.clock_profile = "memory_bw_efficient";
        adv.throttle_recommended = false;
        adv.reason = "decode phase is memory-bandwidth bound; cap sclk waste";
    } else {
        adv.recommended_batch_cap = 128;
        adv.clock_profile = "idle_low_power";
        adv.throttle_recommended = false;
        adv.reason = "idle phase power saving";
    }
    return adv;
}

} // namespace server_os_ipc

#if defined(_MSC_VER)
#    pragma warning(pop)
#endif
