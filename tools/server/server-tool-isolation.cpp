#include "server-tool-isolation.h"
#include <stdexcept>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define NOMINMAX
#include <windows.h>
#include <userenv.h>
#include <aclapi.h>
#include <sddl.h>
#include <objbase.h>
#include "server-tool-isolation-proof.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "userenv.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "ole32.lib")
#endif

namespace server_tool_isolation {
namespace {
struct handle {
    HANDLE h = nullptr;
    ~handle() { reset(); }
    void reset(HANDLE v = nullptr) { if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h); h = v; }
    handle() = default;
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
};
void check(bool value, const char * what) {
    if (!value) throw std::runtime_error(std::string(what) + " (Windows error " + std::to_string(GetLastError()) + ")");
}
std::wstring wide(const std::string & s) {
    if (s.find('\0') != std::string::npos) throw std::runtime_error("embedded NUL");
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    check(n > 0, "UTF-8 path/argument");
    std::wstring r(n, 0);
    check(MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &r[0], n) == n, "UTF-8 conversion");
    return r;
}
std::string narrow(const std::wstring & s) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0, nullptr, nullptr);
    check(n > 0, "UTF-16 conversion");
    std::string r(n, 0);
    check(WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, s.data(), (int) s.size(), &r[0], n, nullptr, nullptr) == n, "UTF-16 conversion");
    return r;
}
std::wstring path(const std::string & s) {
    auto p = wide(s);
    std::replace(p.begin(), p.end(), L'/', L'\\');
    if (p.size() < 4 || p[1] != L':' || p[2] != L'\\' || p.find(L':', 2) != std::wstring::npos || p.find(L"\\\\") != std::wstring::npos)
        throw std::runtime_error("expected absolute local drive path");
    std::vector<wchar_t> buffer(32768);
    DWORD n = GetFullPathNameW(p.c_str(), (DWORD) buffer.size(), buffer.data(), nullptr);
    check(n && n < buffer.size(), "canonical path");
    p.assign(buffer.data(), n);
    while (p.size() > 3 && p.back() == L'\\') p.pop_back();
    // Reject reparses in *every* ancestor, including the root and file itself.
    for (size_t end = 3;;) {
        auto part = p.substr(0, end);
        DWORD attrs = GetFileAttributesW(part.c_str());
        check(attrs != INVALID_FILE_ATTRIBUTES, "path must exist");
        if (attrs & FILE_ATTRIBUTE_REPARSE_POINT) throw std::runtime_error("reparse point refused");
        if (end == p.size()) break;
        end = p.find(L'\\', end + 1);
        if (end == std::wstring::npos) end = p.size();
    }
    return p;
}
bool within(const std::wstring & p, const std::wstring & root) {
    return p.size() >= root.size() && CompareStringOrdinal(p.data(), (int) root.size(), root.data(), (int) root.size(), TRUE) == CSTR_EQUAL &&
        (p.size() == root.size() || p[root.size()] == L'\\');
}
bool directory(const std::wstring & p) { return (GetFileAttributesW(p.c_str()) & FILE_ATTRIBUTE_DIRECTORY) != 0; }
uint64_t root_hash(const std::wstring & root) {
    uint64_t hash = 1469598103934665603ULL;
    for (wchar_t c : root) { hash ^= (uint16_t) towlower(c); hash *= 1099511628211ULL; }
    return hash;
}
std::wstring root_object(const std::wstring & root, const wchar_t * prefix) {
    return std::wstring(L"Local\\BeeToolPrivate") + prefix + L"." + std::to_wstring(root_hash(root));
}
std::wstring profile_name(const std::wstring & root) { return L"BeeTool.PrivateRoot." + std::to_wstring(root_hash(root)); }
void acquire_root(handle & guard, const std::wstring & root) {
    auto name = root_object(root, L"Root");
    guard.h = CreateMutexW(nullptr, FALSE, name.c_str());
    check(guard.h != nullptr, "private root concurrency guard");
    if (GetLastError() == ERROR_ALREADY_EXISTS) throw std::runtime_error("private root is already in use");
}
std::wstring quote(const std::wstring & s) {
    std::wstring r = L"\"";
    size_t backslashes = 0;
    for (wchar_t c : s) {
        if (c == L'\\') { ++backslashes; continue; }
        r.append(backslashes * (c == L'"' ? 2 : 1), L'\\'); backslashes = 0;
        if (c == L'"') r += L'\\';
        r += c;
    }
    r.append(backslashes * 2, L'\\');
    return r + L'"';
}
std::vector<unsigned char> token_info(HANDLE token, TOKEN_INFORMATION_CLASS cls) {
    // Some fixed-size token classes do not implement the NULL sizing probe.
    if (cls == TokenIsAppContainer || cls == TokenIsLessPrivilegedAppContainer) {
        std::vector<unsigned char> data(sizeof(DWORD)); DWORD returned = 0;
        check(GetTokenInformation(token, cls, data.data(), (DWORD) data.size(), &returned) != 0 && returned == sizeof(DWORD), "fixed-size token query");
        return data;
    }
    DWORD size = 0;
    GetTokenInformation(token, cls, nullptr, 0, &size);
    if (!size) throw std::runtime_error("token query size class " + std::to_string((int) cls) + " (Windows error " + std::to_string(GetLastError()) + ")");
    std::vector<unsigned char> data(size);
    check(GetTokenInformation(token, cls, data.data(), size, &size) != 0, "token query");
    return data;
}
struct profile {
    std::wstring name;
    PSID sid = nullptr;
    ~profile() { if (sid) { FreeSid(sid); DeleteAppContainerProfile(name.c_str()); } }
};
struct attributes {
    std::vector<unsigned char> memory;
    LPPROC_THREAD_ATTRIBUTE_LIST list = nullptr;
    ~attributes() { if (list) DeleteProcThreadAttributeList(list); }
    void init() {
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 4, 0, &size);
        check(size != 0, "attribute allocation");
        memory.resize(size);
        auto p = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(memory.data());
        check(InitializeProcThreadAttributeList(p, 4, 0, &size) != 0, "attribute initialization");
        list = p;
    }
    void set(DWORD_PTR key, void * value, SIZE_T size) { check(UpdateProcThreadAttribute(list, 0, key, value, size, nullptr, nullptr) != 0, "required process attribute"); }
};
void acl(const std::wstring & p, PSID user, PSID package, DWORD access) {
    // Protected DACL: no inherited Everyone/Users/ALL APPLICATION PACKAGES ACEs.
    BYTE system[SECURITY_MAX_SID_SIZE], admins[SECURITY_MAX_SID_SIZE];
    DWORD n = sizeof(system), m = sizeof(admins);
    check(CreateWellKnownSid(WinLocalSystemSid, nullptr, system, &n) != 0, "system SID");
    check(CreateWellKnownSid(WinBuiltinAdministratorsSid, nullptr, admins, &m) != 0, "admin SID");
    EXPLICIT_ACCESSW entries[4] = {};
    PSID sids[] = {user, system, admins, package};
    for (int i = 0; i < 4; ++i) {
        entries[i].grfAccessPermissions = i == 3 ? access : FILE_ALL_ACCESS;
        entries[i].grfAccessMode = SET_ACCESS;
        entries[i].grfInheritance = i == 3 ? NO_INHERITANCE : SUB_CONTAINERS_AND_OBJECTS_INHERIT;
        entries[i].Trustee.TrusteeForm = TRUSTEE_IS_SID;
        entries[i].Trustee.TrusteeType = TRUSTEE_IS_UNKNOWN;
        entries[i].Trustee.ptstrName = reinterpret_cast<LPWSTR>(sids[i]);
    }
    // Writable directories need inheritable package rights for newly created output.
    if (directory(p) && (access & FILE_WRITE_DATA)) entries[3].grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
    PACL dacl = nullptr;
    DWORD status = SetEntriesInAclW(4, entries, nullptr, &dacl);
    if (status != ERROR_SUCCESS) { SetLastError(status); check(false, "private DACL build"); }
    status = SetNamedSecurityInfoW(const_cast<LPWSTR>(p.c_str()), SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, nullptr, nullptr, dacl, nullptr);
    LocalFree(dacl);
    if (status != ERROR_SUCCESS) { SetLastError(status); check(false, "private DACL application"); }
    // Only writable outputs receive low integrity. Marking executable images
    // low also changes Windows' image-launch behavior and breaks LLVM startup.
    // Medium read-only inputs remain readable/executable by the low token.
    PSECURITY_DESCRIPTOR label = nullptr;
    const wchar_t * label_sddl = (access & FILE_WRITE_DATA) ? L"S:(ML;;NW;;;LW)" : L"S:(ML;;NW;;;ME)";
    check(ConvertStringSecurityDescriptorToSecurityDescriptorW(label_sddl, SDDL_REVISION_1, &label, nullptr) != 0, "integrity descriptor");
    PACL sacl = nullptr; BOOL present = FALSE, def = FALSE;
    BOOL got = GetSecurityDescriptorSacl(label, &present, &sacl, &def);
    status = got && present ? SetNamedSecurityInfoW(const_cast<LPWSTR>(p.c_str()), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, sacl) : ERROR_INVALID_SECURITY_DESCR;
    LocalFree(label);
    if (status != ERROR_SUCCESS) { SetLastError(status); check(false, "private low integrity label"); }
}
void pipe(handle & read, handle & write) {
    SECURITY_ATTRIBUTES sa = {sizeof(sa), nullptr, TRUE};
    check(CreatePipe(&read.h, &write.h, &sa, 0) != 0, "stdio pipe");
}
bool drain(HANDLE h, std::string & output, uint64_t & total, uint64_t maximum) {
    DWORD available = 0;
    if (!PeekNamedPipe(h, nullptr, 0, nullptr, &available, nullptr)) {
        check(GetLastError() == ERROR_BROKEN_PIPE, "stdio inspection"); return true;
    }
    if (!available) return true;
    char buffer[8192]; DWORD read = 0;
    check(ReadFile(h, buffer, std::min<DWORD>(available, sizeof(buffer)), &read, nullptr) != 0, "stdio read");
    size_t keep = (size_t) std::min<uint64_t>(read, maximum - total);
    output.append(buffer, keep); total += keep;
    return keep == read;
}
} // namespace

Result run(const Request & r) {
    Result result;
    result.receipt = {{"backend", "windows-lpac"}, {"attested", false}};
    profile sandbox;
    handle job, process, thread, token, parent_token, root_guard;
    handle in_read, in_write, out_read, out_write, err_read, err_write;
    std::thread writer;
    try {
        if (!r.limits.timeout_ms || !r.limits.max_processes || !r.limits.max_memory_bytes || !r.limits.max_output_bytes || r.input.size() > 1024 * 1024)
            throw std::runtime_error("invalid isolation limits or input exceeds 1 MiB");
        const auto root = path(r.private_root), exe = path(r.exe), cwd = path(r.cwd);
        if (root.size() <= 3 || !directory(root) || !within(exe, root) || !within(cwd, root) || directory(exe) || !directory(cwd))
            throw std::runtime_error("executable and working directory must be in a dedicated private root");
        acquire_root(root_guard, root);
        std::vector<std::wstring> reads, writes, paths = {root};
        for (const auto & s : r.read_only_paths) { auto p = path(s); if (!within(p, root)) throw std::runtime_error("read grant outside private root"); reads.push_back(p); }
        for (const auto & s : r.writable_paths) { auto p = path(s); if (!within(p, root) || p == root) throw std::runtime_error("write grant outside private subtree"); writes.push_back(p); }
        auto covered = [](const std::wstring & p, const std::vector<std::wstring> & grants) {
            for (const auto & g : grants) if (p == g || (directory(g) && within(p, g))) return true;
            return false;
        };
        if (!covered(exe, reads) || covered(exe, writes)) throw std::runtime_error("executable must have read-only grant");
        for (const auto & entry : std::filesystem::recursive_directory_iterator(root)) {
            auto p = path(narrow(entry.path().wstring()));
            if (!directory(p)) {
                handle file;
                file.h = CreateFileW(p.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                check(file.h != INVALID_HANDLE_VALUE, "staged file inspection");
                BY_HANDLE_FILE_INFORMATION info = {};
                check(GetFileInformationByHandle(file.h, &info) != 0, "staged file identity");
                if (info.nNumberOfLinks != 1) throw std::runtime_error("hard-linked staged file refused");
            }
            paths.push_back(p);
        }
        sandbox.name = profile_name(root);
        HRESULT hr = CreateAppContainerProfile(sandbox.name.c_str(), L"Bee isolated CPU tool", L"Private transient tool worker", nullptr, 0, &sandbox.sid);
        if (FAILED(hr)) throw std::runtime_error("CreateAppContainerProfile failed: " + std::to_string((uint32_t) hr));
        result.receipt["private_profile_name"] = narrow(sandbox.name);
        check(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &parent_token.h) != 0, "parent token");
        auto user_data = token_info(parent_token.h, TokenUser);
        auto user = reinterpret_cast<TOKEN_USER *>(user_data.data())->User.Sid;
        for (const auto & p : paths) {
            DWORD rights = FILE_TRAVERSE | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE;
            // Windows GetLongPathName expands short child names by enumerating
            // their parent. Root listing reveals staged names, never file data;
            // no inheritance or rights on unlisted descendants are granted.
            if (p == root) rights |= FILE_LIST_DIRECTORY;
            if (covered(p, reads)) rights |= FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
            if (covered(p, writes)) rights |= FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE | DELETE | FILE_DELETE_CHILD;
            acl(p, user, sandbox.sid, rights);
        }
        auto job_name = root_object(root, L"Job");
        job.h = CreateJobObjectW(nullptr, job_name.c_str()); check(job.h != nullptr, "private named job");
        if (GetLastError() == ERROR_ALREADY_EXISTS) {
            job.reset(); // Never change or terminate an un-recovered existing job.
            throw std::runtime_error("prior named isolation job requires recovery");
        }
        result.receipt["job_name"] = narrow(job_name);
        result.receipt["admission_policy"] = "creation-time-job-list-v1";
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
        limits.BasicLimitInformation.ActiveProcessLimit = r.limits.max_processes;
        limits.JobMemoryLimit = (SIZE_T) r.limits.max_memory_bytes;
        if ((uint64_t) limits.JobMemoryLimit != r.limits.max_memory_bytes) throw std::runtime_error("memory limit cannot be represented");
        check(SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) != 0, "mandatory job limits");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION actual = {};
        check(QueryInformationJobObject(job.h, JobObjectExtendedLimitInformation, &actual, sizeof(actual), nullptr) != 0, "job limits attestation");
        if (actual.BasicLimitInformation.LimitFlags != limits.BasicLimitInformation.LimitFlags || actual.BasicLimitInformation.ActiveProcessLimit != r.limits.max_processes || actual.JobMemoryLimit != limits.JobMemoryLimit)
            throw std::runtime_error("mandatory job limits mismatch");
        pipe(in_read, in_write); pipe(out_read, out_write); pipe(err_read, err_write);
        for (HANDLE h : {in_write.h, out_read.h, err_read.h}) check(SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0) != 0, "parent stdio inheritance");
        attributes attr; attr.init();
        SECURITY_CAPABILITIES caps = {}; caps.AppContainerSid = sandbox.sid;
        DWORD policy = PROCESS_CREATION_ALL_APPLICATION_PACKAGES_OPT_OUT;
        HANDLE inherited[] = {in_read.h, out_write.h, err_write.h};
        attr.set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &caps, sizeof(caps));
        attr.set(PROC_THREAD_ATTRIBUTE_ALL_APPLICATION_PACKAGES_POLICY, &policy, sizeof(policy));
        attr.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited));
        HANDLE jobs[] = {job.h};
        attr.set(PROC_THREAD_ATTRIBUTE_JOB_LIST, jobs, sizeof(jobs));
        STARTUPINFOEXW si = {}; si.StartupInfo.cb = sizeof(si); si.lpAttributeList = attr.list;
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = in_read.h; si.StartupInfo.hStdOutput = out_write.h; si.StartupInfo.hStdError = err_write.h;
        wchar_t system[MAX_PATH]; check(GetWindowsDirectoryW(system, MAX_PATH) != 0, "Windows directory");
        // No inherited secrets, PATH, COMSPEC, compiler hooks, loader hooks, or user profile paths.
        std::vector<std::wstring> env = {L"APPDATA=" + cwd, L"LOCALAPPDATA=" + cwd, L"PATH=" + root,
            L"SystemDrive=" + std::wstring(system, 2), L"SystemRoot=" + std::wstring(system),
            L"TEMP=" + cwd, L"TMP=" + cwd, L"USERPROFILE=" + cwd, L"WINDIR=" + std::wstring(system)};
        std::vector<wchar_t> environment;
        for (const auto & e : env) { environment.insert(environment.end(), e.begin(), e.end()); environment.push_back(0); } environment.push_back(0);
        std::wstring command = quote(r.argv0.empty() ? exe : wide(r.argv0));
        for (const auto & a : r.argv) command += L" " + quote(wide(a));
        if (command.size() >= 32767) throw std::runtime_error("command line exceeds Windows limit");
        PROCESS_INFORMATION pi = {};
        check(CreateProcessW(exe.c_str(), &command[0], nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
            environment.data(), cwd.c_str(), &si.StartupInfo, &pi) != 0, "LPAC suspended process creation");
        process.h = pi.hProcess; thread.h = pi.hThread;
        BOOL in_job = FALSE; check(IsProcessInJob(process.h, job.h, &in_job) && in_job, "child job attestation");
        check(OpenProcessToken(process.h, TOKEN_QUERY | TOKEN_DUPLICATE, &token.h) != 0, "child token attestation");
        auto app = token_info(token.h, TokenIsAppContainer);
        auto lpac = verify_lpac(token.h);
        auto sid = token_info(token.h, TokenAppContainerSid), capabilities = token_info(token.h, TokenCapabilities), integrity = token_info(token.h, TokenIntegrityLevel);
        auto child_sid = reinterpret_cast<TOKEN_APPCONTAINER_INFORMATION *>(sid.data())->TokenAppContainer;
        auto label_sid = reinterpret_cast<TOKEN_MANDATORY_LABEL *>(integrity.data())->Label.Sid;
        DWORD il = *GetSidSubAuthority(label_sid, *GetSidSubAuthorityCount(label_sid) - 1);
        if (!*reinterpret_cast<DWORD *>(app.data()) || !lpac.verified || !child_sid || !EqualSid(child_sid, sandbox.sid) || reinterpret_cast<TOKEN_GROUPS *>(capabilities.data())->GroupCount != 0 || il > SECURITY_MANDATORY_LOW_RID)
            throw std::runtime_error("child token confinement mismatch");
        LPWSTR sid_text = nullptr; check(ConvertSidToStringSidW(child_sid, &sid_text) != 0, "receipt SID");
        std::string receipt_sid = narrow(sid_text); LocalFree(sid_text);
        result.receipt = {{"backend", "windows-lpac"}, {"attested", true}, {"pid", pi.dwProcessId}, {"appcontainer_sid", receipt_sid}, {"appcontainer", true}, {"lpac", true}, {"capability_count", 0}, {"integrity_rid", il}, {"job_assigned", true}, {"job_limit_flags", actual.BasicLimitInformation.LimitFlags}, {"max_processes", r.limits.max_processes}, {"max_memory_bytes", r.limits.max_memory_bytes}, {"inherited_handle_count", 3}, {"timeout_ms", r.limits.timeout_ms}, {"max_output_bytes", r.limits.max_output_bytes}};
        result.receipt["lpac_proof"] = {{"method", "AccessCheck dual-DACL behavior"}, {"class46_available", lpac.class46_available}, {"all_applications_denied", lpac.all_applications_denied}, {"restricted_applications_allowed", lpac.restricted_applications_allowed}};
        result.receipt["private_root"] = narrow(root);
        result.receipt["read_only_paths"] = r.read_only_paths;
        result.receipt["writable_paths"] = r.writable_paths;
        result.receipt["private_profile_name"] = narrow(sandbox.name);
        result.receipt["job_name"] = narrow(job_name);
        result.receipt["admission_policy"] = "creation-time-job-list-v1";
        in_read.reset(); out_write.reset(); err_write.reset();
        check(ResumeThread(thread.h) != (DWORD) -1, "resume attested worker");
        writer = std::thread([&]() {
            size_t offset = 0;
            while (offset < r.input.size()) {
                DWORD written = 0;
                if (!WriteFile(in_write.h, r.input.data() + offset, (DWORD) std::min<size_t>(8192, r.input.size() - offset), &written, nullptr) || !written) break;
                offset += written;
            }
            in_write.reset();
        });
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(r.limits.timeout_ms);
        uint64_t total = 0;
        bool exited = false;
        for (;;) {
            if (!drain(out_read.h, result.stdout_text, total, r.limits.max_output_bytes) || !drain(err_read.h, result.stderr_text, total, r.limits.max_output_bytes)) throw std::runtime_error("worker output limit exceeded");
            DWORD wait = WaitForSingleObject(process.h, 1);
            check(wait != WAIT_FAILED, "worker wait");
            if (wait == WAIT_OBJECT_0) {
                if (!exited) { check(TerminateJobObject(job.h, 1) != 0, "descendant cleanup"); exited = true; }
                DWORD a = 0, b = 0;
                PeekNamedPipe(out_read.h, nullptr, 0, nullptr, &a, nullptr); PeekNamedPipe(err_read.h, nullptr, 0, nullptr, &b, nullptr);
                if (!a && !b) break;
            }
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("worker timeout");
        }
        DWORD exit = 0; check(GetExitCodeProcess(process.h, &exit) != 0, "worker exit status");
        result.exit_code = (int) exit;
        result.ok = exit == 0;
        if (!result.ok) result.error = "isolated worker returned nonzero status";
    } catch (const std::exception & e) { result.error = e.what(); }
    // Also kills a suspended child if assignment/attestation failed.
    if (process.h) { TerminateProcess(process.h, 1); WaitForSingleObject(process.h, 5000); }
    if (job.h) TerminateJobObject(job.h, 1);
    if (writer.joinable()) writer.join();
    token.reset(); thread.reset(); process.reset();
    in_read.reset(); in_write.reset(); out_read.reset(); out_write.reset(); err_read.reset(); err_write.reset();
    result.receipt["job_drained"] = false;
    if (job.h) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION measured = {};
        if (QueryInformationJobObject(job.h, JobObjectExtendedLimitInformation, &measured, sizeof(measured), nullptr))
            result.receipt["peak_job_memory_bytes"] = (uint64_t) measured.PeakJobMemoryUsed;
        else { result.ok = false; result.error = "job peak-memory attestation failed"; }
        auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting = {};
        BOOL queried = FALSE;
        while ((queried = QueryInformationJobObject(job.h, JobObjectBasicAccountingInformation, &accounting, sizeof(accounting), nullptr)) && accounting.ActiveProcesses && std::chrono::steady_clock::now() < until) Sleep(1);
        if (!queried) { result.ok = false; result.error = "isolated job cleanup attestation failed"; }
        if (accounting.ActiveProcesses) { result.ok = false; result.error = "isolated job did not drain during cleanup"; }
        result.receipt["job_drained"] = queried && accounting.ActiveProcesses == 0;
        job.reset();
    }
    if (sandbox.sid) {
        HRESULT deleted = DeleteAppContainerProfile(sandbox.name.c_str());
        result.receipt["private_profile_deleted"] = SUCCEEDED(deleted);
        if (FAILED(deleted)) { result.ok = false; result.error = "private AppContainer profile cleanup failed: " + std::to_string((uint32_t) deleted); }
        FreeSid(sandbox.sid); sandbox.sid = nullptr;
    }
    result.receipt["exit_code"] = result.exit_code;
    result.receipt["ok"] = result.ok;
    return result;
}
std::string named_job_for_root(const std::string & private_root) {
    return narrow(root_object(path(private_root), L"Job"));
}
std::string named_profile_for_root(const std::string & private_root) {
    return narrow(profile_name(path(private_root)));
}

RecoveryResult recover(const std::string & private_root, uint32_t timeout_ms) {
    RecoveryResult result;
    result.receipt = {{"admission_policy", "creation-time-job-list-v1"}, {"scope", "exact recorded creation-time named job only"}};
    handle guard, job;
    try {
        if (!timeout_ms) throw std::runtime_error("recovery timeout must be positive");
        auto root = path(private_root);
        acquire_root(guard, root); // An active launcher is never interrupted.
        auto name = root_object(root, L"Job");
        result.receipt["job_name"] = narrow(name);
        result.receipt["private_root"] = narrow(root);
        job.h = OpenJobObjectW(JOB_OBJECT_QUERY | JOB_OBJECT_TERMINATE, FALSE, name.c_str());
        if (!job.h) {
            check(GetLastError() == ERROR_FILE_NOT_FOUND, "open recorded isolation job");
            result.receipt["job_absent"] = true;
            // Microsoft documents destruction only after handle closure and
            // member termination. This proves only versioned JOB_LIST launches.
            result.ok = true;
        } else {
            result.job_found = true;
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
            check(QueryInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits), nullptr) != 0, "recovery job limits");
            DWORD flags = limits.BasicLimitInformation.LimitFlags;
            if (!(flags & JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) || (flags & (JOB_OBJECT_LIMIT_BREAKAWAY_OK | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK)))
                throw std::runtime_error("recorded job lacks mandatory confinement flags");
            check(TerminateJobObject(job.h, 1) != 0, "terminate recorded isolation job");
            auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            for (;;) {
                JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting = {};
                check(QueryInformationJobObject(job.h, JobObjectBasicAccountingInformation, &accounting, sizeof(accounting), nullptr) != 0, "recovery member accounting");
                result.active_processes = accounting.ActiveProcesses;
                if (!accounting.ActiveProcesses) { result.ok = true; break; }
                if (std::chrono::steady_clock::now() >= until) throw std::runtime_error("recorded isolation job did not drain within recovery timeout");
                Sleep(1);
            }
            result.receipt["job_absent"] = false;
            result.receipt["active_processes"] = result.active_processes;
            result.receipt["job_limit_flags"] = flags;
        }
        if (result.ok) {
            auto profile = profile_name(root);
            HRESULT deleted = DeleteAppContainerProfile(profile.c_str());
            bool absent = deleted == HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND) || deleted == HRESULT_FROM_WIN32(ERROR_PATH_NOT_FOUND) || deleted == HRESULT_FROM_WIN32(ERROR_NOT_FOUND);
            result.receipt["private_profile_name"] = narrow(profile);
            result.receipt["private_profile_deleted_or_absent"] = SUCCEEDED(deleted) || absent;
            if (FAILED(deleted) && !absent) { result.ok = false; result.error = "recorded private profile recovery failed: " + std::to_string((uint32_t) deleted); }
        }
    } catch (const std::exception & e) { result.error = e.what(); }
    result.receipt["ok"] = result.ok;
    return result;
}
} // namespace server_tool_isolation
#else
namespace server_tool_isolation {
Result run(const Request &) {
    Result r;
    r.error = "CPU tool isolation requires qualified Windows LPAC support";
    r.receipt = {{"backend", "unsupported"}, {"attested", false}};
    return r;
}
std::string named_job_for_root(const std::string &) { throw std::runtime_error("Windows named-job isolation unavailable"); }
std::string named_profile_for_root(const std::string &) { throw std::runtime_error("Windows named-profile isolation unavailable"); }
RecoveryResult recover(const std::string &, uint32_t) {
    RecoveryResult r; r.error = "Windows named-job isolation unavailable"; return r;
}
}
#endif
