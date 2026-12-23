// Standalone Windows qualification: compile with server-tool-isolation.cpp.
// No models or shared directories are granted or modified.
#include "../tools/server/server-tool-isolation.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <windows.h>
#include <userenv.h>
#include <aclapi.h>
#include "../tools/server/server-tool-isolation-proof.h"
#endif
namespace fs = std::filesystem;
static void require(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
#ifdef _WIN32
static bool has_integrity(const fs::path & path, DWORD expected) {
    PSECURITY_DESCRIPTOR sd = nullptr; PACL sacl = nullptr;
    if (GetNamedSecurityInfoW(const_cast<LPWSTR>(path.c_str()), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, &sacl, &sd) != ERROR_SUCCESS) return false;
    bool matched = false;
    if (sacl) for (DWORD i = 0; i < sacl->AceCount; ++i) {
        void * ace = nullptr;
        if (GetAce(sacl, i, &ace) && reinterpret_cast<ACE_HEADER *>(ace)->AceType == SYSTEM_MANDATORY_LABEL_ACE_TYPE) {
            PSID sid = &reinterpret_cast<SYSTEM_MANDATORY_LABEL_ACE *>(ace)->SidStart;
            matched = *GetSidSubAuthority(sid, *GetSidSubAuthorityCount(sid) - 1) == expected;
        }
    }
    LocalFree(sd); return matched;
}
#endif
int main(int argc, char ** argv) {
#ifdef _WIN32
    if (argc > 1 && std::string(argv[1]) == "--child") {
        HANDLE current_token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &current_token)) return 30;
        auto current_proof = server_tool_isolation::verify_lpac(current_token); CloseHandle(current_token);
        if (!current_proof.verified) return 31;
        const std::string mode = argv[2];
        if (mode == "echo") { std::string s; std::getline(std::cin, s); std::cout << s; return 0; }
        if (mode == "timeout") { Sleep(10000); return 0; }
        if (mode == "flood") { for (int i = 0; i < 100000; ++i) std::cout << "0123456789abcdef"; return 0; }
        if (mode == "network") {
            WSADATA data{}; int startup = WSAStartup(MAKEWORD(2, 2), &data);
            if (startup) { std::cout << "Winsock initialization denied " << startup; return 0; }
            SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            if (s == INVALID_SOCKET) return WSAGetLastError() == WSAEACCES ? 0 : 22;
            sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons((u_short) std::stoi(argv[3])); address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            int status = connect(s, reinterpret_cast<sockaddr *>(&address), sizeof(address));
            int error = WSAGetLastError(); closesocket(s); WSACleanup();
            if (status == 0 || error != WSAEACCES) return 23;
            std::cout << "network denied WSAEACCES"; return 0;
        }
        if (mode == "spawn") {
            wchar_t self[32768]; GetModuleFileNameW(nullptr, self, 32768);
            wchar_t long_path[32768];
            if (!GetLongPathNameW(self, long_path, 32768)) std::cerr << "GetLongPathName error " << GetLastError() << "; ";
            if (GetFileAttributesW(self) == INVALID_FILE_ATTRIBUTES) std::cerr << "GetFileAttributes error " << GetLastError() << "; ";
            HANDLE file = CreateFileW(self, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
            if (file == INVALID_HANDLE_VALUE) std::cerr << "absolute self read error " << GetLastError() << "; "; else CloseHandle(file);
            STARTUPINFOW si{}; si.cb = sizeof(si); PROCESS_INFORMATION pi{};
            wchar_t command[] = L"child --child echo";
            if (!CreateProcessW(L".\\child.exe", command, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) { std::cerr << "spawn error " << GetLastError(); return 24; }
            WaitForSingleObject(pi.hProcess, 5000); DWORD code = 0; GetExitCodeProcess(pi.hProcess, &code); CloseHandle(pi.hProcess); CloseHandle(pi.hThread); return (int) code;
        }
        if (mode == "deny") {
            std::ifstream secret(argv[3]);
            if (secret.is_open()) return 11;
            std::ifstream parent_only("parent-only.txt");
            if (parent_only.is_open()) return 16;
            HKEY key = nullptr;
            if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Environment", 0, KEY_READ, &key) == ERROR_SUCCESS) { RegCloseKey(key); return 17; }
            std::ofstream outside(argv[4]);
            if (outside.is_open()) return 12;
            std::ofstream readonly("readonly.txt", std::ios::app);
            if (readonly.is_open()) return 13;
            std::ofstream allowed("output/allowed.txt");
            if (!allowed.is_open()) return 14;
            allowed << "private output";
            wchar_t self[32768]; GetModuleFileNameW(nullptr, self, 32768);
            STARTUPINFOW si = {}; si.cb = sizeof(si); PROCESS_INFORMATION pi = {};
            wchar_t command[] = L"child --child echo";
            if (CreateProcessW(self, command, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
                TerminateProcess(pi.hProcess, 1); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); return 15;
            }
            std::cout << "read/write/process denials verified"; return 0;
        }
        return 19;
    }
    try {
        require(argc == 2, "supply dedicated test evidence directory");
        const fs::path base = fs::absolute(argv[1]);
        fs::create_directories(base);
        const fs::path root = base / ("private-" + std::to_string(GetCurrentProcessId()));
        require(!fs::exists(root), "test private root already exists");
        fs::create_directories(root / "output");
        wchar_t self[32768]; GetModuleFileNameW(nullptr, self, 32768);
        fs::copy_file(self, root / "child.exe");
        { std::ofstream f(root / "readonly.txt"); f << "readonly"; }
        { std::ofstream f(root / "parent-only.txt"); f << "synthetic-private-parent-proof"; }
        { std::ofstream f(base / "outside-secret.txt"); f << "synthetic-private-secret"; }
        server_tool_isolation::Request r;
        r.exe = (root / "child.exe").u8string(); r.cwd = root.u8string(); r.private_root = root.u8string();
        r.read_only_paths = {(root / "child.exe").u8string(), (root / "readonly.txt").u8string()};
        r.writable_paths = {(root / "output").u8string()};
        r.argv = {"--child", "echo"}; r.input = "isolated echo\n";
        nlohmann::json evidence = nlohmann::json::array();
        auto run = [&](const char * name) { auto v = server_tool_isolation::run(r); evidence.push_back({{"test", name}, {"ok", v.ok}, {"error", v.error}, {"stdout", v.stdout_text}, {"stderr", v.stderr_text}, {"receipt", v.receipt}}); std::ofstream(base / "qualification.json") << evidence.dump(2); return v; };
        auto echo = run("stdio-attestation");
        require(echo.ok && echo.stdout_text == "isolated echo", echo.error.c_str());
        r.argv = {"--child", "deny", (base / "outside-secret.txt").u8string(), (base / "outside-write.txt").u8string()}; r.input.clear();
        auto denied = run("private-write-external-read-write-process-denial");
        require(denied.ok, denied.error.c_str());
        require(fs::exists(root / "output/allowed.txt") && !fs::exists(base / "outside-write.txt"), "file grants differ");
        require(has_integrity(root / "child.exe", SECURITY_MANDATORY_MEDIUM_RID), "read-only executable must retain medium integrity");
        require(has_integrity(root / "output", SECURITY_MANDATORY_LOW_RID), "writable output must have low integrity");
        r.argv = {"--child", "spawn"}; r.limits.max_processes = 3;
        auto spawn = run("child-process-platform-observation");
        require(spawn.ok || spawn.stderr_text.find("spawn error 5") != std::string::npos, "unexpected child-process behavior"); r.limits.max_processes = 1;
        WSADATA data{}; require(WSAStartup(MAKEWORD(2, 2), &data) == 0, "network control startup");
        SOCKET listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP); require(listener != INVALID_SOCKET, "network control socket");
        sockaddr_in local{}; local.sin_family = AF_INET; local.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        require(bind(listener, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0 && listen(listener, 1) == 0, "network control listener");
        int length = sizeof(local); require(getsockname(listener, reinterpret_cast<sockaddr *>(&local), &length) == 0, "network control port");
        r.argv = {"--child", "network", std::to_string(ntohs(local.sin_port))};
        auto network = run("network-denial-live-loopback-listener"); closesocket(listener); WSACleanup(); require(network.ok, network.error.c_str());
        r.argv = {"--child", "timeout"}; r.limits.timeout_ms = 100;
        auto timeout = run("timeout"); require(!timeout.ok && timeout.error == "worker timeout", "timeout not enforced");
        r.argv = {"--child", "flood"}; r.limits.timeout_ms = 30000; r.limits.max_output_bytes = 1024;
        auto flood = run("output-limit"); require(!flood.ok && flood.error == "worker output limit exceeded", "output bound not enforced");
        r.read_only_paths.push_back((base / "outside-secret.txt").u8string());
        auto escape = run("reject-external-grant"); require(!escape.ok && !escape.receipt.value("attested", false), "external grant accepted");
        r.read_only_paths.pop_back();
        fs::create_hard_link(base / "outside-secret.txt", root / "hardlinked.txt");
        auto hardlink = run("reject-hardlinked-stage-before-ACL-change"); require(!hardlink.ok && hardlink.error == "hard-linked staged file refused", "hard link not rejected");
        // Ordinary AppContainer control is suspended and NEVER resumed.
        std::wstring profile = L"BeeTool.Control." + std::to_wstring(GetCurrentProcessId());
        PSID sid = nullptr; require(SUCCEEDED(CreateAppContainerProfile(profile.c_str(), L"Synthetic AC control", L"Never resumed", nullptr, 0, &sid)), "control profile");
        SIZE_T size = 0; InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<unsigned char> storage(size); auto attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        require(InitializeProcThreadAttributeList(attrs, 1, 0, &size), "control attributes");
        SECURITY_CAPABILITIES caps{}; caps.AppContainerSid = sid;
        require(UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &caps, sizeof(caps), nullptr, nullptr), "control capability attribute");
        wchar_t system[MAX_PATH]; GetSystemDirectoryW(system, MAX_PATH);
        std::wstring exe = std::wstring(system) + L"\\cmd.exe", command = L"cmd.exe";
        STARTUPINFOEXW si{}; si.StartupInfo.cb = sizeof(si); si.lpAttributeList = attrs; PROCESS_INFORMATION pi{};
        BOOL created = CreateProcessW(exe.c_str(), &command[0], nullptr, nullptr, FALSE, CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, system, &si.StartupInfo, &pi);
        DeleteProcThreadAttributeList(attrs);
        server_tool_isolation::LpacProof control;
        if (created) { HANDLE token = nullptr; if (OpenProcessToken(pi.hProcess, TOKEN_QUERY | TOKEN_DUPLICATE, &token)) { control = server_tool_isolation::verify_lpac(token); CloseHandle(token); } TerminateProcess(pi.hProcess, 1); WaitForSingleObject(pi.hProcess, 5000); CloseHandle(pi.hProcess); CloseHandle(pi.hThread); }
        HRESULT deleted = DeleteAppContainerProfile(profile.c_str()); FreeSid(sid);
        evidence.push_back({{"test", "ordinary-appcontainer-negative-control-never-resumed"}, {"created", created != FALSE}, {"verified", control.verified}, {"all_applications_denied", control.all_applications_denied}, {"restricted_applications_allowed", control.restricted_applications_allowed}, {"error", control.error}, {"profile_deleted", SUCCEEDED(deleted)}});
        std::ofstream(base / "qualification.json") << evidence.dump(2);
        require(created && !control.verified && !control.all_applications_denied && SUCCEEDED(deleted), "ordinary AppContainer negative control differs");
        std::cout << "all isolation qualification checks passed\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
#else
    auto r = server_tool_isolation::run({});
    return r.ok || r.error.empty() ? 1 : 0;
#endif
}
