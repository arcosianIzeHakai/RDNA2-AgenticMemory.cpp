// Deterministic crash recovery qualification, synthetic private Windows files.
#include "../tools/server/server-tool-isolation.h"
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include "../tools/server/server-tool-isolation-proof.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
namespace fs = std::filesystem;
static void require(bool v, const char * message) { if (!v) throw std::runtime_error(message); }
static std::wstring quote(const fs::path & p) { return L"\"" + p.wstring() + L"\""; }
static uint64_t creation(HANDLE process) {
    FILETIME a{}, b{}, c{}, d{}; require(GetProcessTimes(process, &a, &b, &c, &d), "process creation identity");
    return (uint64_t(a.dwHighDateTime) << 32) | a.dwLowDateTime;
}
static server_tool_isolation::Request request(const fs::path & root) {
    server_tool_isolation::Request r; r.private_root = root.u8string(); r.exe = (root / "child.exe").u8string();
    r.argv = {"--worker"}; r.cwd = (root / "output").u8string(); r.read_only_paths = {r.exe};
    r.writable_paths = {r.cwd}; r.limits.timeout_ms = 60000; return r;
}
int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--worker") {
            HANDLE token = nullptr; require(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &token), "worker token");
            auto proof = server_tool_isolation::verify_lpac(token); CloseHandle(token); require(proof.verified, "worker LPAC proof");
            std::ofstream("ready.json") << nlohmann::json{{"pid", GetCurrentProcessId()}, {"created", creation(GetCurrentProcess())}}.dump();
            Sleep(60000); return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--victim") {
            auto result = server_tool_isolation::run(request(fs::u8path(argv[2])));
            std::cerr << result.error; return result.ok ? 0 : 1;
        }
        require(argc == 2, "supply private direct-volume qualification directory");
        const fs::path base = fs::absolute(fs::u8path(argv[1])); fs::create_directories(base);
        wchar_t self[32768]; require(GetModuleFileNameW(nullptr, self, 32768), "self image");
        nlohmann::json evidence = nlohmann::json::array();
        for (bool witness : {false, true}) {
            const auto root = base / (std::string(witness ? "HeldJobStage" : "KillCloseStage") + std::to_string(GetCurrentProcessId()));
            require(!fs::exists(root), "qualification stage exists"); fs::create_directories(root / "output"); fs::copy_file(self, root / "child.exe");
            const auto name = server_tool_isolation::named_job_for_root(root.u8string());
            // Durable reservation precedes process creation, without a PID guess.
            const auto reservation = base / (witness ? "held-reservation.json" : "kill-close-reservation.json");
            { std::ofstream(reservation) << nlohmann::json{{"private_root", root.u8string()}, {"job_name", name}, {"private_profile_name", server_tool_isolation::named_profile_for_root(root.u8string())}, {"admission_policy", "creation-time-job-list-v1"}}.dump(); }
            HANDLE journal = CreateFileW(reservation.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
            require(journal != INVALID_HANDLE_VALUE && FlushFileBuffers(journal), "durable reservation"); CloseHandle(journal);
            std::wstring command = quote(self) + L" --victim " + quote(root);
            STARTUPINFOW si{}; si.cb = sizeof(si); PROCESS_INFORMATION pi{};
            require(CreateProcessW(self, &command[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi), "victim parent creation");
            CloseHandle(pi.hThread);
            nlohmann::json ready;
            for (int i = 0; i < 1000; ++i) {
                std::ifstream input(root / "output/ready.json");
                if (input) { try { input >> ready; if (ready.contains("pid")) break; } catch (...) {} }
                Sleep(10);
            }
            if (!ready.contains("pid")) { TerminateProcess(pi.hProcess, 1); CloseHandle(pi.hProcess); throw std::runtime_error("isolated child readiness timeout"); }
            HANDLE child = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, ready.at("pid").get<DWORD>());
            require(child && creation(child) == ready.at("created").get<uint64_t>(), "exact child identity");
            wchar_t image[32768]; DWORD chars = 32768;
            require(QueryFullProcessImageNameW(child, 0, image, &chars) && fs::equivalent(image, root / "child.exe"), "exact child image");
            auto active = server_tool_isolation::recover(root.u8string(), 100);
            require(!active.ok && active.error == "private root is already in use", "active owner recovery must refuse");
            HANDLE held_job = nullptr;
            if (witness) {
                auto job_name = fs::u8path(name).wstring();
                held_job = OpenJobObjectW(JOB_OBJECT_QUERY, FALSE, job_name.c_str()); require(held_job, "witness job handle");
            }
            require(TerminateProcess(pi.hProcess, 137), "forced victim-parent termination");
            require(WaitForSingleObject(pi.hProcess, 5000) == WAIT_OBJECT_0, "victim parent stopped"); CloseHandle(pi.hProcess);
            if (!witness) require(WaitForSingleObject(child, 5000) == WAIT_OBJECT_0, "kill-on-close child termination");
            auto recovered = server_tool_isolation::recover(root.u8string(), 5000);
            require(recovered.ok && !recovered.active_processes, "recorded exact-job recovery");
            require(WaitForSingleObject(child, 5000) == WAIT_OBJECT_0, "exact worker process is terminated");
            if (witness) { require(recovered.job_found, "retained exact job must be found"); CloseHandle(held_job); }
            CloseHandle(child);
            auto repeated = server_tool_isolation::recover(root.u8string(), 5000);
            require(repeated.ok, "repeated absent-job/profile recovery");
            evidence.push_back({{"test", witness ? "forced-parent-kill-with-witness-job" : "forced-parent-kill-last-job-handle"}, {"child_identity", ready}, {"reservation", reservation.u8string()}, {"recovery", recovered.receipt}, {"repeated_recovery", repeated.receipt}, {"active_parent_recovery_refused", true}, {"exact_child_signaled", true}});
            std::ofstream(base / "recovery-qualification.json") << evidence.dump(2);
        }
        std::cout << "forced parent-kill recovery checks passed\n"; return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
#else
int main() { return 0; }
#endif
