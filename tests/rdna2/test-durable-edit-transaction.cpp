// 1172: real child-process restart and interrupted transaction recovery.
#include "server-edit-transaction.h"
#include "server-skill-storage.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstdlib>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif
namespace fs = std::filesystem;
using json = nlohmann::json;
static unsigned checks;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while(false)
static void write(const fs::path & p, const std::string & data) { std::ofstream f(p, std::ios::binary); f << data; }
static std::string read(const fs::path & p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
static void crash_env(const std::string & phase) {
#ifdef _WIN32
    _putenv_s("RDNA2_EDIT_TEST_CRASH", phase.c_str());
#else
    setenv("RDNA2_EDIT_TEST_CRASH", phase.c_str(), 1);
#endif
}
static int child(const fs::path & exe, const fs::path & root, const std::string & mode) {
#ifdef _WIN32
    std::wstring command = L"\"" + exe.wstring() + L"\" \"" + root.wstring() + L"\" " + std::wstring(mode.begin(), mode.end());
    STARTUPINFOW si{}; si.cb = sizeof(si); PROCESS_INFORMATION pi{};
    CHECK(CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi));
    WaitForSingleObject(pi.hProcess, INFINITE); DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread); return int(code);
#else
    const auto pid = fork(); CHECK(pid >= 0);
    if (pid == 0) { execl(exe.c_str(), exe.c_str(), root.c_str(), mode.c_str(), nullptr); std::_Exit(99); }
    int status = 0; CHECK(waitpid(pid, &status, 0) == pid); return WIFEXITED(status) ? WEXITSTATUS(status) : 99;
#endif
}
int main(int argc, char ** argv) {
 try {
    CHECK(argc >= 2);
    const auto root = fs::absolute(fs::u8path(argv[1]));
    fs::create_directories(root / "workspace");
    const auto workspace = fs::weakly_canonical(root / "workspace").u8string();
    const auto path = (fs::u8path(workspace) / "sample.txt").u8string();
    server_edit_transaction::durable_journal journal((root / "journal").u8string());
    if (argc == 3) {
        const std::string mode = argv[2];
        if (mode == "plan") {
            const auto plan = journal.plan("owner/chat/main", workspace, path, {{"before", "after"}});
            CHECK(plan.value("ok", false)); write(root / "plan.json", plan.dump()); return 0;
        }
        const auto p = json::parse(read(root / "plan.json"));
        const auto result = journal.transition(p.at("plan_id"), "owner/chat/main", workspace, path,
                p.at("before_sha256"), p.at("after_sha256"), mode == "undo");
        write(root / "result.json", result.dump());
        return result.value("ok", false) ? 0 : 2;
    }
    const auto exe = fs::absolute(fs::u8path(argv[0]));
    auto transition = [&](const json & p, bool undo = false, std::string owner = "owner/chat/main", std::string target = "") {
        return journal.transition(p.at("plan_id"), owner, workspace, target.empty() ? path : target,
                p.at("before_sha256"), p.at("after_sha256"), undo);
    };
    // The planning process exits completely before a different process commits.
    write(fs::u8path(path), "before\n"); CHECK(child(exe, root, "plan") == 0);
    auto p = json::parse(read(root / "plan.json"));
    CHECK(read(fs::u8path(path)) == "before\n");
    CHECK(!transition(p, false, "foreign/chat/main").value("ok", true));
    CHECK(!transition(p, false, "owner/foreign/main").value("ok", true));
    CHECK(!transition(p, false, "owner/chat/branch").value("ok", true));
    auto tampered = p; tampered["before_sha256"] = std::string(64, '0');
    CHECK(!transition(tampered).value("ok", true));
    const auto other_workspace = fs::weakly_canonical(root).u8string();
    CHECK(!journal.transition(p.at("plan_id"), "owner/chat/main", other_workspace, path,
                p.at("before_sha256"), p.at("after_sha256")).value("ok", true));
    write(fs::u8path(workspace) / "other.txt", "before\n");
    CHECK(!transition(p, false, "owner/chat/main", (fs::u8path(workspace) / "other.txt").u8string()).value("ok", true));
    const auto competing = journal.plan("owner/chat/main", workspace, path, {{"before", "different"}});
    CHECK(child(exe, root, "commit") == 0); CHECK(read(fs::u8path(path)) == "after\n");
    CHECK(!transition(competing).value("ok", true)); // first writer won
    CHECK(child(exe, root, "commit") == 0);
    auto result = json::parse(read(root / "result.json"));
    CHECK(result.at("replayed") == true && result.at("mutation_applied") == false);
    write(fs::u8path(path), "later work\n");
    CHECK(transition(p).at("replayed") == true); CHECK(read(fs::u8path(path)) == "later work\n");
    CHECK(!transition(p, true).value("ok", true)); // undo source validation
    write(fs::u8path(path), "after\n"); CHECK(child(exe, root, "undo") == 0);
    CHECK(read(fs::u8path(path)) == "before\n"); CHECK(child(exe, root, "undo") == 0);
    CHECK(json::parse(read(root / "result.json")).at("replayed") == true);
    CHECK(!transition(p).value("ok", true)); // an undone plan cannot be recommitted
    for (const std::string phase : {"commit-intent", "commit-replaced", "undo-intent", "undo-replaced"}) {
        write(fs::u8path(path), "before\n"); CHECK(child(exe, root, "plan") == 0);
        const bool undo = phase.rfind("undo", 0) == 0;
        if (undo) CHECK(child(exe, root, "commit") == 0);
        crash_env(phase);
        CHECK(child(exe, root, undo ? "undo" : "commit") == 86); // actual abrupt process exit
        crash_env("");
        const auto expected = undo ? "before\n" : "after\n";
        if (phase.find("replaced") != std::string::npos) CHECK(read(fs::u8path(path)) == expected);
        const auto timestamp = fs::last_write_time(fs::u8path(path));
        {
#if defined(_WIN32)
            // Denying replacement proves post-replace crash recovery performs no second write.
            server_skill_storage::handle deny_replace;
            if (phase.find("replaced") != std::string::npos) {
                deny_replace.value = CreateFileW(fs::u8path(path).c_str(), GENERIC_READ,
                        FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                CHECK(deny_replace.value != INVALID_HANDLE_VALUE);
            }
#endif
            CHECK(child(exe, root, undo ? "undo" : "commit") == 0);
        }
        const auto recovered = json::parse(read(root / "result.json"));
        if (phase.find("replaced") != std::string::npos) {
            CHECK(!recovered.value("mutation_applied", true));
            CHECK(recovered.value("replayed", false));
            CHECK(fs::last_write_time(fs::u8path(path)) == timestamp);
        } else CHECK(recovered.value("mutation_applied", false));
        CHECK(read(fs::u8path(path)) == expected);
        CHECK(child(exe, root, undo ? "undo" : "commit") == 0);
        CHECK(!json::parse(read(root / "result.json")).value("mutation_applied", true));
    }
    // Recovery never overwrites intervening work, even after a durable intent.
    write(fs::u8path(path), "before\n"); CHECK(child(exe, root, "plan") == 0);
    crash_env("commit-intent"); CHECK(child(exe, root, "commit") == 86); crash_env("");
    write(fs::u8path(path), "intervening\n"); CHECK(child(exe, root, "commit") == 2);
    CHECK(read(fs::u8path(path)) == "intervening\n");
    // Immutable payload integrity is checked before any source mutation.
    write(fs::u8path(path), "before\n"); CHECK(child(exe, root, "plan") == 0);
    p = json::parse(read(root / "plan.json"));
    const auto payload = root / "journal" / (p.at("plan_id").get<std::string>() + ".after");
    write(payload, "corrupt"); CHECK(child(exe, root, "commit") == 2);
    CHECK(read(fs::u8path(path)) == "before\n");
    write(payload, "after\n");
    const auto reviewed = root / "journal" / (p.at("plan_id").get<std::string>() + ".edits");
    const auto original_reviewed = read(reviewed);
    write(reviewed, "[]"); CHECK(child(exe, root, "commit") == 2);
    CHECK(read(fs::u8path(path)) == "before\n");
    write(reviewed, original_reviewed);
    CHECK(child(exe, root, "commit") == 0);
    CHECK(json::parse(read(root / "result.json")).at("plan").at("edits") ==
            json::array({{{"old_text", "before"}, {"new_text", "after"}}}));
    CHECK(child(exe, root, "undo") == 0);
    // Concurrent process lock is released by OS after an abrupt process exit;
    // an active writer refuses another writer instead of allowing lost updates.
    {
        server_skill_storage::writer_lock lock(root / "journal");
        CHECK(child(exe, root, "commit") == 2);
    }
    CHECK(child(exe, root, "commit") == 2); // last plan was undone, permanently consumed
    std::cout << "durable-edit-transaction OK checks=" << checks << "\n";
    return 0;
 } catch (const std::exception & e) { std::cerr << "FAIL " << e.what() << "\n"; return 1; }
}
