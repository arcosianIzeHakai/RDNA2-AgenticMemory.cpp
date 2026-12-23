// 1173 capability broker process/token confinement.
// Deterministic and offline: real confined children, no network.
#include "server-os-ipc.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string system_cmd() {
#if defined(_WIN32)
    const char * root = std::getenv("SystemRoot");
    return std::string(root ? root : "C:\\Windows") + "\\System32\\cmd.exe";
#else
    return "/bin/sh";
#endif
}

int main() {
    try {
#if !defined(_WIN32)
        std::cout << "confined-process SKIP (Windows only)\n";
        return 0;
#else
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-confined-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);

        server_os_ipc::BrokerPolicy policy;
        policy.workspace_roots = {root.string()};
        server_os_ipc::CapabilityBroker broker(policy);
        server_os_ipc::ConfinedProcess confined(broker);

        // A normal child runs, and both confinement layers are reported.
        auto r = confined.run({system_cmd(), "/c", "echo confined-ok"}, root.string());
        if (!r.ok) throw std::runtime_error("first run: " + r.error + " exit=" +
                std::to_string(r.exit_code) + " launched=" + std::to_string(r.launched) +
                " token=" + std::to_string(r.token_restricted) + " job=" + std::to_string(r.job_assigned) +
                " out=" + r.stdout_text + " err=" + r.stderr_text);
        CHECK(r.launched);
        CHECK(r.token_restricted);
        CHECK(r.job_assigned);
        CHECK(r.stdout_text.find("confined-ok") != std::string::npos);

        // The environment is rebuilt, not inherited: a parent secret is not
        // visible to the child.
        _putenv_s("RDNA2_CONFINE_SECRET", "parent-secret-value");
        r = confined.run({system_cmd(), "/c", "echo [%RDNA2_CONFINE_SECRET%]"}, root.string());
        CHECK(r.ok);
        CHECK(r.stdout_text.find("parent-secret-value") == std::string::npos);
        _putenv_s("RDNA2_CONFINE_SECRET", "");

        // stdin is delivered to the child (a builtin reads one line).
        r = confined.run({system_cmd(), "/v", "/c", "set /p x= && echo [!x!]"}, root.string(), "stdin-payload\n");
        if (!r.ok) throw std::runtime_error("stdin run: exit=" + std::to_string(r.exit_code) +
                " out=[" + r.stdout_text + "] err=[" + r.stderr_text + "] error=" + r.error);
        CHECK(r.stdout_text.find("stdin-payload") != std::string::npos);

        // Active-process confinement: with the default limit of one process
        // the child cannot launch a second executable at all. The attempt is
        // refused inside the child, so no second console process is ever
        // created (and no console window can appear).
        r = confined.run({system_cmd(), "/c", "where.exe", "cmd"}, root.string());
        CHECK(!r.ok);
        CHECK(r.stderr_text.find("quota") != std::string::npos ||
                r.stderr_text.find("denied") != std::string::npos ||
                r.stderr_text.find("Access") != std::string::npos);
        const server_os_ipc::ConfinementLimits two_processes; // defaults

        // A child can write inside the workspace by default...
        const fs::path produced = root / "produced.txt";
        r = confined.run({system_cmd(), "/c", "echo produced > " + produced.string()}, root.string());
        CHECK(r.ok && fs::exists(produced));
        // ...but a low-integrity child cannot write to the medium-integrity
        // workspace, which is the stronger read-only mode.
        const fs::path denied = root / "denied.txt";
        server_os_ipc::ConfinementLimits low = two_processes;
        low.low_integrity = true;
        r = confined.run({system_cmd(), "/c", "echo denied > " + denied.string()}, root.string(), "", low);
        CHECK(!fs::exists(denied));

        // The timeout kills the whole job.
        server_os_ipc::ConfinementLimits short_lived = two_processes;
        short_lived.timeout_ms = 500;
        r = confined.run({system_cmd(), "/c", "for /L %i in (1,1,200000000) do @rem"}, root.string(), "", short_lived);
        CHECK(!r.ok);
        CHECK(r.timed_out);

        // Output is capped.
        server_os_ipc::ConfinementLimits small_output;
        small_output.max_output_bytes = 64;
        r = confined.run({system_cmd(), "/c",
                "for /L %i in (1,1,200) do @echo 0123456789"}, root.string(), "", small_output);
        CHECK(r.ok);
        CHECK(r.stdout_text.size() <= 64);

        // A non-zero exit is reported, not swallowed.
        r = confined.run({system_cmd(), "/c", "exit 7"}, root.string());
        CHECK(!r.ok);
        CHECK(r.exit_code == 7);

        // The broker refuses an action class it does not allow, and a working
        // directory outside the allowlist, before anything is launched.
        server_os_ipc::BrokerPolicy read_only;
        read_only.workspace_roots = {root.string()};
        read_only.allowed_actions = {server_os_ipc::ActionClass::ReadOnly};
        server_os_ipc::CapabilityBroker strict_broker(read_only);
        server_os_ipc::ConfinedProcess strict(strict_broker);
        r = strict.run({system_cmd(), "/c", "echo nope"}, root.string());
        CHECK(!r.ok && !r.launched);
        CHECK(r.error.find("disallowed") != std::string::npos);

        r = confined.run({system_cmd(), "/c", "echo nope"}, fs::temp_directory_path().string());
        CHECK(!r.ok && !r.launched);
        CHECK(r.error.find("outside workspace") != std::string::npos);

        // The broker's own bounds: the per-minute rate limit and the caller
        // PID scope are enforced before the action is admitted.
        server_os_ipc::BrokerPolicy limited_policy;
        limited_policy.workspace_roots = {root.string()};
        limited_policy.max_actions_per_minute = 2;
        server_os_ipc::CapabilityBroker limited_broker(limited_policy);
        CHECK(limited_broker.authorize(server_os_ipc::ActionClass::ReadOnly, (root / "a.txt").string()).allowed);
        CHECK(limited_broker.authorize(server_os_ipc::ActionClass::ReadOnly, (root / "b.txt").string()).allowed);
        const auto over_limit =
                limited_broker.authorize(server_os_ipc::ActionClass::ReadOnly, (root / "c.txt").string());
        CHECK(!over_limit.allowed);
        CHECK(over_limit.reason.find("rate limit") != std::string::npos);
        // A caller that is not this process is refused even inside the
        // workspace.
        const auto foreign_pid = limited_broker.authorize(
                server_os_ipc::ActionClass::ReadOnly, root.string(), 0xFFFFFFFEu);
        CHECK(!foreign_pid.allowed);
        CHECK(foreign_pid.reason.find("PID") != std::string::npos);

        fs::remove_all(root);
        std::cout << "confined-process OK checks=" << checks << "\n";
        return 0;
#endif
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
