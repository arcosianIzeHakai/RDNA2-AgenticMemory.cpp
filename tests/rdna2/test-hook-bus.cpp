// 1177 hook bus: bounded, opt-in, fail-closed command execution.
// Deterministic and offline: each hook is a real PowerShell child process.
#include "server-hook-bus.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string ps_quote(const std::string & s) {
    std::string out;
    for (char c : s) {
        if (c == '\'') out += "''";
        else out.push_back(c);
    }
    return "'" + out + "'";
}

static std::vector<std::string> ps(const std::string & script) {
    return {"powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script};
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-hook-bus-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        const fs::path outside = fs::temp_directory_path();

        server_hook_bus::bus bus;
        bus.set_workspace_root(root.string());

        std::string error;
        // A hook cwd outside the workspace is refused at registration.
        server_hook_bus::hook_spec escaped;
        escaped.id = "escaped";
        escaped.command = ps("Write-Output '{\"decision\":\"allow\"}'");
        escaped.cwd = outside.string();
        CHECK(!bus.register_hook(escaped, &error));
        CHECK(error.find("workspace root") != std::string::npos);

        // Empty argv and empty id are refused too.
        server_hook_bus::hook_spec bad = escaped;
        bad.cwd = root.string();
        bad.id.clear();
        CHECK(!bus.register_hook(bad, &error));
        bad.id = "bad";
        bad.command.clear();
        CHECK(!bus.register_hook(bad, &error));

        const fs::path ran_marker = root / "ran.txt";
        server_hook_bus::hook_spec allow;
        allow.id = "allow";
        allow.ev = server_hook_bus::event::pre_tool;
        allow.enabled = false; // opt-in: registered but not executed
        allow.cwd = root.string();
        allow.timeout_ms = 10000;
        allow.command = ps("$null=[Console]::In.ReadToEnd(); Set-Content -Path " +
                ps_quote(ran_marker.string()) + " -Value ran; Write-Output '{\"decision\":\"allow\"}'");
        CHECK(bus.register_hook(allow, &error));

        CHECK(bus.hooks().size() == 1);
        auto d = bus.run(server_hook_bus::event::pre_tool, {{"tool", "read_file"}});
        CHECK(d.allow && !d.ran);
        CHECK(!fs::exists(ran_marker));

        // Enabling the hook makes it run; the marker proves the child executed.
        CHECK(bus.set_enabled("allow", true, &error));
        d = bus.run(server_hook_bus::event::pre_tool, {{"tool", "read_file"}});
        if (!(d.allow && d.ran)) throw std::runtime_error("allow hook: reason=" + d.reason + " exit=" + std::to_string(d.exit_code));
        CHECK(d.allow && d.ran && d.hook_id == "allow");
        CHECK(fs::exists(ran_marker));

        // The payload reaches the hook on stdin: the hook records it verbatim.
        const fs::path payload_out = root / "payload.json";
        server_hook_bus::hook_spec capture = allow;
        capture.id = "capture";
        capture.ev = server_hook_bus::event::on_loop;
        capture.enabled = true;
        capture.command = ps("$raw=[Console]::In.ReadToEnd(); Set-Content -Path " +
                ps_quote(payload_out.string()) + " -Value $raw; Write-Output '{\"decision\":\"allow\"}'");
        CHECK(bus.register_hook(capture, &error));
        d = bus.run(server_hook_bus::event::on_loop, {{"step", 7}});
        CHECK(d.allow && d.ran);
        {
            std::ifstream in(payload_out);
            const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            CHECK(raw.find("\"hook\"") != std::string::npos);
            CHECK(raw.find("\"on_loop\"") != std::string::npos);
            CHECK(raw.find("\"step\":7") != std::string::npos);
        }

        // A deny hook refuses the guarded action.
        server_hook_bus::hook_spec deny = allow;
        deny.id = "deny";
        deny.ev = server_hook_bus::event::pre_tool;
        deny.enabled = true;
        deny.command = ps("Write-Output '{\"decision\":\"deny\",\"reason\":\"policy\"}'");
        CHECK(bus.register_hook(deny, &error));
        // Replace the allow hook so the deny is the only pre_tool hook.
        CHECK(bus.remove_hook("allow"));
        d = bus.run(server_hook_bus::event::pre_tool, {});
        CHECK(!d.allow && d.ran && d.hook_id == "deny" && d.reason == "policy");

        // Fail closed: malformed output, a non-zero exit and a timeout all deny.
        server_hook_bus::hook_spec garbage = deny;
        garbage.id = "garbage";
        garbage.command = ps("Write-Output 'not json'");
        CHECK(bus.register_hook(garbage, &error));
        CHECK(bus.remove_hook("deny"));
        d = bus.run(server_hook_bus::event::pre_tool, {});
        CHECK(!d.allow && d.reason.find("not valid JSON") != std::string::npos);

        server_hook_bus::hook_spec failing = garbage;
        failing.id = "failing";
        failing.command = ps("exit 3");
        CHECK(bus.register_hook(failing, &error));
        CHECK(bus.remove_hook("garbage"));
        d = bus.run(server_hook_bus::event::pre_tool, {});
        CHECK(!d.allow && d.exit_code == 3);

        server_hook_bus::hook_spec slow = failing;
        slow.id = "slow";
        slow.timeout_ms = 200;
        slow.command = ps("Start-Sleep -Milliseconds 5000; Write-Output '{\"decision\":\"allow\"}'");
        CHECK(bus.register_hook(slow, &error));
        CHECK(bus.remove_hook("failing"));
        const auto t0 = std::chrono::steady_clock::now();
        d = bus.run(server_hook_bus::event::pre_tool, {});
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        CHECK(!d.allow && d.reason.find("timed out") != std::string::npos);
        CHECK(elapsed_ms < 4000);

        // "ask" is not an allow: with no interactive approver it fails closed.
        server_hook_bus::hook_spec ask = slow;
        ask.id = "ask";
        ask.timeout_ms = 10000;
        ask.command = ps("Write-Output '{\"decision\":\"ask\"}'");
        CHECK(bus.register_hook(ask, &error));
        CHECK(bus.remove_hook("slow"));
        d = bus.run(server_hook_bus::event::pre_tool, {});
        CHECK(!d.allow);

        // Raw bounded runner: output is capped and timeouts are reported.
        const auto bounded = server_hook_bus::run_bounded_command(
                ps("Write-Output ('x' * 100000)"), root.string(), "", 10000, 1024);
        CHECK(bounded.ok);
        CHECK(bounded.stdout_text.size() <= 1024);
        const auto timed = server_hook_bus::run_bounded_command(
                ps("Start-Sleep -Milliseconds 5000"), root.string(), "", 200, 1024);
        CHECK(timed.timed_out && !timed.ok);

        // Event ring is bounded and records every executed hook.
        const auto recent = bus.recent_events(64);
        CHECK(!recent.empty());
        CHECK(bus.status().at("runs").get<uint64_t>() >= 4);

        // Executor bounds: specs are clamped to the configured limits and a
        // new hook past max_hooks is refused; replacing an id still works.
        server_hook_bus::bus limited;
        limited.set_workspace_root(root.string());
        server_hook_bus::bus::limits lim;
        lim.max_hooks = 1;
        lim.max_timeout_ms = 500;
        lim.max_output_bytes = 128;
        limited.set_limits(lim);
        CHECK(limited.get_limits().max_timeout_ms == 500);
        server_hook_bus::hook_spec first = allow;
        first.id = "first";
        first.timeout_ms = 60000;
        first.max_output_bytes = 999999;
        CHECK(limited.register_hook(first, &error));
        const auto stored = limited.hooks();
        CHECK(stored.size() == 1 && stored[0].timeout_ms == 500 && stored[0].max_output_bytes == 128);
        server_hook_bus::hook_spec second = first;
        second.id = "second";
        CHECK(!limited.register_hook(second, &error));
        CHECK(error.find("hook limit") != std::string::npos);
        CHECK(limited.register_hook(first, &error)); // same id replaces, no new slot

        fs::remove_all(root);
        std::cout << "hook-bus OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
