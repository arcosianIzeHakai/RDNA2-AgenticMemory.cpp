#include "server-runtime-hub.h"
#include "server-tool-evolution-host.h"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <cpp-httplib/httplib.h>
namespace fs = std::filesystem;
static size_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while(false)
static void env(const char * key, const std::string & value) {
#ifdef _WIN32
    CHECK(_putenv_s(key, value.c_str()) == 0);
#else
    CHECK(setenv(key, value.c_str(), 1) == 0);
#endif
}
static std::string read(const fs::path & p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
static void write(const fs::path & p, const std::string & text) { std::ofstream f(p, std::ios::binary); f << text; }
int main(int argc, char ** argv) {
    try {
        using nlohmann::json;
        CHECK(argc >= 2);
        const auto root = fs::absolute(fs::u8path(argv[1])) / ("execution-receipts-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "workspace"); fs::create_directories(root / "temp");
        for (const auto & key : {"TEMP", "TMP"}) env(key, (root / "temp").u8string());
        env("LOCALAPPDATA", (root / "local").u8string()); env("APPDATA", (root / "appdata").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string()); env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string()); env("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        env("LLAMA_RUNTIME_OWNER_CONFIRMATION_TOKEN", "fixture-owner-secret");
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        server_runtime_hub::RuntimeHub::configure_runtime_tools(true, false, false);
        server_memory_archive::archive archive;
        const server_memory_archive::identity owner{"receipt-profile", "receipt-chat", "main"};
        auto call = [&](const std::string & tool, const json & args, bool trusted = false, const std::string & profile = "receipt-profile") {
            return hub.execute_tool(profile, owner.conversation_id, owner.branch_id, tool, args, trusted);
        };
        std::string error;
        server_tool_evolution::replay_fixture fixture;
        const auto args = json{{"section", "persona"}, {"text", "Actual host receipt witness."}};
        const auto result = call("core_memory_append", args);
        CHECK(result.value("ok", false)); CHECK(result.at("execution_receipt").at("persisted") == true);
        const auto source = result.at("execution_receipt").at("source_id").get<std::string>();
        const auto workspace = fs::weakly_canonical(root / "workspace").u8string();
        CHECK(server_tool_evolution_host::read_fixture(archive, owner, workspace, source, fixture, error));
        CHECK(fixture.args == args); CHECK(fixture.provenance.at("capability") == "memory_write");
        CHECK(fixture.provenance.at("original_tool") == "core_memory_append");
        auto clean = result; clean.erase("execution_receipt"); CHECK(fixture.expected_result == clean);
        CHECK(server_tool_evolution_host::verify_fixture(owner.profile_id, workspace, fixture, error));
        common_json raw;
        CHECK(archive.get_json_bounded(owner, owner.branch_id, source, 256 * 1024, raw, error));
        std::string fake_source;
        CHECK(archive.append_auxiliary_event(owner, owner.branch_id, "assistant", "runtime_executed_tool_v1", "success",
                "caller-synthetic-result", raw, fake_source, error));
        CHECK(!server_tool_evolution_host::read_fixture(archive, owner, workspace, fake_source, fixture, error));
        auto failed_raw = json::parse(raw.dump()); failed_raw["result"]["isError"] = true;
        CHECK(archive.append_auxiliary_event(owner, owner.branch_id, "runtime", "runtime_executed_tool_v1", "success",
                "inconsistent-failed-result", common_json::parse(failed_raw.dump()), fake_source, error));
        CHECK(!server_tool_evolution_host::read_fixture(archive, owner, workspace, fake_source, fixture, error));
        CHECK(server_tool_evolution_host::read_fixture(archive, owner, workspace, source, fixture, error));
        auto forged = fixture; forged.expected_result["ok"] = false;
        CHECK(!server_tool_evolution_host::verify_fixture(owner.profile_id, workspace, forged, error));
        CHECK(!server_tool_evolution_host::read_fixture(archive, owner, workspace + "-foreign", source, fixture, error));
        const auto failed = call("core_memory_replace", {{"old_text", "missing-witness"}, {"new_text", "replacement"}});
        CHECK(failed.value("isError", false)); CHECK(!failed.contains("execution_receipt"));
#if defined(_WIN32)
        const auto process = call("pty_exec", {{"action", "exec"}, {"command", "echo receipt-process-witness"},
                {"working_dir", workspace}, {"timeout_ms", 10000}}, true);
        CHECK(process.value("ok", false)); CHECK(process.at("output").get<std::string>().find("receipt-process-witness") != std::string::npos);
        CHECK(server_tool_evolution_host::read_fixture(archive, owner, workspace,
                process.at("execution_receipt").at("source_id").get<std::string>(), fixture, error));
        CHECK(fixture.provenance.at("capability") == "process_exec");
        const auto alternate = root / "alternate-workspace";
        fs::create_directories(alternate);
        env("LLAMA_RUNTIME_WORKSPACE", alternate.u8string());
        hub.ensure_initialized();
        CHECK(call("pty_exec", {{"action", "list"}}, true).at("sessions").empty());
        CHECK(!call("pty_exec", {{"action", "close"}, {"session_id", process.at("session_id")}}, true).value("ok", false));
        env("LLAMA_RUNTIME_WORKSPACE", workspace);
        hub.ensure_initialized();
        CHECK(call("pty_exec", {{"action", "close"}, {"session_id", process.at("session_id")}}, true).value("ok", false));
        httplib::Server local;
        local.Get("/json", [](const httplib::Request &, httplib::Response & response) { response.set_content("[]", "application/json"); });
        const int port = local.bind_to_any_port("127.0.0.1"); CHECK(port > 0);
        std::thread listener([&] { local.listen_after_bind(); });
        struct stop_listener { httplib::Server & server; std::thread & thread; ~stop_listener() { server.stop(); if (thread.joinable()) thread.join(); } } stop{local, listener};
        const auto network = call("browser_cdp", {{"action", "targets"}, {"port", port}});
        CHECK(network.value("ok", false)); CHECK(network.at("targets").empty());
        CHECK(server_tool_evolution_host::read_fixture(archive, owner, workspace,
                network.at("execution_receipt").at("source_id").get<std::string>(), fixture, error));
        CHECK(fixture.provenance.at("capability") == "network_local");
#endif
        const auto path = root / "workspace" / "actual.txt"; write(path, "before\n");
        auto plan = [&]() { return call("workspace_edit", {{"action", "plan"}, {"path", path.u8string()},
                {"edits", json::array({{{"old_text", "before"}, {"new_text", "after"}}})}}); };
        auto planned = plan(); CHECK(planned.value("ok", false)); CHECK(!planned.contains("execution_receipt")); CHECK(read(path) == "before\n");
        auto commit_args = [&](const json & p) { return json{{"action", "commit"}, {"path", path.u8string()}, {"plan_id", p.at("plan_id")},
                {"before_sha256", p.at("before_sha256")}, {"after_sha256", p.at("after_sha256")}}; };
        const auto commit = commit_args(planned);
        CHECK(call("workspace_edit", commit, true, "foreign-profile").value("isError", false)); CHECK(read(path) == "before\n");
        auto denied = call("workspace_edit", commit); CHECK(denied.value("isError", false)); CHECK(!denied.contains("execution_receipt"));
        CHECK(read(path) == "before\n");
        const auto confirmation = hub.handle_http("POST", "/v1/runtime", json{{"op", "safety.confirm-owner"},
                {"params", json{{"action", denied.at("confirmation_action")},
                {"target", denied.at("confirmation_target")}, {"token", "fixture-owner-secret"}}}}.dump(), json::object());
        CHECK(confirmation.status == 200);
        auto committed = call("workspace_edit", commit); CHECK(committed.value("ok", false)); CHECK(read(path) == "after\n");
        CHECK(committed.at("mutation_applied") == true); CHECK(committed.at("execution_receipt").at("persisted") == true);
        CHECK(server_tool_evolution_host::read_fixture(archive, owner, workspace,
                committed.at("execution_receipt").at("source_id").get<std::string>(), fixture, error));
        CHECK(fixture.provenance.at("capability") == "workspace_write"); CHECK(fixture.args == commit);
        CHECK(fixture.expected_result.at("plan").at("edits").size() == 1);
        const auto retried = call("workspace_edit", commit, true);
        CHECK(retried.value("ok", false) && retried.value("replayed", false));
        CHECK(!retried.value("mutation_applied", true)); CHECK(read(path) == "after\n");
        CHECK(retried.at("execution_receipt").at("replayed") == true);
        CHECK(retried.at("execution_receipt").at("source_id") == committed.at("execution_receipt").at("source_id"));
        write(path, "before\n"); planned = plan(); CHECK(planned.value("ok", false)); write(path, "concurrent\n");
        const auto stale = call("workspace_edit", commit_args(planned), true);
        CHECK(stale.value("isError", false)); CHECK(!stale.contains("execution_receipt")); CHECK(read(path) == "concurrent\n");
        // The unscoped shared journal cannot commit the scoped tool's private plan.
        const auto bypass = hub.handle_http("POST", "/v1/runtime", json{{"op", "edit"},
                {"params", json{{"action", "commit"}, {"plan_id", planned.at("plan_id")}}}}.dump(), json::object());
        CHECK(bypass.status == 400); CHECK(read(path) == "concurrent\n");
        std::cout << checks << " actual runtime execution receipt checks passed\n";
        return 0;
    } catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; return 1; }
}
