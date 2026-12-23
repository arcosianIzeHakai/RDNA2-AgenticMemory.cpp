#include "server-runtime-hub.h"
#include "server-tool-mediated-invocation.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <atomic>
#include <cpp-httplib/httplib.h>

namespace fs = std::filesystem;
static size_t checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error(std::to_string(__LINE__) + ": " #expr); } while (false)

static void env(const char * key, const std::string & value) {
    if (_putenv_s(key, value.c_str()) != 0) throw std::runtime_error("fixture environment failed");
}

int main(int argc, char ** argv) {
    try {
        using nlohmann::json;
        using namespace server_tool_mediation;
        CHECK(argc == 3);
        const auto root = fs::absolute(fs::u8path(argv[1])) /
                ("mediated-host-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto worker = fs::absolute(fs::u8path(argv[2]));
        CHECK(fs::is_regular_file(worker));
        fs::create_directories(root / "workspace");
        fs::create_directories(root / "temp");
        for (const auto * key : {"TEMP", "TMP"}) env(key, (root / "temp").u8string());
        env("LOCALAPPDATA", (root / "local").u8string());
        env("APPDATA", (root / "appdata").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
        env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        env("LLAMA_RUNTIME_TOOL_ARTIFACTS_DIR", (root / "artifacts").u8string());
        env("LLAMA_RUNTIME_TOOL_WORKER", worker.u8string());
        env("BELLAMA_DOD_REVIEWER_TOKEN", "fixture-reviewer-secret");
        env("LLAMA_RUNTIME_OWNER_CONFIRMATION_TOKEN", "fixture-owner-secret");
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        server_runtime_hub::RuntimeHub::configure_runtime_tools(true, true, false);
        const identity owner{"mediated-profile", "mediated-chat", "main"};
        const std::map<std::string, std::string> reviewer{{"Authorization", "Bearer fixture-reviewer-secret"}};
        const auto post = [&](json body, int status = 200, const std::map<std::string, std::string> & headers = std::map<std::string, std::string>{}) {
            if (!body.contains("profile_id")) body["profile_id"] = owner.profile_id;
            if (!body.contains("conversation_id")) body["conversation_id"] = owner.conversation_id;
            if (!body.contains("branch_id")) body["branch_id"] = owner.branch_id;
            const auto reply = hub.handle_http("POST", "/v1/runtime",
                    json{{"op", "tools.evolve"}, {"params", body}}.dump(), json::object(), headers);
            if (reply.status != status) throw std::runtime_error("HTTP " + std::to_string(reply.status) + " expected " + std::to_string(status) + ": " + reply.body);
            ++checks;
            return json::parse(reply.body);
        };
        const auto call = [&](const std::string & tool, const json & arguments) {
            return hub.execute_tool(owner.profile_id, owner.conversation_id, owner.branch_id, tool, arguments, false);
        };
        const auto register_planner = [&](const std::string & cap, const std::string & tool, const std::string & source_id) {
            const auto code = std::string(R"CPP(#include <stddef.h>
#include <string.h>
extern "C" __declspec(dllexport) int __cdecl rdna2_ext_entry(const char * input, char * output, size_t cap) {
    const char * prefix = strstr(input, "\"force_other\"") ? "{\"tool\":\"core_memory_replace\",\"arguments\":" : "{\"tool\":\")CPP") + tool + R"CPP(\",\"arguments\":";
    size_t a = strlen(prefix), b = strlen(input);
    if (a+b+2 > cap) return 1;
    memcpy(output,prefix,a); memcpy(output+a,input,b); output[a+b]='}'; output[a+b+1]=0;
    return 0;
}
)CPP";
            const auto id = post({{"action", "discover"}, {"name", "planner_" + tool}, {"description", "Replay-qualified operation planner"},
                    {"source", code}, {"capability", cap}}).at("id").get<std::string>();
            post({{"action", "fixture"}, {"id", id}, {"source_id", source_id}});
            post({{"action", "replay"}, {"id", id}});
            post({{"action", "review"}, {"id", id}, {"approve", true}, {"note", "Verified exact archived operation"}}, 200, reviewer);
            post({{"action", "promote"}, {"id", id}});
            return id;
        };

        const auto seed_args = json{{"section", "persona"}, {"text", "Archived seed fact: 89321"}};
        const auto seed = call("core_memory_append", seed_args);
        CHECK(seed.value("ok", false));
        CHECK(seed.at("execution_receipt").at("persisted") == true);
        const auto wrong_workspace = hub.execute_tool(owner.profile_id, owner.conversation_id, owner.branch_id,
                "core_memory_append", {{"section", "persona"}, {"text", "wrong workspace must not execute"}}, false,
                (root / "other-workspace").u8string());
        CHECK(wrong_workspace.value("isError", false) && !wrong_workspace.contains("execution_receipt"));
        const auto id = register_planner("memory_write", "core_memory_append", seed.at("execution_receipt").at("source_id"));
        const auto input = json{{"section", "persona"}, {"text", "Mediated fact: 71933"}};
        const auto request = json{{"action", "invoke"}, {"id", id}, {"invocation_id", "memory-write-once"}, {"input", input}};
        auto absent_key = request; absent_key.erase("invocation_id");
        post(absent_key, 400);
        auto invalid_plan = request; invalid_plan["input"]["force_other"] = true;
        post(invalid_plan, 403);
        const auto result = post(request);
        CHECK(result.at("dispatched_tool") == "core_memory_append");
        CHECK(result.at("receipt_durable") == true && result.at("replayed") == false);
        const auto actual = json::parse(result.at("output_json").get<std::string>());
        CHECK(actual.at("execution_receipt").at("persisted") == true);
        archive store;
        std::string error;
        common_json recorded;
        CHECK(store.get_json_bounded(owner, owner.branch_id, result.at("receipt_source_id"), 256 * 1024, recorded, error));
        CHECK(json::parse(recorded.dump()).at("result") == actual);
        const auto repeat = post(request);
        CHECK(repeat.at("replayed") == true && repeat.at("output_json") == result.at("output_json"));
        CHECK(repeat.at("receipt_source_id") == result.at("receipt_source_id"));
        server_runtime_hub::RuntimeHub::configure_runtime_tools(true, false, false);
        CHECK(post(request).at("output_json") == result.at("output_json"));
        auto new_key = request; new_key["invocation_id"] = "compile-disabled-new";
        post(new_key, 403);
        server_runtime_hub::RuntimeHub::configure_runtime_tools(true, true, false);
        auto changed = request; changed["input"]["text"] = "Changed input";
        post(changed, 409);
        auto foreign = request; foreign["profile_id"] = "foreign-profile";
        post(foreign, 404);

        // Independent archive instances race the exact stable id. Only one
        // reservation may acquire the right to dispatch, even across processes.
        CHECK(store.get_json_bounded(owner, owner.branch_id, result.at("reservation_source_id"), 256 * 1024, recorded, error));
        const auto proof = json::parse(recorded.dump()).at("execution_receipt");
        const auto plan = proof.at("plan");
        server_tool_evolution::candidate candidate;
        candidate.id = "reservation-race";
        candidate.content_sha256 = proof.at("candidate_sha256");
        candidate.fixtures_sha256 = proof.at("fixtures_sha256");
        candidate.capability = proof.at("capability");
        invocation first(owner, "scope", candidate, "race", input), second(owner, "scope", candidate, "race", input);
        observed_invocation a, b;
        std::thread one([&] { archive local; a = first.reserve(local, plan, proof); });
        std::thread two([&] { archive local; b = second.reserve(local, plan, proof); });
        one.join(); two.join();
        CHECK((a.state == claim_state::acquired) != (b.state == claim_state::acquired));
        CHECK((a.state == claim_state::pending) != (b.state == claim_state::pending));
        invocation after_restart(owner, "scope", candidate, "race", input);
        CHECK(after_restart.inspect(store).state == claim_state::pending);
        std::string source;
        CHECK((a.state == claim_state::acquired ? first : second).complete(store, actual, true, source, error));
        const auto finished = after_restart.inspect(store);
        CHECK(finished.state == claim_state::completed && finished.result == actual && finished.result_source == source);

        // A real file mutation follows the same reviewed planner path. A
        // candidate review alone must never authorize the new commit.
        const auto path = root / "workspace" / "actual.txt";
        std::ofstream(path, std::ios::binary) << "first\n";
        const auto prepare = [&](const std::string & old_text, const std::string & new_text) {
            const auto p = call("workspace_edit", {{"action", "plan"}, {"path", path.u8string()},
                    {"edits", json::array({{{"old_text", old_text}, {"new_text", new_text}}})}});
            CHECK(p.value("ok", false));
            return json{{"action", "commit"}, {"path", path.u8string()}, {"plan_id", p.at("plan_id")},
                    {"before_sha256", p.at("before_sha256")}, {"after_sha256", p.at("after_sha256")}};
        };
        const auto confirm = [&](const json & denied) {
            CHECK(denied.value("isError", false));
            const auto reply = hub.handle_http("POST", "/v1/runtime",
                    json{{"op", "safety.confirm-owner"}, {"params",
                    json{{"action", denied.at("confirmation_action")}, {"target", denied.at("confirmation_target")},
                         {"token", "fixture-owner-secret"}}}}.dump(), json::object());
            CHECK(reply.status == 200);
        };
        auto seed_commit = prepare("first", "second");
        confirm(call("workspace_edit", seed_commit));
        const auto seed_edit = call("workspace_edit", seed_commit);
        CHECK(seed_edit.value("ok", false));
        const auto edit_id = register_planner("workspace_write", "workspace_edit", seed_edit.at("execution_receipt").at("source_id"));
        auto next_commit = prepare("second", "third");
        auto edit_request = json{{"action", "invoke"}, {"id", edit_id}, {"invocation_id", "edit-before-confirmation"},
                {"input", next_commit}, {"owner_confirmed", true}};
        const auto denied = post(edit_request, 409);
        CHECK(denied.at("receipt_durable") == true);
        const auto denied_actual = json::parse(denied.at("output_json").get<std::string>());
        confirm(denied_actual);
        CHECK(post(edit_request, 409).at("replayed") == true);
        edit_request["invocation_id"] = "edit-confirmed";
        const auto edited = post(edit_request);
        CHECK(edited.at("receipt_durable") == true);
        const auto read_file = [&] { std::ifstream file(path, std::ios::binary); return std::string(std::istreambuf_iterator<char>(file), {}); };
        CHECK(read_file() == "third\n");
        CHECK(post(edit_request).at("output_json") == edited.at("output_json"));
        CHECK(read_file() == "third\n");

        // Native process planners run a real harmless ConPTY command only
        // through the existing dispatcher, then reuse its completed receipt.
        const auto working = (root / "workspace").u8string();
        const auto process_args = json{{"action", "exec"}, {"command", "echo mediated-process-seed"},
                {"working_dir", working}, {"timeout_ms", 10000}};
        confirm(call("pty_exec", process_args));
        const auto foreign_execution = hub.execute_tool("other-profile", owner.conversation_id, owner.branch_id,
                "pty_exec", process_args, false);
        CHECK(foreign_execution.value("isError", false) && !foreign_execution.contains("execution_receipt"));
        const auto process_seed = call("pty_exec", process_args);
        CHECK(process_seed.value("ok", false));
        CHECK(process_seed.at("output").get<std::string>().find("mediated-process-seed") != std::string::npos);
        const auto process_id = register_planner("process_exec", "pty_exec", process_seed.at("execution_receipt").at("source_id"));
        const auto foreign_close = hub.execute_tool("other-profile", owner.conversation_id, owner.branch_id,
                "pty_exec", {{"action", "close"}, {"session_id", process_seed.at("session_id")}}, true);
        CHECK(!foreign_close.value("ok", false));
        CHECK(hub.execute_tool("other-profile", owner.conversation_id, owner.branch_id,
                "pty_exec", {{"action", "list"}}, true).at("sessions").empty());
        auto mismatched = process_args;
        mismatched["session_id"] = process_seed.at("session_id");
        mismatched["working_dir"] = root.u8string();
        CHECK(hub.execute_tool(owner.profile_id, owner.conversation_id, owner.branch_id, "pty_exec", mismatched, true).value("isError", false));
        CHECK(call("pty_exec", {{"action", "close"}, {"session_id", process_seed.at("session_id")}}).value("ok", false));
        auto process_input = process_args; process_input["command"] = "echo mediated-process-fresh";
        auto process_request = json{{"action", "invoke"}, {"id", process_id}, {"invocation_id", "process-before-confirmation"}, {"input", process_input}};
        const auto process_denied = post(process_request, 409);
        confirm(json::parse(process_denied.at("output_json").get<std::string>()));
        CHECK(post(process_request, 409).value("replayed", false));
        process_request["invocation_id"] = "process-once";
        const auto process_result = post(process_request);
        const auto process_actual = json::parse(process_result.at("output_json").get<std::string>());
        CHECK(process_actual.at("output").get<std::string>().find("mediated-process-fresh") != std::string::npos);
        CHECK(process_actual.at("execution_receipt").at("persisted") == true);
        CHECK(post(process_request).at("output_json") == process_result.at("output_json"));
        CHECK(call("pty_exec", {{"action", "close"}, {"session_id", process_actual.at("session_id")}}).value("ok", false));

        // A private HTTP server counts actual requests. Replay and duplicate
        // invocation must cause no extra external requests.
        std::atomic<int> requests{0};
        httplib::Server local;
        local.Get("/json", [&](const httplib::Request &, httplib::Response & response) {
            ++requests; response.set_content("[]", "application/json");
        });
        const int port = local.bind_to_any_port("127.0.0.1"); CHECK(port > 0);
        std::thread listener([&] { local.listen_after_bind(); });
        struct stop_listener { httplib::Server & server; std::thread & thread; ~stop_listener() { server.stop(); if (thread.joinable()) thread.join(); } } stop{local, listener};
        const auto network_args = json{{"action", "targets"}, {"port", port}};
        const auto network_seed = call("browser_cdp", network_args);
        CHECK(network_seed.value("ok", false) && requests == 1);
        const auto network_id = register_planner("network_local", "browser_cdp", network_seed.at("execution_receipt").at("source_id"));
        CHECK(requests == 1);
        const auto network_request = json{{"action", "invoke"}, {"id", network_id}, {"invocation_id", "network-once"}, {"input", network_args}};
        const auto network_result = post(network_request);
        CHECK(requests == 2 && network_result.value("receipt_durable", false));
        CHECK(post(network_request).at("output_json") == network_result.at("output_json"));
        CHECK(requests == 2);
        std::cout << checks << " mediated tool host checks passed\n";
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
