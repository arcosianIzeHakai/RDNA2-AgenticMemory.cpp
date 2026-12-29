#include "server-argus-inference.h"
#include "server-runtime-hub.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using njson = nlohmann::json;
using server_runtime_hub::RuntimeHub;
using namespace std::chrono_literals;

static void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}
static void env(const char * key, const std::string & value) {
#ifdef _WIN32
    check(_putenv_s(key, value.c_str()) == 0, "environment");
#else
    check(setenv(key, value.c_str(), 1) == 0, "environment");
#endif
}
template<class F> static void wait_for(F predicate, const char * message) {
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    while (!predicate()) {
        check(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(20ms);
    }
}
int main(int argc, char ** argv) {
    try {
        check(argc == 2, "provide private test directory");
        auto root = fs::absolute(fs::u8path(argv[1])) /
            ("argus-workflow-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
#ifdef _WIN32
        check(root.root_name() == L"D:", "test directory must be on D:");
#endif
        fs::create_directories(root / "workspace");
        fs::create_directories(root / "temp");
        env("LOCALAPPDATA", (root / "local").u8string());
        env("APPDATA", (root / "appdata").u8string());
        env("TEMP", (root / "temp").u8string());
        env("TMP", (root / "temp").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
        env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_RUNTIME_MODELS_DIR", (root / "absent").u8string());
        for (const auto * key : {"LLAMA_RUNTIME_EMBED_MODEL", "LLAMA_RUNTIME_RERANK_MODEL", "LLAMA_RUNTIME_SMALL_MODEL"})
            env(key, (root / "absent/model.gguf").u8string());
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        env("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
        auto & hub = RuntimeHub::instance();
        hub.ensure_initialized((root / "workspace").u8string(), (root / "local").u8string());
        std::atomic<bool> first_started{false}, allow_first{false}, fail_review{true};
        std::mutex mu;
        std::vector<njson> calls;
        server_argus_inference::set_backend([] { return njson::array({{{"id", "one"}}, {{"id", "two"}}}); },
            [&](const std::string & model, const njson & request, const server_argus_inference::stop_fn & stop,
                const server_argus_inference::progress_fn & progress) {
                {
                    std::lock_guard<std::mutex> lock(mu);
                    calls.push_back(request);
                }
                const auto conversation = request.at("conversation_id").get<std::string>();
                if (!first_started.exchange(true)) {
                    if (progress) progress(njson{{"choices", njson::array({{{"delta", {{"content", "partial"}}}}})}});
                    while (!allow_first.load() && !stop()) std::this_thread::sleep_for(10ms);
                    if (stop()) return njson{{"ok", false}, {"content", "partial"}, {"reasoning", "partial reasoning"},
                        {"branch_id", "returned-branch"}, {"tool_activity", njson::array({{{"source_id", "partial-receipt"}}})},
                        {"error", "paused"}};
                }
                bool review = conversation.find("-review-") != std::string::npos;
                std::string content = review
                    ? njson{{"verdicts", njson::array({{{"id", "c1"}, {"verdict", fail_review && model == "one" ? "fail" : "pass"},
                        {"evidence", "checked tool receipt"}}})}}.dump()
                    : "mission result from " + model;
                return njson{{"ok", true}, {"content", content}, {"reasoning", "reasoning from " + model},
                    {"tool_activity", njson::array({{{"source_id", "receipt-" + model}}})}, {"usage", njson::object()}};
            });
        struct shutdown_guard {
            RuntimeHub & hub;
            ~shutdown_guard() { hub.stop_argus_worker(); server_argus_inference::reset_backend(); }
        } shutdown{hub};
        auto post = [&](const njson & body) {
            auto r = hub.handle_http("POST", "/v1/runtime/argus", body.dump());
            check(r.status == 200, r.body);
            return njson::parse(r.body);
        };
        auto started = post({{"op", "start"}, {"role", "manager"}, {"goal", "Inspect both inputs"},
            {"models", {"one", "two"}}, {"criteria", {"Both inputs have evidence"}},
            {"system_prompt", "fixture system"}, {"workspace", (root / "workspace").u8string()},
            {"tools", njson::array({{{"type", "function"}, {"function", {{"name", "fixture"}}}}})},
            {"request_options", {{"temperature", 0.25}, {"thinking_budget_tokens", 99}}}});
        check(started.value("ok", false), started.dump());
        auto id = started.at("mission_id").get<std::string>();
        auto state = [&] {
            server_argus::mission m;
            check(hub.argus().get_mission(id, m), "mission missing");
            return m;
        };
        wait_for([&] { return first_started.load(); }, "start timeout");
        std::string reason;
        check(!hub.definition_of_done().can_complete(id, reason), "pending DoD allowed completion");
        const server_memory_archive::identity outer{"argus", id, ""};
        const server_memory_archive::identity member{"argus", id + "-member-0", id};
        const server_memory_archive::identity planner{"argus", id + "-plan", id};
        const server_memory_archive::identity reviewer{"argus", id + "-review-0", id};
        const server_memory_archive::identity unrelated{"other", "other-chat", "main"};
        check(hub.has_open_agent_tasks(&outer) && !hub.definition_of_done_completion_block(&outer).empty(),
            "outer mission must remain blocked");
        for (const auto * scope : {&member, &planner, &reviewer, &unrelated}) {
            check(!hub.has_open_agent_tasks(scope), "internal or unrelated turn incorrectly blocked");
            check(hub.definition_of_done_completion_block(scope).empty(), "internal DoD incorrectly blocked");
            check(hub.definition_of_done_scope_state(*scope).at("open") == 0, "scope state leaks mission");
        }
        const auto legacy = hub.argus().start_mission(server_argus::role::manager, "Legacy structured mission",
            server_argus::budgets{}, "", njson{{"schema", 1}});
        check(legacy.ok, "legacy mission fixture");
        check(hub.definition_of_done().declare(legacy.mission_id, {{"c1", "Legacy evidence", true}}, &reason),
            "legacy global DoD fixture");
        check(!hub.has_open_agent_tasks(&unrelated), "legacy structured DoD leaks to unrelated scope");
        const server_memory_archive::identity legacy_outer{"argus", legacy.mission_id, ""};
        check(!hub.definition_of_done_completion_block(&legacy_outer).empty(), "legacy outer DoD not blocked");
        check(hub.definition_of_done().declare("global-owner-task", {{"c1", "Explicit global evidence", true}}, &reason),
            "global DoD fixture");
        check(!hub.definition_of_done_completion_block(&unrelated).empty(), "explicit global DoD was ignored");
        check(post({{"op", "pause"}, {"role", "manager"}, {"mission_id", id}}).value("ok", false), "pause");
        wait_for([&] { auto s = state().round_table; return s.value("paused", false) && s.contains("live") &&
            s.at("live").value("branch_id", "") == "returned-branch"; }, "pause timeout");
        {
            auto live = state().round_table.at("live");
            check(live.at("content") == "partial" && live.at("reasoning") == "partial reasoning" &&
                live.at("tool_activity").size() == 1, "cancelled output was not checkpointed");
        }
        allow_first.store(true);
        check(post({{"op", "run"}, {"role", "manager"}, {"mission_id", id}}).value("ok", false), "resume");
        wait_for([&] { return state().round_table.value("phase", "") == "blocked"; }, "review failure timeout");
        check(!hub.definition_of_done().can_complete(id, reason), "failed review allowed completion");
        fail_review.store(false);
        check(post({{"op", "run"}, {"role", "manager"}, {"mission_id", id}}).value("ok", false), "rework");
        wait_for([&] { return state().state == server_argus::mission_state::completed; }, "completion timeout");
        auto final = state().round_table;
        check(final.at("rounds").size() == 1, "prior work not retained");
        check(final.at("members").at(0).at("review").contains("verdicts"), "review missing");
        check(hub.definition_of_done().can_complete(id, reason), "verified DoD blocked");
        {
            std::lock_guard<std::mutex> lock(mu);
            check(calls.size() == 9, "unexpected number of turns");
            for (size_t i = 0; i < calls.size(); ++i) {
                const auto & r = calls[i];
                const bool has_fixture_first = r.at("tools").is_array() && !r.at("tools").empty() &&
                    r.at("tools").at(0).at("function").at("name") == "fixture";
                check(has_fixture_first && r.at("temperature") == 0.25 &&
                    r.at("thinking_budget_tokens") == 99 && r.at("messages").at(0).at("content") == "fixture system",
                    "normal chat settings lost");
            }
            check(calls[0].at("conversation_id") == calls[1].at("conversation_id"), "resume identity changed");
            check(calls[1].at("branch_id") == "returned-branch", "resume lost returned branch");
            check(calls[1].at("model") == "one" && calls[2].at("model") == "two", "execution order");
            check(calls[3].at("conversation_id").get<std::string>().find("-review-") != std::string::npos &&
                calls[4].at("conversation_id").get<std::string>().find("-review-") != std::string::npos, "review order");
        }
        std::cout << "Argus workflow integration passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
