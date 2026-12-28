// Argus native tools + background tasks: injection, consult/review dispatch,
// exact-prompt transcripts, unbounded member loops, task lifecycle with
// owner-unload handoff, DoD gating and the observation-only watchdog.
// Model-free: the chat backend and task processes are scripted seams.
#include "server-argus-inference.h"
#include "server-argus-native.h"
#include "server-runtime-hub.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using njson = nlohmann::json;
using server_runtime_hub::RuntimeHub;
using namespace std::chrono_literals;

static unsigned checks = 0;
static void check(bool ok, const std::string & message) {
    ++checks;
    if (!ok) throw std::runtime_error(message + " (check " + std::to_string(checks) + ")");
}
static void env(const char * key, const std::string & value) {
#ifdef _WIN32
    check(_putenv_s(key, value.c_str()) == 0, "environment");
#else
    check(setenv(key, value.c_str(), 1) == 0, "environment");
#endif
}
template <class F>
static void wait_for(F predicate, const char * message) {
    const auto deadline = std::chrono::steady_clock::now() + 30s;
    while (!predicate()) {
        check(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::sleep_for(20ms);
    }
}
static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char ** argv) {
    try {
        check(argc == 2, "provide private test directory");
        auto root = fs::absolute(fs::u8path(argv[1])) /
                    ("argus-native-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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

        // --- A3: injection for any client, deduped by name -----------------
        {
            const auto tools = RuntimeHub::with_runtime_tools(common_json::parse("[]"), false);
            std::vector<std::string> names;
            for (const auto & tool : tools) {
                if (tool.is_object() && tool.contains("function"))
                    names.push_back(tool.at("function").value("name", std::string()));
            }
            for (const auto & expected : server_argus_native::native_tool_names())
                check(std::find(names.begin(), names.end(), expected) != names.end(),
                      "native tool not injected: " + expected);
            njson client = njson::array({{{"type", "function"},
                                          {"function", {{"name", "argus_consult"},
                                                        {"description", "client copy"},
                                                        {"parameters", njson::object()}}}}});
            const auto deduped = RuntimeHub::with_runtime_tools(common_json::parse(client.dump()), false);
            unsigned consults = 0;
            for (const auto & tool : deduped)
                if (tool.is_object() && tool.contains("function") &&
                    tool.at("function").value("name", std::string()) == "argus_consult") ++consults;
            check(consults == 1, "native tool duplicated by injection");
        }

        // --- Effective feature-config policy: every cap defaults to 0 -------
        {
            auto r = hub.handle_http("GET", "/v1/runtime/argus", "");
            check(r.status == 200, r.body);
            const auto status = njson::parse(r.body);
            const auto extensions = status.at("policy").at("extensions");
            const auto mission_budgets = extensions.at("mission_budgets").at("value");
            const auto sweep_budgets = extensions.at("sweep_budgets").at("value");
            const auto tree_budgets = extensions.at("tree_budgets").at("value");
            for (const auto * budgets : {&mission_budgets, &sweep_budgets}) {
                check(budgets->value("max_steps", -1) == 0, "effective max_steps must default to 0 (unlimited)");
                check(budgets->value("max_wall_ms", int64_t(-1)) == 0, "effective max_wall_ms must default to 0");
                check(budgets->value("max_tokens", int64_t(-1)) == 0, "effective max_tokens must default to 0");
            }
            check(tree_budgets.value("max_total_steps", int64_t(-1)) == 0, "effective max_total_steps must default to 0");
            check(tree_budgets.value("max_total_tokens", int64_t(-1)) == 0, "effective max_total_tokens must default to 0");
            check(tree_budgets.value("max_total_wall_ms", int64_t(-1)) == 0, "effective max_total_wall_ms must default to 0");
        }

        // --- Scripted backend ----------------------------------------------
        std::mutex mu;
        std::vector<njson> calls;
        std::atomic<bool> review_tool_first{true};
        server_argus_inference::set_backend(
            [] { return njson::array({{{"id", "one"}}, {{"id", "two"}}}); },
            [&](const std::string & model, const njson & request, const server_argus_inference::stop_fn &,
                const server_argus_inference::progress_fn &) {
                {
                    std::lock_guard<std::mutex> lock(mu);
                    calls.push_back(request);
                }
                const std::string prompt = request.at("messages").at(request.at("messages").size() - 1)
                                               .value("content", std::string());
                const std::string first_user = request.at("messages").at(0).value("content", std::string());
                auto pending_read = [&] {
                    return njson{{"ok", true}, {"content", ""}, {"reasoning", ""},
                                 {"finish_reason", "tool_calls"},
                                 {"pending_tool_calls", njson::array({{{"id", "call-loop"},
                                                                      {"type", "function"},
                                                                      {"function", {{"name", "read_file"},
                                                                                    {"arguments", "{\"path\":\"a.txt\"}"}}}}})},
                                 {"usage", njson::object()}};
                };
                const bool review = first_user.find("ONLY a JSON object") != std::string::npos ||
                                    first_user.find("Review the actual mission evidence") != std::string::npos;
                if (review) {
                    unsigned tool_messages = 0;
                    for (const auto & message : request.at("messages"))
                        if (message.value("role", std::string()) == "tool") ++tool_messages;
                    if (review_tool_first.load() && tool_messages == 0) return pending_read();
                    return njson{{"ok", true},
                                 {"content", njson{{"verdicts", njson::array({{{"id", "c1"},
                                                                               {"verdict", "pass"},
                                                                               {"evidence", "read the file"}}})}}.dump()},
                                 {"reasoning", ""}, {"tool_activity", njson::array()},
                                 {"usage", {{"completion_tokens", 42}}}};
                }
                if (first_user.find("LOOPSTEP") != std::string::npos) {
                    unsigned tool_messages = 0;
                    for (const auto & message : request.at("messages"))
                        if (message.value("role", std::string()) == "tool") ++tool_messages;
                    if (tool_messages < 10) return pending_read();
                }
                return njson{{"ok", true},
                             {"content", "member answer from " + model},
                             {"reasoning", "reasoning from " + model},
                             {"tool_activity", njson::array()},
                             {"usage", {{"completion_tokens", 9000}}}};
            });
        server_argus_inference::set_tool_backend(
            [] { return njson::array({{{"tool", "read_file"}}}); },
            [](const njson &, const std::string & name, const njson &, const server_argus_inference::stop_fn &) {
                return njson{{"result", {{"tool", name}, {"text", "contents"}}}};
            });
        struct shutdown_guard {
            RuntimeHub & hub;
            ~shutdown_guard() {
                hub.stop_argus_worker();
                server_argus_inference::set_tool_backend({}, {});
                server_argus_inference::reset_backend();
            }
        } shutdown{hub};

        auto call_tool = [&](const std::string & tool, const njson & args, const std::string & conversation = "native-chat") {
            auto r = hub.handle_http("POST", "/v1/runtime/tool",
                njson{{"tool", tool}, {"params", args}, {"conversation_id", conversation}}.dump());
            check(r.status == 200, r.body);
            return njson::parse(r.body);
        };
        auto captured_user_prompt = [&](const std::string & conversation_id) {
            std::lock_guard<std::mutex> lock(mu);
            std::string found;
            for (const auto & request : calls) {
                if (request.value("conversation_id", std::string()) != conversation_id) continue;
                for (const auto & message : request.at("messages"))
                    if (message.value("role", std::string()) == "user")
                        found = message.value("content", std::string());
            }
            return found;
        };

        // --- A4/A5/A6/A7: synchronous consult, transcript, unbounded loop --
        const auto consult = call_tool("argus_consult",
            {{"question", "What is the airspeed?"}, {"models", {"one", "two"}}, {"mode", "work"}});
        check(consult.value("ok", false), consult.dump());
        check(consult.at("members").size() == 2, "consult must return every member");
        check(consult.at("synthesis").get<std::string>().find("member answer from one") != std::string::npos,
              "synthesis missing member one");
        check(consult.at("synthesis").get<std::string>().find("member answer from two") != std::string::npos,
              "synthesis missing member two");
        check(consult.at("members").at(0).at("tokens").get<int64_t>() == 9000,
              "member tokens must not be bounded by the old 4096 default");
        const std::string consult_mission = consult.at("mission_id").get<std::string>();
        for (size_t i = 0; i < 2; ++i) {
            const std::string conversation = consult_mission + "-member-" + std::to_string(i);
            check(captured_user_prompt(conversation) ==
                      consult.at("members").at(i).at("prompt").get<std::string>(),
                  "consult member prompt is not byte-identical to the recorded prompt");
        }
        const auto transcript = call_tool("argus_mission_transcript", {{"mission_id", consult_mission}});
        check(transcript.value("ok", false), transcript.dump());
        check(transcript.at("members").at(0).at("prompt").get<std::string>() ==
                  consult.at("members").at(0).at("prompt").get<std::string>(),
              "transcript prompt differs from server-recorded prompt");
        check(transcript.at("members").at(0).at("actor").get<std::string>() == "main_model",
              "consult actor must be recorded as main_model");

        // >8 member tool steps complete without a step bound.
        const auto looped = call_tool("argus_consult",
            {{"question", "LOOPSTEP please"}, {"models", {"one"}}, {"mode", "work"}});
        check(looped.value("ok", false), looped.dump());
        check(looped.at("members").at(0).at("tool_activity").size() == 10,
              "member tool loop stopped before 10 steps");

        // --- argus_review with a member executing a real tool --------------
        const auto review = call_tool("argus_review",
            {{"subject", {{"kind", "message"}, {"text", "Two plus two is four."}}},
             {"criteria", {"arithmetic is correct"}}, {"models", {"one"}}});
        check(review.value("ok", false), review.dump());
        check(review.at("members").at(0).at("tool_activity").size() >= 1,
              "review member did not execute its tool");
        check(review.at("verdicts").at(0).at("verdicts").at(0).at("verdict").get<std::string>() == "pass",
              "review verdict not returned");

        // --- Async mission start + transcript -------------------------------
        {
            auto r = hub.handle_http("POST", "/v1/runtime/argus",
                njson{{"op", "native_tool"}, {"tool", "argus_mission_start"}, {"actor", "user"},
                      {"conversation_id", "native-chat"},
                      {"args", {{"goal", "Say hello"}, {"models", {"one"}}, {"criteria", {"greeting said"}}}}}.dump());
            check(r.status == 200, r.body);
            const auto started = njson::parse(r.body);
            check(started.value("ok", false), started.dump());
            const std::string mission_id = started.at("mission_id").get<std::string>();
            {
                const auto deadline = std::chrono::steady_clock::now() + 30s;
                for (;;) {
                    server_argus::mission m;
                    const bool done = hub.argus().get_mission(mission_id, m) &&
                                      m.state == server_argus::mission_state::completed;
                    if (done) break;
                    if (std::chrono::steady_clock::now() >= deadline) {
                        std::cerr << "mission state=" << (hub.argus().get_mission(mission_id, m)
                            ? std::string(server_argus::mission_state_name(m.state)) : std::string("missing"))
                                  << " round_table=" << (hub.argus().get_mission(mission_id, m) ? m.round_table.dump() : std::string()) << "\n";
                        check(false, "native mission did not complete");
                    }
                    std::this_thread::sleep_for(50ms);
                }
            }
            const auto mission_transcript = call_tool("argus_mission_transcript", {{"mission_id", mission_id}});
            check(mission_transcript.at("members").at(0).at("prompt").get<std::string>() ==
                      captured_user_prompt(mission_id + "-member-0"),
                  "mission member prompt is not byte-identical to the sent prompt");
            check(mission_transcript.at("members").at(0).at("actor").get<std::string>() == "user",
                  "mission actor must be recorded");
        }

        // --- Native mission_start parity: request_options survive ----------
        // Canonical path parity with legacy argus start: interp generation
        // options must be stored on the mission and merged into every member
        // request by the workflow, never silently dropped.
        for (const char * mode_c : {"slerp", "lerp", "cog", "block_flow", "dis_flow", "fsr3_of", "rife_hip"}) {
            const std::string mode = mode_c;
            auto r = hub.handle_http("POST", "/v1/runtime/argus",
                njson{{"op", "native_tool"}, {"tool", "argus_mission_start"}, {"actor", "user"},
                      {"conversation_id", "native-chat"},
                      {"args", {{"goal", "Interp parity"}, {"models", {"one"}},
                                {"criteria", {"parity said"}},
                                {"request_options", {{"latent_interp_2x", true},
                                                     {"latent_interp_alpha", 0.7},
                                                     {"latent_interp_mode", mode},
                                                     {"interp_flow_scale", 0.5},
                                                     {"interp_rife_weights", "rife-4.25.packed"},
                                                      }}}}}.dump());
            check(r.status == 200, r.body);
            const auto started = njson::parse(r.body);
            check(started.value("ok", false), started.dump());
            const std::string mid = started.at("mission_id").get<std::string>();
            server_argus::mission stored;
            check(hub.argus().get_mission(mid, stored), "parity mission missing after native start");
            const auto stored_opts = stored.round_table.value("request_options", njson::object());
            check(stored_opts.value("latent_interp_2x", false),
                  "native mission_start dropped latent_interp_2x");
            check(stored_opts.value("latent_interp_alpha", 0.0) == 0.7,
                  "native mission_start dropped latent_interp_alpha");
            check(stored_opts.value("latent_interp_mode", std::string()) == mode,
                  "native mission_start dropped latent_interp_mode");
            check(stored_opts.value("interp_flow_scale", 0.0) == 0.5,
                  "native mission_start dropped interp_flow_scale");
            check(stored_opts.value("interp_rife_weights", std::string()) == "rife-4.25.packed",
                  "native mission_start dropped interp_rife_weights");
            {
                const auto deadline = std::chrono::steady_clock::now() + 30s;
                for (;;) {
                    server_argus::mission m;
                    const bool done = hub.argus().get_mission(mid, m) &&
                                      m.state == server_argus::mission_state::completed;
                    if (done) break;
                    check(std::chrono::steady_clock::now() < deadline, "parity mission did not complete");
                    std::this_thread::sleep_for(50ms);
                }
            }
            bool saw_member = false;
            {
                std::lock_guard<std::mutex> lock(mu);
                for (const auto & request : calls) {
                    if (request.value("conversation_id", std::string()) != mid + "-member-0") continue;
                    saw_member = true;
                    check(request.value("latent_interp_2x", false),
                          "workflow merge dropped latent_interp_2x from member request");
                    check(request.value("latent_interp_alpha", 0.0) == 0.7,
                          "workflow merge dropped latent_interp_alpha from member request");
                    check(request.value("latent_interp_mode", std::string()) == mode,
                          "workflow merge dropped latent_interp_mode from member request");
                    check(request.value("interp_flow_scale", 0.0) == 0.5,
                          "workflow merge dropped interp_flow_scale from member request");
                    check(request.value("interp_rife_weights", std::string()) == "rife-4.25.packed",
                          "workflow merge dropped interp_rife_weights from member request");
                }
            }
            check(saw_member, "no member request captured for parity mission");
        }
        {
            // Unknown interp mode is refused loudly at mission start, never stored.
            auto bad_mode = hub.handle_http("POST", "/v1/runtime/argus",
                njson{{"op", "native_tool"}, {"tool", "argus_mission_start"}, {"actor", "user"},
                      {"conversation_id", "native-chat"},
                      {"args", {{"goal", "Bad mode"}, {"models", {"one"}},
                                {"request_options", {{"latent_interp_mode", "warp9"}}}}}}.dump());
            check(bad_mode.status == 200, bad_mode.body);
            check(!njson::parse(bad_mode.body).value("ok", false),
                  "unknown latent_interp_mode must be refused loudly, not silently stored");
            // Removed rife_vulkan mode is refused loudly at mission start, never stored.
            auto removed_mode = hub.handle_http("POST", "/v1/runtime/argus",
                njson{{"op", "native_tool"}, {"tool", "argus_mission_start"}, {"actor", "user"},
                      {"conversation_id", "native-chat"},
                      {"args", {{"goal", "Removed mode"}, {"models", {"one"}},
                                {"request_options", {{"latent_interp_mode", "rife_vulkan"}}}}}}.dump());
            check(removed_mode.status == 200, removed_mode.body);
            check(!njson::parse(removed_mode.body).value("ok", false),
                  "removed rife_vulkan latent_interp_mode must be refused loudly, not silently stored");
            check(njson::parse(removed_mode.body).dump().find("unsupported and removed") != std::string::npos,
                  "removed rife_vulkan refusal must name the removal and rife_hip replacement");
            // Reserved (workflow-owned) keys are refused loudly, never dropped.
            auto bad = hub.handle_http("POST", "/v1/runtime/argus",
                njson{{"op", "native_tool"}, {"tool", "argus_mission_start"}, {"actor", "user"},
                      {"conversation_id", "native-chat"},
                      {"args", {{"goal", "Bad options"}, {"models", {"one"}},
                                {"request_options", {{"model", "x"}}}}}}.dump());
            check(bad.status == 200, bad.body);
            check(!njson::parse(bad.body).value("ok", false),
                  "reserved request_options key must be refused, not silently dropped");
        }

        // --- A8: task lifecycle with fake processes -------------------------
        {
            auto & store = hub.argus_tasks();
            std::mutex fake_mu;
            std::map<std::string, std::optional<int64_t>> fake_exit;
            std::map<std::string, int64_t> fake_log_size;
            store.set_process_ops(
                [&](const server_argus_native::task_record & task, std::string &) {
                    std::lock_guard<std::mutex> lock(fake_mu);
                    fake_exit[task.id] = std::nullopt;
                    fake_log_size[task.id] = 0;
                    return true;
                },
                [&](const server_argus_native::task_record & task) {
                    std::lock_guard<std::mutex> lock(fake_mu);
                    const auto it = fake_exit.find(task.id);
                    return it == fake_exit.end() ? std::optional<int64_t>() : it->second;
                },
                [&](const server_argus_native::task_record & task) {
                    std::lock_guard<std::mutex> lock(fake_mu);
                    fake_exit[task.id] = 1;
                },
                [&](const server_argus_native::task_record & task) {
                    std::lock_guard<std::mutex> lock(fake_mu);
                    const auto it = fake_log_size.find(task.id);
                    return it == fake_log_size.end() ? int64_t(-1) : it->second;
                });
            store.set_watchdog_ms(60000);
            const int64_t base = now_ms();
            std::string error;
            auto make_task = [&](const std::string & owner, const std::string & title, const std::string & marker) {
                server_argus_native::task_record spec;
                spec.kind = "python";
                spec.script = "print('work')";
                spec.title = title;
                spec.owner = owner;
                spec.criteria = njson::array({marker});
                const auto created = store.create(spec, base, error);
                check(!created.id.empty(), error);
                return created;
            };
            const auto task_a = make_task("one", "Adopt me", "finished-marker");
            check(task_a.state == "running", "task A not running");
            // Watchdog: no progress within the window -> blocked + notified.
            store.tick(base + 120000);
            auto state_a = store.get(task_a.id);
            check(state_a && state_a->state == "blocked", "watchdog did not mark task blocked");
            bool notified = false;
            for (const auto & note : state_a->notifications)
                if (note.value("kind", std::string()) == "blocked_watchdog") notified = true;
            check(notified, "watchdog block did not notify the owner");
            // Owner unload -> handoff_pending (never orphaned).
            store.owner_unloaded("one", base + 130000);
            state_a = store.get(task_a.id);
            check(state_a && state_a->state == "handoff_pending", "owner unload did not hand off");
            check(state_a->owner == "one", "handoff must retain last owner until adoption");
            // Adoption by the second model resumes supervision.
            check(store.send(task_a.id, "two", "adopted", "main_model", base + 140000, error), error);
            state_a = store.get(task_a.id);
            check(state_a && state_a->owner == "two" && state_a->state == "running", "adoption failed");
            // Worker finishes; DoD (marker in log) met at the step boundary.
            {
                std::lock_guard<std::mutex> lock(fake_mu);
                fake_exit[task_a.id] = 0;
            }
            fs::create_directories(fs::path(state_a->log_path).parent_path());
            { std::ofstream out(state_a->log_path); out << "finished-marker\n"; }
            store.tick(base + 150000);
            state_a = store.get(task_a.id);
            check(state_a && state_a->state == "completed", "adopted task did not complete");

            // DoD already met at owner unload -> complete, not orphan.
            const auto task_b = make_task("one", "Done at unload", "marker-b");
            {
                std::lock_guard<std::mutex> lock(fake_mu);
                fake_exit[task_b.id] = 0;
            }
            store.tick(base + 160000);
            auto state_b = store.get(task_b.id);
            check(state_b && state_b->state == "blocked", "DoD-unmet exit must block, not complete");
            fs::create_directories(fs::path(state_b->log_path).parent_path());
            { std::ofstream out(state_b->log_path); out << "marker-b\n"; }
            store.owner_unloaded("one", base + 170000);
            state_b = store.get(task_b.id);
            check(state_b && state_b->state == "completed", "DoD-met task must complete at owner unload");

            // Cancel through the store and the native tool dispatch.
            const auto task_c = make_task("two", "Cancel me", "never");
            check(store.cancel(task_c.id, "test cancel", "main_model", base + 180000, error), error);
            check(store.get(task_c.id)->state == "cancelled", "cancel did not terminate state");

            // task_create / task_list / task_result through the tool surface.
            const auto created_tool = call_tool("task_create",
                {{"command", {{"kind", "python"}, {"script", "print(1)"}}}, {"title", "via tool"}});
            check(created_tool.value("ok", false), created_tool.dump());
            const std::string tool_task = created_tool.at("task_id").get<std::string>();
            const auto listed = call_tool("task_list", njson::object());
            check(listed.value("ok", false) && listed.at("tasks").is_array() && !listed.at("tasks").empty(),
                  "task_list empty");
            const auto result = call_tool("task_result", {{"task_id", tool_task}});
            check(result.value("ok", false), result.dump());
            check(result.at("task").at("owner").get<std::string>() == "main_model",
                  "tool-created task owner must be the calling main model");
        }

        std::cout << "PASS test-argus-native checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "FAIL test-argus-native checks=" << checks << ": " << ex.what() << '\n';
        return 1;
    }
}
