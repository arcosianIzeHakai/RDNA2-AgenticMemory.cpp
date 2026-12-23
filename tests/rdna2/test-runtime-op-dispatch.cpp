// The consolidated runtime HTTP surface: every runtime feature is an op on
// the one /v1/runtime path, dispatched by RuntimeHub::handle_http.
#include "server-log-service.h"
#include "server-runtime-hub.h"

#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

unsigned checks = 0;

void require(bool condition, const std::string & message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

void set_env(const char * name, const std::string & value) {
#if defined(_WIN32)
    if (_putenv_s(name, value.c_str()) != 0) throw std::runtime_error("failed setting test environment");
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error("failed setting test environment");
#endif
}

nlohmann::json parse(const std::string & text) {
    return nlohmann::json::parse(text);
}

bool contains(const nlohmann::json & array, const std::string & value) {
    if (!array.is_array()) return false;
    for (const auto & item : array) {
        if (item.is_string() && item.get<std::string>() == value) return true;
    }
    return false;
}

} // namespace

int main() {
    try {
        // The data dir lives under this test's build directory (passed by
        // CMake), never a developer machine path.
        const std::filesystem::path test_data =
                std::filesystem::path(LLAMA_TEST_BINARY_DIR) / "runtime-op-dispatch-data";
        std::error_code cleanup_error;
        std::filesystem::remove_all(test_data, cleanup_error);
        const auto local_app_data = test_data / "local-app-data";
        const auto workspace = test_data / "workspace";
        std::filesystem::create_directories(local_app_data);
        std::filesystem::create_directories(workspace);
        set_env("LOCALAPPDATA", local_app_data.u8string());
        set_env("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        set_env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");

        auto & hub = server_runtime_hub::RuntimeHub::instance();

        // 1. The bare GET is the generated op index: every entry carries
        //    op/methods/args/summary and nothing advertises a second path.
        const auto index_reply = hub.handle_http("GET", "/v1/runtime", "");
        require(index_reply.status == 200, "bare GET /v1/runtime failed: " + index_reply.body);
        const auto index = parse(index_reply.body);
        require(index.value("path", std::string()) == "/v1/runtime", "the index does not name the one runtime path");
        require(index.contains("ops") && index.at("ops").is_array() && !index.at("ops").empty(),
                "the index has no ops");
        std::set<std::string> op_names;
        bool logs_entry = false;
        for (const auto & entry : index.at("ops")) {
            require(entry.contains("op") && entry.contains("methods") &&
                    entry.contains("args") && entry.contains("summary"),
                    "an index entry is missing op/methods/args/summary: " + entry.dump());
            require(!entry.contains("path"), "the index still advertises a per-op path: " + entry.dump());
            const auto name = entry.at("op").get<std::string>();
            op_names.insert(name);
            if (name == "logs") {
                logs_entry = true;
                require(contains(entry.at("methods"), "GET") && contains(entry.at("methods"), "DELETE"),
                        "logs must advertise GET and DELETE");
                for (const char * arg : {"feature", "level", "after", "limit"}) {
                    require(contains(entry.at("args"), arg), std::string("logs args are missing ") + arg);
                }
            } else {
                require(entry.at("args").empty(),
                        "an op advertises generic args that strict handlers may reject: " + entry.dump());
            }
        }
        require(logs_entry, "the index has no logs op");
        require(op_names.count("status") == 1, "the index has no status op");
        // The hub served personas before this consolidation; the op surface
        // must not lose it.
        require(op_names.count("personas") == 1, "the index has no personas op");

        // 2. GET routing reaches the same handler as the internal path form.
        const auto direct = hub.handle_http("GET", "/v1/runtime/status", "");
        const auto op = hub.handle_http("GET", "/v1/runtime?op=status", "");
        require(direct.status == 200 && op.status == 200, "status did not route through the dispatcher");
        require(parse(op.body).value("ledger_persistent", false),
                "the dispatched status is not the real status handler");
        require(hub.handle_http("GET", "/v1/runtime?op=runtime.status", "").status == 200,
                "the runtime. prefix is not accepted");

        // 3. POST routing: the envelope's params (and flat fields) reach the op.
        const auto post_reply = hub.handle_http("POST", "/v1/runtime",
                R"({"op":"speculative.plan","params":{"effort":"low"}})");
        require(post_reply.status == 200, "POST speculative.plan failed: " + post_reply.body);
        require(parse(post_reply.body).contains("thinking_budget"),
                "the dispatched POST is not the real speculative.plan handler");
        const auto flat_reply = hub.handle_http("POST", "/v1/runtime",
                R"({"op":"speculative.plan","effort":"low"})");
        require(flat_reply.status == 200, "flat envelope fields were not forwarded: " + flat_reply.body);

        // Typed query values are merged as JSON scalars, not as strings: a
        // numeric field reaches the handler as a number (a string threw).
        require(hub.handle_http("POST", "/v1/runtime?op=speculative.plan&max_tokens=64", "").status == 200,
                "a numeric query arg did not reach the handler as a number");
        const auto wrong_type = hub.handle_http("POST", "/v1/runtime?op=speculative.plan&max_tokens=abc", "");
        require(wrong_type.status == 400, "a wrong-typed query arg was not a 400");
        require(wrong_type.body.find("argument type error") != std::string::npos,
                "the wrong-type error is not explicit: " + wrong_type.body);
        // Non-UTF-8 query bytes are a 400, never a serialization 500.
        require(hub.handle_http("GET", "/v1/runtime?op=status&x=%FF", "").status == 400,
                "invalid UTF-8 query bytes were not refused with 400");

        // Steering through the op: the reply describes the real state (applied
        // at the next generation boundary) and the generation key advances.
        // Invalid geometry is refused and keeps the previous profile.
        hub.set_steering_model_limits(4, 2);
        const std::string unsteered = hub.active_steering_generation_key();
        const auto steer = [&](const nlohmann::json & args) {
            return hub.handle_http("POST", "/v1/runtime",
                    nlohmann::json{{"op", "steer"}, {"params", args}}.dump());
        };
        const auto stored = steer({{"model_tag", "test-model"}, {"task_tag", "tool_calling"},
                {"layer_index", 1}, {"strength", 1.0}, {"vector", {0.1, 0.2, 0.3, 0.4}}});
        require(stored.status == 200, "the steer op failed: " + stored.body);
        const auto stored_body = parse(stored.body);
        require(stored_body.value("advisory_only", true) == false,
                "the steer reply still claims the profile is advisory-only");
        require(stored_body.value("applies_at", std::string()) == "next_generation_boundary",
                "the steer reply does not say when the profile applies");
        const std::string steered = hub.active_steering_generation_key();
        require(!steered.empty() && steered != unsteered, "steering did not advance the generation key");
        require(stored_body.value("generation", std::string()) == steered,
                "the reply's generation is not the live one");
        const auto active = hub.active_steering("test-model");
        require(active.enabled && active.layer == 1 && active.vector.size() == 4,
                "the stored steering profile is not the active one");
        const auto short_vector = steer({{"layer_index", 1}, {"vector", {0.1, 0.2, 0.3}}});
        require(short_vector.status == 400, "a wrong-sized steering vector was accepted");
        require(parse(short_vector.body).value("kept_previous_profile", false),
                "the wrong-sized refusal does not say the previous profile was kept");
        const auto bad_layer = steer({{"layer_index", 2}, {"vector", {0.1, 0.2, 0.3, 0.4}}});
        require(bad_layer.status == 400, "an out-of-range steering layer was accepted");
        require(hub.active_steering_generation_key() == steered,
                "a refused steering request changed the active generation");
        hub.clear_steering_vectors();

        // 4. An unknown op is 400 and its list is exactly the index's list.
        const auto unknown = hub.handle_http("GET", "/v1/runtime?op=does.not.exist", "");
        require(unknown.status == 400, "an unknown op was not refused with 400");
        const auto unknown_body = parse(unknown.body);
        require(unknown_body.contains("ops") && unknown_body.at("ops").is_array(),
                "the unknown-op error carries no allowed list");
        std::set<std::string> allowed;
        for (const auto & name : unknown_body.at("ops")) allowed.insert(name.get<std::string>());
        require(allowed == op_names, "the unknown-op list differs from the index's op list");

        // 5. A known op with the wrong method is 405 with its methods.
        const auto wrong_method = hub.handle_http("DELETE", "/v1/runtime?op=status", "");
        require(wrong_method.status == 405, "DELETE status was not refused with 405");
        require(parse(wrong_method.body).at("methods") == nlohmann::json::array({"GET"}),
                "the method error does not name GET");

        // A method suffix in the op name is enforced, not ignored.
        require(hub.handle_http("GET", "/v1/runtime?op=logs.delete", "").status == 405,
                "GET logs.delete was not refused");
        require(hub.handle_http("DELETE", "/v1/runtime?op=logs.get", "").status == 405,
                "DELETE logs.get was not refused");

        // 6. Argument validation stays with the op handler.
        for (const char * query : {"feature=bogus", "level=bogus", "after=not-a-number"}) {
            const auto bad = hub.handle_http("GET", std::string("/v1/runtime?op=logs&") + query, "");
            require(bad.status == 400, std::string("logs accepted an invalid argument: ") + query);
        }
        const auto bad_feature = parse(hub.handle_http("GET", "/v1/runtime?op=logs&feature=bogus", "").body);
        require(bad_feature.contains("allowed"), "the feature error does not list the allowed features");

        // 7. Logs roundtrip: GET reads the ring, DELETE clears it.
        require(hub.handle_http("DELETE", "/v1/runtime?op=logs", "").status == 204, "logs clear did not return 204");
        server_log_service::buffer().add(server_log_service::level::info, "server", "dispatch-one");
        server_log_service::buffer().add(server_log_service::level::warn, "ssd", "dispatch-two");
        const auto read = parse(hub.handle_http("GET", "/v1/runtime?op=logs&feature=ssd&limit=10", "").body);
        require(read.at("entries").size() == 1 &&
                read.at("entries").at(0).value("text", std::string()) == "dispatch-two",
                "logs did not filter by feature: " + read.dump());
        // The dispatcher's own audit line for the GET above is in the ring by
        // now, so page after the current tail, not after the response's seq.
        const auto after = parse(hub.handle_http("GET",
                "/v1/runtime?op=logs&after=" + std::to_string(server_log_service::buffer().last_seq()), "").body);
        require(after.at("entries").empty(), "logs ignored the after sequence");
        require(hub.handle_http("DELETE", "/v1/runtime?op=logs", "").status == 204, "logs clear did not return 204");
        require(parse(hub.handle_http("GET", "/v1/runtime?op=logs", "").body).at("entries").empty(),
                "logs were not cleared");

        // 8. DELETE without an op lists the DELETE-capable ops only.
        const auto no_op = hub.handle_http("DELETE", "/v1/runtime", "");
        require(no_op.status == 400, "DELETE without an op was not refused");
        require(parse(no_op.body).at("ops") == nlohmann::json::array({"logs"}),
                "DELETE without an op does not list logs");

        std::cout << "[PASS] runtime op dispatch checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
