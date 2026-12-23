#include "server-runtime-hub.h"
#include "server-tool-evolution-host.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

static size_t checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error(std::to_string(__LINE__) + ": " #expr); } while (false)

static void env(const char * name, const std::string & value) {
#ifdef _WIN32
    CHECK(_putenv_s(name, value.c_str()) == 0);
#else
    CHECK(setenv(name, value.c_str(), 1) == 0);
#endif
}

int main(int argc, char ** argv) {
    try {
        using nlohmann::json;
        CHECK(argc == 3);
        const auto root = fs::absolute(fs::u8path(argv[1])) /
            ("evolution-host-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto worker = fs::absolute(fs::u8path(argv[2]));
        CHECK(fs::is_regular_file(worker));
        fs::create_directories(root / "workspace");
        fs::create_directories(root / "temp");
        env("LOCALAPPDATA", (root / "local").u8string());
        env("APPDATA", (root / "appdata").u8string());
        env("TEMP", (root / "temp").u8string());
        env("TMP", (root / "temp").u8string());
        env("LLAMA_RUNTIME_WORKSPACE", (root / "workspace").u8string());
        env("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        env("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        env("LLAMA_RUNTIME_TOOL_ARTIFACTS_DIR", (root / "artifacts").u8string());
        env("LLAMA_RUNTIME_TOOL_WORKER", worker.u8string());
        env("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        env("BELLAMA_DOD_REVIEWER_TOKEN", "fixture-reviewer-secret");
        auto & hub = server_runtime_hub::RuntimeHub::instance();
        server_memory_archive::archive archive;
        const server_memory_archive::identity owner{"evolution-profile", "evolution-chat", "main"};
        const std::map<std::string, std::string> reviewer{{"Authorization", "Bearer fixture-reviewer-secret"}};
        auto post = [&](json body, int status = 200, const std::map<std::string, std::string> & headers = std::map<std::string, std::string>{}) {
            if (!body.contains("profile_id")) body["profile_id"] = owner.profile_id;
            if (!body.contains("conversation_id")) body["conversation_id"] = owner.conversation_id;
            if (!body.contains("branch_id")) body["branch_id"] = owner.branch_id;
            auto response = hub.handle_http("POST", "/v1/runtime",
                    json{{"op", "tools.evolve"}, {"params", body}}.dump(), json::object(), headers);
            if (response.status != status) throw std::runtime_error("HTTP " + std::to_string(response.status) + " expected " + std::to_string(status) + ": " + response.body);
            ++checks;
            return json::parse(response.body);
        };
        auto append = [&](const json & result, const std::string & key) {
            std::string source, error;
            const json receipt = {{"schema", 1}, {"call", {{"function", {{"name", "fixture_compute"}, {"arguments", "{\"number\":7}"}}}}},
                    {"result", result}};
            CHECK(archive.append_auxiliary_event(owner, owner.branch_id, "runtime", "runtime_archive_call_v1", "completed", key,
                    common_json::parse(receipt.dump()), source, error));
            return source;
        };
        const auto source = append({{"value", 7}}, "correct");
        const auto failure = append({{"isError", true}}, "failed");
        CHECK(post({{"action", "list"}}).at("supported_capabilities") ==
                json::array({"read_only", "memory_write", "workspace_write", "process_exec", "network_local"}));
        const std::string code = R"CPP(#include <stddef.h>
extern "C" __declspec(dllexport) int __cdecl rdna2_ext_entry(const char *, char * output, size_t cap) {
    const char result[] = "{\"value\":7}";
    if (cap < sizeof(result)) return 1;
    for (size_t i = 0; i < sizeof(result); ++i) output[i] = result[i];
    return 0;
}
)CPP";
        const auto id = post({{"action", "discover"}, {"name", "fixture_compute"}, {"description", "Exact archived computation"},
                {"source", code}, {"capability", "read_only"}}).at("id").get<std::string>();
        post({{"action", "fixture"}, {"id", id}, {"source_id", failure}}, 409);
        post({{"action", "fixture"}, {"id", id}, {"source_id", source}, {"expected_result", {{"value", 8}}}}, 409);
        post({{"action", "fixture"}, {"id", id}, {"source_id", source}});
        post({{"action", "review"}, {"id", id}, {"approve", true}, {"note", "reviewed"}}, 403);
        post({{"action", "replay"}, {"id", id}}, 403);
        server_runtime_hub::RuntimeHub::configure_runtime_tools(true, true, false);
        post({{"action", "invoke"}, {"id", id}, {"input", {{"number", 7}}}}, 409);
        post({{"action", "replay"}, {"id", id}});
        post({{"action", "review"}, {"id", id}, {"approve", true}, {"note", "Verified exact archived result"}}, 200, reviewer);
        post({{"action", "promote"}, {"id", id}});
        // 1273 - promotion registers the tool in the runtime tool registry: it
        // is enabled, appears in the model's tool list and dispatches by name.
        // The registry entry is a manifest; the dispatcher still reauthenticates.
        CHECK(server_runtime_hub::RuntimeHub::is_runtime_tool_enabled("fixture_compute"));
        bool listed = false;
        for (const auto & tool : server_runtime_hub::RuntimeHub::with_runtime_tools(common_json::parse("[]"), false)) {
            if (tool.at("function").value("name", std::string()) == "fixture_compute") listed = true;
        }
        CHECK(listed);
        const auto dispatched = hub.execute_tool(owner.profile_id, owner.conversation_id, owner.branch_id,
                "fixture_compute", {{"number", 7}});
        CHECK(dispatched.at("value") == 7);
        CHECK(dispatched.at("evolution").at("candidate_id") == id);
        const auto invoked = post({{"action", "invoke"}, {"id", id}, {"input", {{"number", 7}}}});
        CHECK(json::parse(invoked.at("output_json").get<std::string>()) == json({{"value", 7}}));
        post({{"action", "invoke"}, {"id", id}, {"profile_id", "foreign-profile"}}, 404);
        std::cout << checks << " isolated tool host checks passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
