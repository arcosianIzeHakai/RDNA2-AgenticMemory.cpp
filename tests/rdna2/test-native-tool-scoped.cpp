#include "server-tools.h"
#include "server-tool-replay.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

namespace fs = std::filesystem;
using test_json = nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)
static void environment(const char * key, const std::string & value) {
#if defined(_WIN32)
    CHECK(_putenv_s(key, value.c_str()) == 0);
#else
    CHECK(setenv(key, value.c_str(), 1) == 0);
#endif
}
static void put(const fs::path & path, const std::string & bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), std::streamsize(bytes.size()));
    CHECK(bool(output));
}
static test_json result(const server_http_res_ptr & response) {
    CHECK(response && response->status == 200 && !response->is_stream());
    server_tool_replay::transcript_result_envelope envelope;
    std::string error;
    CHECK(server_tool_replay::parse_transcript_result_envelope(server_memory_archive::json::parse(response->data), envelope, error));
    CHECK(envelope.present);
    CHECK(envelope.receipt_sha256 == response->headers.at("x-llama-tool-receipt"));
    return test_json::parse(envelope.result_bytes);
}
int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::runtime_error("provide private D: fixture base");
        const auto base = fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("rdna2-native-tool-scoped-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto workspace = root / "workspace";
        fs::create_directories(workspace);
        put(workspace / "readme.txt", "first line\nsecond line\n");
        put(root / "outside.txt", "must not be read by scoped API\n");
        environment("LOCALAPPDATA", (root / "local-app-data").u8string());
        environment("APPDATA", (root / "app-data").u8string());
        environment("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        environment("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        environment("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        for (const char * key : {"LLAMA_RUNTIME_EMBED_MODEL", "LLAMA_RUNTIME_RERANK_MODEL", "LLAMA_RUNTIME_SMALL_MODEL"})
            environment(key, (root / "no-models/absent.gguf").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
        server_mcp mcp;
        server_tools tools;
        tools.setup({"read_file", "grep_search", "file_glob_search", "get_info", "write_file"}, mcp, "");
        const server_tools::read_only_scope scope{"scope-profile", "scope-conversation", "scope-branch", workspace.u8string()};
        size_t dispatches = 0;
        test_json observed;
        std::map<std::string, std::string> observed_headers;
        const auto ordinary_dispatch = tools.handle_post;
        tools.handle_post = [&](const server_http_req & request) {
            ++dispatches;
            observed = test_json::parse(request.body);
            observed_headers = request.headers;
            return ordinary_dispatch(request);
        };
        std::string error;
        test_json definition;
        const test_json args = {{"path", "readme.txt"}, {"start_line", 1}, {"append_loc", false}};
        const auto original_args = args.dump();
        CHECK(tools.preflight_read_only(scope, "read_file", args, definition, error));
        CHECK(error.empty() && args.dump() == original_args && dispatches == 0);
        const auto native = std::find_if(tools.tools.begin(), tools.tools.end(), [](const auto & tool) { return tool->name == "read_file"; });
        CHECK(native != tools.tools.end());
        CHECK(definition == test_json::parse((*native)->get_definition().dump()));
        CHECK(definition.at("function").at("parameters").at("properties").at("path").at("x-rdna-domain") == "filesystem_path");
        CHECK(tools.preflight_read_only(scope, "grep_search", {{"path", "readme.txt"}, {"pattern", "first"}}, definition, error));
        CHECK(tools.preflight_read_only(scope, "file_glob_search", {{"path", "."}}, definition, error));
        CHECK(tools.preflight_read_only(scope, "get_info", test_json::object(), definition, error));
        const auto reject = [&](const std::string & name, const test_json & invalid, const server_tools::read_only_scope & context) {
            const size_t before = dispatches;
            CHECK(!tools.preflight_read_only(context, name, invalid, definition, error));
            CHECK(!error.empty());
            const auto response = tools.invoke_read_only_scoped(context, name, invalid);
            CHECK(response && response->status == 400 && !response->is_stream());
            CHECK(dispatches == before);
        };
        reject("read_file", test_json::object(), scope);
        CHECK(definition.at("function").at("name") == "read_file"); // exact definition remains available on invalid args
        reject("read_file", {{"path", "readme.txt"}, {"start_line", "1"}}, scope);
        reject("read_file", {{"path", "readme.txt"}, {"append_loc", "false"}}, scope);
        reject("read_file", {{"path", "readme.txt"}, {"start_line", uint64_t(INT_MAX)+1}}, scope);
        reject("read_file", {{"path", "readme.txt"}, {"start_line", std::numeric_limits<int64_t>::min()}}, scope);
        for (const char * key : {"cwd", "runtime", "resp_type", "conversation_id", "profile_id", "branch_id", "unknown"}) {
            auto injected = args; injected[key] = "injected";
            reject("read_file", injected, scope);
        }
        reject("read_file", {{"path", "../outside.txt"}}, scope);
        reject("read_file", {{"path", (root / "outside.txt").u8string()}}, scope);
        reject("read_file", {{"path", std::string("readme.txt\0extra", 16)}}, scope);
        reject("write_file", {{"path", "forbidden.txt"}, {"content", "must not execute"}}, scope);
        reject("mcp_read_file", args, scope);
        auto invalid_scope = scope; invalid_scope.conversation_id.clear();
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.branch_id = "branch\nspoof";
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.branch_id = "branch with spaces";
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.profile_id.assign(513, 'p');
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.branch_id.assign(513, 'b');
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.conversation_id.assign(1025, 'c');
        reject("read_file", args, invalid_scope);
        invalid_scope = scope; invalid_scope.working_directory = "relative";
        reject("read_file", args, invalid_scope);
        CHECK(!fs::exists(workspace / "forbidden.txt") && dispatches == 0);
        const std::function<bool()> stopped = [] { return true; };
        CHECK(tools.invoke_read_only_scoped(scope, "read_file", args, stopped)->status == 499 && dispatches == 0);
        auto first = tools.invoke_read_only_scoped(scope, "read_file", args);
        CHECK(dispatches == 1 && observed.at("params") == args && observed.at("stream") == false);
        CHECK(observed_headers.at("X-Llama-Profile-Id") == scope.profile_id &&
              observed_headers.at("X-Llama-Conversation-Id") == scope.conversation_id &&
              observed_headers.at("X-Llama-Branch-Id") == scope.branch_id);
        CHECK(first->headers.at("x-llama-tool-replay") == "miss");
        CHECK(result(first).at("plain_text_response") == "first line\nsecond line\n");
        auto hit = tools.invoke_read_only_scoped(scope, "read_file", args);
        CHECK(dispatches == 2 && hit->headers.at("x-llama-tool-replay") == "hit");
        CHECK(hit->data == first->data && result(hit) == result(first));
        auto other = scope; other.branch_id = "independent-branch";
        auto branch = tools.invoke_read_only_scoped(other, "read_file", args);
        CHECK(branch->headers.at("x-llama-tool-replay") == "miss" && branch->data != first->data);
        CHECK(result(branch) == result(first));
        put(workspace / "readme.txt", "changed line\n");
        auto changed = tools.invoke_read_only_scoped(scope, "read_file", args);
        CHECK(changed->headers.at("x-llama-tool-replay") == "miss" && result(changed).at("plain_text_response") == "changed line\n");
        auto grep = tools.invoke_read_only_scoped(scope, "grep_search", {{"path", "readme.txt"}, {"pattern", "changed"}});
        CHECK(result(grep).at("plain_text_response").get<std::string>().find("changed") != std::string::npos);
        auto files = tools.invoke_read_only_scoped(scope, "file_glob_search", {{"path", "."}, {"include", "*.txt"}});
        CHECK(result(files).at("entries").size() == 1);
        CHECK(args.dump() == original_args);
        std::cout << "native-tool-scoped checks=" << checks << " PASS; fixture=" << root.u8string() << "\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "native-tool-scoped FAIL: " << ex.what() << "\n";
        return 1;
    }
}
