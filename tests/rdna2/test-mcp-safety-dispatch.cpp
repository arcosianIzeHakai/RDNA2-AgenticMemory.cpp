#include "server-common.h"
#include "server-mcp.h"
#include "server-tools.h"
#include "subproc.h"
#include "nlohmann/json.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#ifndef LLAMA_TEST_PYTHON_EXECUTABLE
#error LLAMA_TEST_PYTHON_EXECUTABLE is required for the MCP safety integration test
#endif
#ifndef LLAMA_TEST_MCP_FIXTURE
#error LLAMA_TEST_MCP_FIXTURE is required for the MCP safety integration test
#endif
#ifndef LLAMA_TEST_MCP_LARGE_OUTPUT_FIXTURE
#error LLAMA_TEST_MCP_LARGE_OUTPUT_FIXTURE is required for the MCP output-boundary integration test
#endif
#ifndef LLAMA_TEST_MCP_HTTP_FIXTURE
#error LLAMA_TEST_MCP_HTTP_FIXTURE is required for the remote-helper HTTP transport test
#endif

namespace fs = std::filesystem;
using test_json = nlohmann::json;

namespace {

void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

struct test_tree {
    fs::path path;
    ~test_tree() { std::error_code ec; fs::remove_all(path, ec); }
};

server_http_res_ptr invoke(server_tools & tools, const test_json & body) {
    const std::function<bool()> never_stop = [] { return false; };
    server_http_req req{{}, {}, "/tools", {}, body.dump(), {}, never_stop};
    return tools.handle_post(req);
}

std::string read_file(const fs::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return {};
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

} // namespace

int main() {
    try {
        const fs::path root = fs::absolute("D:/Codex/work/RDNA2-16GB-Runtime/build/storage-cpu-tests/mcp-safety-dispatch-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        test_tree tree{root};
        fs::create_directories(root);
        const fs::path marker = root / "dispatch-marker.txt";

        common_params params;
        // A remote helper node speaks MCP over HTTP. The fixture is a separate
        // process reached only through the network transport.
        const fs::path http_marker = root / "http-helper.ready";
        common_subproc http_helper;
        require(http_helper.create({LLAMA_TEST_PYTHON_EXECUTABLE, LLAMA_TEST_MCP_HTTP_FIXTURE,
                "18731", http_marker.u8string()},
                subprocess_option_no_window | subprocess_option_inherit_environment),
                "HTTP MCP helper fixture could not start");
        for (int i = 0; i < 100 && !fs::exists(http_marker); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        require(fs::exists(http_marker), "HTTP MCP helper fixture did not become ready");
        struct helper_guard {
            common_subproc & proc;
            ~helper_guard() { proc.terminate(); proc.join(); }
        } guard{http_helper};
        test_json mcp_config = test_json::object();
        mcp_config["mcpServers"]["safety_fixture"] = {
            {"command", LLAMA_TEST_PYTHON_EXECUTABLE},
            {"args", {LLAMA_TEST_MCP_FIXTURE}},
            {"env", {{"MCP_SAFETY_TEST_MARKER", marker.u8string()}}}
        };
        mcp_config["mcpServers"]["large_output"] = {
            {"command", LLAMA_TEST_PYTHON_EXECUTABLE},
            {"args", {LLAMA_TEST_MCP_LARGE_OUTPUT_FIXTURE}}
        };
        mcp_config["mcpServers"]["http_helper"] = {
            {"url", "http://127.0.0.1:18731/mcp"},
            {"timeout_ms", 10000}
        };
        params.mcp_servers_json = mcp_config.dump();

        server_mcp mcp;
        mcp.start(params);
        const auto discovered = mcp.list_tools();
        require(discovered.size() == 6, "MCP fixtures did not return all six tools");
        common_json remote_args;
        remote_args["text"] = "hello";
        const auto remote = mcp.call_tool("http_helper", "echo_remote", remote_args);
        require(remote.dump().find("remote:hello") != std::string::npos,
                "HTTP MCP helper did not echo over the network transport: " + remote.dump());

        server_tools tools;
        tools.setup({}, mcp, "");

        const test_json invalid = {
            {"tool", "safety_fixture_unsafe_eval"},
            // Delimiters are balanced, but the assignment is invalid Python;
            // the parser preflight must reject it before the MCP process runs.
            {"params", {{"language", "python"}, {"code", "answer = ;\n"}}}
        };
        const auto rejected = invoke(tools, invalid);
        require(rejected && rejected->status == 400, "malformed source was not rejected before MCP dispatch");
        const test_json rejection = test_json::parse(rejected->data);
        require(rejection.contains("dispatch_receipt") &&
                rejection["dispatch_receipt"].value("reason_code", std::string()) == "code_ast_validation_failed",
                "live MCP rejection did not preserve the stable CRepair receipt");
        require(!fs::exists(marker), "malformed code crossed the real MCP process boundary");

        const std::string ticket = rejection["dispatch_receipt"].value("crepair_ticket", std::string());
        require(ticket.size() == 64, "preflight rejection did not return an opaque one-use repair ticket");
        test_json repaired = invalid;
        repaired["params"]["code"] = "print('verified')\n";
        repaired["params"]["crepair_ticket"] = ticket;
        const auto executed = invoke(tools, repaired);
        require(executed && executed->status == 200, "valid repaired source did not reach the MCP fixture");
        const std::string marker_bytes = read_file(marker);
        require(marker_bytes == "print('verified')\r\n\r\n",
                "MCP fixture did not receive exactly the verified repaired source once: [" + marker_bytes + "]");

        const auto replay = invoke(tools, repaired);
        require(replay && replay->status == 400, "consumed repair ticket was accepted a second time");
        require(read_file(marker) == marker_bytes, "replayed repair ticket crossed the MCP process boundary");

        const auto large = invoke(tools, test_json{{"tool", "large_output_large_output"}, {"params", test_json::object()}});
        require(large && large->status == 200, "oversized MCP result did not complete successfully");
        const test_json large_result = test_json::parse(large->data);
        require(large_result.contains("plain_text_response") && large_result["plain_text_response"].is_string(),
                "oversized MCP result did not preserve the /tools text response shape");
        const std::string bounded_text = large_result["plain_text_response"].get<std::string>();
        // 1179 - oversized output is no longer cut with a dead marker: the
        // response is a bounded first view plus a content-addressed handle and
        // the rest is paged in by range through the runtime op.
        require(bounded_text.rfind("[Tool output is large and pageable.", 0) == 0,
                "oversized MCP output did not carry the pageable-output notice");
        const size_t envelope_at = bounded_text.find('\n');
        require(envelope_at != std::string::npos, "oversized MCP output did not embed the shaping envelope");
        const test_json envelope = test_json::parse(bounded_text.substr(envelope_at + 1));
        require(envelope.is_object() && envelope.value("source_id", std::string()).rfind("toolout-", 0) == 0,
                "oversized MCP output did not return a content-addressed source id");
        const std::string view = envelope.value("text", std::string());
        require(envelope.value("view_offset", uint64_t(0)) == 0 &&
                        envelope.value("view_bytes", uint64_t(0)) == view.size() &&
                        view.size() <= 64 * 1024,
                "oversized MCP output view is not the bounded first page");
        require(envelope.value("total_bytes", uint64_t(0)) == uint64_t(400000) * 3 &&
                        envelope.value("next_offset", uint64_t(0)) == view.size() && envelope.value("has_more", false),
                "oversized MCP output envelope does not describe the remaining pages");
        require(view.size() >= 3 &&
                        static_cast<unsigned char>(view[view.size() - 3]) == 0xe7 &&
                        static_cast<unsigned char>(view[view.size() - 2]) == 0x95 &&
                        static_cast<unsigned char>(view[view.size() - 1]) == 0x8c,
                "UTF-8 MCP output shaping split a multibyte character");

        const auto mcp_snap = mcp.status_snapshot();
        require(mcp_snap.value("server_count", size_t(0)) == 3 &&
                mcp_snap.value("tool_count", size_t(0)) == 6,
                "MCP status_snapshot reported wrong server/tool count");
        std::string mcp_err;
        require(mcp.refresh_tools("safety_fixture", &mcp_err), "MCP refresh_tools failed: " + mcp_err);
        require(mcp.restart_server("safety_fixture", &mcp_err), "MCP restart_server failed: " + mcp_err);

        std::cout << "MCP CRepair dispatch integration: invalid source blocked, corrected source dispatched once, replay blocked\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
}
