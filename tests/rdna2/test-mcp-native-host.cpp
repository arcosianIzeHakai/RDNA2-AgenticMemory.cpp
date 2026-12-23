// 1176 - native MCP host and server: child lifecycle state machine against a
// mock child for fault injection, then the same lifecycle against a REAL
// spawned MCP child (this binary in --mcp-child mode, speaking JSON-RPC over
// stdio through the runtime's own MCP server), timeout kill, restart policy,
// schema canonicalization and a full JSON-RPC handshake round trip of the
// runtime-as-MCP-server. Model-free.
#include "server-mcp-native.h"

#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace server_mcp_native;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

// Counters outlive every child: a timeout kills and replaces the child, so a
// raw pointer to it must not be dereferenced after the call returns.
struct mock_counters {
    int starts = 0;
    int stops = 0;
    int calls = 0;
};

class mock_child : public child_process {
public:
    std::shared_ptr<mock_counters> counters = std::make_shared<mock_counters>();
    bool start_ok = true;
    bool healthy_value = true;
    call_result next_result = call_result::ok;
    nlohmann::json next_reply = {{"jsonrpc", "2.0"}, {"id", 1}, {"result", {{"ok", true}}}};

    bool start(std::string & error) override {
        ++counters->starts;
        if (!start_ok) { error = "mock start failure"; return false; }
        return true;
    }
    void stop() override { ++counters->stops; }
    bool healthy() const override { return healthy_value; }
    call_result call(const nlohmann::json &, int, nlohmann::json & reply, std::string & error) override {
        ++counters->calls;
        if (next_result == call_result::ok) {
            reply = next_reply;
            return call_result::ok;
        }
        error = next_result == call_result::timeout ? "mock timeout" : "mock call error";
        return next_result;
    }
};

struct mock_factory {
    // The host owns every child; the factory keeps raw pointers for inspection.
    std::vector<mock_child *> children;
    std::shared_ptr<mock_counters> counters = std::make_shared<mock_counters>();
    bool start_ok = true;
    call_result next_result = call_result::ok;

    std::function<std::unique_ptr<child_process>(const server_spec &)> function() {
        return [this](const server_spec &) -> std::unique_ptr<child_process> {
            auto child = std::make_unique<mock_child>();
            child->counters = counters;
            child->start_ok = start_ok;
            child->next_result = next_result;
            children.push_back(child.get());
            return std::unique_ptr<child_process>(std::move(child));
        };
    }
    mock_child * last() const { return children.empty() ? nullptr : children.back(); }
};

void test_lifecycle_state_machine() {
    int64_t now = 100;
    mock_factory factory;
    host h(factory.function(), [&now]() { return now; });
    std::string error;
    server_spec spec;
    spec.name = "filesystem";
    spec.call_timeout_ms = 5000;
    spec.policy.max_restarts = 2;
    CHECK(h.add_server(spec, error));
    CHECK(!h.add_server(spec, error)); // duplicate
    CHECK(h.lifecycle("filesystem").state == child_state::stopped);

    CHECK(h.start("filesystem", error));
    CHECK(h.lifecycle("filesystem").state == child_state::running);
    CHECK(factory.counters->starts == 1);

    nlohmann::json reply;
    now += 5;
    CHECK(h.call("filesystem", {{"jsonrpc", "2.0"}, {"id", 1}, {"method", "ping"}}, reply, error));
    CHECK(reply.at("result").at("ok") == true);
    CHECK(factory.counters->calls == 1);

    // A transport error leaves the child unhealthy; recovery restarts it.
    factory.last()->next_result = call_result::error;
    CHECK(!h.call("filesystem", {{"jsonrpc", "2.0"}, {"id", 2}, {"method", "ping"}}, reply, error));
    CHECK(h.lifecycle("filesystem").state == child_state::unhealthy);
    CHECK(h.recover("filesystem", error));
    CHECK(h.lifecycle("filesystem").state == child_state::running);
    CHECK(h.lifecycle("filesystem").restarts == 1);

    // Explicit stop is idempotent and returns the child to stopped.
    CHECK(h.stop("filesystem", error));
    CHECK(h.lifecycle("filesystem").state == child_state::stopped);
    CHECK(h.stop("filesystem", error));

    // Restart budget is exhausted deterministically.
    factory.start_ok = false;
    CHECK(!h.restart("filesystem", error));
    CHECK(h.lifecycle("filesystem").state == child_state::failed);
    CHECK(h.lifecycle("filesystem").restarts == 2);
    CHECK(!error.empty());
    const auto status = h.status();
    CHECK(status.at("server_count") == 1);
    CHECK(status.at("servers").at(0).at("state") == "failed");
    std::cout << "[ok] child lifecycle state machine\n";
}

void test_timeout_kill() {
    int64_t now = 10;
    mock_factory factory;
    host h(factory.function(), [&now]() { return now; });
    std::string error;
    server_spec spec;
    spec.name = "slow";
    spec.call_timeout_ms = 250;
    spec.policy.max_restarts = 1;
    CHECK(h.add_server(spec, error));
    CHECK(h.start("slow", error));

    mock_child * first = factory.last();
    first->next_result = call_result::timeout;
    nlohmann::json reply;
    CHECK(!h.call("slow", {{"jsonrpc", "2.0"}, {"id", 1}, {"method", "x"}}, reply, error));
    CHECK(error.find("timed out") != std::string::npos);
    CHECK(factory.counters->stops == 1);             // the timed-out child was killed
    CHECK(h.lifecycle("slow").state == child_state::running); // restarted under the policy
    CHECK(h.lifecycle("slow").restarts == 1);
    CHECK(factory.children.size() == 2);

    // With no restart budget left a second timeout leaves the child failed.
    mock_child * second = factory.last();
    second->next_result = call_result::timeout;
    CHECK(!h.call("slow", {{"jsonrpc", "2.0"}, {"id", 2}, {"method", "x"}}, reply, error));
    CHECK(factory.counters->stops == 2);
    CHECK(h.lifecycle("slow").state == child_state::failed);
    CHECK(!h.call("slow", {{"jsonrpc", "2.0"}, {"id", 3}, {"method", "x"}}, reply, error));
    std::cout << "[ok] timeout kill and restart policy\n";
}

server_mcp_tool_def tool_def(const std::string & server, const std::string & name,
        const nlohmann::json & schema, bool read_only = false) {
    server_mcp_tool_def def;
    def.server_name = server;
    def.name = name;
    def.description = "A tool described in prose that is not identity";
    def.input_schema = common_json::parse(schema.dump());
    if (read_only) {
        def.has_annotations = true;
        def.read_only_hint = true;
    }
    return def;
}

void test_live_child_lifecycle(const std::string & self) {
    // A real child process: this test binary re-executes itself as an MCP
    // server over stdio. Nothing is mocked here - spawn, handshake, call,
    // timeout kill and restart all cross real pipes and a real process.
    const auto factory = [](const server_spec & spec) {
        server_mcp_server_config config;
        config.name = spec.name;
        config.command = spec.command;
        config.args = spec.args;
        config.timeout_ms = spec.call_timeout_ms;
        return make_stdio_child(config);
    };
    host h(factory);
    std::string error;

    server_spec live;
    live.name = "live";
    live.call_timeout_ms = 10000;
    live.policy.max_restarts = 2;
    live.command = self;
    live.args = {"--mcp-child"};
    CHECK(h.add_server(live, error));
    CHECK(h.start("live", error)); // real spawn
    CHECK(h.lifecycle("live").state == child_state::running);

    nlohmann::json reply;
    CHECK(h.call("live", {{"jsonrpc", "2.0"}, {"id", 1}, {"method", "initialize"},
            {"params", {{"protocolVersion", "2024-11-05"},
                    {"capabilities", nlohmann::json::object()},
                    {"clientInfo", {{"name", "test"}, {"version", "1"}}}}}}, reply, error));
    CHECK(reply.at("result").at("serverInfo").at("name") == "rdna2-runtime");
    CHECK(h.call("live", {{"jsonrpc", "2.0"}, {"id", 2}, {"method", "tools/list"}}, reply, error));
    CHECK(reply.at("result").at("tools").size() == 3);
    CHECK(h.call("live", {{"jsonrpc", "2.0"}, {"id", 3}, {"method", "tools/call"},
            {"params", {{"name", "runtime_status"}, {"arguments", nlohmann::json::object()}}}}, reply, error));
    CHECK(reply.at("result").at("isError") == false);
    CHECK(reply.at("result").at("content").at(0).at("text").get<std::string>().find("child") != std::string::npos);
    CHECK(h.stop("live", error));
    CHECK(h.lifecycle("live").state == child_state::stopped);

    // Timeout kill on a real hung child, then the restart policy brings a new
    // one up and it answers again.
    server_spec slow;
    slow.name = "slow";
    slow.call_timeout_ms = 3000;
    slow.policy.max_restarts = 2;
    slow.command = self;
    slow.args = {"--mcp-child"};
    CHECK(h.add_server(slow, error));
    CHECK(h.start("slow", error));
    CHECK(!h.call("slow", {{"jsonrpc", "2.0"}, {"id", 9}, {"method", "test/hang"}}, reply, error));
    CHECK(error.find("timed out") != std::string::npos);
    CHECK(h.lifecycle("slow").restarts == 1);
    CHECK(h.lifecycle("slow").state == child_state::running);
    // The restarted child is alive and answers.
    CHECK(h.call("slow", {{"jsonrpc", "2.0"}, {"id", 10}, {"method", "ping"}}, reply, error));
    CHECK(reply.at("result").is_object());
    CHECK(h.stop("slow", error));
    std::cout << "[ok] real MCP child: spawn, health, timeout kill, restart\n";
}

void test_schema_canonicalization() {
    schema_registry reg;
    std::string error;
    const nlohmann::json a = {
        {"type", "object"},
        {"title", "Search"},
        {"properties", {
            {"limit", {{"type", "integer"}, {"description", "how many"}}},
            {"query", {{"type", "string"}}},
        }},
        {"required", {"query", "limit"}},
    };
    const nlohmann::json b = {
        {"properties", {
            {"query", {{"type", "string"}, {"title", "q"}}},
            {"limit", {{"type", "integer"}}},
        }},
        {"required", {"limit", "query", "query"}},
        {"$schema", "https://json-schema.org/draft/2020-12/schema"},
        {"type", "object"},
    };
    CHECK(reg.add(tool_def("srv", "search", a, true), error));
    CHECK(reg.add(tool_def("srv", "search", b), error)); // same tool: replaced
    canonical_tool stored;
    CHECK(reg.get("srv/search", stored));
    // Equivalent schemas canonicalize to the same identity.
    const std::string hash_a = stored.schema_sha256;
    schema_registry other;
    CHECK(other.add(tool_def("srv", "search", b), error));
    canonical_tool second;
    CHECK(other.get("srv/search", second));
    CHECK(hash_a == second.schema_sha256);
    CHECK(stored.input_schema == second.input_schema);
    CHECK(!stored.input_schema.at("properties").at("limit").contains("description"));
    CHECK(stored.input_schema.at("required") == nlohmann::json({"limit", "query"}));
    // A different contract is a different identity.
    schema_registry third;
    CHECK(third.add(tool_def("srv", "search", {{"type", "object"},
            {"properties", {{"query", {{"type", "integer"}}}}}}), error));
    canonical_tool changed;
    CHECK(third.get("srv/search", changed));
    CHECK(changed.schema_sha256 != hash_a);
    // Annotations: read-only only when declared and not destructive. The last
    // add for this tool carried no annotations, so the record is conservative.
    CHECK(reg.get("srv/search", stored));
    CHECK(!stored.read_only);
    schema_registry annotated;
    CHECK(annotated.add(tool_def("srv", "reader", {{"type", "object"}}, true), error));
    canonical_tool reader;
    CHECK(annotated.get("srv/reader", reader));
    CHECK(reader.read_only);
    std::cout << "[ok] schema canonicalization\n";
}

void test_handshake_round_trip() {
    std::string seen_query;
    size_t seen_limit = 0;
    server::services svc;
    svc.archive_search = [&](const std::string & query, size_t limit) {
        seen_query = query;
        seen_limit = limit;
        return nlohmann::json{{"hits", nlohmann::json::array({
            {{"source_id", "aux-1"}, {"snippet", "alpha <script>alert(1)</script> beta"}},
        })}};
    };
    svc.archive_get = [](const std::string & source_id, uint64_t offset, size_t max_bytes) {
        return nlohmann::json{{"source_id", source_id}, {"offset", offset},
                {"max_bytes", max_bytes}, {"text", "exact bytes"}};
    };
    svc.runtime_status = []() { return nlohmann::json{{"ok", true}, {"features", 3}}; };
    server srv(svc);

    // A call before the handshake is refused with the MCP error code.
    auto early = srv.handle({{"jsonrpc", "2.0"}, {"id", 1}, {"method", "tools/list"}});
    CHECK(early.contains("error"));
    CHECK(early.at("error").at("code") == -32002);

    auto init = srv.handle({{"jsonrpc", "2.0"}, {"id", 2}, {"method", "initialize"},
            {"params", {{"protocolVersion", "2024-11-05"}, {"capabilities", nlohmann::json::object()},
                    {"clientInfo", {{"name", "test"}, {"version", "1"}}}}}});
    CHECK(init.at("id") == 2);
    CHECK(init.at("result").at("protocolVersion") == "2024-11-05");
    CHECK(init.at("result").at("capabilities").contains("tools"));
    CHECK(init.at("result").at("serverInfo").at("name") == "rdna2-runtime");
    CHECK(srv.initialized());
    CHECK(!srv.ready());

    // A notification gets no reply.
    const auto notified = srv.handle({{"jsonrpc", "2.0"}, {"method", "notifications/initialized"}});
    CHECK(notified.is_null());
    CHECK(srv.ready());

    auto listed = srv.handle({{"jsonrpc", "2.0"}, {"id", 3}, {"method", "tools/list"}});
    CHECK(listed.at("result").at("tools").size() == 3);
    std::vector<std::string> names;
    for (const auto & tool : listed.at("result").at("tools")) names.push_back(tool.at("name"));
    CHECK(names == std::vector<std::string>({"archive_search", "archive_get", "runtime_status"}));

    auto searched = srv.handle({{"jsonrpc", "2.0"}, {"id", 4}, {"method", "tools/call"},
            {"params", {{"name", "archive_search"}, {"arguments", {{"query", "alpha"}, {"limit", 5}}}}}});
    CHECK(searched.at("result").at("isError") == false);
    CHECK(seen_query == "alpha");
    CHECK(seen_limit == 5);
    const std::string search_text = searched.at("result").at("content").at(0).at("text").get<std::string>();
    CHECK(search_text.find("&lt;script&gt;") != std::string::npos); // escaped, never raw
    CHECK(search_text.find("<script>") == std::string::npos);

    auto got = srv.handle({{"jsonrpc", "2.0"}, {"id", 5}, {"method", "tools/call"},
            {"params", {{"name", "archive_get"}, {"arguments", {{"source_id", "aux-1"},
                    {"offset", 4}, {"max_bytes", 16}}}}}});
    CHECK(got.at("result").at("isError") == false);
    CHECK(got.at("result").at("content").at(0).at("text").get<std::string>().find("exact bytes") != std::string::npos);

    auto status = srv.handle({{"jsonrpc", "2.0"}, {"id", 6}, {"method", "tools/call"},
            {"params", {{"name", "runtime_status"}, {"arguments", nlohmann::json::object()}}}});
    CHECK(status.at("result").at("isError") == false);
    CHECK(status.at("result").at("content").at(0).at("text").get<std::string>().find("features") != std::string::npos);

    // Bound violations and unknown tools are tool errors, not crashes.
    auto bad_limit = srv.handle({{"jsonrpc", "2.0"}, {"id", 7}, {"method", "tools/call"},
            {"params", {{"name", "archive_search"}, {"arguments", {{"query", "a"}, {"limit", 999}}}}}});
    CHECK(bad_limit.at("result").at("isError") == true);
    auto unknown = srv.handle({{"jsonrpc", "2.0"}, {"id", 8}, {"method", "tools/call"},
            {"params", {{"name", "nope"}, {"arguments", nlohmann::json::object()}}}});
    CHECK(unknown.at("result").at("isError") == true);
    auto no_method = srv.handle({{"jsonrpc", "2.0"}, {"id", 9}, {"method", "resources/list"}});
    CHECK(no_method.at("error").at("code") == -32601);

    // Results are bounded: a long payload is clipped and cannot carry raw HTML.
    const std::string long_text(server::max_text_bytes * 2, 'x');
    const std::string bounded = server::bounded_escaped_text(
            "<b>" + long_text + "</b>", server::max_text_bytes);
    CHECK(bounded.size() <= server::max_text_bytes);
    CHECK(bounded.find("<b>") == std::string::npos);
    CHECK(bounded.rfind("&lt;b&gt;", 0) == 0);
    std::cout << "[ok] initialize / tools/list / tools/call round trip\n";
}

void test_stdio_serve_mode() {
    // The standalone stdio serve loop used by `llama-server --mcp-serve`:
    // NDJSON in, one reply line per request, notifications silent, malformed
    // input answered with a JSON-RPC error instead of ending the session.
    server::services svc;
    svc.archive_search = [](const std::string & query, size_t limit) {
        return nlohmann::json{{"query", query}, {"limit", limit}, {"hits", nlohmann::json::array()}};
    };
    svc.archive_get = [](const std::string & source_id, uint64_t offset, size_t) {
        return nlohmann::json{{"source_id", source_id}, {"offset", offset}};
    };
    svc.runtime_status = [] { return nlohmann::json{{"ok", true}, {"stdio", true}}; };
    server srv(svc);
    std::istringstream in(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"stdio","version":"1"}}})"
        "\n"
        R"({"jsonrpc":"2.0","method":"notifications/initialized"})"
        "\n"
        R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"
        "\n"
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"archive_search","arguments":{"query":"stdio","limit":4}}})"
        "\n"
        "{not json}\n"
        "\n"
        R"({"jsonrpc":"2.0","id":4,"method":"resources/list"})"
        "\n");
    std::ostringstream out;
    CHECK(serve_stdio(srv, in, out) == 0);

    std::vector<nlohmann::json> replies;
    std::istringstream lines(out.str());
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty()) replies.push_back(nlohmann::json::parse(line));
    }
    // initialize, tools/list, tools/call, parse error, unknown method: the
    // notification produced nothing.
    CHECK(replies.size() == 5);
    CHECK(replies[0].at("id") == 1);
    CHECK(replies[0].at("result").at("serverInfo").at("name") == "rdna2-runtime");
    CHECK(replies[1].at("id") == 2);
    CHECK(replies[1].at("result").at("tools").size() == 3);
    CHECK(replies[2].at("id") == 3);
    CHECK(replies[2].at("result").at("isError") == false);
    CHECK(replies[3].at("error").at("code") == -32700);
    CHECK(replies[3].at("id").is_null()); // parse errors carry a null id
    CHECK(replies[4].at("error").at("code") == -32601);
    CHECK(replies[4].at("id") == 4);

    // Oversized lines are refused by the message bound, not buffered forever.
    server bounded(svc);
    std::istringstream huge(std::string(server::max_message_bytes + 1, 'x') + "\n");
    std::ostringstream huge_out;
    CHECK(serve_stdio(bounded, huge, huge_out) == 0);
    CHECK(nlohmann::json::parse(huge_out.str()).at("error").at("code") == -32600);
    std::cout << "[ok] standalone stdio MCP serve loop\n";
}

// --mcp-child: this binary as a REAL MCP server child. One JSON-RPC message
// per line in, one reply line out, served by the runtime's own MCP server.
// `test/hang` never answers so the parent's timeout kill is deterministic.
int run_mcp_child() {
    server::services svc;
    svc.archive_search = [](const std::string & query, size_t limit) {
        return nlohmann::json{{"query", query}, {"limit", limit}, {"hits", nlohmann::json::array()}};
    };
    svc.archive_get = [](const std::string & source_id, uint64_t offset, size_t max_bytes) {
        return nlohmann::json{{"source_id", source_id}, {"offset", offset}, {"max_bytes", max_bytes}};
    };
    svc.runtime_status = [] { return nlohmann::json{{"ok", true}, {"child", true}}; };
    server srv(svc);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        nlohmann::json message;
        try { message = nlohmann::json::parse(line); } catch (...) { continue; }
        if (message.value("method", std::string()) == "test/hang") {
            std::this_thread::sleep_for(std::chrono::seconds(10));
            continue;
        }
        const auto reply = srv.handle(message);
        if (!reply.is_null()) {
            std::cout << reply.dump() << "\n";
            std::cout.flush();
        }
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--mcp-child") {
        return run_mcp_child();
    }
    try {
        const std::string self = argc > 1 ? argv[1] : argv[0];
        test_lifecycle_state_machine();
        test_timeout_kill();
        test_live_child_lifecycle(self);
        test_schema_canonicalization();
        test_handshake_round_trip();
        test_stdio_serve_mode();
        std::cout << "PASS test-mcp-native-host checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-mcp-native-host checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
