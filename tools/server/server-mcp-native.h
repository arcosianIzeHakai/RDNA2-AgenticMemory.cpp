#pragma once
// 1176 - Native MCP host and server.
//
// Host: manages MCP child-server lifecycles (spawn/stop, health, per-call
// timeouts, restart policy) and a canonical schema registry of normalized tool
// definitions. The existing client-side server_mcp dispatch is untouched; this
// host is a separate seam used by the /v1/runtime/mcp op.
//
// Server: the runtime's own archive search/get and runtime status exposed as a
// standards-compliant MCP server (JSON-RPC 2.0: initialize handshake,
// tools/list, tools/call) over the same message-based transport shape used in
// the client direction. Every result is bounded and escaped.

#include "server-mcp.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace server_mcp_native {

// ---------------------------------------------------------------------------
// Child lifecycle host
// ---------------------------------------------------------------------------

enum class child_state : uint8_t {
    stopped = 0,
    starting,
    running,
    unhealthy,
    restarting,
    failed,
};

const char * child_state_name(child_state value);

enum class call_result : uint8_t {
    ok = 0,
    timeout,
    error,
};

// One MCP child process/transport. The real host adapts server_mcp_stdio; the
// lifecycle tests use a mock.
class child_process {
public:
    virtual ~child_process() = default;
    virtual bool start(std::string & error) = 0;
    virtual void stop() = 0;
    virtual bool healthy() const = 0;
    // Sends one JSON-RPC message and waits at most timeout_ms for one reply.
    virtual call_result call(const nlohmann::json & request, int timeout_ms,
            nlohmann::json & reply, std::string & error) = 0;
};

struct restart_policy {
    int     max_restarts = 3;
    int64_t backoff_ms   = 1000;
};

struct server_spec {
    std::string name;
    int call_timeout_ms = 30000;
    restart_policy policy;
    // Used by the real stdio child factory; the lifecycle tests ignore it.
    std::string command;
    std::vector<std::string> args;
};

struct lifecycle_record {
    child_state state = child_state::stopped;
    int restarts = 0;
    int64_t last_change_ms = 0;
    std::string last_error;
};

class host {
public:
    using clock_fn = std::function<int64_t()>;
    using child_factory = std::function<std::unique_ptr<child_process>(const server_spec & spec)>;

    explicit host(child_factory factory = {}, clock_fn clock = {});

    bool add_server(const server_spec & spec, std::string & error);
    bool has_server(const std::string & name) const;
    bool start(const std::string & name, std::string & error);
    bool stop(const std::string & name, std::string & error);
    bool restart(const std::string & name, std::string & error);
    // Applies the restart policy after a crash/timeout. Bounded by
    // policy.max_restarts; a further failure leaves the child failed.
    bool recover(const std::string & name, std::string & error);

    // One bounded call. A timeout kills the child and applies the restart
    // policy; the call itself still reports failure, never a fabricated reply.
    bool call(const std::string & name, const nlohmann::json & request,
            nlohmann::json & reply, std::string & error);

    lifecycle_record lifecycle(const std::string & name) const;
    nlohmann::json status() const;

    static constexpr size_t max_servers = 16;

    // Runtime bound from the mcp_native_host feature registry.
    void set_max_servers(size_t value);
    size_t max_servers_limit() const;

private:
    struct entry {
        server_spec spec;
        // shared_ptr so a blocking call keeps the child alive even if another
        // thread stops or restarts it.
        std::shared_ptr<child_process> child;
        lifecycle_record record;
    };
    entry * find_locked(const std::string & name);
    const entry * find_locked(const std::string & name) const;
    void touch_locked(entry & e, child_state state, const std::string & error = {});

    mutable std::mutex mutex_;
    std::map<std::string, entry> servers_;
    child_factory factory_;
    clock_fn clock_;
    size_t max_servers_ = max_servers;
};

// ---------------------------------------------------------------------------
// Canonical schema registry
// ---------------------------------------------------------------------------

struct canonical_tool {
    std::string server;
    std::string name;
    std::string qualified_name;
    std::string schema_sha256;
    nlohmann::json input_schema; // canonical form
    bool read_only = false;
};

class schema_registry {
public:
    // Recursively normalizes a JSON Schema for identity: annotations are
    // dropped, object keys are ordered, required/type lists are sorted. The
    // result describes the same argument contract for equivalent inputs.
    static nlohmann::json canonicalize_schema(const nlohmann::json & schema);

    bool add(const server_mcp_tool_def & def, std::string & error);
    bool get(const std::string & qualified_name, canonical_tool & out) const;
    std::vector<canonical_tool> tools() const;
    size_t size() const;
    void clear();
    nlohmann::json to_json() const;

    static constexpr size_t max_tools = 512;

private:
    mutable std::mutex mutex_;
    std::map<std::string, canonical_tool> tools_;
};

// ---------------------------------------------------------------------------
// Runtime as an MCP server
// ---------------------------------------------------------------------------

class server {
public:
    struct services {
        std::function<nlohmann::json(const std::string & query, size_t limit)> archive_search;
        std::function<nlohmann::json(const std::string & source_id, uint64_t offset, size_t max_bytes)> archive_get;
        std::function<nlohmann::json()> runtime_status;
    };

    static constexpr size_t max_message_bytes = 1024 * 1024;
    static constexpr size_t max_text_bytes    = 32 * 1024;
    static constexpr size_t max_string_chars  = 4096;

    explicit server(services svc);

    // Handles one JSON-RPC message. Returns the response, or a null value for
    // a notification (the caller sends nothing back).
    nlohmann::json handle(const nlohmann::json & message);

    bool initialized() const { return initialized_; }
    bool ready() const { return ready_; }
    nlohmann::json tools_list() const;

    // Bounds and escapes one tool result text: control characters removed,
    // '<', '>', '&' escaped, clipped to max_text_bytes on a UTF-8 boundary.
    static std::string bounded_escaped_text(const std::string & text,
            size_t max_bytes = max_text_bytes);

private:
    nlohmann::json handle_initialize(const nlohmann::json & params, const nlohmann::json & id);
    nlohmann::json handle_tools_call(const nlohmann::json & params, const nlohmann::json & id);
    nlohmann::json error_response(const nlohmann::json & id, int code, const std::string & message);

    services services_;
    bool initialized_ = false;
    bool ready_ = false;
};

// Real stdio child adapter over the existing server_mcp_stdio transport.
std::unique_ptr<child_process> make_stdio_child(const server_mcp_server_config & config);

// Standalone stdio serve loop (the server's --mcp-serve): one JSON-RPC message
// per line on `in`, one reply line per request on `out`; notifications produce
// nothing and each reply is flushed. Oversized lines and malformed JSON get a
// standard JSON-RPC error instead of killing the session. Returns 0 at EOF.
int serve_stdio(server & mcp, std::istream & in, std::ostream & out);

} // namespace server_mcp_native
