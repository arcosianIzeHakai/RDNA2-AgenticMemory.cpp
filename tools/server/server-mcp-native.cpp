#include "server-mcp-native.h"

#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <istream>
#include <ostream>
#include <set>

namespace server_mcp_native {

namespace {

int64_t default_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

common_json to_common(const nlohmann::json & value) {
    return common_json::parse(value.dump());
}

nlohmann::json to_native(const common_json & value) {
    return nlohmann::json::parse(value.dump());
}

} // namespace

const char * child_state_name(child_state value) {
    switch (value) {
        case child_state::stopped:    return "stopped";
        case child_state::starting:   return "starting";
        case child_state::running:    return "running";
        case child_state::unhealthy:  return "unhealthy";
        case child_state::restarting: return "restarting";
        case child_state::failed:     return "failed";
    }
    return "stopped";
}

// ---------------------------------------------------------------------------
// host
// ---------------------------------------------------------------------------

host::host(child_factory factory, clock_fn clock)
    : factory_(std::move(factory)), clock_(std::move(clock)) {
    if (!clock_) clock_ = default_now_ms;
}

host::entry * host::find_locked(const std::string & name) {
    const auto it = servers_.find(name);
    return it == servers_.end() ? nullptr : &it->second;
}

const host::entry * host::find_locked(const std::string & name) const {
    const auto it = servers_.find(name);
    return it == servers_.end() ? nullptr : &it->second;
}

void host::touch_locked(entry & e, child_state state, const std::string & error) {
    e.record.state = state;
    e.record.last_change_ms = clock_();
    if (!error.empty()) e.record.last_error = error;
}

bool host::add_server(const server_spec & spec, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (spec.name.empty()) {
        error = "server name must be non-empty";
        return false;
    }
    if (spec.name.size() > 128) {
        error = "server name is bounded to 128 bytes";
        return false;
    }
    if (spec.call_timeout_ms < 1 || spec.call_timeout_ms > 600000) {
        error = "call_timeout_ms is out of range (1..600000)";
        return false;
    }
    if (servers_.count(spec.name)) {
        error = "server already registered: " + spec.name;
        return false;
    }
    if (servers_.size() >= max_servers_) {
        error = "server limit reached";
        return false;
    }
    entry e;
    e.spec = spec;
    e.record.state = child_state::stopped;
    e.record.last_change_ms = clock_();
    servers_.emplace(spec.name, std::move(e));
    return true;
}

bool host::has_server(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return find_locked(name) != nullptr;
}

void host::set_max_servers(size_t value) {
    if (value < 1) return;
    std::lock_guard<std::mutex> lock(mutex_);
    max_servers_ = value;
}

size_t host::max_servers_limit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_servers_;
}

bool host::start(const std::string & name, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    entry * e = find_locked(name);
    if (!e) { error = "unknown MCP server: " + name; return false; }
    if (e->record.state == child_state::running) return true;
    touch_locked(*e, child_state::starting);
    if (!factory_) {
        touch_locked(*e, child_state::failed, "no child factory is installed");
        error = "no child factory is installed";
        return false;
    }
    e->child = factory_(e->spec);
    if (!e->child) {
        touch_locked(*e, child_state::failed, "child factory returned no process");
        error = "child factory returned no process";
        return false;
    }
    std::string start_error;
    if (!e->child->start(start_error)) {
        e->child.reset();
        touch_locked(*e, child_state::unhealthy, start_error.empty() ? "child failed to start" : start_error);
        error = e->record.last_error;
        return false;
    }
    touch_locked(*e, child_state::running);
    return true;
}

bool host::stop(const std::string & name, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    entry * e = find_locked(name);
    if (!e) { error = "unknown MCP server: " + name; return false; }
    if (e->child) e->child->stop();
    e->child.reset();
    touch_locked(*e, child_state::stopped);
    return true;
}

bool host::restart(const std::string & name, std::string & error) {
    std::lock_guard<std::mutex> lock(mutex_);
    entry * e = find_locked(name);
    if (!e) { error = "unknown MCP server: " + name; return false; }
    if (e->child) e->child->stop();
    e->child.reset();
    touch_locked(*e, child_state::restarting);
    ++e->record.restarts;
    if (e->record.restarts > e->spec.policy.max_restarts) {
        touch_locked(*e, child_state::failed, "restart budget exhausted");
        error = "restart budget exhausted";
        return false;
    }
    if (!factory_) {
        touch_locked(*e, child_state::failed, "no child factory is installed");
        error = "no child factory is installed";
        return false;
    }
    e->child = factory_(e->spec);
    std::string start_error;
    if (!e->child || !e->child->start(start_error)) {
        e->child.reset();
        touch_locked(*e, child_state::failed,
                start_error.empty() ? "child failed to restart" : start_error);
        error = e->record.last_error;
        return false;
    }
    touch_locked(*e, child_state::running);
    return true;
}

bool host::recover(const std::string & name, std::string & error) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entry * e = find_locked(name);
        if (!e) { error = "unknown MCP server: " + name; return false; }
        if (e->record.state == child_state::running) return true;
        if (e->record.state == child_state::failed) {
            error = "server is failed: " + e->record.last_error;
            return false;
        }
    }
    return restart(name, error);
}

bool host::call(const std::string & name, const nlohmann::json & request,
        nlohmann::json & reply, std::string & error) {
    std::string timeout_error;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entry * e = find_locked(name);
        if (!e) { error = "unknown MCP server: " + name; return false; }
        if (e->record.state != child_state::running || !e->child) {
            // Lazy spawn keeps the lifecycle explicit: a call never silently
            // runs against a half-started child.
            if (e->record.state != child_state::stopped && e->record.state != child_state::unhealthy) {
                error = std::string("server is not running: ") + child_state_name(e->record.state);
                return false;
            }
        }
    }
    std::string start_error;
    if (!start(name, start_error)) { error = start_error; return false; }

    std::shared_ptr<child_process> child;
    int timeout_ms = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entry * e = find_locked(name);
        child = e ? e->child : nullptr;
        timeout_ms = e ? e->spec.call_timeout_ms : 0;
    }
    if (!child) { error = "server has no live child"; return false; }

    std::string call_error;
    const call_result result = child->call(request, timeout_ms, reply, call_error);
    if (result == call_result::ok) return true;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        entry * e = find_locked(name);
        if (e) {
            if (e->child) e->child->stop();
            e->child.reset();
            if (result == call_result::timeout) {
                // Timeout kill, then the restart policy decides the next state.
                touch_locked(*e, child_state::restarting, "call timed out after " +
                        std::to_string(timeout_ms) + " ms");
                timeout_error = "call timed out after " + std::to_string(timeout_ms) + " ms";
            } else {
                touch_locked(*e, child_state::unhealthy, call_error.empty() ? "call failed" : call_error);
            }
        }
    }
    if (result == call_result::timeout) {
        std::string recover_error;
        recover(name, recover_error);
        error = timeout_error;
        return false;
    }
    error = call_error.empty() ? "call failed" : call_error;
    return false;
}

lifecycle_record host::lifecycle(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const entry * e = find_locked(name);
    return e ? e->record : lifecycle_record{};
}

nlohmann::json host::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json servers = nlohmann::json::array();
    for (const auto & item : servers_) {
        const auto & e = item.second;
        servers.push_back({
            {"name", e.spec.name},
            {"state", child_state_name(e.record.state)},
            {"restarts", e.record.restarts},
            {"max_restarts", e.spec.policy.max_restarts},
            {"call_timeout_ms", e.spec.call_timeout_ms},
            {"last_change_ms", e.record.last_change_ms},
            {"last_error", e.record.last_error},
            {"live", e.child != nullptr},
        });
    }
    return {{"server_count", servers_.size()}, {"servers", std::move(servers)}};
}

// ---------------------------------------------------------------------------
// schema_registry
// ---------------------------------------------------------------------------

namespace {

bool annotation_key(const std::string & key) {
    static const std::set<std::string> annotations = {
        "description", "title", "$schema", "$id", "$comment", "examples", "example",
        "deprecated", "readOnly", "writeOnly", "$defs", "definitions",
    };
    return annotations.count(key) != 0;
}

} // namespace

nlohmann::json schema_registry::canonicalize_schema(const nlohmann::json & schema) {
    if (schema.is_object()) {
        nlohmann::json out = nlohmann::json::object();
        for (auto it = schema.begin(); it != schema.end(); ++it) {
            if (annotation_key(it.key())) continue;
            if (it.key() == "required" && it.value().is_array()) {
                std::vector<std::string> names;
                for (const auto & item : it.value()) {
                    if (item.is_string()) names.push_back(item.get<std::string>());
                }
                std::sort(names.begin(), names.end());
                names.erase(std::unique(names.begin(), names.end()), names.end());
                out["required"] = names;
            } else if (it.key() == "type" && it.value().is_array()) {
                std::vector<std::string> types;
                for (const auto & item : it.value()) {
                    if (item.is_string()) types.push_back(item.get<std::string>());
                }
                std::sort(types.begin(), types.end());
                out["type"] = types;
            } else if (it.key() == "properties" && it.value().is_object()) {
                nlohmann::json props = nlohmann::json::object();
                for (auto p = it.value().begin(); p != it.value().end(); ++p) {
                    props[p.key()] = canonicalize_schema(p.value());
                }
                out["properties"] = std::move(props);
            } else if (it.key() == "items" || it.key() == "additionalProperties" ||
                    it.key() == "not" || it.key() == "contains") {
                out[it.key()] = canonicalize_schema(it.value());
            } else if ((it.key() == "allOf" || it.key() == "anyOf" || it.key() == "oneOf") &&
                    it.value().is_array()) {
                nlohmann::json list = nlohmann::json::array();
                for (const auto & item : it.value()) list.push_back(canonicalize_schema(item));
                out[it.key()] = std::move(list);
            } else {
                out[it.key()] = it.value();
            }
        }
        return out;
    }
    if (schema.is_array()) {
        nlohmann::json out = nlohmann::json::array();
        for (const auto & item : schema) out.push_back(canonicalize_schema(item));
        return out;
    }
    return schema;
}

bool schema_registry::add(const server_mcp_tool_def & def, std::string & error) {
    if (def.server_name.empty() || def.name.empty()) {
        error = "tool server and name must be non-empty";
        return false;
    }
    nlohmann::json schema = nlohmann::json{{"type", "object"}};
    if (!def.input_schema.is_null() && def.input_schema.is_object()) {
        schema = to_native(def.input_schema);
    }
    canonical_tool tool;
    tool.server = def.server_name;
    tool.name = def.name;
    tool.qualified_name = def.server_name + "/" + def.name;
    tool.input_schema = canonicalize_schema(schema);
    const std::string canonical = tool.input_schema.dump();
    tool.schema_sha256 = hash_sha256_hex(canonical.data(), canonical.size());
    tool.read_only = def.has_annotations && def.read_only_hint && !def.destructive_hint;

    std::lock_guard<std::mutex> lock(mutex_);
    const auto existing = tools_.find(tool.qualified_name);
    if (existing == tools_.end() && tools_.size() >= max_tools) {
        error = "canonical schema registry is full";
        return false;
    }
    tools_[tool.qualified_name] = std::move(tool);
    return true;
}

bool schema_registry::get(const std::string & qualified_name, canonical_tool & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = tools_.find(qualified_name);
    if (it == tools_.end()) return false;
    out = it->second;
    return true;
}

std::vector<canonical_tool> schema_registry::tools() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<canonical_tool> out;
    out.reserve(tools_.size());
    for (const auto & item : tools_) out.push_back(item.second);
    return out;
}

size_t schema_registry::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tools_.size();
}

void schema_registry::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    tools_.clear();
}

nlohmann::json schema_registry::to_json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json tools = nlohmann::json::array();
    for (const auto & item : tools_) {
        const auto & t = item.second;
        tools.push_back({
            {"server", t.server},
            {"name", t.name},
            {"qualified_name", t.qualified_name},
            {"schema_sha256", t.schema_sha256},
            {"read_only", t.read_only},
            {"input_schema", t.input_schema},
        });
    }
    return {{"tool_count", tools_.size()}, {"tools", std::move(tools)}};
}

// ---------------------------------------------------------------------------
// server
// ---------------------------------------------------------------------------

namespace {

nlohmann::json text_content(const std::string & text) {
    return nlohmann::json::array({{{"type", "text"}, {"text", text}}});
}

} // namespace

server::server(services svc) : services_(std::move(svc)) {}

std::string server::bounded_escaped_text(const std::string & text, size_t max_bytes) {
    std::string out;
    out.reserve(std::min(text.size(), max_bytes) + 16);
    bool clipped = false;
    for (const char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        // Control characters other than newline and tab are dropped.
        if (u < 0x20 && c != '\n' && c != '\t') continue;
        if (u == 0x7f) continue;
        if (c == '&') { out += "&amp;"; continue; }
        if (c == '<') { out += "&lt;"; continue; }
        if (c == '>') { out += "&gt;"; continue; }
        out.push_back(c);
        if (out.size() >= max_bytes) { clipped = true; break; }
    }
    if (clipped) {
        // Never cut a UTF-8 sequence in half.
        while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) out.pop_back();
        if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0xC0) out.pop_back();
    }
    return out;
}

nlohmann::json server::error_response(const nlohmann::json & id, int code, const std::string & message) {
    return {
        {"jsonrpc", "2.0"},
        {"id", id},
        {"error", {{"code", code}, {"message", message}}},
    };
}

nlohmann::json server::tools_list() const {
    return {
        {"tools", nlohmann::json::array({
            {
                {"name", "archive_search"},
                {"description", "Search the runtime archive. Bounded results."},
                {"inputSchema", {
                    {"type", "object"},
                    {"properties", {
                        {"query", {{"type", "string"}}},
                        {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 50}}},
                    }},
                    {"required", {"query"}},
                }},
            },
            {
                {"name", "archive_get"},
                {"description", "Read a bounded byte range of an archived source."},
                {"inputSchema", {
                    {"type", "object"},
                    {"properties", {
                        {"source_id", {{"type", "string"}}},
                        {"offset", {{"type", "integer"}, {"minimum", 0}}},
                        {"max_bytes", {{"type", "integer"}, {"minimum", 1}, {"maximum", 65536}}},
                    }},
                    {"required", {"source_id"}},
                }},
            },
            {
                {"name", "runtime_status"},
                {"description", "Return the bounded runtime status."},
                {"inputSchema", {{"type", "object"}, {"properties", nlohmann::json::object()}}},
            },
        })},
    };
}

nlohmann::json server::handle_initialize(const nlohmann::json & params, const nlohmann::json & id) {
    std::string version = "2024-11-05";
    if (params.is_object() && params.contains("protocolVersion") && params.at("protocolVersion").is_string()) {
        const std::string requested = params.at("protocolVersion").get<std::string>();
        if (!requested.empty() && requested.size() <= 32) version = requested;
    }
    initialized_ = true;
    return {
        {"jsonrpc", "2.0"},
        {"id", id},
        {"result", {
            {"protocolVersion", version},
            {"capabilities", {{"tools", {{"listChanged", false}}}}},
            {"serverInfo", {{"name", "rdna2-runtime"}, {"version", "1"}}},
        }},
    };
}

nlohmann::json server::handle_tools_call(const nlohmann::json & params, const nlohmann::json & id) {
    auto error_result = [&](const std::string & message) {
        return nlohmann::json{
            {"jsonrpc", "2.0"},
            {"id", id},
            {"result", {{"content", text_content(bounded_escaped_text(message))}, {"isError", true}}},
        };
    };
    if (!params.is_object() || !params.contains("name") || !params.at("name").is_string()) {
        return error_result("tools/call requires a tool name");
    }
    const std::string name = params.at("name").get<std::string>();
    const nlohmann::json arguments = params.contains("arguments") && params.at("arguments").is_object()
            ? params.at("arguments") : nlohmann::json::object();

    try {
        nlohmann::json payload;
        if (name == "archive_search") {
            if (!services_.archive_search) return error_result("archive search is not available");
            if (!arguments.contains("query") || !arguments.at("query").is_string()) {
                return error_result("archive_search requires a string query");
            }
            const std::string query = arguments.at("query").get<std::string>();
            if (query.empty() || query.size() > max_string_chars) {
                return error_result("query must be 1.." + std::to_string(max_string_chars) + " bytes");
            }
            const int64_t limit = arguments.value("limit", int64_t(10));
            if (limit < 1 || limit > 50) return error_result("limit must be 1..50");
            payload = services_.archive_search(query, static_cast<size_t>(limit));
        } else if (name == "archive_get") {
            if (!services_.archive_get) return error_result("archive get is not available");
            if (!arguments.contains("source_id") || !arguments.at("source_id").is_string()) {
                return error_result("archive_get requires a string source_id");
            }
            const std::string source_id = arguments.at("source_id").get<std::string>();
            if (source_id.empty() || source_id.size() > max_string_chars) {
                return error_result("source_id must be 1.." + std::to_string(max_string_chars) + " bytes");
            }
            const int64_t offset = arguments.value("offset", int64_t(0));
            const int64_t max_bytes = arguments.value("max_bytes", int64_t(8192));
            if (offset < 0) return error_result("offset must be non-negative");
            if (max_bytes < 1 || max_bytes > 65536) return error_result("max_bytes must be 1..65536");
            payload = services_.archive_get(source_id, static_cast<uint64_t>(offset),
                    static_cast<size_t>(max_bytes));
        } else if (name == "runtime_status") {
            if (!services_.runtime_status) return error_result("runtime status is not available");
            payload = services_.runtime_status();
        } else {
            return error_result("unknown tool: " + name);
        }
        return {
            {"jsonrpc", "2.0"},
            {"id", id},
            {"result", {{"content", text_content(bounded_escaped_text(payload.dump()))}, {"isError", false}}},
        };
    } catch (const std::exception & e) {
        return error_result(std::string("tool failed: ") + e.what());
    } catch (...) {
        return error_result("tool failed");
    }
}

nlohmann::json server::handle(const nlohmann::json & message) {
    try {
        if (!message.is_object()) return error_response(nullptr, -32600, "invalid request");
        if (message.dump().size() > max_message_bytes) {
            return error_response(nullptr, -32600, "message exceeds the transport bound");
        }
        if (message.value("jsonrpc", std::string()) != "2.0") {
            return error_response(message.contains("id") ? message.at("id") : nlohmann::json(),
                    -32600, "jsonrpc must be 2.0");
        }
        const bool has_id = message.contains("id");
        const nlohmann::json id = has_id ? message.at("id") : nlohmann::json();
        if (!message.contains("method") || !message.at("method").is_string()) {
            return error_response(id, -32600, "method is required");
        }
        const std::string method = message.at("method").get<std::string>();
        nlohmann::json params = message.contains("params") ? message.at("params") : nlohmann::json::object();
        if (!params.is_object() && !params.is_null()) {
            return error_response(id, -32602, "params must be an object");
        }
        if (params.is_null()) params = nlohmann::json::object();

        if (method == "initialize") {
            if (!has_id) return nullptr;
            return handle_initialize(params, id);
        }
        if (method == "notifications/initialized") {
            ready_ = true;
            return nullptr;
        }
        if (!has_id) return nullptr; // other notifications need no reply
        if (method == "ping") {
            return {{"jsonrpc", "2.0"}, {"id", id}, {"result", nlohmann::json::object()}};
        }
        if (method == "tools/list") {
            if (!initialized_) return error_response(id, -32002, "server is not initialized");
            return {{"jsonrpc", "2.0"}, {"id", id}, {"result", tools_list()}};
        }
        if (method == "tools/call") {
            if (!initialized_) return error_response(id, -32002, "server is not initialized");
            return handle_tools_call(params, id);
        }
        return error_response(id, -32601, "method not found: " + method);
    } catch (...) {
        return error_response(nullptr, -32700, "parse error");
    }
}

// ---------------------------------------------------------------------------
// stdio child adapter
// ---------------------------------------------------------------------------

namespace {

class stdio_child : public child_process {
public:
    explicit stdio_child(server_mcp_server_config config)
        : config_(std::move(config)), transport_(std::make_unique<server_mcp_stdio>(config_)) {}

    bool start(std::string & error) override {
        if (!transport_->start()) {
            error = transport_->diagnostics().empty() ? "stdio transport failed to start"
                                                      : transport_->diagnostics();
            return false;
        }
        return true;
    }

    void stop() override { transport_->close(); }
    bool healthy() const override { return transport_->is_alive(); }

    call_result call(const nlohmann::json & request, int timeout_ms,
            nlohmann::json & reply, std::string & error) override {
        (void) timeout_ms; // the stdio transport owns its configured read timeout
        try {
            const common_json response = transport_->send_raw_rpc(to_common(request));
            reply = to_native(response);
            if (reply.is_object() && reply.contains("error")) {
                const auto & e = reply.at("error");
                const std::string message = e.is_object()
                        ? e.value("message", std::string())
                        : (e.is_string() ? e.get<std::string>() : std::string());
                error = e.dump();
                // A read-deadline expiry is a timeout: the host kills the child
                // and applies the restart policy instead of just marking it
                // unhealthy.
                if (message.find("timed out") != std::string::npos) return call_result::timeout;
                return call_result::error;
            }
            return call_result::ok;
        } catch (const std::exception & e) {
            error = e.what();
            return call_result::error;
        }
    }

private:
    server_mcp_server_config config_;
    std::unique_ptr<server_mcp_stdio> transport_;
};

} // namespace

std::unique_ptr<child_process> make_stdio_child(const server_mcp_server_config & config) {
    return std::make_unique<stdio_child>(config);
}

int serve_stdio(server & mcp, std::istream & in, std::ostream & out) {
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() > server::max_message_bytes) {
            out << nlohmann::json{{"jsonrpc", "2.0"}, {"id", nullptr},
                    {"error", {{"code", -32600}, {"message", "message exceeds the size bound"}}}}.dump()
                << '\n';
            out.flush();
            continue;
        }
        nlohmann::json message;
        try {
            message = nlohmann::json::parse(line);
        } catch (const std::exception &) {
            out << nlohmann::json{{"jsonrpc", "2.0"}, {"id", nullptr},
                    {"error", {{"code", -32700}, {"message", "parse error"}}}}.dump() << '\n';
            out.flush();
            continue;
        }
        const nlohmann::json reply = mcp.handle(message);
        if (!reply.is_null()) {
            out << reply.dump() << '\n';
            out.flush();
        }
    }
    return 0;
}

} // namespace server_mcp_native
