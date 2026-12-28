#include "server-argus-inference.h"

#include <condition_variable>
#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace server_argus_inference {
namespace {
std::mutex backend_mutex;
std::condition_variable backend_idle;
catalog_fn catalog;
generate_fn backend;
catalog_fn tool_catalog;
tool_fn tool_backend;
tool_guard_factory guard_factory;
size_t active = 0;

json failure(const std::string & error) {
    return {{"ok", false}, {"content", ""}, {"reasoning", ""}, {"tool_activity", json::array()},
            {"metadata", json::array()}, {"usage", json::object()}, {"error", error},
            {"stopped", false}, {"finish_reason", nullptr}};
}

struct call_lease {
    ~call_lease() {
        std::lock_guard<std::mutex> lock(backend_mutex);
        --active;
        backend_idle.notify_all();
    }
};
}

void set_backend(catalog_fn next_catalog, generate_fn next_backend) {
    reset_backend();
    std::lock_guard<std::mutex> lock(backend_mutex);
    catalog = std::move(next_catalog);
    backend = std::move(next_backend);
}
void set_tool_backend(catalog_fn next_catalog, tool_fn invoke, tool_guard_factory guard) {
    std::lock_guard<std::mutex> lock(backend_mutex);
    tool_catalog = std::move(next_catalog);
    tool_backend = std::move(invoke);
    guard_factory = std::move(guard);
}
void reset_backend() {
    std::unique_lock<std::mutex> lock(backend_mutex);
    catalog = {};
    backend = {};
    backend_idle.wait(lock, [] { return active == 0; });
}
bool ready() {
    std::lock_guard<std::mutex> lock(backend_mutex);
    return bool(catalog) && bool(backend);
}
json available_models() {
    catalog_fn fn;
    {
        std::lock_guard<std::mutex> lock(backend_mutex);
        if (!catalog) return json::array();
        fn = catalog;
        ++active;
    }
    call_lease lease;
    try { return fn(); } catch (...) { return json::array(); }
}
json available_tool_definitions() {
    catalog_fn tools;
    {
        std::lock_guard<std::mutex> lock(backend_mutex);
        if (!tool_catalog) return json::array();
        tools = tool_catalog;
        ++active;
    }
    call_lease lease;
    json out = json::array();
    try {
        const json catalog = tools();
        if (!catalog.is_array()) return out;
        for (const auto & entry : catalog) {
            if (!entry.is_object()) continue;
            if (entry.contains("definition") && entry.at("definition").is_object()) {
                out.push_back(entry.at("definition"));
            } else if (entry.contains("tool") && entry.at("tool").is_string()) {
                out.push_back({{"type", "function"},
                               {"function", {{"name", entry.at("tool").get<std::string>()},
                                             {"description", ""},
                                             {"parameters", {{"type", "object"}, {"properties", json::object()}}}}}});
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "argus available_tool_definitions error: %s\n", e.what());
        std::fflush(stderr);
        return json::array();
    } catch (...) {
        std::fprintf(stderr, "argus available_tool_definitions unknown error\n");
        std::fflush(stderr);
        return json::array();
    }
    return out;
}
json generate(const std::string & model, const json & request, const stop_fn & stop, const progress_fn & progress) {
    generate_fn fn;
    catalog_fn tools;
    tool_fn invoke;
    tool_guard_factory make_guard;
    {
        std::lock_guard<std::mutex> lock(backend_mutex);
        if (!backend) return failure("normal chat backend unavailable");
        fn = backend;
        tools = tool_catalog;
        invoke = tool_backend;
        make_guard = guard_factory;
        ++active;
    }
    call_lease lease;
    json body = request, last_out = failure("normal chat failed");
    json activity = json::array(), metadata = json::array(), usage = json::object();
    std::string content, reasoning;
    auto failed = [&](const std::string & error) {
        last_out["ok"] = false;
        last_out["error"] = error;
        last_out["content"] = content;
        last_out["reasoning"] = reasoning;
        last_out["tool_activity"] = activity;
        last_out["metadata"] = metadata;
        if (!usage.empty()) last_out["usage"] = usage;
        if (body.contains("messages")) last_out["continuation_messages"] = body.at("messages");
        return last_out;
    };
    const char * stage = "start";
    try {
        auto guard = make_guard ? make_guard() : tool_guard_fn{};
        for (;;) {
            if (stop && stop()) {
                auto cancelled = failed("chat cancelled");
                cancelled["stopped"] = true;
                return cancelled;
            }
            stage = "call_fn";
            json out = fn(model, body, stop, progress);
            last_out = out;
            if (out.contains("branch_id") && out.at("branch_id").is_string() &&
                    !out.at("branch_id").get<std::string>().empty())
                body["branch_id"] = out.at("branch_id");
            stage = "merge_out";
            const auto turn_content = out.contains("content") && out.at("content").is_string()
                    ? out.at("content").get<std::string>() : std::string();
            const auto turn_reasoning = out.contains("reasoning") && out.at("reasoning").is_string()
                    ? out.at("reasoning").get<std::string>() : std::string();
            content += turn_content;
            reasoning += turn_reasoning;
            if (out.contains("tool_activity")) for (const auto & item : out.at("tool_activity")) activity.push_back(item);
            if (out.contains("metadata")) for (const auto & item : out.at("metadata")) metadata.push_back(item);
            if (out.contains("usage") && out.at("usage").is_object()) {
                const auto & current = out.at("usage");
                for (const char * key : {"prompt_tokens", "completion_tokens", "total_tokens"}) {
                    if (current.contains(key) && current.at(key).is_number_integer())
                        usage[key] = usage.value(key, int64_t(0)) + current.at(key).get<int64_t>();
                }
            }
            out["content"] = content;
            out["reasoning"] = reasoning;
            out["tool_activity"] = activity;
            out["metadata"] = metadata;
            if (!usage.empty()) {
                auto total = out.value("usage", json::object());
                for (auto it = usage.begin(); it != usage.end(); ++it) total[it.key()] = it.value();
                out["usage"] = std::move(total);
            }
            if (!out.contains("pending_tool_calls") || out.at("pending_tool_calls").empty()) return out;
            stage = "check_tools";
            if ((out.contains("finish_reason") && out.at("finish_reason").is_string()
                    ? out.at("finish_reason").get<std::string>() : std::string()) != "tool_calls" || !tools || !invoke) {
                // 9.9 - unresolved pending calls are an explicit
                // unsuccessful/interrupted outcome, never a prose success.
                // Reasoning/content, the pending calls and the continuation
                // messages are preserved so the member can resume.
                auto res = failed("unexecuted tool calls: normal tool backend unavailable");
                res["pending_tool_calls"] = out.at("pending_tool_calls");
                res["interrupted"] = true;
                res["resumable"] = true;
                return res;
            }
            const json definitions = tools();
            if (!definitions.is_array()) throw std::runtime_error("invalid tool catalog");
            const auto calls = out.at("pending_tool_calls");
            if (!calls.is_array() || !body.contains("messages") || !body.at("messages").is_array())
                throw std::runtime_error("invalid tool continuation");
            json assistant = {{"role", "assistant"}, {"content", turn_content}, {"tool_calls", calls}};
            if (!turn_reasoning.empty()) assistant["reasoning_content"] = turn_reasoning;
            body["messages"].push_back(assistant);
            auto announce = [&](const json & pending) {
                if (progress) progress({{"argus_continuation", {
                    {"conversation_id", body.value("conversation_id", std::string())},
                    {"branch_id", body.value("branch_id", std::string())},
                    {"messages", body.at("messages")}, {"tool_activity", activity}, {"pending_calls", pending}}}});
            };
            stage = "announce_start";
            announce(calls);
            for (size_t i = 0; i < calls.size(); ++i) {
                if (stop && stop()) {
                    auto cancelled = failed("chat cancelled");
                    cancelled["stopped"] = true;
                    return cancelled;
                }
                stage = "parse_call";
                const auto & call = calls.at(i);
                if (!call.is_object() || !call.contains("id") || !call.at("id").is_string() ||
                        call.at("id").get<std::string>().empty() || !call.contains("function") ||
                        !call.at("function").is_object()) throw std::runtime_error("invalid tool call");
                const auto & function = call.at("function");
                if (!function.contains("name") || !function.at("name").is_string())
                    throw std::runtime_error("invalid tool call name");
                const auto name = function.at("name").get<std::string>();
                if (!function.contains("arguments"))
                    throw std::runtime_error("missing tool call arguments for " + name);
                const auto & raw_args = function.at("arguments");
                const auto args = raw_args.is_object() ? raw_args
                        : (raw_args.is_string() ? json::parse(raw_args.get<std::string>())
                                                : json::object());
                if (!raw_args.is_object() && !raw_args.is_string())
                    throw std::runtime_error("tool arguments must be an object or JSON string for " + name);
                if (!args.is_object()) throw std::runtime_error("tool arguments must be an object");
                // fix17-review item 4: dispatch-time mission allowlist
                // enforcement. A disallowed call is refused with a receipt
                // and is NEVER invoked, even if the model calls a tool that
                // injection-site filtering could not have hidden.
                if (body.contains("__argus_allowed_tools") &&
                    body.at("__argus_allowed_tools").is_array()) {
                    bool allowed = false;
                    for (const auto & entry : body.at("__argus_allowed_tools"))
                        if (entry.is_string() && entry.get<std::string>() == name) allowed = true;
                    if (!allowed) {
                        const json receipt = {{"result", {{"ok", false}, {"refused", true},
                                {"error", "tool is outside the mission allowed_tools: " + name}}},
                                {"status", 403}, {"headers", json::object()}};
                        activity.push_back({{"call", call}, {"result", receipt}});
                        body["messages"].push_back({{"role", "tool"}, {"tool_call_id", call.at("id")},
                                {"name", name}, {"content", receipt.at("result").dump()}});
                        json pending = json::array();
                        for (size_t j = i + 1; j < calls.size(); ++j) pending.push_back(calls.at(j));
                        announce(pending);
                        continue;
                    }
                }
                stage = "lookup_tool";
                bool registered = false;
                for (const auto & def : definitions)
                    if (def.is_object() && def.contains("tool") && def.at("tool") == name) registered = true;
                if (!registered) throw std::runtime_error("tool is not registered: " + name);
                stage = "invoke_tool";
                const json receipt = invoke(body, name, args, stop);
                stage = "record_result";
                activity.push_back({{"call", call}, {"result", receipt}});
                body["messages"].push_back({{"role", "tool"}, {"tool_call_id", call.at("id")},
                        {"name", name}, {"content", receipt.at("result").dump()}});
                json pending = json::array();
                for (size_t j = i + 1; j < calls.size(); ++j) pending.push_back(calls.at(j));
                stage = "announce_after";
                announce(pending);
                if (guard) {
                    stage = "loop_guard";
                    const auto reason = guard(name, args, receipt.at("result"));
                    if (!reason.empty()) return failed("tool loop guard: " + reason);
                }
            }
        }
    }
    catch (const std::exception & e) { return failed(std::string(stage) + ": " + e.what()); }
    catch (...) { return failed(std::string(stage) + ": unknown normal chat failure"); }
}

server_http_req chat_request(const json & body, const stop_fn & stop) {
    static const stop_fn never_stop = [] { return false; };
    server_http_req req{{}, {{"X-Argus-Tool-Receipts", "1"}}, "/v1/chat/completions", {}, body.dump(), {},
            stop ? stop : never_stop};
    for (const auto & entry : {std::pair<const char *, const char *>{"conversation_id", "X-Llama-Conversation-Id"},
                              {"profile_id", "X-Llama-Profile-Id"}, {"branch_id", "X-Llama-Branch-Id"},
                              {"workspace", "X-Tool-Cwd"}}) {
        if (body.contains(entry.first) && body.at(entry.first).is_string()) {
            const auto value = body.at(entry.first).get<std::string>();
            if (value.find_first_of("\r\n") != std::string::npos || value.find('\0') != std::string::npos)
                throw std::runtime_error("invalid chat request header value");
            req.headers[entry.second] = value;
        }
    }
    return req;
}

json consume_chat(server_http_res_ptr response, const stop_fn & stop, const progress_fn & progress) {
    if (!response) return failure("missing chat response");
    struct complete_guard {
        server_http_res * response;
        ~complete_guard() { response->on_complete(); }
    } guard{response.get()};
    json result = {{"ok", false}, {"content", ""}, {"reasoning", ""}, {"tool_activity", json::array()},
                   {"metadata", json::array()}, {"usage", json::object()}, {"error", ""}, {"stopped", false},
                   {"finish_reason", nullptr}, {"pending_tool_calls", json::array()}};
    for (const auto & header : response->headers) {
        std::string key = header.first;
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (key == "x-llama-branch-id") result["branch_id"] = header.second;
    }
    auto fail = [&](const std::string & error, bool stopped = false) {
        result["error"] = error;
        result["stopped"] = stopped;
        return result;
    };
    if (response->status != 200) {
        // Proxy responses use next() for error bodies too. Retain the branch
        // header and a bounded body even when the request failed or stopped.
        constexpr size_t max_error_bytes = 64 * 1024;
        std::string detail = response->data.substr(0, max_error_bytes);
        bool truncated = response->data.size() > max_error_bytes;
        bool cancelled = stop && stop();
        try {
            while (!cancelled && !truncated && response->next && detail.size() < max_error_bytes) {
                std::string part;
                const bool more = response->next(part);
                const size_t remaining = max_error_bytes - detail.size();
                detail.append(part, 0, std::min(remaining, part.size()));
                truncated = part.size() > remaining || (more && detail.size() == max_error_bytes);
                cancelled = stop && stop();
                if (!more) break;
            }
        } catch (const std::exception & e) {
            result["metadata"].push_back({{"http_error_read_error", e.what()}});
        }
        result["metadata"].push_back({{"http_status", response->status}, {"body", detail}, {"truncated", truncated}});
        if (cancelled) return fail("chat cancelled", true);
        return fail("chat status " + std::to_string(response->status) + ": " + detail.substr(0, 4096));
    }
    std::string buffer, chunk;
    std::string stream_failure;
    std::map<size_t, json> pending_calls;
    bool finished = false, done = false;
    try {
        // Router proxies expose next() for both JSON and SSE bodies.
        bool prefetched = false;
        if (response->next) {
            bool more = response->next(chunk);
            while (more && chunk.find_first_not_of(" \t\r\n") == std::string::npos) {
                if (stop && stop()) return fail("chat cancelled", true);
                std::string part;
                more = response->next(part);
                chunk += part;
            }
            const auto first = chunk.find_first_not_of(" \t\r\n");
            if (first != std::string::npos && chunk[first] == '{') {
                response->data = std::move(chunk);
                while (more) {
                    if (stop && stop()) return fail("chat cancelled", true);
                    std::string part;
                    more = response->next(part);
                    response->data += part;
                }
                response->next = nullptr;
            } else {
                prefetched = true;
                if (!more) {
                    response->next = [first_chunk = std::move(chunk)](std::string & out) mutable {
                        out = std::move(first_chunk);
                        return false;
                    };
                    prefetched = false;
                }
            }
        }
        if (!response->next) {
            if (stop && stop()) return fail("chat cancelled", true);
            const json body = json::parse(response->data);
            if (!body.is_object()) return fail("malformed buffered chat response");
            if (body.contains("error")) {
                result["metadata"].push_back(body);
                if (progress) progress(body);
                return fail("chat response error: " + body.at("error").dump());
            }
            if (body.contains("usage") && body.at("usage").is_object()) result["usage"] = body.at("usage");
            if (body.contains("argus_tool_activity")) {
                if (!body.at("argus_tool_activity").is_array()) return fail("invalid buffered tool receipts");
                result["tool_activity"] = body.at("argus_tool_activity");
            }
            if (body.contains("argus_diagnostics")) {
                if (!body.at("argus_diagnostics").is_array()) return fail("invalid buffered diagnostics");
                for (const auto & diagnostic : body.at("argus_diagnostics"))
                    result["metadata"].push_back({{"argus_diagnostics", diagnostic}});
            }
            for (auto it = body.begin(); it != body.end(); ++it) {
                const auto & key = it.key();
                if (key != "id" && key != "object" && key != "created" && key != "model" &&
                        key != "choices" && key != "usage" && key != "system_fingerprint" &&
                        key != "argus_tool_activity" && key != "argus_diagnostics")
                    result["metadata"].push_back({{key, it.value()}});
            }
            if (!body.contains("choices") || !body.at("choices").is_array() || body.at("choices").size() != 1)
                return fail("buffered chat must contain exactly one choice");
            const auto & choice = body.at("choices").at(0);
            if (!choice.is_object() || !choice.contains("index") || choice.at("index") != 0 ||
                    !choice.contains("message") || !choice.at("message").is_object() ||
                    !choice.contains("finish_reason")) return fail("malformed buffered chat choice");
            const auto & message = choice.at("message");
            for (const auto & field : {std::pair<const char *, const char *>{"content", "content"}, {"reasoning_content", "reasoning"}}) {
                if (!message.contains(field.first) || message.at(field.first).is_null()) continue;
                if (!message.at(field.first).is_string()) return fail("invalid buffered chat text");
                result[field.second] = message.at(field.first);
            }
            result["finish_reason"] = choice.at("finish_reason");
            for (auto it = choice.begin(); it != choice.end(); ++it) {
                const auto & key = it.key();
                if (key != "index" && key != "message" && key != "finish_reason")
                    result["metadata"].push_back({{key, it.value()}});
            }
            if (progress) progress(body);
            if (message.contains("tool_calls") && !message.at("tool_calls").empty()) {
                if (!message.at("tool_calls").is_array()) return fail("invalid buffered tool calls");
                result["pending_tool_calls"] = message.at("tool_calls");
                if (choice.at("finish_reason") == "tool_calls") return result;
                return fail("chat returned tool calls without a tool_calls finish");
            }
            if (choice.at("finish_reason") != "stop")
                return fail("chat did not finish normally: " + choice.at("finish_reason").dump());
            if (result.at("content") == "") return fail("chat returned no visible answer");
            result["ok"] = true;
            return result;
        }
        for (;;) {
            bool more = true;
            if (prefetched) {
                prefetched = false;
            } else {
                chunk.clear();
                more = response->next(chunk);
            }
            buffer += chunk;
            for (;;) {
                auto end = buffer.find("\n\n");
                auto cr_end = buffer.find("\r\n\r\n");
                bool crlf = cr_end != std::string::npos && (end == std::string::npos || cr_end < end);
                if (crlf) end = cr_end;
                if (end == std::string::npos) break;
                std::string frame = buffer.substr(0, end);
                buffer.erase(0, end + (crlf ? 4 : 2));
                std::string data;
                for (size_t pos = 0; pos < frame.size();) {
                    auto next = frame.find('\n', pos);
                    auto line = frame.substr(pos, next == std::string::npos ? next : next - pos);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.rfind("data:", 0) == 0) {
                        if (!data.empty()) data += '\n';
                        size_t start = line.size() > 5 && line[5] == ' ' ? 6 : 5;
                        data += line.substr(start);
                    }
                    if (next == std::string::npos) break;
                    pos = next + 1;
                }
                if (data.empty()) continue;
                if (data == "[DONE]") { done = true; continue; }
                if (done) return fail("chat data after completion");
                json event = json::parse(data);
                if (!event.is_object()) return fail("malformed chat event");
                if (event.contains("error")) {
                    result["metadata"].push_back(event);
                    if (progress) progress(event);
                    return fail("chat stream error: " + data);
                }
                std::string event_failure;
                if (event.contains("argus_tool_activity")) {
                    result["tool_activity"].push_back(event.at("argus_tool_activity"));
                } else {
                    bool extra = false;
                    for (auto it = event.begin(); it != event.end(); ++it) {
                        const auto & key = it.key();
                        if (key != "id" && key != "object" && key != "created" && key != "model" &&
                                key != "choices" && key != "usage" && key != "system_fingerprint") extra = true;
                    }
                    if (extra) result["metadata"].push_back(event);
                    if (event.contains("usage") && event.at("usage").is_object()) result["usage"] = event.at("usage");
                    if (!event.contains("choices")) {
                        if (!extra) result["metadata"].push_back(event);
                        if (progress) progress(event);
                        continue;
                    }
                    if (!event.at("choices").is_array()) return fail("malformed chat event");
                    for (const auto & choice : event.at("choices")) {
                        if (!choice.is_object() || !choice.contains("index") || choice.at("index") != 0)
                            return fail("unexpected chat choice");
                        if (choice.contains("finish_reason") && !choice.at("finish_reason").is_null()) {
                            result["finish_reason"] = choice.at("finish_reason");
                            if (choice.at("finish_reason") != "stop" && choice.at("finish_reason") != "tool_calls")
                                event_failure = "chat did not finish normally: " + choice.at("finish_reason").dump();
                            else finished = true;
                        }
                        for (auto it = choice.begin(); it != choice.end(); ++it) {
                            const auto & key = it.key();
                            if (key != "index" && key != "delta" && key != "finish_reason") {
                                if (!extra) result["metadata"].push_back(event);
                                extra = true;
                                break;
                            }
                        }
                        if (!choice.contains("delta") || !choice.at("delta").is_object()) return fail("malformed chat delta");
                        const auto & delta = choice.at("delta");
                        for (auto it = delta.begin(); it != delta.end(); ++it) {
                            const auto & key = it.key();
                            if (key != "role" && key != "content" && key != "reasoning_content") {
                                if (!extra) result["metadata"].push_back(event);
                                extra = true;
                                break;
                            }
                        }
                        if (delta.contains("tool_calls") && !delta.at("tool_calls").empty()) {
                            if (!delta.at("tool_calls").is_array()) return fail("invalid streaming tool calls");
                            for (const auto & part : delta.at("tool_calls")) {
                                if (!part.is_object() || !part.contains("index") || !part.at("index").is_number_unsigned())
                                    return fail("invalid streaming tool call index");
                                auto & call = pending_calls[part.at("index").get<size_t>()];
                                if (call.is_null()) call = {{"id", ""}, {"type", "function"},
                                        {"function", {{"name", ""}, {"arguments", ""}}}};
                                if (part.contains("id") && part.at("id").is_string())
                                    call["id"] = call.at("id").get<std::string>() + part.at("id").get<std::string>();
                                if (part.contains("function") && part.at("function").is_object()) {
                                    const auto & fn = part.at("function");
                                    for (const char * key : {"name", "arguments"}) {
                                        if (fn.contains(key) && fn.at(key).is_string())
                                            call["function"][key] = call["function"].at(key).get<std::string>() +
                                                    fn.at(key).get<std::string>();
                                    }
                                }
                            }
                        }
                        for (const auto & field : {std::pair<const char *, const char *>{"content", "content"}, {"reasoning_content", "reasoning"}}) {
                            if (!delta.contains(field.first) || delta.at(field.first).is_null()) continue;
                            if (!delta.at(field.first).is_string()) return fail("invalid chat text delta");
                            auto value = result.at(field.second).get<std::string>();
                            value += delta.at(field.first).get<std::string>();
                            result[field.second] = std::move(value);
                        }
                    }
                }
                if (progress) progress(event);
                if (!event_failure.empty() && stream_failure.empty()) stream_failure = std::move(event_failure);
            }
            if (stop && stop()) return fail("chat cancelled", true);
            if (!more) break;
        }
        if (stop && stop()) return fail("chat cancelled", true);
        if (!stream_failure.empty()) return fail(stream_failure);
        if (!done || !finished || !buffer.empty()) return fail("incomplete chat stream");
        for (const auto & entry : pending_calls) result["pending_tool_calls"].push_back(entry.second);
        if (!pending_calls.empty()) {
            if (result.at("finish_reason") != "tool_calls") return fail("chat returned tool calls without a tool_calls finish");
            return result;
        }
        if (result.at("finish_reason") == "tool_calls") return fail("chat finished with missing tool calls");
        if (result.at("content") == "") return fail("chat returned no visible answer");
        result["ok"] = true;
        return result;
    } catch (const std::exception & e) { return fail(std::string("invalid chat stream: ") + e.what()); }
}
}
