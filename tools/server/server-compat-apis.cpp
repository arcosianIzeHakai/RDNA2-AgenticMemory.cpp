#include "server-compat-apis.h"

#include "common.h"
#include "server-common.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using ordered_json = common_json;

static std::string iso8601_utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &tt);
#else
    gmtime_r(&tt, &utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return buf;
}

static int64_t unix_now_sec() {
    return std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

static server_http_res_ptr json_res(int status, const common_json & body,
        const std::string & content_type = "application/json; charset=utf-8") {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->content_type = content_type;
    res->data = safe_json_to_str(body);
    return res;
}

static std::string safe_json_str(const common_json & obj, const char * key) {
    if (!obj.is_object() || !obj.contains(key)) return {};
    const auto & v = obj.at(key);
    return v.is_string() ? v.get<std::string>() : std::string();
}

static std::string url_decode(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            const int hi = hex(in[i + 1]);
            const int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

static std::string extract_error_message(const std::string & body, const std::string & fallback) {
    try {
        const auto j = common_json::parse(body);
        if (j.is_object()) {
            if (j.contains("error")) {
                const auto & e = j.at("error");
                if (e.is_string()) return e.get<std::string>();
                if (e.is_object() && e.contains("message") && e.at("message").is_string()) {
                    return e.at("message").get<std::string>();
                }
            }
            if (j.contains("message") && j.at("message").is_string()) {
                return j.at("message").get<std::string>();
            }
        }
    } catch (...) {}
    return fallback;
}

static server_http_req make_forwarded_req(const server_http_req & src,
        const std::string & path, const std::string & body,
        std::map<std::string, std::string> params = {}) {
    return server_http_req{
        std::move(params),
        src.headers,
        path,
        "",
        body,
        {},
        src.should_stop,
        src.is_internal_memory_worker,
        src.internal_cache_profile,
        src.internal_cache_conversation,
        src.internal_cache_branch,
    };
}

static std::string collect_response_body(server_http_res & res) {
    if (!res.is_stream()) {
        return res.data;
    }
    std::string full;
    std::string chunk;
    while (res.next(chunk)) {
        full += chunk;
        chunk.clear();
    }
    full += chunk;
    res.on_complete();
    return full;
}

// Drain OpenAI SSE stream into a vector of parsed JSON delta objects.
static std::vector<common_json> parse_sse_events(const std::string & raw) {
    std::vector<common_json> out;
    std::istringstream iss(raw);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("data:", 0) != 0) continue;
        std::string payload = line.substr(5);
        while (!payload.empty() && payload[0] == ' ') payload.erase(payload.begin());
        if (payload.empty() || payload == "[DONE]") continue;
        try {
            out.push_back(common_json::parse(payload));
        } catch (...) {}
    }
    return out;
}

// Shared wrapper that converts an upstream OpenAI SSE stream into another
// chunked wire format (NDJSON for Ollama, SSE for Gemini).
struct stream_adapter_res : server_http_res {
    server_http_res_ptr upstream;
    std::string buf;
    bool finished = false;
    std::function<std::string(const std::string & data_payload, bool is_done)> on_event;
    std::function<std::string()> on_eof;

    void on_complete() override {
        if (upstream) {
            upstream->on_complete();
        }
    }

    bool step(std::string & out) {
        out.clear();
        if (finished || !upstream || !upstream->next) {
            return false;
        }
        std::string chunk;
        while (true) {
            const bool more = upstream->next(chunk);
            if (!chunk.empty()) {
                buf += chunk;
                chunk.clear();
            }
            size_t nl = std::string::npos;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.rfind("data:", 0) != 0) continue;
                std::string payload = line.substr(5);
                while (!payload.empty() && payload[0] == ' ') payload.erase(payload.begin());
                if (payload.empty()) continue;
                const bool is_done = (payload == "[DONE]");
                if (on_event) {
                    out += on_event(payload, is_done);
                }
                if (is_done) {
                    finished = true;
                    return !out.empty();
                }
            }
            if (!out.empty()) {
                return true;
            }
            if (!more) {
                if (on_eof) {
                    out += on_eof();
                }
                finished = true;
                return !out.empty();
            }
        }
    }
};

static std::string map_finish_reason_ollama(const std::string & r) {
    if (r == "length") return "length";
    if (r == "tool_calls") return "stop";
    return r.empty() ? "stop" : r;
}

static std::string map_finish_reason_gemini(const std::string & r) {
    if (r == "length") return "MAX_TOKENS";
    if (r == "content_filter") return "SAFETY";
    return "STOP";
}

static void apply_ollama_options(const common_json & opts, common_json & oai) {
    if (!opts.is_object()) return;
    if (opts.contains("temperature"))    oai["temperature"] = opts.at("temperature");
    if (opts.contains("top_p"))          oai["top_p"] = opts.at("top_p");
    if (opts.contains("top_k"))          oai["top_k"] = opts.at("top_k");
    if (opts.contains("min_p"))          oai["min_p"] = opts.at("min_p");
    if (opts.contains("repeat_penalty")) oai["repeat_penalty"] = opts.at("repeat_penalty");
    if (opts.contains("presence_penalty")) oai["presence_penalty"] = opts.at("presence_penalty");
    if (opts.contains("frequency_penalty")) oai["frequency_penalty"] = opts.at("frequency_penalty");
    if (opts.contains("seed"))           oai["seed"] = opts.at("seed");
    if (opts.contains("stop"))           oai["stop"] = opts.at("stop");
    if (opts.contains("num_predict") && opts.at("num_predict").is_number_integer()) {
        const int64_t np = opts.at("num_predict").get<int64_t>();
        if (np > 0) oai["max_tokens"] = np;
    }
}

static common_json ollama_messages_to_oai(const common_json & msgs) {
    common_json out = common_json::array();
    if (!msgs.is_array()) return out;
    for (const auto & m : msgs) {
        if (!m.is_object()) continue;
        common_json om = common_json::object();
        const std::string role = m.value("role", std::string("user"));
        om["role"] = role;
        const std::string text = m.value("content", std::string());
        if (m.contains("images") && m.at("images").is_array() && !m.at("images").empty()) {
            common_json parts = common_json::array();
            if (!text.empty()) {
                parts.push_back({{"type", "text"}, {"text", text}});
            }
            for (const auto & img : m.at("images")) {
                if (img.is_string() && !img.get<std::string>().empty()) {
                    const std::string b64 = img.get<std::string>();
                    const std::string url = (b64.rfind("data:", 0) == 0 || b64.rfind("http", 0) == 0)
                        ? b64
                        : ("data:image/png;base64," + b64);
                    parts.push_back({{"type", "image_url"}, {"image_url", {{"url", url}}}});
                }
            }
            om["content"] = std::move(parts);
        } else {
            om["content"] = text;
        }
        if (m.contains("tool_calls") && m.at("tool_calls").is_array()) {
            om["tool_calls"] = m.at("tool_calls");
        }
        if (m.contains("tool_name") && m.at("tool_name").is_string()) {
            om["name"] = m.at("tool_name");
        }
        out.push_back(std::move(om));
    }
    return out;
}

static common_json oai_tool_calls_to_ollama(const common_json & tool_calls) {
    common_json out = common_json::array();
    if (!tool_calls.is_array()) return out;
    for (const auto & tc : tool_calls) {
        if (!tc.is_object() || !tc.contains("function")) continue;
        const auto & fn = tc.at("function");
        common_json args = common_json::object();
        if (fn.contains("arguments")) {
            if (fn.at("arguments").is_object()) {
                args = fn.at("arguments");
            } else if (fn.at("arguments").is_string()) {
                try { args = common_json::parse(fn.at("arguments").get<std::string>()); } catch (...) {}
            }
        }
        out.push_back({{"function", {
            {"name", fn.value("name", std::string())},
            {"arguments", std::move(args)},
        }}});
    }
    return out;
}

static common_json oai_models_to_ollama_tags(const common_json & oai) {
    common_json models = common_json::array();
    const std::string now = iso8601_utc_now();
    if (oai.is_object() && oai.contains("data") && oai.at("data").is_array()) {
        for (const auto & m : oai.at("data")) {
            if (!m.is_object()) continue;
            const std::string id = m.value("id", std::string());
            if (id.empty()) continue;
            models.push_back({
                {"name", id},
                {"model", id},
                {"modified_at", now},
                {"size", 0},
                {"digest", ""},
                {"details", {
                    {"format", "gguf"},
                    {"family", "llama"},
                    {"families", common_json::array({"llama"})},
                    {"parameter_size", ""},
                    {"quantization_level", ""},
                }},
            });
        }
    }
    return {{"models", std::move(models)}};
}

static common_json gemini_contents_to_oai(const common_json & body) {
    common_json msgs = common_json::array();
    if (body.contains("systemInstruction") && body.at("systemInstruction").is_object()) {
        const auto & si = body.at("systemInstruction");
        std::string sys_text;
        if (si.contains("parts") && si.at("parts").is_array()) {
            for (const auto & p : si.at("parts")) {
                if (p.is_object() && p.contains("text") && p.at("text").is_string()) {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += p.at("text").get<std::string>();
                }
            }
        }
        if (!sys_text.empty()) {
            msgs.push_back({{"role", "system"}, {"content", sys_text}});
        }
    }
    if (body.contains("contents") && body.at("contents").is_array()) {
        for (const auto & item : body.at("contents")) {
            if (!item.is_object()) continue;
            std::string role = item.value("role", std::string("user"));
            if (role == "model") role = "assistant";
            common_json parts = common_json::array();
            common_json tool_calls = common_json::array();
            bool has_non_text = false;
            std::string text_only;
            if (item.contains("parts") && item.at("parts").is_array()) {
                for (const auto & p : item.at("parts")) {
                    if (!p.is_object()) continue;
                    if (p.contains("text") && p.at("text").is_string()) {
                        const std::string t = p.at("text").get<std::string>();
                        text_only += t;
                        parts.push_back({{"type", "text"}, {"text", t}});
                    } else if (p.contains("inlineData") && p.at("inlineData").is_object()) {
                        has_non_text = true;
                        const auto & idata = p.at("inlineData");
                        const std::string mime = idata.value("mimeType", std::string("image/png"));
                        const std::string b64  = idata.value("data", std::string());
                        if (!b64.empty()) {
                            parts.push_back({{"type", "image_url"}, {"image_url", {{"url", "data:" + mime + ";base64," + b64}}}});
                        }
                    } else if (p.contains("functionCall") && p.at("functionCall").is_object()) {
                        const auto & fc = p.at("functionCall");
                        tool_calls.push_back({
                            {"id", "call_" + fc.value("name", std::string("fn"))},
                            {"type", "function"},
                            {"function", {
                                {"name", fc.value("name", std::string())},
                                {"arguments", fc.contains("args") ? fc.at("args").dump() : std::string("{}")},
                            }},
                        });
                    } else if (p.contains("functionResponse") && p.at("functionResponse").is_object()) {
                        const auto & fr = p.at("functionResponse");
                        msgs.push_back({
                            {"role", "tool"},
                            {"name", fr.value("name", std::string())},
                            {"tool_call_id", "call_" + fr.value("name", std::string("fn"))},
                            {"content", fr.contains("response") ? fr.at("response").dump() : std::string("{}")},
                        });
                    }
                }
            }
            if (!tool_calls.empty()) {
                common_json om = {{"role", role}, {"content", text_only.empty() ? common_json(nullptr) : common_json(text_only)}, {"tool_calls", std::move(tool_calls)}};
                msgs.push_back(std::move(om));
            } else if (has_non_text) {
                msgs.push_back({{"role", role}, {"content", std::move(parts)}});
            } else if (!text_only.empty()) {
                msgs.push_back({{"role", role}, {"content", text_only}});
            }
        }
    }
    return msgs;
}

static common_json gemini_tools_to_oai(const common_json & tools) {
    common_json out = common_json::array();
    if (!tools.is_array()) return out;
    for (const auto & t : tools) {
        if (!t.is_object() || !t.contains("functionDeclarations") || !t.at("functionDeclarations").is_array()) continue;
        for (const auto & fn : t.at("functionDeclarations")) {
            if (!fn.is_object()) continue;
            common_json def = {
                {"name", fn.value("name", std::string())},
                {"description", fn.value("description", std::string())},
            };
            if (fn.contains("parameters")) {
                def["parameters"] = fn.at("parameters");
            }
            out.push_back({{"type", "function"}, {"function", std::move(def)}});
        }
    }
    return out;
}

static common_json oai_response_to_gemini(const common_json & oai, bool is_stream_chunk) {
    std::string text;
    std::string finish_reason;
    common_json parts = common_json::array();
    if (oai.is_object() && oai.contains("choices") && oai.at("choices").is_array() && !oai.at("choices").empty()) {
        const auto & ch = oai.at("choices").at(0);
        const auto & msg = is_stream_chunk && ch.contains("delta") ? ch.at("delta") : (ch.contains("message") ? ch.at("message") : ch);
        if (msg.is_object()) {
            if (msg.contains("content") && msg.at("content").is_string()) {
                text = msg.at("content").get<std::string>();
                if (!text.empty()) parts.push_back({{"text", text}});
            }
            if (msg.contains("tool_calls") && msg.at("tool_calls").is_array()) {
                for (const auto & tc : msg.at("tool_calls")) {
                    if (!tc.is_object() || !tc.contains("function")) continue;
                    const auto & fn = tc.at("function");
                    common_json args = common_json::object();
                    if (fn.contains("arguments") && fn.at("arguments").is_string()) {
                        try { args = common_json::parse(fn.at("arguments").get<std::string>()); } catch (...) {}
                    } else if (fn.contains("arguments") && fn.at("arguments").is_object()) {
                        args = fn.at("arguments");
                    }
                    parts.push_back({{"functionCall", {{"name", fn.value("name", std::string())}, {"args", std::move(args)}}}});
                }
            }
        }
        if (ch.contains("finish_reason") && ch.at("finish_reason").is_string()) {
            finish_reason = map_finish_reason_gemini(ch.at("finish_reason").get<std::string>());
        }
    }
    common_json cand = {
        {"content", {{"role", "model"}, {"parts", std::move(parts)}}},
        {"index", 0},
    };
    if (!finish_reason.empty()) {
        cand["finishReason"] = finish_reason;
    }
    common_json res = {{"candidates", common_json::array({std::move(cand)})}};
    if (oai.is_object() && oai.contains("usage") && oai.at("usage").is_object()) {
        const auto & u = oai.at("usage");
        res["usageMetadata"] = {
            {"promptTokenCount",     u.value("prompt_tokens", 0)},
            {"candidatesTokenCount", u.value("completion_tokens", 0)},
            {"totalTokenCount",      u.value("total_tokens", 0)},
        };
    }
    return res;
}

static server_http_res_ptr make_ollama_error(int status, const std::string & msg) {
    return json_res(status, {{"error", msg}});
}

static server_http_res_ptr make_gemini_error(int status, const std::string & msg) {
    const std::string gstat = status == 400 ? "INVALID_ARGUMENT"
        : status == 401 ? "UNAUTHENTICATED"
        : status == 403 ? "PERMISSION_DENIED"
        : status == 404 ? "NOT_FOUND"
        : "INTERNAL";
    return json_res(status, {{"error", {{"code", status}, {"message", msg}, {"status", gstat}}}});
}

struct compat_dispatch {
    server_http_context::handler_t get_models;
    server_http_context::handler_t post_chat_completions;
    server_http_context::handler_t post_chat_completions_tok;
    server_http_context::handler_t post_embeddings_oai;
    server_http_context::handler_t post_runtime_endpoint;
};

static server_http_res_ptr handle_ollama_chat_or_generate(
        const server_http_req & req, const compat_dispatch & d, bool is_generate) {
    common_json body;
    try {
        body = common_json::parse(req.body);
    } catch (const std::exception & e) {
        return make_ollama_error(400, std::string("invalid JSON: ") + e.what());
    }
    if (!body.is_object()) {
        return make_ollama_error(400, "request body must be a JSON object");
    }

    const std::string model = body.value("model", std::string());
    const bool stream = body.value("stream", true);

    common_json oai = common_json::object();
    if (!model.empty()) oai["model"] = model;
    oai["stream"] = stream;
    if (stream) {
        oai["stream_options"] = {{"include_usage", true}};
    }

    if (is_generate) {
        common_json msgs = common_json::array();
        const std::string sys = body.value("system", std::string());
        if (!sys.empty()) msgs.push_back({{"role", "system"}, {"content", sys}});
        const std::string prompt = body.value("prompt", std::string());
        if (body.contains("images") && body.at("images").is_array() && !body.at("images").empty()) {
            common_json parts = common_json::array();
            if (!prompt.empty()) parts.push_back({{"type", "text"}, {"text", prompt}});
            for (const auto & img : body.at("images")) {
                if (img.is_string() && !img.get<std::string>().empty()) {
                    const std::string b64 = img.get<std::string>();
                    const std::string url = (b64.rfind("data:", 0) == 0 || b64.rfind("http", 0) == 0)
                        ? b64 : ("data:image/png;base64," + b64);
                    parts.push_back({{"type", "image_url"}, {"image_url", {{"url", url}}}});
                }
            }
            msgs.push_back({{"role", "user"}, {"content", std::move(parts)}});
        } else {
            msgs.push_back({{"role", "user"}, {"content", prompt}});
        }
        oai["messages"] = std::move(msgs);
    } else {
        oai["messages"] = ollama_messages_to_oai(body.contains("messages") ? body.at("messages") : common_json::array());
        if (body.contains("tools") && body.at("tools").is_array()) {
            oai["tools"] = body.at("tools");
        }
    }

    if (body.contains("options")) apply_ollama_options(body.at("options"), oai);
    if (body.contains("format")) {
        if (body.at("format").is_string() && body.at("format").get<std::string>() == "json") {
            oai["response_format"] = {{"type", "json_object"}};
        } else if (body.at("format").is_object()) {
            oai["response_format"] = {{"type", "json_schema"}, {"json_schema", {{"schema", body.at("format")}}}};
        }
    }

    auto fwd = make_forwarded_req(req, "/v1/chat/completions", oai.dump());
    auto up = d.post_chat_completions(fwd);
    if (!up) {
        return make_ollama_error(500, "internal completion error");
    }
    if (up->status != 200) {
        const std::string raw = collect_response_body(*up);
        return make_ollama_error(up->status, extract_error_message(raw, "completion failed"));
    }

    if (stream && up->is_stream()) {
        auto res = std::make_unique<stream_adapter_res>();
        res->status = 200;
        res->content_type = "application/x-ndjson";
        res->upstream = std::move(up);
        auto sent_done = std::make_shared<bool>(false);
        auto pending_finish = std::make_shared<std::string>();
        auto last_usage = std::make_shared<common_json>(common_json::object());
        auto last_model = std::make_shared<std::string>(model);
        auto emit_done = [last_model, is_generate, sent_done, pending_finish, last_usage]() -> std::string {
            if (*sent_done) return {};
            *sent_done = true;
            const std::string reason = pending_finish->empty() ? "stop" : map_finish_reason_ollama(*pending_finish);
            common_json end = {
                {"model", *last_model},
                {"created_at", iso8601_utc_now()},
                {"done", true},
                {"done_reason", reason},
            };
            if (is_generate) end["response"] = "";
            else end["message"] = {{"role", "assistant"}, {"content", ""}};
            if (last_usage->is_object() && !last_usage->empty()) {
                end["prompt_eval_count"] = last_usage->value("prompt_tokens", 0);
                end["eval_count"]        = last_usage->value("completion_tokens", 0);
            }
            return safe_json_to_str(end) + "\n";
        };
        res->on_event = [last_model, is_generate, sent_done, pending_finish, last_usage, emit_done](const std::string & payload, bool is_done) -> std::string {
            if (is_done) {
                return emit_done();
            }
            common_json j;
            try { j = common_json::parse(payload); } catch (...) { return {}; }
            if (j.contains("model") && j.at("model").is_string()) {
                *last_model = j.at("model").get<std::string>();
            }
            if (j.contains("usage") && j.at("usage").is_object()) {
                *last_usage = j.at("usage");
            }
            std::string delta_text;
            std::string delta_thinking;
            std::string finish_reason;
            common_json tool_calls = common_json::array();
            bool has_choice = false;
            if (j.contains("choices") && j.at("choices").is_array() && !j.at("choices").empty()) {
                has_choice = true;
                const auto & ch = j.at("choices").at(0);
                if (ch.contains("delta") && ch.at("delta").is_object()) {
                    const auto & d = ch.at("delta");
                    if (d.contains("content") && d.at("content").is_string()) {
                        delta_text = d.at("content").get<std::string>();
                    }
                    if (d.contains("reasoning_content") && d.at("reasoning_content").is_string()) {
                        delta_thinking = d.at("reasoning_content").get<std::string>();
                    }
                    if (d.contains("tool_calls") && d.at("tool_calls").is_array()) {
                        tool_calls = oai_tool_calls_to_ollama(d.at("tool_calls"));
                    }
                }
                if (ch.contains("finish_reason") && ch.at("finish_reason").is_string()) {
                    finish_reason = ch.at("finish_reason").get<std::string>();
                }
            }
            if (!finish_reason.empty()) {
                *pending_finish = finish_reason;
            }
            // Do not emit a trailing done:false chunk for the empty usage-only
            // SSE event that OpenAI sends after finish_reason; emit done:true
            // once at [DONE]/EOF with final usage counts attached.
            if (!has_choice || (*sent_done) || (delta_text.empty() && delta_thinking.empty() && tool_calls.empty() && !finish_reason.empty())) {
                return {};
            }
            common_json out = {
                {"model", *last_model},
                {"created_at", iso8601_utc_now()},
                {"done", false},
            };
            if (is_generate) {
                out["response"] = delta_text;
                if (!delta_thinking.empty()) out["thinking"] = delta_thinking;
            } else {
                common_json msg = {{"role", "assistant"}, {"content", delta_text}};
                if (!delta_thinking.empty()) msg["thinking"] = delta_thinking;
                if (!tool_calls.empty()) msg["tool_calls"] = std::move(tool_calls);
                out["message"] = std::move(msg);
            }
            return safe_json_to_str(out) + "\n";
        };
        res->on_eof = emit_done;
        auto * raw = res.get();
        res->next = [raw](std::string & out) { return raw->step(out); };
        return res;
    }

    const std::string raw = collect_response_body(*up);
    common_json j;
    try { j = common_json::parse(raw); } catch (...) {
        return make_ollama_error(500, "invalid JSON from completion handler");
    }
    std::string content;
    std::string thinking;
    std::string finish_reason = "stop";
    common_json tool_calls = common_json::array();
    if (j.contains("choices") && j.at("choices").is_array() && !j.at("choices").empty()) {
        const auto & ch = j.at("choices").at(0);
        if (ch.contains("message") && ch.at("message").is_object()) {
            const auto & m = ch.at("message");
            if (m.contains("content") && m.at("content").is_string()) {
                content = m.at("content").get<std::string>();
            }
            if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
                thinking = m.at("reasoning_content").get<std::string>();
            }
            if (m.contains("tool_calls") && m.at("tool_calls").is_array()) {
                tool_calls = oai_tool_calls_to_ollama(m.at("tool_calls"));
            }
        }
        if (ch.contains("finish_reason") && ch.at("finish_reason").is_string()) {
            finish_reason = map_finish_reason_ollama(ch.at("finish_reason").get<std::string>());
        }
    }
    common_json out = {
        {"model", j.value("model", model)},
        {"created_at", iso8601_utc_now()},
        {"done", true},
        {"done_reason", finish_reason},
    };
    if (is_generate) {
        out["response"] = content;
        if (!thinking.empty()) out["thinking"] = thinking;
    } else {
        common_json msg = {{"role", "assistant"}, {"content", content}};
        if (!thinking.empty()) msg["thinking"] = thinking;
        if (!tool_calls.empty()) msg["tool_calls"] = std::move(tool_calls);
        out["message"] = std::move(msg);
    }
    if (j.contains("usage") && j.at("usage").is_object()) {
        out["prompt_eval_count"] = j.at("usage").value("prompt_tokens", 0);
        out["eval_count"]        = j.at("usage").value("completion_tokens", 0);
    }
    return json_res(200, out);
}

static server_http_res_ptr handle_openai_images(
        const server_http_req & req, const compat_dispatch & d) {
    common_json body;
    try {
        body = common_json::parse(req.body);
    } catch (const std::exception & e) {
        return json_res(400, {{"error", {{"message", std::string("invalid JSON: ") + e.what()}, {"type", "invalid_request_error"}}}});
    }
    if (!body.is_object()) {
        return json_res(400, {{"error", {{"message", "request body must be a JSON object"}, {"type", "invalid_request_error"}}}});
    }
    const std::string prompt = body.value("prompt", std::string());
    if (prompt.empty()) {
        return json_res(400, {{"error", {{"message", "prompt is required"}, {"type", "invalid_request_error"}}}});
    }
    if (body.contains("n") && body.at("n").is_number_integer() && body.at("n").get<int64_t>() != 1) {
        return json_res(400, {{"error", {{"message", "only n=1 is supported per request"}, {"type", "invalid_request_error"}}}});
    }
    const std::string fmt = body.value("response_format", std::string("b64_json"));
    if (fmt != "b64_json") {
        return json_res(400, {{"error", {{"message", "only response_format=b64_json is supported"}, {"type", "invalid_request_error"}}}});
    }

    common_json mparams = {{"prompt", prompt}};
    if (body.contains("model") && body.at("model").is_string() && !body.at("model").get<std::string>().empty()) {
        mparams["profile_id"] = body.at("model").get<std::string>();
    }
    if (body.contains("size") && body.at("size").is_string()) {
        const std::string sz = body.at("size").get<std::string>();
        const size_t x = sz.find('x');
        if (x != std::string::npos) {
            try {
                mparams["width"]  = std::stoi(sz.substr(0, x));
                mparams["height"] = std::stoi(sz.substr(x + 1));
            } catch (...) {}
        }
    }
    for (const char * k : {"width", "height", "steps", "seed", "guidance", "negative_prompt"}) {
        if (body.contains(k)) mparams[k] = body.at(k);
    }

    const common_json submit_body = {{"op", "runtime.media.generate_image"}, {"params", std::move(mparams)}};
    auto sub_req = make_forwarded_req(req, "/v1/runtime", submit_body.dump());
    auto sub_res = d.post_runtime_endpoint(sub_req);
    if (!sub_res) {
        return json_res(500, {{"error", {{"message", "media runtime unavailable"}, {"type", "server_error"}}}});
    }
    const std::string sub_raw = collect_response_body(*sub_res);
    common_json sub_j;
    try { sub_j = common_json::parse(sub_raw); } catch (...) {
        return json_res(500, {{"error", {{"message", "invalid media submit response"}, {"type", "server_error"}}}});
    }
    if (sub_res->status != 200 || !sub_j.value("ok", false)) {
        const int st = sub_res->status >= 400 ? sub_res->status : 400;
        return json_res(st, {{"error", {{"message", extract_error_message(sub_raw, "image generation request rejected")}, {"type", "invalid_request_error"}}}});
    }
    const std::string job_id = sub_j.value("job_id", std::string());
    if (job_id.empty()) {
        return json_res(500, {{"error", {{"message", "media runtime returned no job_id"}, {"type", "server_error"}}}});
    }

    // Poll until completed/failed/cancelled or client disconnect.
    while (true) {
        if (req.should_stop && req.should_stop()) {
            const common_json cancel_body = {{"op", "runtime.media.cancel"}, {"params", {{"job_id", job_id}}}};
            auto creq = make_forwarded_req(req, "/v1/runtime", cancel_body.dump());
            (void)d.post_runtime_endpoint(creq);
            return json_res(499, {{"error", {{"message", "client closed request"}, {"type", "invalid_request_error"}}}});
        }
        const common_json status_body = {{"op", "runtime.media.status"}, {"params", {{"job_id", job_id}}}};
        auto sreq = make_forwarded_req(req, "/v1/runtime", status_body.dump());
        auto sres = d.post_runtime_endpoint(sreq);
        if (!sres) {
            return json_res(500, {{"error", {{"message", "media status failed"}, {"type", "server_error"}}}});
        }
        const std::string sraw = collect_response_body(*sres);
        common_json sj;
        try { sj = common_json::parse(sraw); } catch (...) {
            return json_res(500, {{"error", {{"message", "invalid media status response"}, {"type", "server_error"}}}});
        }
        std::string state;
        std::string err_msg;
        if (sj.contains("job") && sj.at("job").is_object()) {
            state   = safe_json_str(sj.at("job"), "state");
            err_msg = safe_json_str(sj.at("job"), "error");
        } else {
            state   = safe_json_str(sj, "state");
            err_msg = safe_json_str(sj, "error");
        }
        if (state == "completed") {
            break;
        }
        if (state == "failed" || state == "cancelled") {
            return json_res(500, {{"error", {{"message", err_msg.empty() ? ("media job " + state) : err_msg}, {"type", "server_error"}}}});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    const common_json art_body = {{"op", "runtime.media.artifact"}, {"params", {{"job_id", job_id}, {"index", 0}}}};
    auto areq = make_forwarded_req(req, "/v1/runtime", art_body.dump());
    auto ares = d.post_runtime_endpoint(areq);
    if (!ares) {
        return json_res(500, {{"error", {{"message", "failed to fetch generated image artifact"}, {"type", "server_error"}}}});
    }
    const std::string araw = collect_response_body(*ares);
    common_json aj;
    try { aj = common_json::parse(araw); } catch (...) {
        return json_res(500, {{"error", {{"message", "invalid artifact response"}, {"type", "server_error"}}}});
    }
    if (ares->status != 200 || !aj.value("ok", false) || !aj.contains("data_base64")) {
        return json_res(500, {{"error", {{"message", extract_error_message(araw, "artifact unavailable")}, {"type", "server_error"}}}});
    }
    return json_res(200, {
        {"created", unix_now_sec()},
        {"data", common_json::array({{
            {"b64_json", aj.at("data_base64")},
            {"revised_prompt", prompt},
        }})},
    });
}

static common_json mcp_handle_one(const common_json & rpc, const server_http_req & req,
        const common_params & params, server_tools & tools, const compat_dispatch & dispatch, bool & is_notification) {
    is_notification = false;
    const bool has_id = rpc.is_object() && rpc.contains("id") && !rpc.at("id").is_null();
    const common_json id = has_id ? rpc.at("id") : common_json(nullptr);

    auto make_err = [&](int code, const std::string & msg) -> common_json {
        return {{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", msg}}}};
    };

    if (!rpc.is_object() || rpc.value("jsonrpc", std::string()) != "2.0" || !rpc.contains("method") || !rpc.at("method").is_string()) {
        return make_err(-32600, "Invalid Request");
    }
    const std::string method = rpc.at("method").get<std::string>();
    if (!has_id || method.rfind("notifications/", 0) == 0) {
        is_notification = true;
        return common_json();
    }

    if (method == "initialize") {
        const common_json req_params = rpc.contains("params") && rpc.at("params").is_object() ? rpc.at("params") : common_json::object();
        const std::string proto = req_params.value("protocolVersion", std::string("2025-03-26"));
        return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {
            {"protocolVersion", proto},
            {"capabilities", {{"tools", {{"listChanged", false}}}}},
            {"serverInfo", {{"name", "rdna2-agenticmemory"}, {"version", "0.2.9"}}},
        }}};
    }
    if (method == "ping") {
        return {{"jsonrpc", "2.0"}, {"id", id}, {"result", common_json::object()}};
    }
    if (params.server_tools.empty()) {
        return make_err(-32000, "server tools are disabled (start without --tools none / --no-agent)");
    }
    if (method == "tools/list") {
        auto greq = make_forwarded_req(req, "/tools", "");
        auto gres = tools.handle_get(greq);
        if (!gres || gres->status != 200) {
            return make_err(-32000, "tool catalog unavailable");
        }
        common_json catalog;
        try { catalog = common_json::parse(collect_response_body(*gres)); } catch (...) {
            return make_err(-32000, "invalid tool catalog");
        }
        common_json mcp_tools = common_json::array();
        if (catalog.is_array()) {
            for (const auto & entry : catalog) {
                if (!entry.is_object() || !entry.contains("definition") || !entry.at("definition").is_object()) continue;
                const auto & def = entry.at("definition");
                if (!def.contains("function") || !def.at("function").is_object()) continue;
                const auto & fn = def.at("function");
                common_json schema = fn.contains("parameters") && fn.at("parameters").is_object()
                    ? fn.at("parameters")
                    : common_json{{"type", "object"}, {"properties", common_json::object()}};
                mcp_tools.push_back({
                    {"name", fn.value("name", entry.value("tool", std::string()))},
                    {"description", fn.value("description", std::string())},
                    {"inputSchema", std::move(schema)},
                });
            }
        }
        // Curated runtime MCP tools routed strictly through existing /v1/runtime handlers
        // with the caller's exact scope/auth/reviewer headers forwarded unchanged.
        mcp_tools.push_back({
            {"name", "archive_search"},
            {"description", "Search the caller-scoped conversation archive (no cross-profile access)."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"query", {{"type", "string"}, {"description", "Search query text"}}},
                    {"limit", {{"type", "integer"}, {"description", "Max results (1-50, default 8)"}}},
                }},
                {"required", common_json::array({"query"})},
            }},
        });
        mcp_tools.push_back({
            {"name", "definition_of_done_verify"},
            {"description", "Check or reviewer-verify a task definition-of-done gate via /v1/runtime/definition-of-done."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"task_id", {{"type", "string"}, {"description", "Task identifier"}}},
                    {"action", {{"type", "string"}, {"description", "status | declare | verify (verify requires reviewer auth)"}}},
                    {"criteria", {{"type", "array"}}},
                    {"verdicts", {{"type", "object"}}},
                }},
                {"required", common_json::array({"task_id"})},
            }},
        });
        mcp_tools.push_back({
            {"name", "dream_trigger"},
            {"description", "Trigger a scoped memory consolidation / dream cycle via /v1/runtime/dream."},
            {"inputSchema", {
                {"type", "object"},
                {"properties", {
                    {"action", {{"type", "string"}, {"description", "dream | plan-consolidation | adapters"}}},
                    {"min_promoted", {{"type", "integer"}}},
                    {"min_mean_quality", {{"type", "number"}}},
                }},
            }},
        });
        return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {{"tools", std::move(mcp_tools)}}}};
    }
    if (method == "tools/call") {
        const common_json rparams = rpc.contains("params") && rpc.at("params").is_object() ? rpc.at("params") : common_json::object();
        const std::string tname = rparams.value("name", std::string());
        if (tname.empty()) {
            return make_err(-32602, "tools/call requires params.name");
        }
        const common_json args = rparams.contains("arguments") && rparams.at("arguments").is_object()
            ? rparams.at("arguments")
            : common_json::object();
        // Route curated runtime MCP tools through /v1/runtime with exact caller headers/scope.
        // Reject cross-scope overrides in arguments if caller supplied header scope.
        if (tname == "archive_search" || tname == "definition_of_done_verify" || tname == "dream_trigger") {
            if (!dispatch.post_runtime_endpoint) {
                return make_err(-32000, "runtime endpoint unavailable");
            }
            const auto header_val = [&](const std::string & wanted) -> std::string {
                for (const auto & kv : req.headers) {
                    std::string k = kv.first;
                    std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                    if (k == wanted) return kv.second;
                }
                return {};
            };
            const std::string h_prof = header_val("x-llama-profile-id");
            const std::string h_conv = header_val("x-llama-conversation-id");
            if (!h_prof.empty() && args.contains("profile_id") && args.at("profile_id").is_string() &&
                    args.at("profile_id").get<std::string>() != h_prof) {
                return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {
                    {"content", common_json::array({{{"type", "text"}, {"text", R"({"ok":false,"error":"cross-profile scope rejected"})"}}})},
                    {"isError", true},
                }}};
            }
            if (!h_conv.empty() && args.contains("conversation_id") && args.at("conversation_id").is_string() &&
                    args.at("conversation_id").get<std::string>() != h_conv) {
                return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {
                    {"content", common_json::array({{{"type", "text"}, {"text", R"({"ok":false,"error":"cross-conversation scope rejected"})"}}})},
                    {"isError", true},
                }}};
            }
            std::string rt_path;
            common_json rt_body = args;
            if (tname == "archive_search") {
                rt_path = "/v1/runtime/archive/maintenance";
                rt_body["action"] = "search";
                if (!h_prof.empty()) rt_body["profile_id"] = h_prof;
                if (!h_conv.empty()) rt_body["conversation_id"] = h_conv;
            } else if (tname == "definition_of_done_verify") {
                rt_path = "/v1/runtime/definition-of-done";
                if (!rt_body.contains("action")) rt_body["action"] = "status";
                if (!h_prof.empty()) rt_body["profile_id"] = h_prof;
                if (!h_conv.empty()) rt_body["conversation_id"] = h_conv;
            } else {
                rt_path = "/v1/runtime/dream";
                if (!rt_body.contains("action")) rt_body["action"] = "dream";
                if (!h_prof.empty()) rt_body["profile_id"] = h_prof;
                if (!h_conv.empty()) rt_body["conversation_id"] = h_conv;
            }
            auto rreq = make_forwarded_req(req, rt_path, rt_body.dump());
            auto rres = dispatch.post_runtime_endpoint(rreq);
            if (!rres) return make_err(-32000, "runtime dispatch returned no response");
            const std::string raw = collect_response_body(*rres);
            bool is_err = (rres->status != 200);
            try {
                const auto p = common_json::parse(raw);
                if (p.is_object() && p.contains("ok") && p.at("ok").is_boolean() && !p.at("ok").get<bool>()) is_err = true;
            } catch (...) {}
            return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {
                {"content", common_json::array({{{"type", "text"}, {"text", raw}}})},
                {"isError", is_err},
            }}};
        }
        const common_json dispatch_body = {
            {"tool", tname},
            {"params", args},
            {"stream", false},
        };
        auto treq = make_forwarded_req(req, "/tools", dispatch_body.dump());
        auto tres = tools.handle_post(treq);
        if (!tres) {
            return make_err(-32000, "tool execution returned no response");
        }
        const std::string raw = collect_response_body(*tres);
        bool is_err = (tres->status != 200);
        try {
            const auto parsed = common_json::parse(raw);
            if (parsed.is_object()) {
                if (parsed.value("isError", false)) is_err = true;
                if (parsed.contains("ok") && parsed.at("ok").is_boolean() && !parsed.at("ok").get<bool>()) is_err = true;
            }
        } catch (...) {}
        return {{"jsonrpc", "2.0"}, {"id", id}, {"result", {
            {"content", common_json::array({{{"type", "text"}, {"text", raw}}})},
            {"isError", is_err},
        }}};
    }
    return make_err(-32601, "Method not found: " + method);
}

} // namespace

void server_register_compat_apis(
        server_http_context & ctx_http,
        const server_routes & routes,
        const common_params & params,
        server_tools & tools) {

    const compat_dispatch dispatch{
        routes.get_models,
        routes.post_chat_completions,
        routes.post_chat_completions_tok,
        routes.post_embeddings_oai,
        routes.post_runtime_endpoint,
    };

    // ------------------------------------------------------------------
    // Ollama compatibility API
    // ------------------------------------------------------------------
    ctx_http.get("/api/version", [](const server_http_req &) {
        return json_res(200, {{"version", "0.6.0-rdna2"}});
    });

    ctx_http.get("/api/tags", [get_models = routes.get_models](const server_http_req & req) {
        auto res = get_models(req);
        if (!res) return make_ollama_error(500, "model list unavailable");
        const std::string raw = collect_response_body(*res);
        if (res->status != 200) {
            return make_ollama_error(res->status, extract_error_message(raw, "failed to list models"));
        }
        try {
            return json_res(200, oai_models_to_ollama_tags(common_json::parse(raw)));
        } catch (...) {
            return make_ollama_error(500, "invalid model list");
        }
    });

    ctx_http.post("/api/show", [get_models = routes.get_models](const server_http_req & req) {
        common_json body;
        try { body = common_json::parse(req.body); } catch (const std::exception & e) {
            return make_ollama_error(400, std::string("invalid JSON: ") + e.what());
        }
        const std::string wanted = body.value("model", body.value("name", std::string()));
        if (wanted.empty()) {
            return make_ollama_error(400, "model is required");
        }
        auto mreq = make_forwarded_req(req, "/v1/models", "");
        auto mres = get_models(mreq);
        if (!mres || mres->status != 200) {
            return make_ollama_error(500, "model list unavailable");
        }
        common_json oai;
        try { oai = common_json::parse(collect_response_body(*mres)); } catch (...) {
            return make_ollama_error(500, "invalid model list");
        }
        bool found = false;
        if (oai.contains("data") && oai.at("data").is_array()) {
            for (const auto & m : oai.at("data")) {
                if (m.is_object() && m.value("id", std::string()) == wanted) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            return make_ollama_error(404, "model '" + wanted + "' not found");
        }
        return json_res(200, {
            {"modelfile", ""},
            {"parameters", ""},
            {"template", ""},
            {"details", {
                {"format", "gguf"},
                {"family", "llama"},
                {"families", common_json::array({"llama"})},
            }},
            {"model_info", {{"general.name", wanted}}},
            {"capabilities", common_json::array({"completion", "tools"})},
        });
    });

    ctx_http.post("/api/chat", [dispatch](const server_http_req & req) {
        return handle_ollama_chat_or_generate(req, dispatch, false);
    });

    ctx_http.post("/api/generate", [dispatch](const server_http_req & req) {
        return handle_ollama_chat_or_generate(req, dispatch, true);
    });

    auto ollama_embed = [post_emb = routes.post_embeddings_oai](const server_http_req & req, bool legacy) {
        common_json body;
        try { body = common_json::parse(req.body); } catch (const std::exception & e) {
            return make_ollama_error(400, std::string("invalid JSON: ") + e.what());
        }
        if (!body.is_object()) {
            return make_ollama_error(400, "request body must be a JSON object");
        }
        common_json oai = common_json::object();
        const std::string model = body.value("model", std::string());
        if (!model.empty()) oai["model"] = model;
        if (legacy) {
            if (!body.contains("prompt")) return make_ollama_error(400, "prompt is required");
            oai["input"] = body.at("prompt");
        } else {
            if (!body.contains("input")) return make_ollama_error(400, "input is required");
            oai["input"] = body.at("input");
        }
        auto fwd = make_forwarded_req(req, "/v1/embeddings", oai.dump());
        auto up = post_emb(fwd);
        if (!up) return make_ollama_error(500, "embeddings unavailable");
        const std::string raw = collect_response_body(*up);
        if (up->status != 200) {
            return make_ollama_error(up->status, extract_error_message(raw, "embeddings failed"));
        }
        common_json j;
        try { j = common_json::parse(raw); } catch (...) {
            return make_ollama_error(500, "invalid embeddings response");
        }
        common_json vectors = common_json::array();
        if (j.contains("data") && j.at("data").is_array()) {
            for (const auto & item : j.at("data")) {
                if (item.is_object() && item.contains("embedding")) {
                    vectors.push_back(item.at("embedding"));
                }
            }
        }
        if (legacy) {
            return json_res(200, {{"embedding", vectors.empty() ? common_json::array() : vectors.at(0)}});
        }
        return json_res(200, {{"model", j.value("model", model)}, {"embeddings", std::move(vectors)}});
    };

    ctx_http.post("/api/embed",      [ollama_embed](const server_http_req & req) { return ollama_embed(req, false); });
    ctx_http.post("/api/embeddings", [ollama_embed](const server_http_req & req) { return ollama_embed(req, true); });

    // ------------------------------------------------------------------
    // Google Gemini REST compatibility API
    // ------------------------------------------------------------------
    ctx_http.get("/v1beta/models", [get_models = routes.get_models](const server_http_req & req) {
        auto res = get_models(req);
        if (!res) return make_gemini_error(500, "model list unavailable");
        const std::string raw = collect_response_body(*res);
        if (res->status != 200) {
            return make_gemini_error(res->status, extract_error_message(raw, "failed to list models"));
        }
        common_json models = common_json::array();
        try {
            const auto oai = common_json::parse(raw);
            if (oai.contains("data") && oai.at("data").is_array()) {
                for (const auto & m : oai.at("data")) {
                    if (!m.is_object()) continue;
                    const std::string id = m.value("id", std::string());
                    if (id.empty()) continue;
                    models.push_back({
                        {"name", "models/" + id},
                        {"displayName", id},
                        {"supportedGenerationMethods", common_json::array({"generateContent", "streamGenerateContent", "countTokens"})},
                    });
                }
            }
        } catch (...) {
            return make_gemini_error(500, "invalid model list");
        }
        return json_res(200, {{"models", std::move(models)}});
    });

    ctx_http.post("/v1beta/models/:model_action", [dispatch](const server_http_req & req) -> server_http_res_ptr {
        const std::string ma = url_decode(req.get_param("model_action"));
        const size_t colon = ma.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= ma.size()) {
            return make_gemini_error(400, "expected /v1beta/models/<model>:<action>");
        }
        const std::string model  = ma.substr(0, colon);
        const std::string action = ma.substr(colon + 1);
        if (action != "generateContent" && action != "streamGenerateContent" && action != "countTokens") {
            return make_gemini_error(404, "unsupported Gemini action: " + action);
        }

        common_json body;
        try { body = common_json::parse(req.body); } catch (const std::exception & e) {
            return make_gemini_error(400, std::string("invalid JSON: ") + e.what());
        }
        if (!body.is_object()) {
            return make_gemini_error(400, "request body must be a JSON object");
        }

        common_json oai = common_json::object();
        oai["model"] = model;
        oai["messages"] = gemini_contents_to_oai(body);

        if (action == "countTokens") {
            auto fwd = make_forwarded_req(req, "/v1/chat/completions/input_tokens", oai.dump());
            auto up = dispatch.post_chat_completions_tok(fwd);
            if (!up) return make_gemini_error(500, "token counting unavailable");
            const std::string raw = collect_response_body(*up);
            if (up->status != 200) {
                return make_gemini_error(up->status, extract_error_message(raw, "countTokens failed"));
            }
            try {
                const auto j = common_json::parse(raw);
                return json_res(200, {{"totalTokens", j.value("input_tokens", j.value("total_tokens", 0))}});
            } catch (...) {
                return make_gemini_error(500, "invalid token count response");
            }
        }

        if (body.contains("tools")) {
            auto ot = gemini_tools_to_oai(body.at("tools"));
            if (!ot.empty()) oai["tools"] = std::move(ot);
        }
        if (body.contains("generationConfig") && body.at("generationConfig").is_object()) {
            const auto & gc = body.at("generationConfig");
            if (gc.contains("temperature"))     oai["temperature"] = gc.at("temperature");
            if (gc.contains("topP"))            oai["top_p"] = gc.at("topP");
            if (gc.contains("topK"))            oai["top_k"] = gc.at("topK");
            if (gc.contains("maxOutputTokens")) oai["max_tokens"] = gc.at("maxOutputTokens");
            if (gc.contains("stopSequences"))   oai["stop"] = gc.at("stopSequences");
            if (gc.contains("presencePenalty")) oai["presence_penalty"] = gc.at("presencePenalty");
            if (gc.contains("frequencyPenalty")) oai["frequency_penalty"] = gc.at("frequencyPenalty");
            if (gc.contains("seed"))            oai["seed"] = gc.at("seed");
            if (gc.contains("responseMimeType") && gc.at("responseMimeType").is_string() &&
                gc.at("responseMimeType").get<std::string>() == "application/json") {
                oai["response_format"] = {{"type", "json_object"}};
            }
        }

        const bool want_stream = (action == "streamGenerateContent");
        const bool alt_sse = (req.get_param("alt") == "sse");
        oai["stream"] = want_stream;
        if (want_stream) {
            oai["stream_options"] = {{"include_usage", true}};
        }

        auto fwd = make_forwarded_req(req, "/v1/chat/completions", oai.dump());
        auto up = dispatch.post_chat_completions(fwd);
        if (!up) return make_gemini_error(500, "internal completion error");
        if (up->status != 200) {
            const std::string raw = collect_response_body(*up);
            return make_gemini_error(up->status, extract_error_message(raw, "generateContent failed"));
        }

        if (want_stream && alt_sse && up->is_stream()) {
            auto res = std::make_unique<stream_adapter_res>();
            res->status = 200;
            res->content_type = "text/event-stream; charset=utf-8";
            res->upstream = std::move(up);
            res->on_event = [](const std::string & payload, bool is_done) -> std::string {
                if (is_done) return {};
                try {
                    const auto j = common_json::parse(payload);
                    return "data: " + safe_json_to_str(oai_response_to_gemini(j, true)) + "\n\n";
                } catch (...) {
                    return {};
                }
            };
            auto * raw = res.get();
            res->next = [raw](std::string & out) { return raw->step(out); };
            return res;
        }

        const std::string raw = collect_response_body(*up);
        if (want_stream) {
            common_json arr = common_json::array();
            for (const auto & ev : parse_sse_events(raw)) {
                arr.push_back(oai_response_to_gemini(ev, true));
            }
            return json_res(200, arr);
        }
        try {
            return json_res(200, oai_response_to_gemini(common_json::parse(raw), false));
        } catch (...) {
            return make_gemini_error(500, "invalid JSON from completion handler");
        }
    });

    // ------------------------------------------------------------------
    // OpenAI Images API (delegates to /v1/runtime media.generate_image)
    // ------------------------------------------------------------------
    ctx_http.post("/v1/images/generations", [dispatch](const server_http_req & req) {
        return handle_openai_images(req, dispatch);
    });

    // ------------------------------------------------------------------
    // MCP Streamable HTTP (delegates straight to existing /tools handler)
    // ------------------------------------------------------------------
    ctx_http.post("/mcp", [&params, &tools, dispatch](const server_http_req & req) {
        common_json parsed;
        try {
            parsed = common_json::parse(req.body);
        } catch (const std::exception & e) {
            return json_res(400, {{"jsonrpc", "2.0"}, {"id", nullptr}, {"error", {{"code", -32700}, {"message", std::string("Parse error: ") + e.what()}}}});
        }
        if (parsed.is_array()) {
            common_json replies = common_json::array();
            for (const auto & item : parsed) {
                bool is_notif = false;
                auto r = mcp_handle_one(item, req, params, tools, dispatch, is_notif);
                if (!is_notif) replies.push_back(std::move(r));
            }
            if (replies.empty()) {
                auto res = std::make_unique<server_http_res>();
                res->status = 202;
                return res;
            }
            return json_res(200, replies);
        }
        bool is_notif = false;
        auto reply = mcp_handle_one(parsed, req, params, tools, dispatch, is_notif);
        if (is_notif) {
            auto res = std::make_unique<server_http_res>();
            res->status = 202;
            return res;
        }
        const int http_status = (reply.contains("error") && reply.at("error").is_object() &&
            reply.at("error").value("code", 0) == -32000 && params.server_tools.empty()) ? 403 : 200;
        return json_res(http_status, reply);
    });

    ctx_http.get("/mcp", [](const server_http_req &) {
        auto res = json_res(405, {{"error", "GET /mcp SSE channel is not offered; use POST /mcp"}});
        res->headers["Allow"] = "POST, DELETE";
        return res;
    });

    ctx_http.del("/mcp", [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 204;
        return res;
    });
}
