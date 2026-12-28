#include "server-argus-inference.h"

#include <iostream>
#include <stdexcept>
#include <vector>

using namespace server_argus_inference;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static server_http_res_ptr stream(std::vector<std::string> chunks) {
    auto response = std::make_unique<server_http_res>();
    response->next = [chunks = std::move(chunks), at = size_t(0)](std::string & output) mutable {
        if (at >= chunks.size()) return false;
        output = chunks[at++];
        return at < chunks.size();
    };
    return response;
}

static std::string event(const json & value) { return "data: " + value.dump() + "\n\n"; }
static json delta(const json & value, const json & finish = nullptr) {
    return {{"choices", {{{"index", 0}, {"delta", value}, {"finish_reason", finish}}}}};
}

int main() {
    try {
        const stop_fn stop = [] { return false; };
        auto bad_response = stream({"{\"error\":", "{\"message\":\"failed\"}}"});
        bad_response->status = 503;
        bad_response->headers["X-Llama-Branch-Id"] = "failed-branch";
        const auto bad = consume_chat(std::move(bad_response), stop, {});
        CHECK(bad.at("ok") == false);
        CHECK(bad.at("branch_id") == "failed-branch");
        CHECK(bad.at("metadata").at(0).at("http_status") == 503);
        CHECK(bad.at("metadata").at(0).at("body") == "{\"error\":{\"message\":\"failed\"}}");
        auto cancelled_response = stream({"unread"});
        cancelled_response->status = 500;
        cancelled_response->headers["X-Llama-Branch-Id"] = "cancelled-branch";
        const auto cancelled = consume_chat(std::move(cancelled_response), [] { return true; }, {});
        CHECK(cancelled.at("stopped") == true);
        CHECK(cancelled.at("branch_id") == "cancelled-branch");
        reset_backend();
        CHECK(!ready());
        CHECK(available_models().empty());
        CHECK(!generate("missing", json::object(), stop).at("ok").get<bool>());
        set_backend([] { return json::array({{{"id", "selected-model"}}}); },
            [](const std::string & model, const json & body, const stop_fn &, const progress_fn &) {
                return json{{"ok", true}, {"model", model}, {"request", body}};
            });
        CHECK(ready());
        CHECK(available_models().at(0).at("id") == "selected-model");
        auto forwarded = generate("selected-model", {{"messages", json::array()}, {"tools", json::array()}}, stop);
        CHECK(forwarded.at("model") == "selected-model");
        CHECK(forwarded.at("request").contains("tools"));
        const json body = {{"conversation_id", "mission-member-1"}, {"profile_id", "argus"},
            {"branch_id", "mission-1"}, {"messages", json::array()}};
        auto request = chat_request(body, stop);
        CHECK(request.path == "/v1/chat/completions");
        CHECK(!request.is_internal_memory_worker);
        CHECK(request.headers.at("X-Llama-Conversation-Id") == "mission-member-1");

        // A final next() returning false may still carry the last SSE frame.
        const auto text = event(delta({{"reasoning_content", "Reasoning"}})) +
            event({{"argus_tool_activity", {{"tool", "archive_get"}, {"source_id", "src-1"}}}}) +
            event(delta({{"content", "Exact answer"}})) + event(delta(json::object(), "stop")) + "data: [DONE]\n\n";
        unsigned progress = 0;
        auto result = consume_chat(stream({text.substr(0, 7), text.substr(7)}), stop,
            [&](const json &) { ++progress; });
        CHECK(result.at("ok") == true);
        CHECK(result.at("content") == "Exact answer");
        CHECK(result.at("reasoning") == "Reasoning");
        CHECK(result.at("tool_activity").at(0).at("source_id") == "src-1");
        CHECK(progress >= 4);

        auto incomplete = consume_chat(stream({event(delta({{"content", "Partial answer"}}))}), stop, {});
        CHECK(incomplete.at("ok") == false);
        CHECK(incomplete.at("content") == "Partial answer");
        auto limited = consume_chat(stream({event(delta({{"content", "Budget reached"}}, "length")) + "data: [DONE]\n\n"}), stop, {});
        CHECK(limited.at("ok") == false);
        auto external = consume_chat(stream({event(delta({{"tool_calls", json::array({{{"id", "external"}}})}}))}), stop, {});
        CHECK(external.at("ok") == false);
        auto pending = consume_chat(stream({
            event(delta({{"tool_calls", json::array({{{"index", 0}, {"id", "call-1"},
                {"function", {{"name", "read_file"}, {"arguments", "{\"path\":"}}}}})}})) +
            event(delta({{"tool_calls", json::array({{{"index", 0},
                {"function", {{"arguments", "\"a.txt\"}"}}}}})}}, "tool_calls")) + "data: [DONE]\n\n"
        }), stop, {});
        CHECK(pending.at("finish_reason") == "tool_calls");
        CHECK(pending.at("pending_tool_calls").at(0).at("function").at("arguments") == "{\"path\":\"a.txt\"}");
        pending["branch_id"] = "resolved-branch";
        pending["usage"] = {{"completion_tokens", 5}};
        unsigned dispatched = 0, announced = 0;
        set_tool_backend([] { return json::array({{{"tool", "read_file"}}}); },
            [&](const json & scope, const std::string & name, const json & args, const stop_fn &) {
                ++dispatched;
                CHECK(scope.at("conversation_id") == "conv");
                CHECK(name == "read_file");
                CHECK(args.at("path") == "a.txt");
                return json{{"result", {{"text", "contents"}}}};
            });
        set_backend([] { return json::array(); },
            [&](const std::string &, const json & req, const stop_fn &, const progress_fn &) {
                if (req.at("messages").size() == 1) return pending;
                CHECK(req.at("messages").at(1).at("role") == "assistant");
                CHECK(req.at("messages").at(2).at("role") == "tool");
                CHECK(req.at("branch_id") == "resolved-branch");
                return json{{"ok", true}, {"content", "done"}, {"reasoning", ""},
                    {"tool_activity", json::array()}, {"metadata", json::array()}, {"finish_reason", "stop"},
                    {"usage", {{"completion_tokens", 7}}}};
            });
        auto continued = generate("model", {{"conversation_id", "conv"},
            {"messages", {{{"role", "user"}, {"content", "read"}}}}}, stop,
            [&](const json & event) { if (event.contains("argus_continuation")) ++announced; });
        CHECK(continued.at("ok") == true);
        CHECK(dispatched == 1);
        CHECK(announced == 2);
        CHECK(continued.at("tool_activity").size() == 1);
        CHECK(continued.at("usage").at("completion_tokens") == 12);
        // fix17-review item 4: a call outside the mission allowlist is
        // refused at dispatch (receipt recorded, tool never invoked) and
        // the loop continues with the refusal as the tool result.
        set_tool_backend([] { return json::array({{{"tool", "read_file"}}}); },
            [&](const json &, const std::string &, const json &, const stop_fn &) -> json {
                ++dispatched;
                return json{{"result", {{"text", "should not run"}}}};
            });
        auto refused = generate("model", {{"conversation_id", "conv"},
            {"__argus_allowed_tools", json::array({"some_other_tool"})},
            {"messages", {{{"role", "user"}, {"content", "read"}}}}}, stop, {});
        CHECK(refused.at("ok") == true);
        CHECK(dispatched == 1); // unchanged by the refused leg
        CHECK(refused.at("tool_activity").size() == 1);
        CHECK(refused.at("tool_activity").at(0).at("result").at("result").at("refused") == true);
        CHECK(refused.at("tool_activity").at(0).at("call").at("function").at("name") == "read_file");
        set_tool_backend([] { return json::array({{{"tool", "read_file"}}}); },
            [](const json &, const std::string &, const json &, const stop_fn &) -> json {
                throw std::runtime_error("tool failed");
            });
        auto failed = generate("model", {{"conversation_id", "conv"},
            {"messages", {{{"role", "user"}, {"content", "read"}}}}}, stop, {});
        CHECK(failed.at("ok") == false);
        CHECK(failed.at("continuation_messages").size() == 2);
        // 9.9 - pending tool calls with no usable backend are an explicit
        // unsuccessful/interrupted/resumable outcome: ok=false, the pending
        // calls and continuation are preserved, never a prose success.
        set_tool_backend({}, {});
        auto unresolved = generate("model", {{"conversation_id", "conv"},
            {"messages", {{{"role", "user"}, {"content", "read"}}}}}, stop, {});
        CHECK(unresolved.at("ok") == false);
        CHECK(unresolved.at("interrupted") == true);
        CHECK(unresolved.at("resumable") == true);
        CHECK(unresolved.at("pending_tool_calls").size() == 1);
        CHECK(unresolved.at("pending_tool_calls").at(0).at("id") == "call-1");
        CHECK(unresolved.contains("continuation_messages"));
        set_tool_backend({}, {});
        auto malformed = consume_chat(stream({"data: broken-json\n\n"}), stop, {});
        CHECK(malformed.at("ok") == false);
        reset_backend();
        CHECK(!ready());
        std::cout << "PASS test-argus-inference checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "FAIL test-argus-inference checks=" << checks << ": " << ex.what() << '\n';
        return 1;
    }
}
