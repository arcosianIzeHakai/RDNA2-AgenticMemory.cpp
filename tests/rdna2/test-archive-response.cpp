#include "server-archive-response.h"
#include "../../tools/server/server-task.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = common_json;
using server_archive_response::choice;
using server_archive_response::protocol;

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #value); \
    throw std::runtime_error("archive native response check failed"); \
} } while (0)

static common_chat_tool_call tool_call(std::string id, std::string name, std::string arguments) {
    common_chat_tool_call call;
    call.id = std::move(id);
    call.name = std::move(name);
    call.arguments = std::move(arguments);
    return call;
}

static choice chat_choice(size_t index, std::string content, std::string reasoning,
        std::vector<common_chat_tool_call> tools, std::string finish) {
    choice result;
    result.index = index;
    result.message.role = "assistant";
    result.message.content = std::move(content);
    result.message.reasoning_content = std::move(reasoning);
    result.message.tool_calls = std::move(tools);
    result.finish_reason = std::move(finish);
    return result;
}

int main() {
    try {
        {
            const std::string raw_args = R"({"raw":"λ\\quoted"})";
            std::vector<choice> choices = {
                chat_choice(1, "café one", "reason-1", {tool_call("tool-id-1", "lookup", raw_args)}, "tool_calls"),
                chat_choice(0, "🔧 two", "reason-2", {tool_call("tool-id-2", "search", "not json {")}, "stop"),
            };
            choices[0].native_metadata = json::object();
            choices[0].native_metadata["logprobs"] = json::object();
            choices[0].native_metadata["logprobs"]["content"] = json::array();
            choices[0].native_metadata["logprobs"]["content"].push_back({{"token", "café"}});
            choices[1].native_metadata = json::object();
            choices[1].native_metadata["logprobs"] = json::object();
            choices[1].native_metadata["logprobs"]["content"] = json::array();
            choices[1].native_metadata["loop_guard"] = {{"triggered", true}};
            choices[1].native_metadata["__verbose"] = {{"debug", "native"}};
            choices[1].native_metadata["timings"] = {{"predicted_ms", 12.5}};
            json response;
            std::string error;
            CHECK(server_archive_response::serialize(protocol::chat, "chat-outer", "model-c",
                    choices, {20, 4, 9}, response, error));
            CHECK(error.empty());
            CHECK(response["id"] == "chat-outer");
            CHECK(response["choices"].size() == 2);
            CHECK(response["choices"][0]["index"] == 1);
            CHECK(response["choices"][0]["message"]["content"] == "café one");
            CHECK(response["choices"][0]["message"]["reasoning_content"] == "reason-1");
            CHECK(response["choices"][0]["message"]["tool_calls"][0]["id"] == "tool-id-1");
            CHECK(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == raw_args);
            CHECK(response["choices"][1]["index"] == 0);
            CHECK(response["choices"][1]["message"]["content"] == "🔧 two");
            CHECK(response["choices"][1]["message"]["tool_calls"][0]["function"]["arguments"] == "not json {");
            CHECK(response["choices"][0]["logprobs"]["content"][0]["token"] == "café");
            CHECK(response["choices"][1]["logprobs"]["content"].empty());
            CHECK(response["loop_guard"]["triggered"] == true);
            CHECK(response["__verbose"]["debug"] == "native");
            CHECK(response["timings"]["predicted_ms"] == 12.5);
            CHECK(response["usage"]["prompt_tokens"] == 20);
            CHECK(response["usage"]["completion_tokens"] == 9);
            CHECK(response["usage"]["total_tokens"] == 29);
            CHECK(response["usage"]["prompt_tokens_details"]["cached_tokens"] == 4);
        }

        {
            const std::string raw_args = R"({"not":"normalized", "n": 1})";
            std::vector<choice> choices = {
                chat_choice(0, "partial at limit", "reason", {tool_call("id-9", "open", raw_args)}, "length")};
            json response;
            std::string error;
            CHECK(server_archive_response::serialize(protocol::responses, "resp-outer", "model-r",
                    choices, {8, 2, 5}, response, error));
            CHECK(response["status"] == "incomplete");
            CHECK(response["completed_at"].is_null());
            CHECK(response["incomplete_details"]["reason"] == "max_output_tokens");
            CHECK(response["output"].size() == 3);
            CHECK(response["output"][0]["type"] == "reasoning");
            CHECK(response["output"][0]["content"][0]["text"] == "reason");
            CHECK(response["output"][1]["type"] == "message");
            CHECK(response["output"][1]["content"][0]["text"] == "partial at limit");
            CHECK(response["output"][2]["id"] == "fc_id-9");
            CHECK(response["output"][2]["arguments"] == raw_args);
            CHECK(response["output"][2]["call_id"] == "call_id-9");
            CHECK(choices[0].message.tool_calls[0].id == "id-9");
            CHECK(response["usage"]["input_tokens_details"]["cached_tokens"] == 2);
        }

        {
            std::vector<choice> choices = {
                chat_choice(0, "anthropic text", "thought", {tool_call("tool-id", "lookup", "{invalid")}, "tool_calls")};
            json response = {{"sentinel", true}};
            std::string error;
            CHECK(!server_archive_response::serialize(protocol::anthropic, "msg-outer", "model-a",
                    choices, {10, 3, 6}, response, error));
            CHECK(error.find("valid JSON objects") != std::string::npos);
            const json expected = {{"sentinel", true}};
            CHECK(response == expected);
        }

        {
            std::vector<choice> choices = {
                chat_choice(0, "anthropic text", "thought", {tool_call("tool-id", "lookup", R"({"x":2})")}, "tool_calls")};
            choices[0].native_metadata = {{"stop_sequence", "<end-turn>"}, {"timings", {{"wall_ms", 42}}}};
            json response;
            std::string error;
            CHECK(server_archive_response::serialize(protocol::anthropic, "msg-outer", "model-a",
                    choices, {10, 3, 6}, response, error));
            CHECK(response["content"].size() == 3);
            CHECK(response["content"][0]["type"] == "thinking");
            CHECK(response["content"][0]["thinking"] == "thought");
            CHECK(response["content"][1]["text"] == "anthropic text");
            const json expected_input = {{"x", 2}};
            CHECK(response["content"][2]["input"] == expected_input);
            CHECK(response["stop_reason"] == "tool_use");
            CHECK(response["usage"]["input_tokens"] == 7);
            CHECK(response["usage"]["cache_read_input_tokens"] == 3);
            CHECK(response["stop_sequence"] == "<end-turn>");
            CHECK(response["timings"]["wall_ms"] == 42);
        }

        {
            choice with_parts;
            with_parts.index = 3;
            with_parts.message.role = "assistant";
            with_parts.message.content_parts = {{"text", "first", ""}, {"text", " λ", ""}};
            with_parts.finish_reason = "stop";
            const std::vector<choice> choices = {with_parts};
            std::string error;
            json responses;
            CHECK(server_archive_response::serialize(protocol::responses, "parts-id", "model",
                    choices, {}, responses, error));
            CHECK(responses["output"][0]["content"].size() == 2);
            CHECK(responses["output"][0]["content"][0]["text"] == "first");
            CHECK(responses["output"][0]["content"][1]["text"] == " λ");
            json anthropic;
            CHECK(server_archive_response::serialize(protocol::anthropic, "parts-id", "model",
                    choices, {}, anthropic, error));
            CHECK(anthropic["content"].size() == 2);
            CHECK(anthropic["content"][0]["text"] == "first");
            CHECK(anthropic["content"][1]["text"] == " λ");
        }

        {
            std::vector<choice> choices = {chat_choice(0, "x", "", {}, "stop")};
            json response;
            std::string error;
            CHECK(!server_archive_response::serialize(protocol::chat, "id", "model",
                    choices, {UINT64_MAX, 0, 1}, response, error));
            CHECK(error.find("overflow") != std::string::npos);
            CHECK(response.is_null());
        }

        {
            std::vector<choice> choices = {chat_choice(0, "x", "", {}, "stop")};
            choices[0].native_metadata = {{"id", "attempted-core-override"}};
            json response = {{"sentinel", "unchanged"}};
            const json expected = {{"sentinel", "unchanged"}};
            std::string error;
            CHECK(!server_archive_response::serialize(protocol::chat, "id", "model", choices, {}, response, error));
            CHECK(error.find("unsupported field") != std::string::npos);
            CHECK(response == expected);
        }

        {
            std::vector<choice> choices = {chat_choice(0, "x", "", {}, "stop")};
            choices[0].native_metadata = {{"timings", json::array()}};
            json response = {{"sentinel", "unchanged"}};
            const json expected = {{"sentinel", "unchanged"}};
            std::string error;
            CHECK(!server_archive_response::serialize(protocol::chat, "id", "model", choices, {}, response, error));
            CHECK(error.find("invalid type") != std::string::npos);
            CHECK(response == expected);
        }

        {
            server_task_result_cmpl_final final{};
            final.stream = false;
            final.verbose = true;
            final.index = 0;
            final.n_prompt_tokens = 12;
            final.n_decoded = 2;
            final.oaicompat_msg.role = "assistant";
            final.oaicompat_msg.content = "native final";
            final.oaicompat_msg.tool_calls = {tool_call("raw-call", "lookup", "not-json {exact")};
            final.loop_guard_event.triggered = true;
            final.loop_guard_event.region = "reasoning";
            final.loop_guard_event.detector = "fixture";
            final.loop_guard_event.token_piece = "repeat";
            final.loop_guard_event.reason = "fixture reason";
            final.stats.t_start = 1;
            final.stats.n_gen = 2;
            completion_token_output probability{};
            probability.tok = 7;
            probability.prob = 0.25f;
            probability.text_to_send = "token";
            probability.probs.push_back({8, "top", 0.1f});
            final.probs_output.push_back(std::move(probability));
            json metadata;
            std::string error;
            CHECK(server_archive_response::capture_native_metadata(protocol::chat, final, metadata, error));
            CHECK(metadata["logprobs"]["content"].size() == 1);
            CHECK(metadata.contains("loop_guard"));
            CHECK(metadata.contains("__verbose"));
            CHECK(metadata.contains("timings"));
            CHECK(metadata.dump().find("not-json {exact") == std::string::npos);
        }

        {
            server_task_result_cmpl_final final{};
            final.stopping_word = "<custom-stop>";
            final.stats.t_start = 1;
            json metadata;
            std::string error;
            CHECK(server_archive_response::capture_native_metadata(protocol::anthropic, final, metadata, error));
            CHECK(metadata["stop_sequence"] == "<custom-stop>");
            CHECK(metadata.contains("timings"));
        }

        {
            server_task_result_cmpl_partial partial{};
            partial.n_decoded = 2;
            partial.is_progress = true;
            partial.progress.total = 6;
            partial.progress.processed = 3;
            partial.stats.t_start = 1;
            common_chat_msg_diff diff;
            diff.content_delta = "token";
            diff.tool_call_index = 0;
            diff.tool_call_delta.arguments = "private-raw-tool-fragment";
            partial.oaicompat_msg_diffs.push_back(std::move(diff));
            partial.prob_output.tok = 12;
            partial.prob_output.text_to_send = "token";
            partial.prob_output.probs.push_back({13, "top", 0.1f});
            json metadata;
            std::string error;
            CHECK(server_archive_response::capture_native_metadata(protocol::chat, partial, metadata, error));
            CHECK(metadata["logprobs"]["content"].size() == 1);
            CHECK(metadata["prompt_progress"]["processed"] == 3);
            CHECK(metadata.contains("timings"));
            CHECK(metadata.dump().find("private-raw-tool-fragment") == std::string::npos);
        }

        {
            server_task_result_cmpl_final final{};
            final.stream = true;
            final.stats.t_start = 1;
            json metadata;
            std::string error;
            CHECK(server_archive_response::capture_native_metadata(protocol::responses, final, metadata, error));
            CHECK(metadata.contains("timings"));
        }

        std::printf("archive native response: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
