#include "server-archive-stream-format.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;
using server_archive_stream_format::formatter;
using server_archive_stream_format::protocol;

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #value); \
    throw std::runtime_error("archive stream format check failed"); \
} } while (0)

struct parsed_event {
    std::string name;
    json data;
};

static std::vector<parsed_event> parse_sse(const std::vector<std::string> & chunks) {
    std::vector<parsed_event> result;
    for (const auto & chunk : chunks) {
        if (chunk == "data: [DONE]\n\n") continue;
        parsed_event item;
        size_t data_start = chunk.find("data: ");
        CHECK(data_start != std::string::npos);
        const size_t event_start = chunk.find("event: ");
        if (event_start != std::string::npos && event_start < data_start) {
            const size_t event_value = event_start + 7;
            const size_t event_end = chunk.find('\n', event_value);
            CHECK(event_end != std::string::npos);
            item.name = chunk.substr(event_value, event_end - event_value);
        }
        data_start += 6;
        const size_t data_end = chunk.find("\n\n", data_start);
        CHECK(data_end != std::string::npos);
        item.data = json::parse(chunk.substr(data_start, data_end - data_start));
        result.push_back(std::move(item));
    }
    return result;
}

static size_t count_text(const std::vector<std::string> & chunks, const std::string & text) {
    size_t result = 0;
    for (const auto & chunk : chunks) {
        size_t pos = 0;
        while ((pos = chunk.find(text, pos)) != std::string::npos) {
            ++result;
            pos += text.size();
        }
    }
    return result;
}

static common_chat_msg_diff content_diff(const std::string & text) {
    common_chat_msg_diff diff;
    diff.content_delta = text;
    return diff;
}

static common_chat_msg_diff reasoning_diff(const std::string & text) {
    common_chat_msg_diff diff;
    diff.reasoning_content_delta = text;
    return diff;
}

static common_chat_msg_diff hidden_tool_diff() {
    common_chat_msg_diff diff;
    diff.tool_call_index = 0;
    diff.tool_call_delta.id = "internal-archive-call";
    diff.tool_call_delta.name = "archive_get";
    diff.tool_call_delta.arguments = R"({"source_id":"aux-hidden"})";
    return diff;
}

static common_chat_tool_call external_call(std::string id, std::string name, std::string args) {
    common_chat_tool_call call;
    call.id = std::move(id);
    call.name = std::move(name);
    call.arguments = std::move(args);
    return call;
}

int main() {
    try {
        {
            // Two hidden rounds share one Chat stream. The controller omits
            // its owned call; visible UTF-8 deltas and complete external calls
            // remain under the same outer ID, with role and terminal frames once.
            formatter stream(protocol::chat, "chat_outer", "model-x", 2, true);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stream.begin(frames, error));
            CHECK(stream.visible_partial(0, {content_diff("café "), hidden_tool_diff()}, frames, error));
            CHECK(stream.visible_partial(0, {reasoning_diff("thinking "), content_diff("🔧")}, frames, error));
            CHECK(stream.visible_partial(1, {content_diff("second choice")}, frames, error));
            const auto calls = std::vector<common_chat_tool_call>{
                    external_call("call-abc", "lookup", R"({"raw":"λ\\x"})")};
            CHECK(stream.external_tools(0, calls, frames, error));
            CHECK(stream.choice_done(0, "tool_calls", frames, error));
            CHECK(stream.choice_done(1, "stop", frames, error));
            CHECK(stream.finish({{"prompt_tokens", 15}, {"completion_tokens", 7}, {"total_tokens", 22}}, frames, error));
            CHECK(count_text(frames, "\"role\":\"assistant\"") == 2);
            CHECK(count_text(frames, "chat_outer") >= 6);
            CHECK(count_text(frames, "internal-archive-call") == 0);
            CHECK(count_text(frames, "data: [DONE]") == 1);
            const auto events = parse_sse(frames);
            CHECK(events[0].data["choices"][0]["index"] == 0);
            CHECK(events[1].data["choices"][0]["index"] == 1);
            bool got_utf8 = false, got_tool = false, got_usage = false;
            for (const auto & event : events) {
                if (event.data.contains("choices") && !event.data["choices"].empty()) {
                    const auto & choice = event.data["choices"][0];
                    if (choice.contains("delta") && choice["delta"].contains("content") &&
                            choice["delta"]["content"] == "🔧") got_utf8 = true;
                    if (choice.contains("delta") && choice["delta"].contains("tool_calls")) {
                        const auto & tool = choice["delta"]["tool_calls"][0];
                        got_tool = tool["id"] == "call-abc" && tool["index"] == 0 &&
                                tool["function"]["arguments"] == R"({"raw":"λ\\x"})";
                    }
                }
                if (event.data.contains("usage")) {
                    got_usage = event.data["choices"].empty() && event.data["usage"]["total_tokens"] == 22;
                }
            }
            CHECK(got_utf8 && got_tool && got_usage);
            size_t usage_chunks = 0;
            for (const auto & event : events) if (event.data.contains("usage")) ++usage_chunks;
            CHECK(usage_chunks == 1);
            CHECK(!stream.finish(json::object(), frames, error));
        }

        {
            formatter stream(protocol::chat, "chat_no_usage", "model-x", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stream.begin(frames, error));
            CHECK(stream.visible_partial(0, {content_diff("done")}, frames, error));
            CHECK(stream.choice_done(0, "stop", frames, error));
            CHECK(stream.finish({{"prompt_tokens", 1}, {"completion_tokens", 1}}, frames, error));
            for (const auto & event : parse_sse(frames)) CHECK(!event.data.contains("usage"));
            CHECK(count_text(frames, "data: [DONE]") == 1);
        }

        {
            // Responses item indexes are assigned once and remain monotonic
            // across partials and the completed external call.
            formatter stream(protocol::responses, "resp_stable", "model-r", 1, true);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stream.begin(frames, error));
            CHECK(stream.visible_partial(0, {content_diff("A"), reasoning_diff("why")}, frames, error));
            CHECK(stream.visible_partial(0, {content_diff("λ")}, frames, error));
            CHECK(stream.external_tools(0, {external_call("id-9", "open", "{\"p\":1}")}, frames, error));
            CHECK(stream.choice_done(0, "tool_calls", frames, error));
            CHECK(stream.finish({{"prompt_tokens", 8}, {"completion_tokens", 3}, {"total_tokens", 11}}, frames, error));
            const auto events = parse_sse(frames);
            CHECK(events.front().name == "response.created");
            CHECK(events[1].name == "response.in_progress");
            CHECK(events.back().name == "response.completed");
            CHECK(count_text(frames, "response.created") == 2); // event line and type field
            size_t added_count = 0;
            size_t done_count = 0;
            size_t reasoning_done_count = 0;
            std::vector<int64_t> output_indexes;
            bool saw_aggregate_usage = false;
            bool preserved_external_call_id = false;
            for (const auto & event : events) {
                if (event.name == "response.output_item.added") {
                    ++added_count;
                    output_indexes.push_back(event.data["output_index"].get<int64_t>());
                    CHECK(event.data["item"].is_object());
                }
                if (event.name == "response.output_item.done") ++done_count;
                if (event.name == "response.reasoning_text.done") {
                    ++reasoning_done_count;
                    CHECK(event.data["text"] == "why");
                }
                if (event.name == "response.output_item.added" && event.data["item"]["type"] == "function_call") {
                    preserved_external_call_id = event.data["item"]["call_id"] == "id-9";
                }
                if (event.name == "response.completed") {
                    const auto & response = event.data["response"];
                    CHECK(response["id"] == "resp_stable");
                    CHECK(response["output"].size() == 3);
                    CHECK(response["completed_at"].is_number_integer());
                    CHECK(response["usage"]["total_tokens"] == 11);
                    saw_aggregate_usage = true;
                }
            }
            CHECK(added_count == 3 && done_count == 3);
            CHECK(reasoning_done_count == 1);
            CHECK((output_indexes == std::vector<int64_t>{0, 1, 2}));
            CHECK(saw_aggregate_usage);
            CHECK(preserved_external_call_id);
            size_t response_usage_count = 0;
            for (const auto & event : events) {
                if (event.name == "response.completed" && event.data["response"].contains("usage")) ++response_usage_count;
            }
            CHECK(response_usage_count == 1);
            CHECK(!stream.choice_done(0, "stop", frames, error));
        }

        {
            formatter stream(protocol::anthropic, "msg-stable", "model-a", 1, true);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stream.begin(frames, error));
            CHECK(stream.visible_partial(0, {reasoning_diff("hmm ")}, frames, error));
            CHECK(stream.visible_partial(0, {content_diff("café")}, frames, error));
            CHECK(stream.external_tools(0, {external_call("tool-1", "query", "{\"x\":2}")}, frames, error));
            CHECK(stream.choice_done(0, "tool_calls", frames, error));
            CHECK(stream.finish({{"prompt_tokens", 6}, {"completion_tokens", 5}, {"total_tokens", 11},
                    {"prompt_tokens_details", {{"cached_tokens", 2}}}}, frames, error));
            const auto events = parse_sse(frames);
            CHECK(events.front().name == "message_start");
            CHECK(events.back().name == "message_stop");
            CHECK(count_text(frames, "message_start") == 2);
            CHECK(count_text(frames, "message_stop") == 2);
            std::vector<int64_t> block_starts;
            size_t message_delta_count = 0;
            bool exact_raw_tool_args = false;
            for (const auto & event : events) {
                if (event.name == "content_block_start") block_starts.push_back(event.data["index"].get<int64_t>());
                if (event.name == "content_block_delta" &&
                        event.data["delta"].value("type", std::string()) == "input_json_delta") {
                    exact_raw_tool_args = event.data["delta"]["partial_json"] == "{\"x\":2}";
                }
                if (event.name == "message_delta") {
                    ++message_delta_count;
                    CHECK(event.data["delta"]["stop_reason"] == "tool_use");
                    CHECK(event.data["usage"]["input_tokens"] == 4);
                    CHECK(event.data["usage"]["output_tokens"] == 5);
                    CHECK(event.data["usage"]["cache_read_input_tokens"] == 2);
                }
            }
            CHECK((block_starts == std::vector<int64_t>{0, 1, 2}));
            CHECK(message_delta_count == 1);
            CHECK(exact_raw_tool_args);
        }

        {
            formatter stream(protocol::responses, "resp-limited", "model-r", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stream.begin(frames, error));
            CHECK(stream.visible_partial(0, {content_diff("bounded output")}, frames, error));
            CHECK(stream.choice_done(0, "length", frames, error));
            CHECK(stream.finish(json::object(), frames, error));
            const auto events = parse_sse(frames);
            CHECK(events.back().name == "response.incomplete");
            CHECK(events.back().data["response"]["status"] == "incomplete");
            CHECK(events.back().data["response"]["completed_at"].is_null());
            CHECK(events.back().data["response"]["incomplete_details"]["reason"] == "max_output_tokens");
            for (const auto & event : events) CHECK(event.name != "response.completed");
        }

        {
            // Native protocol emits its own stop/error data frames and does
            // not gain Chat/Responses/Anthropic terminal sentinels.
            formatter stopped(protocol::native, "native-id", "native-model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(stopped.begin(frames, error));
            CHECK(stopped.visible_partial(0, {content_diff("partial")}, frames, error));
            CHECK(stopped.choice_done(0, "stop", frames, error));
            CHECK(stopped.finish(json::object(), frames, error));
            CHECK(count_text(frames, "\"stop\":true") == 1);
            CHECK(count_text(frames, "[DONE]") == 0);

            formatter failed(protocol::native, "native-error", "native-model", 1, false);
            frames.clear();
            CHECK(failed.begin(frames, error));
            CHECK(failed.visible_partial(0, {content_diff("partial before error")}, frames, error));
            CHECK(failed.error({{"message", "synthetic stop"}}, frames, error));
            CHECK(count_text(frames, "\"error\"") == 1);
            CHECK(!failed.finish(json::object(), frames, error));
        }

        {
            formatter bounded(protocol::chat, "bounded", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(bounded.begin(frames, error));
            const size_t original_frame_count = frames.size();
            const std::string oversized(16 * 1024 * 1024, 'x');
            CHECK(!bounded.visible_partial(0, {content_diff(oversized)}, frames, error));
            CHECK(frames.size() == original_frame_count);
        }

        {
            // Responses reserves item and final-output copies as well as the
            // admitted source bytes, so a payload that fits only one copy is rejected.
            formatter bounded(protocol::responses, "bounded-response", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(bounded.begin(frames, error));
            const size_t original_frame_count = frames.size();
            const std::string large_but_single_copy_fits(6 * 1024 * 1024, 'y');
            CHECK(!bounded.visible_partial(0, {content_diff(large_but_single_copy_fits)}, frames, error));
            CHECK(frames.size() == original_frame_count);
        }

        {
            formatter reserved(protocol::chat, "reserved", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(reserved.begin(frames, error));
            const size_t original_frame_count = frames.size();
            CHECK(!reserved.external_tools(0,
                    {external_call("archive-call", "archive_get", R"({"source_id":"private"})")}, frames, error));
            CHECK(frames.size() == original_frame_count);
        }

        {
            formatter anthropic(protocol::anthropic, "anthropic-invalid", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(anthropic.begin(frames, error));
            const size_t original_frame_count = frames.size();
            CHECK(!anthropic.external_tools(0, {external_call("bad-json", "lookup", "{invalid")}, frames, error));
            CHECK(frames.size() == original_frame_count);
            CHECK(count_text(frames, "content_block_start") == 0);
        }

        {
            formatter failed(protocol::responses, "response-failed", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(failed.begin(frames, error));
            CHECK(failed.visible_partial(0, {content_diff("partial"), reasoning_diff("private reasoning")}, frames, error));
            CHECK(failed.error({{"message", "synthetic failure"}, {"code", 500}}, frames, error));
            const auto events = parse_sse(frames);
            CHECK(events.back().name == "response.failed");
            bool closed_text = false;
            bool failed_response_has_partial = false;
            for (const auto & event : events) {
                if (event.name == "response.output_text.done") closed_text = event.data["text"] == "partial";
                if (event.name == "response.failed") {
                    const auto & response = event.data["response"];
                    CHECK(response["created_at"].is_number_integer());
                    CHECK(response["completed_at"].is_null());
                    CHECK(response["output"].size() == 2);
                    CHECK(response["error"]["code"] == "server_error");
                    failed_response_has_partial = response["output"][0]["content"][0]["text"] == "partial";
                }
            }
            CHECK(closed_text && failed_response_has_partial);
        }

        {
            formatter chat(protocol::chat, "metadata-chat", "model", 1, true);
            std::vector<std::string> frames;
            std::string error;
            const json partial_metadata = {
                {"logprobs", {{"content", json::array({json{{"token", "raw-token"}}})}}},
                {"prompt_progress", {{"total", 10}, {"processed", 8}}},
                {"timings", {{"predicted_ms", 2.5}}},
            };
            const json final_metadata = {
                {"loop_guard", {{"triggered", true}, {"token_piece", "repeat"}}},
                {"__verbose", {{"native", true}}},
                {"timings", {{"predicted_ms", 3.5}}},
            };
            CHECK(chat.begin(frames, error));
            CHECK(chat.visible_partial(0, {content_diff("visible"), hidden_tool_diff()},
                    frames, error, partial_metadata));
            CHECK(chat.choice_done(0, "stop", frames, error, final_metadata));
            CHECK(chat.finish({{"prompt_tokens", 3}, {"completion_tokens", 2}}, frames, error));
            const auto events = parse_sse(frames);
            bool partial_logprobs = false, partial_progress = false, final_fields = false;
            size_t usage_events = 0;
            for (const auto & item : events) {
                if (item.data.contains("choices") && !item.data["choices"].empty() &&
                        item.data["choices"][0].contains("logprobs")) {
                    partial_logprobs = item.data["choices"][0]["logprobs"]["content"][0]["token"] == "raw-token" &&
                            item.data["choices"][0]["delta"].empty() &&
                            !item.data["choices"][0].contains("content");
                }
                if (item.data.contains("choices") && !item.data["choices"].empty() &&
                        item.data["choices"][0].contains("delta") && item.data["choices"][0]["delta"].contains("content"))
                    partial_progress = !item.data["choices"][0].contains("logprobs") &&
                            item.data["prompt_progress"]["processed"] == 8 &&
                            item.data["timings"]["predicted_ms"] == 2.5;
                if (item.data.contains("loop_guard"))
                    final_fields = item.data["loop_guard"]["token_piece"] == "repeat" &&
                            item.data["__verbose"]["native"] == true && item.data["timings"]["predicted_ms"] == 3.5;
                if (item.data.contains("usage")) ++usage_events;
            }
            CHECK(partial_logprobs && partial_progress && final_fields);
            CHECK(usage_events == 1);
        }

        {
            formatter anthropic(protocol::anthropic, "metadata-anthropic", "model", 1, true);
            std::vector<std::string> frames;
            std::string error;
            const json final_metadata = {{"stop_sequence", "<custom>"}, {"timings", {{"wall_ms", 5}}}};
            CHECK(anthropic.begin(frames, error));
            CHECK(anthropic.visible_partial(0, {content_diff("answer")}, frames, error));
            CHECK(anthropic.choice_done(0, "stop", frames, error, final_metadata));
            CHECK(anthropic.finish({{"input_tokens", 4}, {"output_tokens", 2}}, frames, error));
            const auto events = parse_sse(frames);
            size_t usage_events = 0;
            bool got_final = false;
            for (const auto & item : events) {
                if (item.name == "message_delta") {
                    got_final = item.data["delta"]["stop_sequence"] == "<custom>" &&
                            item.data["timings"]["wall_ms"] == 5;
                    if (item.data.contains("usage")) ++usage_events;
                }
            }
            CHECK(got_final && usage_events == 1);
        }

        {
            formatter guarded(protocol::chat, "metadata-guard", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(guarded.begin(frames, error));
            const size_t prior = frames.size();
            CHECK(!guarded.visible_partial(0, {content_diff("x")}, frames, error,
                    {{"id", "must-not-override"}}));
            CHECK(frames.size() == prior);
        }

        {
            formatter guarded(protocol::anthropic, "metadata-final-guard", "model", 1, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(guarded.begin(frames, error));
            const size_t prior = frames.size();
            CHECK(!guarded.choice_done(0, "stop", frames, error, {{"id", "must-not-override"}}));
            CHECK(frames.size() == prior);
        }

        {
            formatter too_many(protocol::chat, "many", "model", 65, false);
            std::vector<std::string> frames;
            std::string error;
            CHECK(!too_many.begin(frames, error));
            CHECK(frames.empty());
        }

        std::printf("archive stream formatter: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
