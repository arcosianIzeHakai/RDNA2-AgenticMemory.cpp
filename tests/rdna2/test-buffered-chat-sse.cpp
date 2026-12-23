#include "server-buffered-chat-sse.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using json = common_json;

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #value); \
    throw std::runtime_error("buffered Chat SSE check failed"); \
} } while (0)

static std::vector<json> parse_data_events(const std::vector<std::string> & chunks,
        size_t & done_count) {
    std::vector<json> events;
    done_count = 0;
    for (const auto & chunk : chunks) {
        if (chunk == "data: [DONE]\n\n") {
            ++done_count;
            continue;
        }
        CHECK(chunk.rfind("data: ", 0) == 0);
        CHECK(chunk.size() >= 8 && chunk.substr(chunk.size() - 2) == "\n\n");
        events.push_back(json::parse(chunk.substr(6, chunk.size() - 8)));
    }
    return events;
}

static json choice(int index, const json & message, const json & finish) {
    json value = json::object();
    value["index"] = index;
    value["message"] = message;
    value["finish_reason"] = finish;
    return value;
}

int main() {
    try {
        {
            json first_message = json::object();
            first_message["role"] = "assistant";
            first_message["content"] = "café 🔧";
            first_message["reasoning_content"] = "checking Δ";
            first_message["refusal"] = "";
            json calls = json::array();
            json second_call = json::object();
            second_call["index"] = 6;
            second_call["id"] = "call_6";
            second_call["type"] = "function";
            second_call["function"] = {{"name", "lookup"}, {"arguments", R"({"raw":"A\\B","n":1})"}};
            calls.push_back(second_call);
            json first_call = json::object();
            first_call["index"] = 2;
            first_call["id"] = "call_2";
            first_call["type"] = "function";
            first_call["function"] = {{"name", "quote"}, {"arguments", "{\"value\":\"λ\"}"}};
            calls.push_back(first_call);
            first_message["tool_calls"] = calls;

            json empty_message = {{"role", "assistant"}, {"content", ""}};
            json null_message = {{"role", "assistant"}, {"content", nullptr}, {"refusal", nullptr}};
            json response = {{"id", "chatcmpl-buffered"}, {"created", 123}, {"model", "test"},
                    {"system_fingerprint", "fp-test"}, {"choices", json::array({
                            choice(8, first_message, "tool_calls"),
                            choice(2, empty_message, "stop"),
                            choice(5, null_message, "length")})},
                    {"usage", {{"prompt_tokens", 21}, {"completion_tokens", 9}, {"total_tokens", 30}}}};
            const std::string original = response.dump();
            std::vector<std::string> chunks;
            std::string error;
            CHECK(server_buffered_chat_sse::make_chunks(response, true, chunks, error));
            CHECK(error.empty());
            CHECK(response.dump() == original);
            size_t done_count = 0;
            const auto events = parse_data_events(chunks, done_count);
            CHECK(events.size() == 7); // two events per choice, then aggregate usage
            CHECK(done_count == 1);
            CHECK(events[0]["choices"][0]["index"] == 8);
            CHECK(events[0]["choices"][0]["delta"]["role"] == "assistant");
            CHECK(events[0]["choices"][0]["delta"]["content"] == "café 🔧");
            CHECK(events[0]["choices"][0]["delta"]["reasoning_content"] == "checking Δ");
            CHECK(events[0]["choices"][0]["delta"]["refusal"] == "");
            const auto & streamed_calls = events[0]["choices"][0]["delta"]["tool_calls"];
            CHECK(streamed_calls.size() == 2);
            CHECK(streamed_calls[0]["index"] == 6);
            CHECK(streamed_calls[0]["id"] == "call_6");
            CHECK(streamed_calls[0]["function"]["arguments"] == R"({"raw":"A\\B","n":1})");
            CHECK(streamed_calls[1]["index"] == 2);
            CHECK(streamed_calls[1]["id"] == "call_2");
            CHECK(streamed_calls[1]["function"]["arguments"] == "{\"value\":\"λ\"}");
            CHECK(events[1]["choices"][0]["index"] == 8);
            CHECK(events[1]["choices"][0]["finish_reason"] == "tool_calls");
            CHECK(events[2]["choices"][0]["index"] == 2);
            CHECK(events[2]["choices"][0]["delta"]["content"] == "");
            CHECK(events[3]["choices"][0]["finish_reason"] == "stop");
            CHECK(events[4]["choices"][0]["index"] == 5);
            CHECK(events[4]["choices"][0]["delta"]["content"].is_null());
            CHECK(events[5]["choices"][0]["finish_reason"] == "length");
            CHECK(events[6]["choices"].empty());
            CHECK(events[6]["usage"]["total_tokens"] == 30);
        }

        {
            json response = {{"choices", json::array({
                    choice(4, {{"role", "assistant"}, {"content", "ok"}}, "stop")})},
                    {"usage", {{"prompt_tokens", 3}, {"completion_tokens", 1}, {"total_tokens", 4}}}};
            std::vector<std::string> chunks;
            std::string error;
            CHECK(server_buffered_chat_sse::make_chunks(response, false, chunks, error));
            size_t done_count = 0;
            const auto events = parse_data_events(chunks, done_count);
            CHECK(events.size() == 2);
            CHECK(done_count == 1);
            for (const auto & event : events) CHECK(!event.contains("usage"));
        }

        {
            std::vector<std::string> chunks = {"stale"};
            std::string error;
            CHECK(!server_buffered_chat_sse::make_chunks(json::object(), false, chunks, error));
            CHECK(chunks.empty());
            CHECK(!error.empty());
            CHECK(!server_buffered_chat_sse::make_chunks({{"choices", "not-an-array"}}, false, chunks, error));
            CHECK(chunks.empty());
            json malformed = {{"choices", json::array({
                    choice(4, {{"role", "assistant"}, {"content", "valid first"}}, "stop"),
                    choice(5, {{"content", "missing role"}}, "stop")})}};
            CHECK(!server_buffered_chat_sse::make_chunks(malformed, false, chunks, error));
            CHECK(chunks.empty()); // validate every choice before materializing events
            malformed["choices"][1] = choice(4, {{"role", "assistant"}, {"content", "duplicate"}}, "stop");
            CHECK(!server_buffered_chat_sse::make_chunks(malformed, false, chunks, error));
            CHECK(chunks.empty());
        }

        {
            json response = {{"choices", json::array({
                    choice(0, {{"role", "assistant"}, {"content", "ok"}}, "stop")})}};
            std::vector<std::string> chunks;
            std::string error;
            CHECK(!server_buffered_chat_sse::make_chunks(response, true, chunks, error));
            CHECK(chunks.empty());
            CHECK(error.find("usage") != std::string::npos);
        }

        std::printf("buffered Chat SSE: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
