#include "server-task.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using server_json = common_json;

static void check(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        server_task_result_cmpl_final result;
        result.stream = true;
        result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
        result.oaicompat_model = "fixture-model";
        result.oai_resp_id = "resp-fixture";
        result.oaicompat_msg.role = "assistant";
        result.oaicompat_msg.content = "Keep Text CASE and punctuation. ";
        result.oaicompat_msg.tool_calls = {
            {"first", " { \"k\" : \"v\" } ", "call-a"},
            {"empty", "", "call-b"},
            {"unicode", "{\"label\":\"caf\xc3\xa9 \xf0\x9f\x90\x88\"}", "call-c"},
        };
        result.n_prompt_tokens = 11;
        result.n_prompt_tokens_cache = 2;
        result.n_decoded = 9;

        const server_json events = result.to_json_oaicompat_resp_stream();
        check(events.is_array() && events.size() >= 4, "Responses stream events were not returned");
        check(events.back().at("event") == "response.completed", "response.completed is not terminal");
        const auto & completed = events.back().at("data").at("response");
        check(completed.at("id") == "resp-fixture", "completed response ID changed");
        check(completed.at("output").size() == 4, "completed output item count is wrong");
        check(completed.at("output").at(0).at("content").at(0).at("text") ==
                        "Keep Text CASE and punctuation. ",
                "text output changed while serializing function calls");

        const std::string expected_arguments[] = {
            " { \"k\" : \"v\" } ",
            "",
            "{\"label\":\"caf\xc3\xa9 \xf0\x9f\x90\x88\"}",
        };
        const std::string expected_item_ids[] = {"fc_call-a", "fc_call-b", "fc_call-c"};
        const size_t expected_output_indices[] = {1, 2, 3};

        size_t function_done_count = 0;
        size_t last_tool_item_done = 0;
        for (size_t i = 0; i < events.size(); ++i) {
            if (events.at(i).at("event") == "response.function_call_arguments.done") {
                check(function_done_count < 3, "unexpected extra arguments.done event");
                const auto & data = events.at(i).at("data");
                check(data.at("type") == "response.function_call_arguments.done", "event type mismatch");
                check(data.at("item_id") == expected_item_ids[function_done_count], "tool item ID/order mismatch");
                check(data.at("output_index") == expected_output_indices[function_done_count], "tool output index mismatch");
                check(data.at("arguments") == expected_arguments[function_done_count], "arguments bytes were normalized or lost");

                const size_t next = i + 1;
                check(next < events.size() && events.at(next).at("event") == "response.output_item.done",
                        "arguments.done must precede its output_item.done");
                check(events.at(next).at("data").at("item").at("id") == expected_item_ids[function_done_count],
                        "arguments.done/output_item.done IDs diverged");
                last_tool_item_done = next;
                ++function_done_count;
            }
        }
        check(function_done_count == 3, "one arguments.done event per function call is required, including empty arguments");
        check(last_tool_item_done + 1 == events.size() - 1,
                "response.completed must immediately follow the last completed tool item");
        std::puts("Responses function-call final event checks passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Responses function-call final event check failed: %s\n", e.what());
        return 1;
    }
}
