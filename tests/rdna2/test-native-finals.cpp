#include "server-native-finals.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using json = server_native_finals::json;

static void check(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        server_native_finals::store finals(3);
        std::string error;

        common_chat_msg choice_two;
        choice_two.role = "assistant";
        choice_two.content = "choice two";
        check(finals.record(2, choice_two, error), "out-of-order native choice record failed");

        common_chat_msg choice_zero;
        choice_zero.role = "assistant";
        choice_zero.content = "Exact text";
        choice_zero.reasoning_content = "Native reasoning bytes";
        choice_zero.tool_calls = {
            {"archive_search", " { \"query\" : \"Caf\xc3\xa9\" } ", "call-valid"},
            {"archive_get", "{ malformed raw arguments ", "call-malformed"},
            {"archive_get", "{\"path\":\"na\xc3\xafve\"}", "call-unicode"},
        };
        check(finals.record(0, choice_zero, error), "choice zero record failed");
        const size_t recorded_bytes = finals.captured_bytes();
        check(finals.record(0, choice_zero, error), "identical native final retry was not idempotent");
        check(finals.captured_bytes() == recorded_bytes, "idempotent retry consumed payload budget");

        json assistant;
        check(finals.assistant_message(0, assistant, error), "native assistant message lookup failed");
        check(assistant.at("role") == "assistant", "native role was not retained");
        check(assistant.at("content") == "Exact text", "native content was not retained");
        check(assistant.at("reasoning_content") == "Native reasoning bytes", "native reasoning was not retained");
        const auto & calls = assistant.at("tool_calls");
        check(calls.size() == 3, "native tool-call count changed");
        check(calls.at(0).at("id") == "call-valid" &&
                calls.at(0).at("function").at("name") == "archive_search" &&
                calls.at(0).at("function").at("arguments") == " { \"query\" : \"Caf\xc3\xa9\" } ",
                "valid raw tool arguments, ID, or name changed");
        check(calls.at(1).at("id") == "call-malformed" &&
                calls.at(1).at("function").at("arguments") == "{ malformed raw arguments ",
                "malformed raw tool arguments were discarded or normalized");
        check(calls.at(2).at("function").at("arguments") == "{\"path\":\"na\xc3\xafve\"}",
                "Unicode tool arguments changed");

        json second_choice;
        check(finals.assistant_message(2, second_choice, error), "choice two lookup failed");
        check(second_choice.at("content") == "choice two", "choice-index lookup returned the wrong native message");
        check(!finals.assistant_message(1, second_choice, error) && !error.empty(),
                "missing native choice did not fail explicitly");
        check(!finals.record(3, choice_two, error) && !error.empty(),
                "out-of-range native choice was accepted");

        common_chat_msg conflict = choice_zero;
        conflict.content = "changed retry";
        check(!finals.record(0, conflict, error) && !error.empty(),
                "conflicting retry replaced the retained native message");
        check(finals.assistant_message(0, assistant, error) && assistant.at("content") == "Exact text",
                "conflicting retry mutated the original native choice");

        common_chat_msg small;
        server_native_finals::store sizing(1);
        check(sizing.record(0, small, error), "could not measure the minimum retained native message");
        server_native_finals::store limited(1, sizing.captured_bytes());
        common_chat_msg large;
        large.role = "assistant";
        large.content.assign(64, 'x');
        check(!limited.record(0, large, error) && !error.empty(),
                "over-budget native message was accepted");
        check(limited.recorded_choices() == 0 && limited.captured_bytes() == 0,
                "budget refusal partially recorded the native message");
        check(limited.record(0, small, error), "budget refusal did not leave store usable");

        std::puts("Native final message retention checks passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Native final message retention check failed: %s\n", e.what());
        return 1;
    }
}
