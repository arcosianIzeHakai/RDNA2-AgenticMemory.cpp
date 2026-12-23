#include "server-partial-archive.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

int main() {
    using server_memory_archive::json;
    try {
        server_partial_archive::capture capture(2);

        // Begin/progress/control-only chunks do not create empty archive records.
        capture.observe(0, true, false, "", {});
        capture.observe(1, false, true, "", {});
        capture.observe(0, false, false, "", {});
        CHECK(capture.active_choices().empty());

        common_chat_msg_diff c0_text;
        c0_text.content_delta = "Visible evt-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        common_chat_msg_diff c1_text;
        c1_text.content_delta = "Visible aux-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        common_chat_msg_diff c0_reason;
        c0_reason.reasoning_content_delta = "reasoning choice zero";
        common_chat_msg_diff c1_tool_name;
        c1_tool_name.tool_call_index = 0;
        c1_tool_name.tool_call_delta = {"read_text_file", "", "call-one"};
        common_chat_msg_diff c1_tool_args;
        c1_tool_args.tool_call_index = 0;
        c1_tool_args.tool_call_delta.arguments = R"({"path":"D:/notes.txt","start":2})";

        capture.observe(0, false, false, "", {c0_text});
        capture.observe(1, false, false, "", {c1_text});
        capture.observe(0, false, false, "", {c0_reason});
        capture.observe(1, false, false, "", {c1_tool_name});
        capture.observe(1, false, false, "", {c1_tool_args});

        auto active = capture.active_choices();
        CHECK(active.size() == 2);
        CHECK(active[0].index == 0 && active[1].index == 1);
        CHECK(active[0].content.find("evt-") != std::string::npos);
        CHECK(active[1].content.find("aux-") != std::string::npos);
        CHECK(active[0].content.find("aux-") == std::string::npos);
        CHECK(active[1].content.find("evt-") == std::string::npos);
        CHECK(active[0].reasoning == "reasoning choice zero");
        CHECK(active[1].reasoning.empty());
        CHECK(active[1].tool_calls.size() == 1);
        CHECK(active[1].tool_calls[0].name == "read_text_file");
        CHECK(active[1].tool_calls[0].id == "call-one");
        CHECK(active[1].tool_calls[0].arguments == R"({"path":"D:/notes.txt","start":2})");
        const json message0 = active[0].message("stopped");
        const json message1 = active[1].message("stopped");
        CHECK(message0.at("partial_terminal_status") == "stopped");
        CHECK(message0.at("content").get<std::string>().find("evt-") != std::string::npos);
        CHECK(message1.at("content").get<std::string>().find("aux-") != std::string::npos);
        CHECK(!message0.contains("tool_calls"));
        CHECK(message1.at("tool_calls").at(0).at("function").at("arguments") ==
                R"({"path":"D:/notes.txt","start":2})");

        server_partial_archive::capture tool_only(1);
        common_chat_msg_diff sparse_tool;
        sparse_tool.tool_call_index = 2;
        sparse_tool.tool_call_delta.arguments = "partial-args";
        tool_only.observe(0, false, false, "", {sparse_tool});
        active = tool_only.active_choices();
        CHECK(active.size() == 1);
        CHECK(active[0].content.empty());
        CHECK(active[0].tool_calls.size() == 3);
        CHECK(active[0].tool_calls[0].name.empty() && active[0].tool_calls[0].arguments.empty());
        CHECK(active[0].tool_calls[2].arguments == "partial-args");

        // A choice already completed by the target is never re-archived as a
        // partial when a different sibling choice is stopped.
        server_partial_archive::capture one_done_one_stopped(2);
        common_chat_msg_diff done_delta;
        done_delta.content_delta = "completed choice";
        common_chat_msg_diff stopped_delta;
        stopped_delta.content_delta = "still partial";
        one_done_one_stopped.observe(0, false, false, "", {done_delta});
        one_done_one_stopped.observe(1, false, false, "", {stopped_delta});
        one_done_one_stopped.mark_completed(0);
        active = one_done_one_stopped.active_choices();
        CHECK(active.size() == 1 && active[0].index == 1);

        const std::string key0 = capture.dedupe_key(12345, 0);
        const std::string key1 = capture.dedupe_key(12345, 1);
        CHECK(key0 != key1);
        CHECK(key0 == capture.dedupe_key(12345, 0));

        // A failed citation/write callback leaves only that choice pending.
        std::vector<size_t> attempted;
        std::string error;
        const bool first_save = capture.save_pending("stopped",
                [&](const server_partial_archive::choice_output & choice, const std::string & terminal_status,
                        std::string & save_error) {
            CHECK(terminal_status == "stopped");
            attempted.push_back(choice.index);
            if (choice.index == 1) { save_error = "fixture failure after choice zero"; return false; }
            return true;
        }, error);
        CHECK(!first_save);
        CHECK(error == "fixture failure after choice zero");
        CHECK(attempted.size() == 2 && attempted[0] == 0 && attempted[1] == 1);
        active = capture.active_choices();
        CHECK(active.size() == 1 && active[0].index == 1);

        attempted.clear();
        error.clear();
        CHECK(capture.save_pending("stopped", [&](const server_partial_archive::choice_output & choice,
                const std::string & terminal_status, std::string &) {
            CHECK(terminal_status == "stopped");
            attempted.push_back(choice.index);
            return true;
        }, error));
        CHECK(attempted.size() == 1 && attempted[0] == 1);
        CHECK(capture.active_choices().empty());

        server_partial_archive::capture errored(1);
        common_chat_msg_diff error_choice;
        error_choice.content_delta = "partial before generation error";
        errored.observe(0, false, false, "", {error_choice});
        std::string saved_terminal_status;
        json error_payload;
        CHECK(errored.save_pending("error", [&](const server_partial_archive::choice_output & choice,
                const std::string & terminal_status, std::string &) {
            saved_terminal_status = terminal_status;
            error_payload = choice.message(terminal_status);
            return true;
        }, error));
        CHECK(saved_terminal_status == "error");
        CHECK(error_payload.at("partial_terminal_status") == "error");
        CHECK(errored.active_choices().empty());
        CHECK(errored.tool_call_count() == 0);

        server_partial_archive::capture bounded(1, 8);
        common_chat_msg_diff over_limit;
        over_limit.content_delta = "123456789";
        bounded.observe(0, false, false, "", {over_limit});
        active = bounded.active_choices();
        CHECK(active.size() == 1);
        CHECK(active[0].content == "12345678");
        CHECK(active[0].truncated && bounded.truncated());
        CHECK(active[0].message().at("partial_capture_truncated").get<bool>());
        (void) active[0].message().dump();

        server_partial_archive::capture utf8_bounded(1, 1);
        common_chat_msg_diff utf8_over_limit;
        utf8_over_limit.content_delta = "\xc3\xa9"; // U+00E9, two UTF-8 bytes
        utf8_bounded.observe(0, false, false, "", {utf8_over_limit});
        active = utf8_bounded.active_choices();
        CHECK(active.size() == 1 && active[0].content.empty());
        CHECK(active[0].truncated && utf8_bounded.truncated());
        (void) active[0].message("stopped").dump();

        server_partial_archive::capture invalid(1);
        invalid.observe(1, false, false, "out of range", {});
        CHECK(invalid.active_choices().empty());

        std::printf("partial-archive checks passed: %u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "partial-archive fixture failed after %u checks: %s\n", checks, e.what());
        return 1;
    }
}
