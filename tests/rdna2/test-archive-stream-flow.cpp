#include "server-archive-stream-flow.h"
#include "server-idle-work.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_archive_stream_flow;
using server_archive_stream_format::protocol;

static void check(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

static common_chat_tool_call tool(std::string name, std::string args, std::string id) {
    return {std::move(name), std::move(args), std::move(id)};
}

static std::string progress_key(size_t choice, size_t round) {
    return std::string(64, static_cast<char>('a' + ((choice * 3 + round) % 6)));
}

int main() {
    try {
        size_t active_choice = 0, active_round = 0;
        size_t started_per_choice[2] = {0, 0};
        size_t turns_started = 0, events_in_turn = 0, dispatched = 0, journaled = 0, saved = 0;
        std::vector<std::string> receipts;
        std::vector<std::string> external_save_order;
        std::vector<std::string> wire;
        callbacks cb;
        cb.should_stop = [] { return false; };
        cb.start_turn = [&](size_t choice, size_t round, std::string &) {
            check(choice < 2 && round == started_per_choice[choice], "turn began before its prior round completed");
            ++started_per_choice[choice];
            active_choice = choice;
            active_round = round;
            events_in_turn = 0;
            ++turns_started;
            return true;
        };
        cb.next_event = [&](event & out, std::string &) {
            if (events_in_turn++ == 0) {
                out.kind = event_kind::partial;
                common_chat_msg_diff diff;
                diff.content_delta = "visible-" + std::to_string(active_choice) + "-" + std::to_string(active_round);
                diff.tool_call_index = 0;
                diff.tool_call_delta = tool("archive_search", "{hidden-partial}", "hidden-partial-id");
                out.diffs.push_back(std::move(diff));
                return true;
            }
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content = "visible-" + std::to_string(active_choice) + "-" + std::to_string(active_round);
            out.usage = {10, 2, 3};
            out.finish_reason = active_round == 2 ? "tool_calls" : "stop";
            if (active_round < 2) {
                out.final_message.tool_calls.push_back(tool("archive_search", " { malformed ",
                        "owned-" + std::to_string(active_choice) + "-" + std::to_string(active_round)));
            } else {
                out.final_message.tool_calls.push_back(tool("lookup", " { \"x\" : 1 } ",
                        "external-" + std::to_string(active_choice)));
            }
            return true;
        };
        cb.journal_final = [&](size_t, size_t, const common_chat_msg & msg,
                const server_archive_stream_state::usage_metrics &, std::string &) {
            ++journaled;
            if (msg.tool_calls.size() && msg.tool_calls[0].name == "archive_search")
                check(msg.tool_calls[0].arguments == " { malformed ", "journal changed raw tool arguments");
            return true;
        };
        cb.dispatch_and_project = [&](size_t choice, size_t round,
                const std::vector<common_chat_tool_call> & calls, std::string & receipt,
                std::string & key, std::string &) {
            check(calls.size() == 1 && calls[0].arguments == " { malformed ", "dispatch changed raw arguments");
            ++dispatched;
            receipt = "durable-" + std::to_string(choice) + "-" + std::to_string(round);
            key = progress_key(choice, round);
            receipts.push_back(receipt);
            return true;
        };
        cb.save_visible = [&](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            check(status == "completed" && msg.role == "assistant", "visible transcript status/role mismatch");
            if (!msg.tool_calls.empty() && msg.tool_calls.front().name == "lookup") {
                std::vector<std::string> sources = {"user-source"};
                const auto staged = server_idle_work::persist_visible_then_stage(
                        sources, "assistant-call-source",
                        [&]() { external_save_order.push_back("persist"); return true; },
                        [&](const std::vector<std::string> & ids) {
                            check(ids.size() == 2 && ids.back() == "assistant-call-source",
                                    "external tool-call source missing from staged snapshot");
                            external_save_order.push_back("stage");
                        });
                check(staged.projection_persisted && staged.staging_attempted && !staged.staging_failed,
                        "visible external tool-call was not staged after persistence");
            }
            ++saved;
            return true;
        };
        cb.stop_pending = [](size_t, size_t, std::string &) { return true; };

        {
            flow stream(2, protocol::chat, "outer-id", "fixture-model", true, std::move(cb));
            while (stream.next(wire.emplace_back())) {
                if (wire.back().find("lookup") != std::string::npos) external_save_order.push_back("client-visible");
            }
            wire.pop_back();
            check(stream.last_error().empty(), "successful flow reported an error");
        }
        check(turns_started == 6 && journaled == 6 && dispatched == 4 && saved == 2,
                "two-choice multi-round flow lost callbacks");
        std::string complete;
        for (const auto & chunk : wire) complete += chunk;
        check(complete.find("archive_search") == std::string::npos &&
                complete.find("hidden-partial") == std::string::npos &&
                complete.find("lookup") != std::string::npos,
                "internal tool call leaked or external call was lost");
        check(complete.find("outer-id") != std::string::npos &&
                complete.find("visible-0-0") != std::string::npos &&
                complete.find("visible-1-2") != std::string::npos,
                "outer identity or sibling visible text was lost");
        check((external_save_order == std::vector<std::string>{
                "persist", "stage", "client-visible", "persist", "stage", "client-visible"}),
                "external tool call became client-visible before durable-save staging completed");
        size_t done_count = 0, usage_count = 0;
        for (const auto & chunk : wire) {
            if (chunk.find("[DONE]") != std::string::npos) ++done_count;
            if (chunk.find("\"usage\"") != std::string::npos) ++usage_count;
        }
        check(done_count == 1 && usage_count == 1, "flow emitted duplicate or missing terminal/aggregate usage");

        size_t stop_saves = 0, stop_journals = 0;
        std::vector<std::string> stop_stage_order;
        callbacks stop_cb;
        stop_cb.should_stop = [] { return false; };
        stop_cb.start_turn = [](size_t, size_t, std::string &) { return true; };
        stop_cb.next_event = [](event & out, std::string &) {
            out.kind = event_kind::partial;
            common_chat_msg_diff diff;
            diff.content_delta = "saved-before-disconnect";
            out.diffs.push_back(std::move(diff));
            return true;
        };
        stop_cb.save_visible = [&](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            check(msg.content == "saved-before-disconnect" && status == "stopped",
                    "disconnect did not preserve the visible partial");
            std::vector<std::string> sources = {"user-source"};
            const auto staged = server_idle_work::persist_visible_then_stage(
                    sources, "stopped-output-source",
                    [&]() { stop_stage_order.push_back("persist"); return true; },
                    [&](const std::vector<std::string> & ids) {
                        check(ids.back() == "stopped-output-source", "stopped suffix missing from archive snapshot");
                        stop_stage_order.push_back("stage");
                    });
            check(staged.projection_persisted && staged.staging_attempted && !staged.staging_failed,
                    "stopped partial was not staged after persistence");
            ++stop_saves;
            return true;
        };
        stop_cb.stop_pending = [&](size_t, size_t, std::string &) { ++stop_journals; return true; };
        {
            flow stream(1, protocol::chat, "stop-id", "fixture-model", false, std::move(stop_cb));
            std::string chunk;
            check(stream.next(chunk), "fixture did not emit response start");
            check(stream.next(chunk) && chunk.find("saved-before-disconnect") != std::string::npos,
                    "fixture did not emit partial output");
        }
        check(stop_saves == 1 && stop_journals == 1,
                "flow destructor did not durably retain a stopped partial exactly once");
        check((stop_stage_order == std::vector<std::string>{"persist", "stage"}),
                "stopped partial was staged before its projection was durable");

        size_t followup_starts = 0, hidden_dispatches = 0, failed_saves = 0;
        std::vector<std::string> failed_start_wire;
        callbacks failed_start;
        failed_start.should_stop = [] { return false; };
        failed_start.start_turn = [&](size_t, size_t round, std::string & error) {
            ++followup_starts;
            if (round == 1) { error = "follow-up preparation failed"; return false; }
            return true;
        };
        size_t failed_start_events = 0;
        failed_start.next_event = [&](event & out, std::string &) {
            if (failed_start_events++ == 0) {
                out.kind = event_kind::partial;
                common_chat_msg_diff diff;
                diff.content_delta = "kept-visible-before-follow-up";
                out.diffs.push_back(std::move(diff));
                return true;
            }
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content = "kept-visible-before-follow-up";
            out.final_message.tool_calls.push_back(tool("archive_search", "{\"q\":\"x\"}", "owned-0"));
            out.usage = {5, 0, 1};
            return true;
        };
        failed_start.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
            return true;
        };
        failed_start.dispatch_and_project = [&](size_t, size_t,
                const std::vector<common_chat_tool_call> &, std::string & receipt,
                std::string & key, std::string &) {
            ++hidden_dispatches;
            receipt = "round-zero-durable";
            key = progress_key(0, 0);
            return true;
        };
        failed_start.save_visible = [&](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            check(status == "error" && msg.content == "kept-visible-before-follow-up",
                    "failed follow-up did not save the prior visible aggregate");
            ++failed_saves;
            return true;
        };
        failed_start.stop_pending = [](size_t, size_t, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "failed-followup", "fixture-model", false, std::move(failed_start));
            std::string chunk;
            while (stream.next(chunk)) failed_start_wire.push_back(std::move(chunk));
            check(stream.last_error().find("follow-up preparation failed") != std::string::npos,
                    "failed follow-up error was lost");
        }
        std::string failed_start_output;
        for (const auto & chunk : failed_start_wire) failed_start_output += chunk;
        check(followup_starts == 2 && hidden_dispatches == 1 && failed_saves == 1 &&
                failed_start_output.find("kept-visible-before-follow-up") != std::string::npos &&
                failed_start_output.find("archive_search") == std::string::npos,
                "failed follow-up lost visible data or exposed the hidden call");

        std::vector<std::string> journal_failure_wire;
        callbacks journal_failure;
        journal_failure.should_stop = [] { return false; };
        journal_failure.start_turn = [](size_t, size_t, std::string &) { return true; };
        journal_failure.next_event = [](event & out, std::string &) {
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content = "must-not-stream-before-journal";
            return true;
        };
        journal_failure.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string & error) {
            error = "journal unavailable";
            return false;
        };
        journal_failure.stop_pending = [](size_t, size_t, std::string &) { return true; };
        journal_failure.save_visible = [](size_t, const common_chat_msg &, const std::string &, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "journal-failure", "fixture-model", false, std::move(journal_failure));
            std::string chunk;
            while (stream.next(chunk)) journal_failure_wire.push_back(std::move(chunk));
        }
        std::string journal_failure_output;
        for (const auto & chunk : journal_failure_wire) journal_failure_output += chunk;
        check(journal_failure_output.find("must-not-stream-before-journal") == std::string::npos &&
                journal_failure_output.find("journal unavailable") != std::string::npos,
                "final-only suffix leaked before a durable native final journal");

        bool stop_after_final = false;
        std::string retained_final_content;
        size_t stop_final_saves = 0, stop_final_pending = 0, stop_final_journals = 0;
        std::vector<std::string> stop_final_wire;
        callbacks stop_final;
        stop_final.should_stop = [&] { return stop_after_final; };
        stop_final.start_turn = [](size_t, size_t, std::string &) { return true; };
        size_t stop_final_events = 0;
        stop_final.next_event = [&](event & out, std::string &) {
            if (stop_final_events++ == 0) {
                out.kind = event_kind::partial;
                common_chat_msg_diff diff;
                diff.content_delta = "visible-prefix";
                out.diffs.push_back(std::move(diff));
            } else {
                out.kind = event_kind::final;
                out.final_message.role = "assistant";
                out.final_message.content = "visible-prefix plus-unstreamed-suffix";
                retained_final_content = out.final_message.content;
                out.usage = {7, 1, 2};
                stop_after_final = true;
            }
            return true;
        };
        stop_final.journal_final = [&](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
            ++stop_final_journals;
            return true;
        };
        stop_final.dispatch_and_project = [](size_t, size_t, const auto &, std::string &, std::string &, std::string &) {
            return true;
        };
        stop_final.save_visible = [&](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            check(status == "stopped" && msg.content == "visible-prefix",
                    "Stop after final arrival exposed unstreamed final suffix");
            ++stop_final_saves;
            return true;
        };
        stop_final.stop_pending = [&](size_t, size_t, std::string &) {
            ++stop_final_pending;
            return stop_final_events == 2 &&
                    retained_final_content == "visible-prefix plus-unstreamed-suffix";
        };
        {
            flow stream(1, protocol::chat, "stop-final", "fixture-model", false, std::move(stop_final));
            std::string chunk;
            while (stream.next(chunk)) stop_final_wire.push_back(std::move(chunk));
        }
        std::string stop_final_output;
        for (const auto & chunk : stop_final_wire) stop_final_output += chunk;
        check(stop_final_saves == 1 && stop_final_pending == 1 && stop_final_journals == 0 &&
                stop_final_output.find("visible-prefix") != std::string::npos &&
                stop_final_output.find("unstreamed-suffix") == std::string::npos &&
                stop_final_output.find("[DONE]") == std::string::npos,
                "Stop after native final arrival emitted completion or lost pending capture");

        callbacks throwing;
        throwing.should_stop = [] { return false; };
        throwing.start_turn = [](size_t, size_t, std::string &) -> bool { throw std::runtime_error("fixture callback exception"); };
        throwing.stop_pending = [](size_t, size_t, std::string &) { return true; };
        throwing.save_visible = [](size_t, const common_chat_msg &, const std::string &, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "throw-id", "fixture-model", false, std::move(throwing));
            std::string chunk;
            check(stream.next(chunk), "throwing callback fixture did not start");
            check(stream.next(chunk) && chunk.find("fixture callback exception") != std::string::npos,
                    "callback exception escaped or failed to serialize as an error");
            check(stream.last_error().find("fixture callback exception") != std::string::npos,
                    "callback exception was not retained in flow error");
        }

        callbacks rejected;
        {
            flow stream(65, protocol::chat, "reject-id", "fixture-model", false, std::move(rejected));
            std::string chunk;
            check(stream.next(chunk) && chunk.find("error") != std::string::npos,
                    "pre-start protocol rejection produced an empty response");
        }

        callbacks collected;
        size_t collect_round = 0;
        collected.should_stop = [] { return false; };
        collected.start_turn = [&](size_t, size_t round, std::string &) {
            check(round == collect_round++, "collect-only flow round order changed");
            return true;
        };
        collected.next_event = [&](event & out, std::string &) {
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.usage = {9, 2, 3};
            if (collect_round == 1) {
                out.final_message.content = "Searching.";
                out.final_message.tool_calls.push_back(tool("archive_get", "{\"source_id\":\"a\"}", "hidden"));
            } else {
                out.final_message.content_parts = {{"text", "Answer", {}}, {"text", ".", {}}};
                out.final_message.tool_calls.push_back(tool("lookup", " { \"x\" : 1 } ", "external"));
                out.finish_reason = "tool_calls";
            }
            return true;
        };
        collected.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
            return true;
        };
        collected.dispatch_and_project = [](size_t, size_t, const auto &, std::string & receipt,
                std::string & progress, std::string &) {
            receipt = "collect-receipt";
            progress = progress_key(0, 0);
            return true;
        };
        collected.save_visible = [](size_t, const common_chat_msg &, const std::string & status, std::string &) {
            return status == "completed";
        };
        collected.stop_pending = [](size_t, size_t, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "collect-id", "fixture-model", false,
                    std::move(collected), 0, flow::DEFAULT_MAX_PAYLOAD_BYTES, false);
            std::string chunk;
            while (stream.next(chunk)) check(chunk.empty(), "collect-only mode emitted wire bytes");
            check(stream.status() == run_status::completed, "collect-only mode did not complete");
            result collected_result;
            std::string collect_error;
            check(stream.get_result(collected_result, collect_error) && collect_error.empty(),
                    "collect-only result getter failed");
            check(collected_result.choice_messages.size() == 1 &&
                    collected_result.choice_messages[0].content == "Searching.Answer." &&
                    collected_result.choice_messages[0].content_parts.empty() &&
                    collected_result.choice_messages[0].tool_calls.size() == 1 &&
                    collected_result.choice_messages[0].tool_calls[0].name == "lookup" &&
                    collected_result.native_final_messages[0].content.empty() &&
                    collected_result.native_final_messages[0].content_parts.size() == 2 &&
                    collected_result.native_final_messages[0].tool_calls[0].arguments == " { \"x\" : 1 } " &&
                    collected_result.finish_reasons[0] == "tool_calls" &&
                    collected_result.choice_usage[0].prompt_tokens == 18 &&
                    collected_result.usage.generated_tokens == 6,
                    "collect-only result lost the visible aggregate, exact native final, or per-choice usage");
        }

        common_chat_msg typed_probe;
        typed_probe.role = "assistant";
        typed_probe.content_parts = {{"text", "alpha", {}}, {"text", "omega", {}}};
        std::string flattened, flatten_error;
        check(native_text_content(typed_probe, flattened, flatten_error) && flattened == "alphaomega",
                "native typed text flattening inserted or lost bytes");
        common_chat_msg extra_probe;
        extra_probe.role = "assistant";
        extra_probe.extra_json = "{\"refusal\":\"fixture\"}";
        check(!native_text_content(extra_probe, flattened, flatten_error) && !flatten_error.empty(),
                "unsupported refusal/message metadata was silently dropped");

        size_t typed_saves = 0;
        callbacks typed_collector;
        typed_collector.should_stop = [] { return false; };
        typed_collector.start_turn = [](size_t, size_t, std::string &) { return true; };
        typed_collector.next_event = [](event & out, std::string &) {
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content_parts = {{"text", "alpha", {}}, {"text", "omega", {}}};
            out.finish_reason = "stop";
            return true;
        };
        typed_collector.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) { return true; };
        typed_collector.save_visible = [&](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            check(status == "completed" && msg.content.empty() && msg.content_parts.size() == 2,
                    "collect-only result did not preserve conflict-free typed text parts");
            ++typed_saves;
            return true;
        };
        typed_collector.stop_pending = [](size_t, size_t, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "typed-collect", "fixture-model", false,
                    std::move(typed_collector), 0, flow::DEFAULT_MAX_PAYLOAD_BYTES, false);
            std::string empty;
            while (stream.next(empty)) check(empty.empty(), "typed collect-only flow emitted wire bytes");
            result value;
            std::string error;
            check(stream.status() == run_status::completed && stream.get_result(value, error) &&
                    value.choice_messages[0].content.empty() && value.choice_messages[0].content_parts.size() == 2 &&
                    typed_saves == 1, "collect-only flow lost native typed text parts");
        }

        callbacks typed_wire;
        typed_wire.should_stop = [] { return false; };
        typed_wire.start_turn = [](size_t, size_t, std::string &) { return true; };
        typed_wire.next_event = [](event & out, std::string &) {
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content_parts = {{"text", "alpha", {}}, {"text", "omega", {}}};
            out.finish_reason = "stop";
            return true;
        };
        typed_wire.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) { return true; };
        typed_wire.save_visible = [](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            return status == "completed" && msg.content == "alphaomega" && msg.content_parts.empty();
        };
        typed_wire.stop_pending = [](size_t, size_t, std::string &) { return true; };
        std::string typed_wire_output;
        {
            flow stream(1, protocol::chat, "typed-wire", "fixture-model", false, std::move(typed_wire));
            std::string chunk;
            while (stream.next(chunk)) typed_wire_output += chunk;
            check(stream.status() == run_status::completed, "typed streaming flow did not complete");
        }
        check(typed_wire_output.find("alphaomega") != std::string::npos &&
                typed_wire_output.find("alpha\\n\\nomega") == std::string::npos,
                "typed streaming inserted a fabricated separator or dropped text");

        callbacks typed_then_plain;
        typed_then_plain.should_stop = [] { return false; };
        size_t typed_plain_round = 0;
        size_t typed_plain_active_round = 0;
        size_t typed_plain_events = 0;
        typed_then_plain.start_turn = [&](size_t, size_t round, std::string &) {
            typed_plain_active_round = round;
            typed_plain_events = 0;
            return round == typed_plain_round++;
        };
        typed_then_plain.next_event = [&](event & out, std::string &) {
            if (typed_plain_active_round == 0) {
                out.kind = event_kind::final;
                out.final_message.role = "assistant";
                out.final_message.content_parts = {{"text", "typed", {}}, {"text", "hidden", {}}};
                out.final_message.tool_calls.push_back(tool("archive_search", "{}", "hidden-retrieval"));
            } else if (typed_plain_events++ == 0) {
                out.kind = event_kind::partial;
                common_chat_msg_diff diff;
                diff.content_delta = "plain";
                out.diffs.push_back(std::move(diff));
            } else {
                out.kind = event_kind::final;
                out.final_message.role = "assistant";
                out.final_message.content = "plain";
            }
            return true;
        };
        typed_then_plain.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) { return true; };
        typed_then_plain.dispatch_and_project = [](size_t, size_t, const auto &, std::string & receipt,
                std::string & progress, std::string &) {
            receipt = "typed-hidden-receipt";
            progress = progress_key(0, 0);
            return true;
        };
        typed_then_plain.save_visible = [](size_t, const common_chat_msg & msg, const std::string & status, std::string &) {
            return status == "completed" && msg.content == "typedhiddenplain" && msg.content_parts.empty();
        };
        typed_then_plain.stop_pending = [](size_t, size_t, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "typed-then-plain", "fixture-model", false,
                    std::move(typed_then_plain), 0, flow::DEFAULT_MAX_PAYLOAD_BYTES, false);
            std::string empty;
            while (stream.next(empty)) check(empty.empty(), "typed follow-up collect-only flow emitted wire");
            result value;
            std::string error;
            check(stream.status() == run_status::completed && stream.get_result(value, error) &&
                    value.choice_messages[0].content == "typedhiddenplain" &&
                    value.choice_messages[0].content_parts.empty(),
                    "typed hidden round followed by plain output did not flatten cleanly");
        }

        size_t unsupported_journals = 0;
        callbacks unsupported;
        unsupported.should_stop = [] { return false; };
        unsupported.start_turn = [](size_t, size_t, std::string &) { return true; };
        unsupported.next_event = [](event & out, std::string &) {
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content_parts = {{"image", "opaque-payload", {}}};
            return true;
        };
        unsupported.journal_final = [&](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
            ++unsupported_journals;
            return true;
        };
        unsupported.stop_pending = [](size_t, size_t, std::string &) { return true; };
        unsupported.save_visible = [](size_t, const common_chat_msg &, const std::string &, std::string &) { return true; };
        {
            flow stream(1, protocol::chat, "unsupported-parts", "fixture-model", false,
                    std::move(unsupported), 0, flow::DEFAULT_MAX_PAYLOAD_BYTES, false);
            std::string empty;
            while (stream.next(empty)) {}
            check(stream.status() == run_status::failed && unsupported_journals == 1 &&
                    stream.last_error().find("unsupported content-part") != std::string::npos,
                    "unsupported native part was dropped or rejected before raw-final journaling");
            result value;
            std::string error;
            check(!stream.get_result(value, error), "failed collect-only flow returned a success result");
        }

        callbacks metadata_flow;
        metadata_flow.should_stop = [] { return false; };
        metadata_flow.start_turn = [](size_t, size_t, std::string &) { return true; };
        size_t metadata_event = 0;
        metadata_flow.next_event = [&](event & out, std::string &) {
            if (metadata_event++ == 0) {
                out.kind = event_kind::partial;
                common_chat_msg_diff diff;
                diff.content_delta = "metadata-visible";
                out.diffs.push_back(std::move(diff));
                out.native_metadata = {{"logprobs", {{"content", common_json::array({common_json{{"token", "raw"}}})}}},
                        {"prompt_progress", {{"processed", 1}, {"total", 1}}},
                        {"timings", {{"predicted_ms", 1.0}}}};
                return true;
            }
            out.kind = event_kind::final;
            out.final_message.role = "assistant";
            out.final_message.content = "metadata-visible";
            out.usage = {2, 0, 1};
            out.finish_reason = "stop";
            out.native_metadata = {{"loop_guard", {{"triggered", true}}},
                    {"__verbose", {{"native", true}}}, {"timings", {{"predicted_ms", 2.0}}}};
            return true;
        };
        metadata_flow.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) { return true; };
        metadata_flow.save_visible = [](size_t, const common_chat_msg &, const std::string & status, std::string &) {
            return status == "completed";
        };
        metadata_flow.stop_pending = [](size_t, size_t, std::string &) { return true; };
        {
            std::vector<std::string> chunks;
            flow stream(1, protocol::chat, "metadata-flow", "fixture-model", true,
                    std::move(metadata_flow), 12, flow::DEFAULT_MAX_PAYLOAD_BYTES, true);
            std::string chunk;
            while (stream.next(chunk)) chunks.push_back(chunk);
            std::string all;
            for (const auto & item : chunks) all += item;
            check(all.find("raw") != std::string::npos && all.find("prompt_progress") != std::string::npos &&
                    all.find("loop_guard") != std::string::npos && all.find("__verbose") != std::string::npos,
                    "flow dropped bounded native partial/final metadata");
            result value;
            std::string error;
            check(stream.get_result(value, error) && value.choice_native_metadata.size() == 1 &&
                    value.choice_native_metadata[0]["loop_guard"]["triggered"] == true,
                    "collect result dropped final native metadata");
            size_t usage_events = 0;
            for (const auto & item : chunks) if (item.find("\"usage\"") != std::string::npos) ++usage_events;
            check(usage_events == 1, "metadata relay duplicated aggregate usage");
        }

        auto capture_receipt_flow = [](protocol wire_protocol, bool include_receipt, bool wire) {
            callbacks handlers;
            handlers.should_stop = [] { return false; };
            handlers.start_turn = [](size_t, size_t, std::string &) { return true; };
            size_t next = 0;
            handlers.next_event = [&, include_receipt](event & out, std::string &) {
                if (include_receipt && next++ == 0) {
                    out.kind = event_kind::compaction_receipt;
                    out.compaction_receipt = {{"compaction_id", "compact-42"},
                            {"profile_id", "profile-main"}, {"conversation_id", "chat-7"},
                            {"branch_id", "branch\n: injected"}};
                    return true;
                }
                out.kind = event_kind::final;
                out.final_message.role = "assistant";
                out.final_message.content = "receipt-visible";
                out.usage = {3, 1, 0};
                out.finish_reason = "stop";
                return true;
            };
            handlers.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
                return true;
            };
            handlers.save_visible = [](size_t, const common_chat_msg &, const std::string & status, std::string &) {
                return status == "completed";
            };
            handlers.stop_pending = [](size_t, size_t, std::string &) { return true; };
            flow stream(1, wire_protocol, "receipt-flow", "fixture-model", true,
                    std::move(handlers), 12, flow::DEFAULT_MAX_PAYLOAD_BYTES, wire);
            std::vector<std::string> chunks;
            std::string chunk;
            while (stream.next(chunk)) chunks.push_back(chunk);
            check(stream.status() == run_status::completed, "receipt flow did not complete");
            return chunks;
        };
        auto normalize_wire_times = [](std::vector<std::string> frames) {
            for (auto & frame : frames) {
                for (const char * key : {"\"created\":", "\"created_at\":"}) {
                    size_t position = 0;
                    while ((position = frame.find(key, position)) != std::string::npos) {
                        const size_t value_start = position + std::char_traits<char>::length(key);
                        size_t value_end = value_start;
                        while (value_end < frame.size() && frame[value_end] >= '0' && frame[value_end] <= '9') ++value_end;
                        if (value_end > value_start) {
                            frame.replace(value_start, value_end - value_start, "0");
                            position = value_start + 1;
                        } else {
                            position = value_start;
                        }
                    }
                }
            }
            return frames;
        };
        for (const auto wire_protocol : {protocol::chat, protocol::responses, protocol::anthropic}) {
            const auto without = normalize_wire_times(capture_receipt_flow(wire_protocol, false, true));
            const auto with = capture_receipt_flow(wire_protocol, true, true);
            auto receipt_frame = std::find_if(with.begin(), with.end(), [](const std::string & frame) {
                return frame.rfind(": llama-compaction ", 0) == 0;
            });
            check(with.size() == without.size() + 1 && receipt_frame != with.end(),
                    "compaction receipt was not emitted as an SSE comment for every typed client");
            auto without_receipt = with;
            without_receipt.erase(without_receipt.begin() + (receipt_frame - with.begin()));
            check(normalize_wire_times(std::move(without_receipt)) == without,
                    "receipt changed protocol data frames or usage");
            const auto & frame = *receipt_frame;
            check(frame.find("\n: injected") == std::string::npos &&
                    frame.find("branch\\n: injected") != std::string::npos &&
                    frame.find("\"choice_index\":0") != std::string::npos &&
                    frame.find("\"round\":0") != std::string::npos,
                    "receipt comment did not escape newlines or include flow scope");
            const auto json_start = std::string(": llama-compaction ").size();
            const auto receipt = common_json::parse(frame.substr(json_start, frame.size() - json_start - 2));
            check(receipt["compaction_id"] == "compact-42" && receipt["profile_id"] == "profile-main" &&
                    receipt["conversation_id"] == "chat-7" && receipt["branch_id"] == "branch\n: injected",
                    "structured compaction receipt lost its exact archive lookup scope");
        }
        const auto collect_only_receipt = capture_receipt_flow(protocol::chat, true, false);
        check(collect_only_receipt.empty(), "collect-only flow exposed an out-of-band wire receipt");

        callbacks malformed_receipt;
        malformed_receipt.should_stop = [] { return false; };
        malformed_receipt.start_turn = [](size_t, size_t, std::string &) { return true; };
        size_t malformed_receipt_events = 0;
        malformed_receipt.next_event = [&](event & out, std::string &) {
            if (malformed_receipt_events++ == 0) {
                out.kind = event_kind::compaction_receipt;
                out.compaction_receipt = {{"compaction_id", "malformed-only"}};
            } else {
                out.kind = event_kind::final;
                out.final_message.role = "assistant";
                out.final_message.content = "still-completes";
                out.usage = {1, 1, 0};
                out.finish_reason = "stop";
            }
            return true;
        };
        malformed_receipt.journal_final = [](size_t, size_t, const common_chat_msg &, const auto &, std::string &) {
            return true;
        };
        malformed_receipt.save_visible = [](size_t, const common_chat_msg &, const std::string & status, std::string &) {
            return status == "completed";
        };
        {
            flow stream(1, protocol::chat, "malformed-receipt", "fixture-model", false,
                    std::move(malformed_receipt));
            std::string chunk;
            bool emitted_comment = false;
            while (stream.next(chunk)) emitted_comment = emitted_comment ||
                    chunk.rfind(": llama-compaction ", 0) == 0;
            check(stream.status() == run_status::completed && stream.last_error().empty() && !emitted_comment,
                    "malformed receipt notice interfered with an otherwise valid stream");
        }

        bool stop_after_receipt = false;
        callbacks canceled_receipt;
        canceled_receipt.should_stop = [&] { return stop_after_receipt; };
        canceled_receipt.start_turn = [](size_t, size_t, std::string &) { return true; };
        canceled_receipt.next_event = [&](event & out, std::string &) {
            out.kind = event_kind::compaction_receipt;
            out.compaction_receipt = {{"compaction_id", "compact-stop"}, {"profile_id", "p"},
                    {"conversation_id", "c"}, {"branch_id", "b"}};
            stop_after_receipt = true;
            return true;
        };
        canceled_receipt.stop_pending = [](size_t, size_t, std::string &) { return true; };
        canceled_receipt.save_visible = [](size_t, const common_chat_msg &, const std::string &, std::string &) {
            return true;
        };
        {
            flow stream(1, protocol::chat, "cancel-receipt", "fixture-model", false,
                    std::move(canceled_receipt));
            std::string chunk;
            bool emitted_comment = false;
            while (stream.next(chunk)) emitted_comment = emitted_comment ||
                    chunk.rfind(": llama-compaction ", 0) == 0;
            check(!emitted_comment && stream.status() == run_status::stopped,
                    "cancellation after receipt callback still emitted the receipt frame");
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive stream flow fixture: %s\n", e.what());
        return 1;
    }
}
