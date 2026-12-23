#include "server-archive-stream-state.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

using namespace server_archive_stream_state;

static void check(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

static common_chat_msg assistant(std::string content = {}) {
    common_chat_msg message;
    message.role = "assistant";
    message.content = std::move(content);
    return message;
}

static common_chat_tool_call call(std::string name, std::string arguments, std::string id) {
    return {std::move(name), std::move(arguments), std::move(id)};
}

static std::string key(char value) { return std::string(64, value); }
static std::string unique_key(uint64_t value) {
    static const char digits[] = "0123456789abcdef";
    std::string result(64, 'a');
    for (size_t i = 0; i < 16; ++i) {
        result[15 - i] = digits[value & 0xf];
        value >>= 4;
    }
    return result;
}

int main() {
    try {
        controller state(3, 3, 8);
        std::string error;
        decision d0, d1, d2;

        auto c0r0 = assistant("choice zero");
        c0r0.tool_calls.push_back(call("archive_search", " { \"query\" : \"exact\" } ", "a0"));
        check(state.accept_native_final(0, 0, c0r0, {100, 10, 4}, d0, error), "choice 0 round 0 rejected");
        check(d0.needs_internal_tools && !d0.choice_complete && d0.raw_owned_calls.size() == 1 &&
                d0.raw_owned_calls[0].arguments == " { \"query\" : \"exact\" } " && d0.raw_owned_calls[0].id == "a0",
                "owned call decision lost exact original call data");

        auto c1r0 = assistant("choice one");
        c1r0.tool_calls.push_back(call("external_tool", "{\"x\":1}", "b0"));
        check(state.accept_native_final(1, 0, c1r0, {50, 5, 2}, d1, error), "choice 1 round 0 rejected");
        check(!d1.needs_internal_tools && d1.choice_complete && d1.external_calls.size() == 1 &&
                d1.external_calls[0].id == "b0", "external-only choice was not completed faithfully");

        auto c2r0 = assistant("choice two");
        c2r0.tool_calls = {
            call("archive_get", "{ malformed", "c-owned"),
            call("external_tool", " { \"v\" : 2 } ", "c-external"),
        };
        check(state.accept_native_final(2, 0, c2r0, {70, 7, 3}, d2, error), "choice 2 round 0 rejected");
        check(d2.needs_internal_tools && !d2.choice_complete && d2.raw_owned_calls.size() == 1 &&
                d2.raw_owned_calls[0].arguments == "{ malformed" && d2.external_calls.size() == 1 &&
                d2.external_calls[0].arguments == " { \"v\" : 2 } ",
                "mixed owned/external call decision changed raw calls");

        const size_t bytes_after_first = state.captured_bytes();
        decision retried;
        check(state.accept_native_final(0, 0, c0r0, {100, 10, 4}, retried, error),
                "identical final retry was not idempotent");
        check(state.captured_bytes() == bytes_after_first, "identical retry consumed memory budget twice");
        auto conflict = c0r0;
        conflict.tool_calls[0].arguments = "different";
        check(!state.accept_native_final(0, 0, conflict, {100, 10, 4}, retried, error) && !error.empty(),
                "conflicting final retry was accepted");
        check(!state.accept_native_final(0, 0, c0r0, {101, 10, 4}, retried, error) && !error.empty(),
                "conflicting retry metrics were accepted");

        check(!state.can_continue(0, 1), "continuation allowed before durable dispatch/projection acknowledgement");
        common_chat_msg unauthorized = assistant("round one");
        check(!state.accept_native_final(0, 1, unauthorized, {1, 0, 1}, retried, error) && !error.empty(),
                "unacknowledged next round was accepted");
        check(!state.acknowledge_durable(0, 0, "receipt-a0", key('a'), error) && !error.empty(),
                "durable acknowledgement without a started dispatch was accepted");

        std::vector<common_chat_tool_call> dispatched;
        check(state.begin_internal_dispatch(0, 0, dispatched, error) && dispatched.size() == 1 &&
                dispatched[0].arguments == c0r0.tool_calls[0].arguments && dispatched[0].id == "a0",
                "internal dispatch did not return exact raw owned calls");
        check(!state.begin_internal_dispatch(0, 0, dispatched, error), "internal dispatch was allowed twice");
        check(state.acknowledge_durable(0, 0, "receipt-a0", key('a'), error) &&
                state.acknowledge_durable(0, 0, "receipt-a0", key('a'), error),
                "durable acknowledgement failed or was not idempotent");
        check(!state.acknowledge_durable(0, 0, "receipt-conflict", key('a'), error),
                "conflicting durable receipt was accepted");

        auto c0r1 = assistant("repeat retrieval");
        c0r1.tool_calls.push_back(call("archive_get", "{\"source_id\":\"evt-x\"}", "a1"));
        check(state.can_continue(0, 1) && state.accept_native_final(0, 1, c0r1, {80, 8, 4}, d0, error) &&
                d0.needs_internal_tools, "durably acknowledged repeated retrieval was not accepted");
        auto c2r1 = assistant("choice two follow-up");
        c2r1.tool_calls.push_back(call("archive_search", "{\"query\":\"next\"}", "c-next"));
        check(state.begin_internal_dispatch(2, 0, dispatched, error) &&
                state.acknowledge_durable(2, 0, "receipt-c0", key('b'), error),
                "choice 2 did not progress independently");
        check(state.accept_native_final(2, 1, c2r1, {60, 6, 3}, d2, error),
                "choice 2 next round was blocked by another choice");

        check(state.begin_internal_dispatch(0, 1, dispatched, error) &&
                state.acknowledge_durable(0, 1, "receipt-a1", key('c'), error),
                "second choice 0 retrieval was not durably acknowledged");
        auto c0r2 = assistant("last retrieval");
        c0r2.tool_calls.push_back(call("archive_search", "{\"query\":\"last\"}", "a2"));
        check(state.accept_native_final(0, 2, c0r2, {30, 3, 1}, d0, error),
                "choice 0 max allowed round was rejected");
        check(!state.can_continue(0, 3), "controller authorized a round beyond max_rounds");

        usage_metrics totals;
        check(state.total_usage(totals, error) && totals.prompt_tokens == 390 &&
                totals.cached_prompt_tokens == 39 && totals.generated_tokens == 17,
                "per-choice/per-round usage aggregation double-counted or lost metrics");
        check(state.accept_native_final(0, 1, c0r1, {80, 8, 4}, d0, error),
                "identical later-round final retry failed");
        usage_metrics retried_totals;
        check(state.total_usage(retried_totals, error) && retried_totals.prompt_tokens == totals.prompt_tokens &&
                retried_totals.cached_prompt_tokens == totals.cached_prompt_tokens &&
                retried_totals.generated_tokens == totals.generated_tokens,
                "idempotent retry double-counted actual usage");

        state.stop();
        check(!state.begin_internal_dispatch(2, 1, dispatched, error) && !error.empty(),
                "Stop did not block a new internal dispatch");
        check(!state.accept_native_final(2, 2, assistant("after stop"), {1, 0, 1}, d2, error) && !error.empty(),
                "Stop did not block a new choice turn");

        controller partials(1);
        std::vector<partial_delta> raw_diffs = {
            {"visible text", "", "", std::string::npos, {}},
            {"", "visible reasoning", "", std::string::npos, {}},
            {"", "", "visible refusal", std::string::npos, {}},
            {"", "", "", 0, call("external_tool", "{\"x\":1}", "external-id")},
            {"", "", "", 1, call("archive_search", "{\"q\":\"hidden\"}", "owned-id")},
            {"", "", "", 2, call("", "unclassified", "unknown-id")},
        };
        auto visible = partials.visible_partial_diffs(0, 0, raw_diffs, [](const std::string & name) {
            if (name.empty()) return tool_classification::unclassified;
            if (name == "archive_search") return tool_classification::owned;
            return tool_classification::external;
        });
        check(visible.size() == 4 && visible[0].content_delta == "visible text" &&
                visible[1].reasoning_delta == "visible reasoning" && visible[2].refusal_delta == "visible refusal" &&
                visible[3].tool_call_index == 0 && visible[3].tool_call_delta.id == "external-id",
                "visible partial projection leaked owned/unclassified calls or lost allowed text");
        partials.stop();
        check(partials.visible_partial_diffs(0, 0, raw_diffs, {}) .empty(),
                "stopped controller exposed further partial output");

        common_chat_msg small;
        controller sizing(1);
        decision small_decision;
        check(sizing.accept_native_final(0, 0, small, {}, small_decision, error),
                "could not measure minimal controller payload");
        controller limited(1, 1, 8, sizing.captured_bytes());
        common_chat_msg large = assistant(std::string(256, 'x'));
        decision refused;
        check(!limited.accept_native_final(0, 0, large, {}, refused, error) && !error.empty(),
                "controller accepted an over-budget final");
        check(limited.captured_bytes() == 0 && limited.accept_native_final(0, 0, small, {}, refused, error),
                "budget refusal partially mutated controller or prevented a valid retry");

        controller call_limited(1, 1, 1);
        common_chat_msg too_many = assistant();
        too_many.tool_calls = {
            call("archive_search", "{}", "one"),
            call("archive_get", "{}", "two"),
        };
        check(!call_limited.accept_native_final(0, 0, too_many, {}, refused, error) && !error.empty() &&
                call_limited.captured_bytes() == 0,
                "per-round tool-call limit was not fail-closed");

        controller invalid_cache(1);
        check(!invalid_cache.accept_native_final(0, 0, small, {10, 11, 1}, refused, error) &&
                !error.empty() && invalid_cache.captured_bytes() == 0,
                "cached-token count greater than prompt count was accepted");

        controller overflowing_usage(2);
        check(overflowing_usage.accept_native_final(0, 0, small,
                {std::numeric_limits<uint64_t>::max(), 0, 0}, refused, error),
                "large first usage counter was unexpectedly rejected");
        check(!overflowing_usage.accept_native_final(1, 0, small, {1, 0, 0}, refused, error) &&
                !error.empty() && overflowing_usage.captured_bytes() > 0,
                "cumulative usage overflow was not rejected before accepting the second final");

        controller unbounded(1, 0, 8, 1024 * 1024);
        size_t peak_bytes = 0;
        for (size_t round = 0; round < 120; ++round) {
            common_chat_msg message = assistant("progress");
            message.tool_calls.push_back(call("archive_search", "{\"page\":" + std::to_string(round) + "}",
                    "page-" + std::to_string(round)));
            check(unbounded.accept_native_final(0, round, message, {1, 0, 2}, refused, error),
                    "unbounded progressive retrieval round was rejected");
            std::vector<common_chat_tool_call> calls;
            check(unbounded.begin_internal_dispatch(0, round, calls, error) && calls.size() == 1,
                    "unbounded round could not enter durable dispatch");
            const auto progress = unique_key(round + 1);
            const auto receipt = "receipt-" + std::to_string(round);
            check(unbounded.acknowledge_durable(0, round, receipt, progress, error),
                    "unbounded progressive round could not be acknowledged");
            check(unbounded.acknowledge_durable(0, round, receipt, progress, error),
                    "current acknowledgement retry was not idempotent");
            peak_bytes = std::max(peak_bytes, unbounded.captured_bytes());
            if (round + 1 < 120) check(unbounded.can_continue(0, round + 1),
                    "changing result keys were incorrectly classified as stalled");
        }
        check(peak_bytes < 8192, "controller retained unbounded historical native finals");
        check(!unbounded.accept_native_final(0, 0, assistant("stale"), {1, 0, 2}, refused, error) &&
                !error.empty(), "controller accepted a retry older than its retained retry proof");
        usage_metrics long_usage;
        check(unbounded.total_usage(long_usage, error) && long_usage.prompt_tokens == 120 &&
                long_usage.generated_tokens == 240, "unbounded cumulative usage was lost or double-counted");

        controller repeated(1, 0);
        for (size_t round = 0; round < 4; ++round) {
            common_chat_msg message = assistant("same-result");
            message.tool_calls.push_back(call("archive_get", "{}", "retry-" + std::to_string(round)));
            check(repeated.accept_native_final(0, round, message, {}, refused, error),
                    "repeated-result fixture round was rejected early");
            check(repeated.begin_internal_dispatch(0, round, dispatched, error),
                    "repeated-result fixture dispatch did not start");
            check(repeated.acknowledge_durable(0, round, "repeat-receipt-" + std::to_string(round), key('d'), error),
                    "repeated-result fixture acknowledgement failed");
        }
        check(repeated.progress_stalled(0) && !repeated.can_continue(0, 4),
                "identical repeated result keys did not stop a stalled retrieval");

        controller cycle(1, 0);
        for (size_t round = 0; round < 8; ++round) {
            common_chat_msg message = assistant("cycle");
            message.tool_calls.push_back(call("archive_search", "{}", "cycle-" + std::to_string(round)));
            check(cycle.accept_native_final(0, round, message, {}, refused, error) &&
                    cycle.begin_internal_dispatch(0, round, dispatched, error),
                    "cycle fixture round was rejected before its threshold");
            check(cycle.acknowledge_durable(0, round, "cycle-receipt-" + std::to_string(round),
                    key(round % 2 ? 'f' : 'e'), error), "cycle fixture acknowledgement failed");
        }
        check(cycle.progress_stalled(0), "four repetitions of a two-key cycle were not detected");

        std::puts("Archive stream state controller checks passed");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Archive stream state controller check failed: %s\n", e.what());
        return 1;
    }
}
