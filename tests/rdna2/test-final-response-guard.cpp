// 1166/1257 - final-response continuation guard: a refused final response
// continues generation with no token-budget cut-off of its own, the request
// preset (context, batch, generation and reasoning budget) is copied through
// unchanged, loop detection still stops pathological repetition and
// auto-compact keeps an oversized context working. Model-free.
#include "server-final-response-guard.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_final_response_guard;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

// A scripted generation backend: every call produces the next final-response
// attempt. Its preset is the configured one and the guard may never change it.
struct scripted_backend {
    request_preset preset;
    int responses = 0;

    std::string next() {
        ++responses;
        return "attempt-" + std::to_string(responses);
    }
};

const request_preset & configured_preset() {
    static const request_preset preset = [] {
        request_preset p;
        p.n_ctx = 262144;
        p.n_batch = 2048;
        p.n_ubatch = 512;
        p.n_predict = -1;              // no generation limit
        p.n_parallel = 1;
        p.reasoning_budget_tokens = 8192; // a real budget, never zeroed
        return p;
    }();
    return preset;
}

std::vector<std::string> open_tasks() {
    return {"dod:task-open", "argus_mission:m-1"};
}

// Builds the blocking rules from the real gates.
std::vector<block> blocking_rules(bool standing_order = true,
        bool definition_of_done = true) {
    server_standing_orders::violation order;
    if (standing_order) {
        server_standing_orders::standing_orders orders;
        std::string error;
        CHECK(orders.add_source("message:42",
                "Do not stop working and do not generate a final response before all tasks have been completed.",
                &error));
        order = orders.check_final_response(true);
        CHECK(order.blocked);
    }

    server_definition_of_done::gate dod;
    std::string dod_reason;
    if (definition_of_done) {
        std::string error;
        CHECK(dod.declare("task-open", {
            {"c1", "the test passes", true},
            {"c2", "the artifact is reviewed", true},
        }, &error));
        CHECK(!dod.can_complete("task-open", dod_reason));
        CHECK(!dod_reason.empty());
    }
    return collect(order, &dod, dod_reason);
}

stop_state normal_stop() {
    stop_state stop;
    stop.stop_detail = "eos";
    return stop;
}

void test_refused_response_continues_without_budget() {
    const auto blocks = blocking_rules();
    CHECK(!blocks.empty());

    scripted_backend backend;
    backend.preset = configured_preset();
    state st;
    for (int turn = 0; turn < 200; ++turn) {
        // The backend produces another response after each refusal.
        const std::string response = backend.next();
        CHECK(!response.empty());

        const auto decision = evaluate(blocks, open_tasks(), normal_stop(),
                backend.preset, st, int64_t(turn) * 1000);
        CHECK(decision.act == action::continue_work);
        CHECK(!decision.feedback.empty());
        CHECK(decision.stop_reason.empty());
        CHECK(st.continuations == turn + 1);
        CHECK(st.bounded_stops == 0);
        // No token cut-off: the decision carries the unlimited generation.
        CHECK(decision.preset.n_predict == -1);
        CHECK(decision.preset.reasoning_budget_tokens == 8192);
    }
    CHECK(backend.responses == 200);
    std::cout << "[ok] refused final response continues without a budget cut-off\n";
}

void test_preset_is_never_changed() {
    const auto blocks = blocking_rules();
    scripted_backend backend;
    backend.preset = configured_preset();
    state st;
    for (int turn = 0; turn < 32; ++turn) {
        const auto decision = evaluate(blocks, open_tasks(), normal_stop(),
                backend.preset, st, turn);
        CHECK(decision.act == action::continue_work);
        // The continued request uses exactly the configured preset values.
        CHECK(decision.preset == configured_preset());
        CHECK(decision.preset == backend.preset);
        CHECK(decision.preset.n_ctx == 262144);
        CHECK(decision.preset.n_batch == 2048);
        CHECK(decision.preset.n_ubatch == 512);
        CHECK(decision.preset.n_parallel == 1);
        CHECK(decision.preset.reasoning_budget_tokens == 8192);
    }
    // Nothing in the guard mutates the backend's preset either.
    CHECK(backend.preset == configured_preset());
    std::cout << "[ok] continuation keeps the configured preset exactly\n";
}

void test_loop_guard_still_stops() {
    const auto blocks = blocking_rules();
    state st;
    stop_state stop;
    stop.stop_detail = "reasoning_loop_guard";
    stop.loop_guard_tripped = true;
    const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 1);
    CHECK(decision.act == action::bounded_stop);
    CHECK(decision.stop_reason == "loop_guard");
    CHECK(decision.feedback.empty());
    CHECK(st.bounded_stops == 1);
    CHECK(st.last_stop_reason == "loop_guard");
    CHECK(decision.preset == configured_preset());
    std::cout << "[ok] loop detection still stops pathological repetition\n";
}

void test_auto_compact_keeps_oversized_context_working() {
    const auto blocks = blocking_rules();
    state st;
    stop_state stop;
    stop.context_full = true;

    // With context shifting enabled the continuation may compact and run on.
    stop.ctx_shift_enabled = true;
    auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 1);
    CHECK(decision.act == action::continue_work);

    // Without auto-compact there is nowhere to continue: a recorded stop,
    // never an error and never a silent context shrink.
    stop.ctx_shift_enabled = false;
    decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 2);
    CHECK(decision.act == action::bounded_stop);
    CHECK(decision.stop_reason == "context_full_without_auto_compact");
    CHECK(decision.preset == configured_preset());
    std::cout << "[ok] auto-compact keeps an oversized context working\n";
}

void test_configured_budget_exhaustion_is_a_recorded_stop() {
    // The caller's own n_predict / time limit is the ordinary stop; the guard
    // adds no bound but does not pretend generation can continue past it.
    const auto blocks = blocking_rules();
    state st;
    stop_state stop;
    stop.budget_exhausted = true;
    const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 1);
    CHECK(decision.act == action::bounded_stop);
    CHECK(decision.stop_reason == "generation_budget_exhausted");
    CHECK(decision.preset == configured_preset());
    std::cout << "[ok] spent configured budget records a stop, not an error\n";
}

void test_continue_until_complete_round_bound() {
    // The owner's Continue setting: while the DoD gate is open the ordinary
    // budget stop is ignored, but the hard round bound always terminates.
    const auto blocks = blocking_rules();
    continue_policy policy;
    policy.enabled = true;
    policy.max_rounds = 5;
    policy.max_stalled_rounds = 0; // only the hard bound
    state st;
    stop_state stop = normal_stop();
    stop.budget_exhausted = true; // n_predict / time limit is already spent
    progress_snapshot progress;
    progress.dod_revision = 1;
    for (int round = 1; round <= 5; ++round) {
        const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(),
                st, round, policy, progress);
        CHECK(decision.act == action::continue_work);
        CHECK(decision.continue_until_complete);
        CHECK(decision.round == round);
        CHECK(decision.max_rounds == 5);
        CHECK(decision.status == "continued_until_complete");
        CHECK(decision.preset == configured_preset());
    }
    // The 6th attempt is the bound: one clear status, then nothing continues.
    for (int i = 0; i < 10; ++i) {
        const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(),
                st, 100 + i, policy, progress);
        CHECK(decision.act == action::bounded_stop);
        CHECK(decision.stop_reason == "continue_until_complete_round_bound");
        CHECK(decision.status == "continue_until_complete_round_bound");
    }
    CHECK(st.continuations == 5); // finitely many rounds, no infinite loop
    CHECK(st.bounded_stops == 10);
    CHECK(st.last_stop_reason == "continue_until_complete_round_bound");
    std::cout << "[ok] continue-until-complete terminates at the hard round bound\n";
}

void test_continue_until_complete_gate_pass_and_scope() {
    // A passing gate allows immediately; the bound is never consulted.
    continue_policy policy;
    policy.enabled = true;
    policy.max_rounds = 2;
    state st;
    const auto allowed = evaluate({}, {}, normal_stop(), configured_preset(), st, 1, policy);
    CHECK(allowed.act == action::allow);
    CHECK(allowed.status == "allowed");
    CHECK(st.continuations == 0);

    // A standing-orders-only refusal is not a DoD block: the budget stop is
    // still the ordinary stop, exactly as with the setting off.
    const auto order_only = blocking_rules(true, false);
    CHECK(order_only.size() == 1);
    state order_state;
    stop_state budget_stop = normal_stop();
    budget_stop.budget_exhausted = true;
    const auto decision = evaluate(order_only, open_tasks(), budget_stop,
            configured_preset(), order_state, 1, policy);
    CHECK(decision.act == action::bounded_stop);
    CHECK(decision.stop_reason == "generation_budget_exhausted");
    std::cout << "[ok] the round bound is scoped to an open DoD gate\n";
}

void test_continue_until_complete_no_progress_bound() {
    // With a progress bound configured, unchanged DoD/mission revisions stop
    // the turn early; a changed revision resets the stall counter.
    const auto blocks = blocking_rules();
    continue_policy policy;
    policy.enabled = true;
    policy.max_rounds = 100;
    policy.max_stalled_rounds = 2;
    state st;
    progress_snapshot progress;
    progress.dod_revision = 7;
    progress.mission_revision = 3;
    auto decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 1, policy, progress);
    CHECK(decision.act == action::continue_work); // first observation
    decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 2, policy, progress);
    CHECK(decision.act == action::continue_work); // stalled 1
    progress.mission_revision = 4;                // real progress
    decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 3, policy, progress);
    CHECK(decision.act == action::continue_work); // stall reset
    decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 4, policy, progress);
    CHECK(decision.act == action::continue_work); // stalled 1
    decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 5, policy, progress);
    CHECK(decision.act == action::bounded_stop); // stalled 2
    CHECK(decision.stop_reason == "continue_until_complete_no_progress");
    CHECK(st.continuations == 4);
    std::cout << "[ok] a stalled mission stops at the progress bound\n";
}

void test_feedback_names_rule_tasks_and_criteria() {
    const auto blocks = blocking_rules();
    state st;
    const auto decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 1);
    CHECK(decision.act == action::continue_work);
    // The verbatim rule and its source id.
    CHECK(decision.feedback.find("Do not stop working") != std::string::npos);
    CHECK(decision.feedback.find("message:42") != std::string::npos);
    CHECK(decision.feedback.find("standing order so-") != std::string::npos);
    // The open DoD task with its criteria and verdict state.
    CHECK(decision.feedback.find("task-open") != std::string::npos);
    CHECK(decision.feedback.find("c1") != std::string::npos);
    CHECK(decision.feedback.find("pending") != std::string::npos);
    // The open agent tasks.
    CHECK(decision.feedback.find("argus_mission:m-1") != std::string::npos);
    std::cout << "[ok] feedback carries the verbatim rule, tasks and criteria\n";
}

void test_dod_only_block() {
    const auto blocks = blocking_rules(false, true);
    CHECK(blocks.size() == 1);
    CHECK(blocks[0].family == "definition_of_done");
    state st;
    const auto decision = evaluate(blocks, open_tasks(), normal_stop(), configured_preset(), st, 1);
    CHECK(decision.act == action::continue_work);
    CHECK(decision.feedback.find("definition of done") != std::string::npos);
    std::cout << "[ok] a DoD-only refusal continues too\n";
}

void test_feedback_never_truncates_the_rule() {
    // A very large DoD state and a long open-task list exceed the feedback
    // bound: the task detail is truncated, the blocking rule text and its
    // source id are never cut, and they come first.
    server_standing_orders::standing_orders orders;
    std::string error;
    CHECK(orders.add_source("message:42",
            "Do not stop working and do not generate a final response before all tasks have been completed.",
            &error));
    const auto order = orders.check_final_response(true);
    CHECK(order.blocked);
    server_definition_of_done::gate dod;
    for (int t = 0; t < 64; ++t) {
        std::vector<server_definition_of_done::criterion> criteria;
        for (int c = 0; c < 20; ++c) {
            criteria.push_back({"criterion-" + std::to_string(t) + "-" + std::to_string(c),
                    std::string(200, 'x'), true});
        }
        CHECK(dod.declare("huge-task-" + std::to_string(t), criteria, &error));
    }
    std::string dod_reason;
    CHECK(!dod.can_complete("huge-task-0", dod_reason));
    const auto blocks = collect(order, &dod, dod_reason);
    CHECK(blocks.size() == 2);

    std::vector<std::string> tasks;
    for (int i = 0; i < 100; ++i) {
        tasks.push_back("open-task-" + std::to_string(i) + "-" + std::string(100, 'y'));
    }
    state st;
    const auto decision = evaluate(blocks, tasks, normal_stop(), configured_preset(), st, 1);
    CHECK(decision.act == action::continue_work);
    const std::string & feedback = decision.feedback;
    CHECK(feedback.size() <= size_t(16) * 1024);
    const size_t source = feedback.find("message:42");
    const size_t verbatim = feedback.find("Do not stop working");
    const size_t reason = feedback.find("definition of done");
    const size_t first_task = feedback.find("huge-task-0");
    CHECK(source != std::string::npos);
    CHECK(verbatim != std::string::npos);
    CHECK(reason != std::string::npos);
    CHECK(first_task != std::string::npos);
    // Rule text, source id and DoD reason precede every task detail.
    CHECK(verbatim < first_task);
    CHECK(source < first_task);
    CHECK(reason < first_task);
    CHECK(feedback.find("more open work omitted") != std::string::npos);
    // The tail the model is told to act on is still there.
    CHECK(feedback.find("Continue working now") != std::string::npos);
    std::cout << "[ok] a huge task list never truncates the blocking rule\n";
}

void test_every_final_path_is_covered() {
    // Every final path that can still generate is forced to continue; the
    // empty prompt is the one that cannot and records a path-named stop.
    const auto blocks = blocking_rules();
    const std::vector<final_path> continuable = {
        final_path::ordinary_completion,
        final_path::multi_choice_turn,
        final_path::audio_stream_end,
        final_path::speculative_replay_terminal,
        final_path::orchestration,
    };
    for (const auto path : continuable) {
        state st;
        stop_state stop = normal_stop();
        stop.path = path;
        CHECK(stop.can_continue_generation);
        const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 1);
        CHECK(decision.act == action::continue_work);
        CHECK(decision.feedback.find("Blocking rules") != std::string::npos);
        CHECK(st.continuations == 1);
    }
    CHECK(std::string(final_path_name(final_path::multi_choice_turn)) == "multi_choice_turn");

    state st;
    stop_state stop = normal_stop();
    stop.path = final_path::empty_prompt;
    stop.can_continue_generation = false;
    const auto decision = evaluate(blocks, open_tasks(), stop, configured_preset(), st, 1);
    CHECK(decision.act == action::bounded_stop);
    CHECK(decision.stop_reason == "final_path_without_continuation:empty_prompt");
    CHECK(st.bounded_stops == 1);

    // With no blocking rule the same path is allowed, never an artificial stop.
    state allowed_state;
    const auto allowed = evaluate({}, {}, stop, configured_preset(), allowed_state, 1);
    CHECK(allowed.act == action::allow);
    std::cout << "[ok] every final path is classified: continue or named stop\n";
}

void test_no_blocks_allows() {
    state st;
    const auto decision = evaluate({}, {}, normal_stop(), configured_preset(), st, 1);
    CHECK(decision.act == action::allow);
    CHECK(decision.feedback.empty());
    CHECK(st.continuations == 0);
    CHECK(decision.preset == configured_preset());
    std::cout << "[ok] no blocking rule allows the final response\n";
}

} // namespace

int main() {
    try {
        test_refused_response_continues_without_budget();
        test_preset_is_never_changed();
        test_loop_guard_still_stops();
        test_auto_compact_keeps_oversized_context_working();
        test_configured_budget_exhaustion_is_a_recorded_stop();
        test_continue_until_complete_round_bound();
        test_continue_until_complete_gate_pass_and_scope();
        test_continue_until_complete_no_progress_bound();
        test_feedback_names_rule_tasks_and_criteria();
        test_feedback_never_truncates_the_rule();
        test_every_final_path_is_covered();
        test_dod_only_block();
        test_no_blocks_allows();
        std::cout << "PASS test-final-response-guard checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-final-response-guard checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
