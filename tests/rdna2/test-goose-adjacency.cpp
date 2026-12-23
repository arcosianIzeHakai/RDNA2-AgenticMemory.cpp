// Component test for the Goose context-matched adjacency table.
//
// The table is fed a history with a known repeated pattern and must:
//   * propose the real continuation as its most frequent candidate,
//   * report the measured frequency as the expected accept rate,
//   * build a deep spine for a strongly repeated context,
//   * stay bounded when the history exceeds its capacity.
#include "server-speculative-extensions.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace server_speculative_ext;

    // A repeated context: "1 2 3 4" is followed by "5 6" four times and by 7 once.
    std::vector<int32_t> history;
    for (int repeat = 0; repeat < 4; ++repeat) {
        for (const int32_t token : {1, 2, 3, 4, 5, 6}) history.push_back(token);
    }
    history.insert(history.end(), {1, 2, 3, 4, 7});

    goose::adjacency_table table(1024, 4);
    table.observe(history);
    require(table.size() > 0, "the adjacency table recorded nothing");

    const std::vector<int32_t> context = {0, 1, 2, 3, 4};
    const auto goose_candidates = table.propose(context, 4, 8);
    std::vector<DraftCandidate> candidates;
    for (const auto & gc : goose_candidates) {
        DraftCandidate dc;
        dc.source = DraftSource::NeuralNgram;
        dc.tokens = gc.tokens;
        dc.token_probs = gc.token_probs;
        dc.expected_accept_rate = gc.expected_accept_rate;
        candidates.push_back(std::move(dc));
    }
    require(!candidates.empty(), "no candidates were proposed for a known context");

    // The most frequent continuation is 5, with the measured ratio 4/5.
    require(candidates.front().tokens.front() == 5, "the most frequent continuation was not first");
    const double expected = 4.0 / 5.0;
    require(std::fabs(candidates.front().expected_accept_rate - expected) < 1e-9,
            "the expected accept rate is not the measured frequency ratio");

    // The spine continues through 6 because that chain is the most frequent.
    require(candidates.front().tokens.size() >= 2 && candidates.front().tokens[1] == 6,
            "the spine did not follow the most frequent chain");
    std::printf("[MEASURED] top candidate: len=%zu accept=%.3f tokens:", candidates.front().tokens.size(),
            candidates.front().expected_accept_rate);
    for (const int32_t token : candidates.front().tokens) std::printf(" %d", token);
    std::printf("\n");

    // The alternative continuation 7 is present as a lower-confidence branch.
    bool has_seven = false;
    for (const auto & candidate : candidates) {
        if (!candidate.tokens.empty() && candidate.tokens.front() == 7) {
            has_seven = true;
            require(candidate.expected_accept_rate < candidates.front().expected_accept_rate,
                    "the rare branch has no lower confidence");
        }
    }
    require(has_seven, "the alternative continuation was not proposed as a branch");

    // The anisotropic planner consumes the candidates.
    const auto plan = anisotropic_tree_planner{}.build_tree(candidates);
    require(!plan.nodes.empty(), "the anisotropic planner produced no tree nodes");
    std::printf("[MEASURED] tree nodes=%zu best_accept=%.3f crossover=%.3f\n", plan.nodes.size(),
            plan.best_expected_accept_rate, plan.crossover_threshold);

    // Boundedness: with capacity 16, the table never exceeds 16 contexts.
    goose::adjacency_table bounded(16, 2);
    std::vector<int32_t> long_history;
    for (int32_t i = 0; i < 1000; ++i) long_history.push_back(i);
    bounded.observe(long_history);
    std::printf("[MEASURED] bounded table size=%zu (cap 16)\n", bounded.size());
    require(bounded.size() <= 16, "the adjacency table exceeded its capacity");

    std::printf("[PASS] goose adjacency drafting: measured frequency, spine, branches and boundedness\n");

    // ------------------------------------------------------------------
    // WhiFlash token-level cross-paradigm routing
    // ------------------------------------------------------------------
    whiflash_controller controller;
    // The diffusion drafter is clearly better for the first tokens.
    for (int i = 0; i < 5; ++i) {
        const auto decision = controller.route(0.30, 0.90);
        require(decision.chosen == DraftParadigm::Diffusion, "WhiFlash did not route to the diffusion drafter");
    }
    // A near-tie must not flip the choice (hysteresis).
    const auto near_tie = controller.route(0.52, 0.50);
    require(near_tie.chosen == DraftParadigm::Diffusion, "WhiFlash oscillated on a near-tie");
    require(near_tie.reason.find("hysteresis") != std::string::npos, "WhiFlash did not report hysteresis");
    // A clear autoregressive win switches.
    const auto clear_ar = controller.route(0.95, 0.20);
    require(clear_ar.chosen == DraftParadigm::Autoregressive && clear_ar.switched,
            "WhiFlash did not switch on a clear autoregressive win");
    // An unavailable drafter is never chosen.
    const auto only_ar = controller.route(0.10, 1.0, true, false);
    require(only_ar.chosen == DraftParadigm::Autoregressive, "WhiFlash chose an unavailable diffusion drafter");
    std::printf("[MEASURED] whiflash: ar_tokens=%zu diffusion_tokens=%zu switches=%zu\n",
            controller.ar_tokens(), controller.diffusion_tokens(), controller.switches());

    std::printf("[PASS] whiflash routing: per-token choice, hysteresis, availability and counters\n");

    // ------------------------------------------------------------------
    // Nexus: cost model + phase-specific scheduling
    // ------------------------------------------------------------------
    nexus_cost_model model;
    model.total_sms = 64;
    model.prefill_ms_per_token_per_sm = 0.0005;
    model.decode_ms_per_token_per_sm  = 0.002;
    model.decode_base_ms             = 1.0;

    // The estimates must fall as the SM share grows.
    require(model.estimate_prefill_ms(1000, 16) > model.estimate_prefill_ms(1000, 32),
            "the Nexus prefill estimate does not decrease with more SMs");
    require(model.estimate_decode_ms(100, 8) > model.estimate_decode_ms(100, 16),
            "the Nexus decode estimate does not decrease with more SMs");

    // The split solver respects the decode deadline and balances the phases.
    const auto split = model.solve_split(2000, 200, 4.0);
    require(split.deadline_met, "the Nexus split solver found no allocation within the deadline");
    require(split.decode_ms <= 4.0, "the Nexus split violated the decode deadline");
    require(split.prefill_sms > 0 && split.prefill_sms < 64, "the Nexus split is not a real partition");
    std::printf("[MEASURED] nexus split: prefill_sms=%u prefill_ms=%.3f decode_ms=%.3f\n",
            split.prefill_sms, split.prefill_ms, split.decode_ms);

    nexus_scheduler scheduler(model);
    scheduler.enqueue({0, 400, 0, 0});
    scheduler.enqueue({0, 100, 0, 0});
    scheduler.enqueue({0, 250, 0, 0});
    const auto prefill = scheduler.next_prefill(3);
    require(prefill.size() == 3, "the Nexus prefill scheduler returned the wrong count");
    // Shortest prompt first: the request with 100 tokens was enqueued second.
    require(prefill.front() == 2, "the Nexus prefill scheduler did not order shortest-prompt-first");
    require(scheduler.mark_prefilled(prefill.front()), "the Nexus scheduler could not move a request to decode");
    const auto decode_order = scheduler.next_decode(4);
    require(decode_order.size() == 1 && decode_order.front() == prefill.front(),
            "the Nexus decode scheduler is not serving the prefilled request");
    require(scheduler.mark_decoded(decode_order.front()), "the Nexus scheduler could not retire a request");
    require(scheduler.decode_queue_size() == 0, "the Nexus decode queue was not drained");
    std::printf("[MEASURED] nexus prefill order: %llu %llu %llu\n",
            (unsigned long long) prefill[0], (unsigned long long) prefill[1], (unsigned long long) prefill[2]);

    std::printf("[PASS] nexus disaggregation: SM cost model, balanced split, SPF prefill and FCFS decode\n");

    // ------------------------------------------------------------------
    // FLy two-tier gate
    // ------------------------------------------------------------------
    {
        // Disabled by default: only exact matches pass.
        fly_gate off;
        require(!off.is_enabled(), "the FLy gate must be disabled by default");
        FlyPosition mismatch;
        mismatch.draft_token = 10; mismatch.target_top1 = 11;
        mismatch.logprob_target_top1 = -0.1; mismatch.logprob_draft = -0.2;
        mismatch.entropy_nats = 3.0;
        require(off.evaluate(mismatch).result == FlyVerdict::Reject, "a disabled FLy gate accepted a mismatch");
        FlyPosition exact;
        exact.draft_token = 11; exact.target_top1 = 11;
        require(off.evaluate(exact).result == FlyVerdict::Accept, "the FLy gate rejected an exact match");
    }

    {
        FlyConfig cfg;
        cfg.enabled = true;
        cfg.tau = 0.30;
        cfg.deferred_window = 3;
        cfg.entropy_gate_nats = 1.0;
        fly_gate gate(cfg);

        // Soft distribution, small dlogP -> provisional accept.
        FlyPosition soft;
        soft.draft_token = 10; soft.target_top1 = 11;
        soft.logprob_target_top1 = -0.05; soft.logprob_draft = -0.20; // dlogP = 0.15
        soft.entropy_nats = 3.0;
        const auto loose = gate.evaluate(soft);
        require(loose.result == FlyVerdict::LooseAccept && loose.deferred,
                "the FLy gate did not provisionally accept a soft, close mismatch");
        require(gate.pending() == 1, "the provisional accept was not tracked");

        // Window expires without re-convergence -> rollback.
        uint32_t rolled = 0;
        for (int i = 0; i < 3; ++i) rolled = gate.observe_following(99);
        require(rolled == 1 && gate.rollbacks() == 1, "the FLy deferred window did not roll back");

        // Re-convergence within the window -> confirmed, no rollback.
        gate.evaluate(soft);
        require(gate.observe_following(10) == 0, "a re-converged loose accept was rolled back");
        require(gate.confirms() == 1, "the re-converged loose accept was not confirmed");

        // Sharp distribution -> entropy gate closed.
        FlyPosition sharp = soft;
        sharp.entropy_nats = 0.2;
        const auto gated = gate.evaluate(sharp);
        require(gated.result == FlyVerdict::Reject && !gated.entropy_gate_open,
                "the FLy entropy gate did not reject a nearly deterministic mismatch");

        // Big dlogP -> rejected even when soft.
        FlyPosition far = soft;
        far.logprob_draft = -0.60; // dlogP = 0.55
        require(gate.evaluate(far).result == FlyVerdict::Reject, "the FLy dlogP threshold did not reject");

        // Control-sensitive token -> never loosely accepted.
        FlyPosition control = soft;
        control.is_protected = true;
        require(gate.evaluate(control).result == FlyVerdict::Reject,
                "the FLy gate loosely accepted a control-sensitive token");

        std::printf("[MEASURED] fly: loose_accepts=%zu confirms=%zu rollbacks=%zu\n",
                gate.loose_accepts(), gate.confirms(), gate.rollbacks());
    }

    std::printf("[PASS] fly gate: entropy tier, dlogP tier, deferred window with rollback, control protection\n");
    return 0;
}
