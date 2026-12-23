// 1168 effort dial: pure mapping and bounded escalation. No model, no GPU.
#include "server-effort-dial.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_effort_dial;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        level parsed;
        CHECK(parse_level("fast", parsed) && parsed == level::fast);
        CHECK(parse_level("Standard", parsed) && parsed == level::standard);
        CHECK(parse_level("DEEP", parsed) && parsed == level::deep);
        CHECK(parse_level("medium", parsed) && parsed == level::standard);
        CHECK(!parse_level("turbo", parsed));
        CHECK(std::string(level_name(level::deep)) == "deep");

        // One control governs every dimension, monotonically.
        const auto fast = profile_for(level::fast);
        const auto standard = profile_for(level::standard);
        const auto deep = profile_for(level::deep);
        CHECK(fast.reasoning_budget < standard.reasoning_budget && standard.reasoning_budget < deep.reasoning_budget);
        CHECK(fast.draft_n_max < standard.draft_n_max && standard.draft_n_max < deep.draft_n_max);
        CHECK(fast.retrieval_limit < standard.retrieval_limit && standard.retrieval_limit < deep.retrieval_limit);
        CHECK(!fast.verification && standard.verification && deep.verification);

        // The dial can only lower configured ceilings, never raise them.
        limits caps;
        caps.reasoning_cap = 1024;
        caps.draft_base = 2;
        caps.retrieval_base = 3;
        const auto capped = profile_for(level::deep, caps);
        CHECK(capped.reasoning_budget == 1024);
        CHECK(capped.draft_n_max == 2);
        CHECK(capped.retrieval_limit == 3);

        // A low-confidence probe escalates one step, bounded at deep and once.
        CHECK(escalate_if_low_confidence(level::fast, 0.1f, escalation_threshold(level::fast)) == level::standard);
        CHECK(escalate_if_low_confidence(level::standard, 0.1f, escalation_threshold(level::standard)) == level::deep);
        CHECK(escalate_if_low_confidence(level::deep, 0.0f, escalation_threshold(level::deep)) == level::deep);
        CHECK(escalate_if_low_confidence(level::fast, 0.9f, escalation_threshold(level::fast)) == level::fast);
        CHECK(escalate_if_low_confidence(level::fast, 0.0f, escalation_threshold(level::fast), true) == level::fast);
        // Deep probes earlier than standard, and standard earlier than fast.
        CHECK(escalation_threshold(level::deep) > escalation_threshold(level::standard));
        CHECK(escalation_threshold(level::standard) > escalation_threshold(level::fast));

        // 1132 - the dial also owns the soft reasoning landing: a stronger,
        // earlier ramp at higher effort, and it always rides the resolved plan.
        CHECK(fast.reasoning_ramp_strength < standard.reasoning_ramp_strength &&
                standard.reasoning_ramp_strength < deep.reasoning_ramp_strength);
        CHECK(fast.reasoning_ramp_window < standard.reasoning_ramp_window &&
                standard.reasoning_ramp_window < deep.reasoning_ramp_window);
        CHECK(reasoning_ramp_for(level::standard).reasoning_ramp_strength == standard.reasoning_ramp_strength);
        CHECK(plan_execution(level::deep).reasoning_ramp_strength == deep.reasoning_ramp_strength);
        {
            const auto exec = plan_execution(level::fast, {}, 0.0f);
            CHECK(exec.escalated && exec.reasoning_ramp_strength == standard.reasoning_ramp_strength);
        }

        // The dial owns the thinking budget: unconfigured uses the model
        // ceiling, an explicit cap is respected, zero stays zero.
        CHECK(reasoning_budget_for(level::deep, -1) == -1);
        CHECK(reasoning_budget_for(level::fast, -1) == 512);
        CHECK(reasoning_budget_for(level::deep, 1024) == 1024);
        CHECK(reasoning_budget_for(level::fast, 0) == 0);
        CHECK(reasoning_budget_for(level::deep, 32768) == 32768);
        CHECK(reasoning_budget_for(level::standard, 32768) == 2048);
        {
            limits large;
            large.reasoning_cap = 32768;
            large.draft_base = 24;
            large.retrieval_base = 32;
            const auto full = plan_execution(level::deep, large);
            CHECK(full.reasoning_budget == 32768);
            CHECK(full.draft_n_max == 24 && full.retrieval_limit == 32);
        }

        // The unified executor resolves every dimension in one plan and is
        // exactly the profile of the chosen (possibly escalated) level.
        for (const level lv : {level::fast, level::standard, level::deep}) {
            const auto exec = plan_execution(lv);
            const auto prof = profile_for(lv);
            CHECK(!exec.escalated && exec.chosen == lv);
            CHECK(exec.reasoning_budget == prof.reasoning_budget);
            CHECK(exec.draft_n_max == prof.draft_n_max);
            CHECK(exec.retrieval_limit == prof.retrieval_limit);
            CHECK(exec.verification == prof.verification);
        }
        // An empty first retrieval escalates one step and re-resolves all
        // dimensions; deep cannot escalate and an already escalated request
        // is stable.
        {
            const auto exec = plan_execution(level::fast, {}, 0.0f);
            CHECK(exec.escalated && exec.chosen == level::standard);
            CHECK(exec.retrieval_limit == profile_for(level::standard).retrieval_limit);
            CHECK(exec.verification);
        }
        CHECK(!plan_execution(level::deep, {}, 0.0f).escalated);
        CHECK(!plan_execution(level::fast, {}, 0.0f, true).escalated);
        // Ceilings still bind through the executor.
        {
            limits c;
            c.reasoning_cap = 100;
            c.draft_base = 1;
            c.retrieval_base = 2;
            const auto exec = plan_execution(level::deep, c);
            CHECK(exec.reasoning_budget == 100 && exec.draft_n_max == 1 && exec.retrieval_limit == 2);
        }
        // 1168 - the verification dimension gates optional probes only. The
        // consumer reads the resolved bundle, not the level. With no probe
        // configured nothing runs; without an explicit effort request the
        // configured probe behavior is preserved; an explicit fast request
        // disables it and standard/deep keep it.
        const auto fast_plan = plan_execution(level::fast);
        const auto standard_plan = plan_execution(level::standard);
        const auto deep_plan = plan_execution(level::deep);
        CHECK(!optional_probe_enabled(false, fast_plan, false));
        CHECK(!optional_probe_enabled(true, deep_plan, false));
        CHECK(optional_probe_enabled(false, fast_plan, true));
        CHECK(optional_probe_enabled(false, standard_plan, true));
        CHECK(!optional_probe_enabled(true, fast_plan, true));
        CHECK(optional_probe_enabled(true, standard_plan, true));
        CHECK(optional_probe_enabled(true, deep_plan, true));
        // The sample cap is part of the bundle: a zero cap turns the probe off.
        {
            limits no_samples;
            no_samples.verification_samples = 0;
            const auto p = plan_execution(level::deep, no_samples);
            CHECK(p.verification && p.verification_samples == 0);
            CHECK(!optional_probe_enabled(true, p, true));
        }

        // 1168 - every level resolves to one valid bundle, monotone in cost.
        {
            const auto plans = {plan_execution(level::fast), plan_execution(level::standard), plan_execution(level::deep)};
            int prev_budget = -2, prev_draft = -1, prev_samples = -1;
            size_t prev_retrieval = 0;
            bool prev_verification = false;
            for (const auto & plan : plans) {
                CHECK(plan.reasoning_budget >= 0);
                CHECK(plan.draft_n_max >= 0);
                CHECK(plan.retrieval_limit >= 1);
                CHECK(plan.verification_samples >= 0);
                CHECK(plan.verification || plan.verification_samples == 0);
                CHECK(plan.reasoning_budget >= prev_budget);
                CHECK(plan.draft_n_max >= prev_draft);
                CHECK(plan.retrieval_limit >= prev_retrieval);
                CHECK(plan.verification_samples >= prev_samples);
                CHECK(plan.verification >= prev_verification);
                prev_budget = plan.reasoning_budget;
                prev_draft = plan.draft_n_max;
                prev_retrieval = plan.retrieval_limit;
                prev_samples = plan.verification_samples;
                prev_verification = plan.verification;
            }
        }
        // Clamps hold at both extremes.
        {
            limits zero;
            zero.reasoning_cap = 0;
            zero.draft_base = 0;
            zero.retrieval_base = 0;
            zero.verification_samples = 0;
            for (const level lv : {level::fast, level::standard, level::deep}) {
                const auto plan = plan_execution(lv, zero);
                CHECK(plan.reasoning_budget == 0);
                CHECK(plan.draft_n_max == 0);
                CHECK(plan.retrieval_limit == 1);
                CHECK(plan.verification_samples == 0);
            }
            limits huge;
            huge.reasoning_cap = 65536;
            huge.draft_base = 64;
            huge.retrieval_base = 128;
            huge.verification_samples = 7;
            const auto deep_huge = plan_execution(level::deep, huge);
            CHECK(deep_huge.reasoning_budget == 65536);
            CHECK(deep_huge.draft_n_max == 64);
            CHECK(deep_huge.retrieval_limit == 128);
            CHECK(deep_huge.verification_samples == 7);
            const auto fast_huge = plan_execution(level::fast, huge);
            CHECK(fast_huge.reasoning_budget == 512);
            CHECK(fast_huge.draft_n_max == 2);
            CHECK(fast_huge.retrieval_limit == 4);
            CHECK(fast_huge.verification_samples == 0);
        }
        // An unknown level name is refused by the one-step resolver.
        {
            request_execution out;
            CHECK(!plan_execution_named("turbo", out));
            CHECK(!plan_execution_named("", out));
            CHECK(plan_execution_named("standard", out) && out.chosen == level::standard);
        }
        // The default bundle is exactly today's behavior.
        {
            const auto plan = plan_execution(level::standard);
            CHECK(plan.reasoning_budget == 2048);
            CHECK(plan.draft_n_max == 4);
            CHECK(plan.retrieval_limit == 8);
            CHECK(plan.verification);
            CHECK(plan.verification_samples == 1); // the probe runs once, as before
            CHECK(reasoning_budget_for(level::standard, 8192) == plan.reasoning_budget);
        }

        // 1168 - one request resolution feeds every consumer view. At the
        // default level each view equals the consumer's previous derivation
        // (with its own cap) and no view resolves the level again.
        {
            detail::resolution_count() = 0;
            const auto bundle = plan_execution(level::standard);
            CHECK(detail::resolution_count() == 1);
            limits reasoning_caps; reasoning_caps.reasoning_cap = 8192;
            limits draft_caps;     draft_caps.draft_base = 8;
            limits retrieval_caps; retrieval_caps.retrieval_base = 8;
            CHECK(consumed_reasoning_budget(bundle) ==
                    plan_execution(level::standard, reasoning_caps).reasoning_budget);
            CHECK(consumed_draft_n_max(bundle, 8) ==
                    plan_execution(level::standard, draft_caps).draft_n_max);
            CHECK(consumed_retrieval_limit(bundle, true, 8) ==
                    plan_execution(level::standard, retrieval_caps).retrieval_limit);
            CHECK(consumed_retrieval_limit(bundle, false, 8) == 8);
            float strength = 0.0f; int window = 0;
            consumed_reasoning_ramp(bundle, strength, window);
            CHECK(strength == bundle.reasoning_ramp_strength && window == bundle.reasoning_ramp_window);
            // The bundle plus the three comparison derivations: no consumer
            // view added a resolution of its own.
            CHECK(detail::resolution_count() == 4);
        }
        // A changed cap propagates to the bundle every consumer reads.
        {
            limits caps;
            caps.verification_samples = 5;
            caps.draft_base = 2;
            caps.retrieval_base = 3;
            const auto deep_capped = plan_execution(level::deep, caps);
            CHECK(deep_capped.verification_samples == 5); // deep is every ceiling
            CHECK(consumed_draft_n_max(deep_capped, 8) == 2);
            CHECK(consumed_retrieval_limit(deep_capped, true, 8) == 3);
            CHECK(consumed_draft_n_max(deep_capped, 1) == 1); // the slot still bounds the width
        }

        std::cout << "PASS effort_dial checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL effort_dial checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
