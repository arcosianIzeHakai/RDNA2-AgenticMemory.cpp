// 1132 - own thinking budget: the soft landing ramp.
//
// As the reasoning budget runs out, the budget sampler adds a quadratic logit
// bonus to the token that opens the end-of-thinking sequence. The bonus is
// consumed by generation control (the sampler runs before the chain), never
// applies outside the counting state, and is zero when the ramp is disabled.
#include "reasoning-budget.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("reasoning ramp assertion failed"); } } while (0)

int main() {
    try {
        const std::vector<llama_token> start = {100};
        const std::vector<llama_tokens> end = {{101}, {103, 104}};
        const std::vector<llama_token> forced = {102, 101};

        auto * sampler = common_reasoning_budget_init(nullptr, {start}, end, forced, 10, REASONING_BUDGET_IDLE);
        common_reasoning_budget_set_ramp(sampler, 4.0f, 5);

        auto logit_of = [&](llama_token token) {
            std::vector<llama_token_data> cur;
            for (llama_token i = 0; i <= 110; ++i) cur.emplace_back(llama_token_data{i, 0.0f, 0.0f});
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(sampler, &cur_p);
            for (const auto & candidate : cur) {
                if (candidate.id == token) return candidate.logit;
            }
            return 0.0f;
        };

        // IDLE: no bias, even inside the window.
        CHECK(logit_of(101) == 0.0f);
        llama_sampler_accept(sampler, 100); // COUNTING, remaining = 10
        CHECK(logit_of(101) == 0.0f);       // outside the window
        for (int i = 0; i < 5; ++i) llama_sampler_accept(sampler, 50); // remaining = 5
        CHECK(logit_of(101) == 0.0f);       // the window starts below 5 remaining
        llama_sampler_accept(sampler, 50);  // remaining = 4
        const float early = logit_of(101);
        CHECK(early > 0.0f);
        CHECK(logit_of(103) == early);      // opener of the second end sequence
        CHECK(logit_of(102) == 0.0f);       // non-opener untouched
        CHECK(logit_of(50) == 0.0f);        // ordinary token untouched
        CHECK(std::fabs(common_reasoning_budget_current_bias(sampler) - early) < 1e-6f);

        for (int i = 0; i < 3; ++i) llama_sampler_accept(sampler, 50); // remaining = 1
        const float late = logit_of(101);
        CHECK(late > early); // the ramp is quadratic
        CHECK(late <= 4.0f);  // never above the configured strength

        // Natural end: DONE, no bias.
        llama_sampler_accept(sampler, 101);
        CHECK(common_reasoning_budget_get_state(sampler) == REASONING_BUDGET_DONE);
        CHECK(logit_of(101) == 0.0f);

        // A disabled ramp never touches the logits.
        common_reasoning_budget_set_ramp(sampler, 0.0f, 5);
        llama_sampler_accept(sampler, 100); // re-arm
        for (int i = 0; i < 8; ++i) llama_sampler_accept(sampler, 50);
        CHECK(logit_of(101) == 0.0f);

        // A clone carries the ramp configuration and the remaining budget.
        common_reasoning_budget_set_ramp(sampler, 2.0f, 8);
        auto * clone = llama_sampler_clone(sampler);
        std::vector<llama_token_data> cur;
        for (llama_token i = 0; i <= 110; ++i) cur.emplace_back(llama_token_data{i, 0.0f, 0.0f});
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(clone, &cur_p);
        float clone_bias = 0.0f;
        for (const auto & candidate : cur) {
            if (candidate.id == 101) clone_bias = candidate.logit;
        }
        CHECK(clone_bias > 0.0f);
        CHECK(std::fabs(clone_bias - common_reasoning_budget_current_bias(clone)) < 1e-6f);
        llama_sampler_free(clone);

        llama_sampler_free(sampler);
        std::printf("PASS reasoning_ramp checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL reasoning_ramp checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
