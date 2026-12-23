#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace server_context_budget {

// Match the generation schema aliases before deriving a prompt-fit budget.
// The fixed early-compaction reserve below remains independent of this limit.
template<class Json>
inline int64_t requested_output_tokens(const Json & request, int64_t default_tokens) {
    for (const char * key : {"n_predict", "max_completion_tokens", "max_tokens"}) {
        if (!request.is_object() || !request.contains(key)) continue;
        const auto & value=request.at(key);
        if (!value.is_number_integer()) throw std::invalid_argument("completion token limit must be an integer");
        const auto encoded=value.dump();
        size_t consumed=0;
        const auto tokens=std::stoll(encoded,&consumed);
        if(consumed!=encoded.size())throw std::invalid_argument("invalid completion token limit");
        return tokens;
    }
    return default_tokens;
}

enum class compaction_trigger {
    none,
    context_85_percent,
    output_reserve,
    context_overflow,
};

// Choose the earliest configured context boundary. The 85% boundary rounds up
// so a prompt cannot cross the requested percentage without triggering. The
// output boundary fires only when the remaining capacity is strictly less
// than the allowance, matching the runtime's documented output reserve.
inline compaction_trigger trigger_for_prompt(
        const size_t prompt_tokens,
        const size_t context_tokens,
        const size_t requested_output_tokens) noexcept {
    if (context_tokens == 0) return compaction_trigger::none;
    if (prompt_tokens > context_tokens) return compaction_trigger::context_overflow;

    const size_t output_allowance_tokens = std::max<size_t>(32768, requested_output_tokens);
    const size_t percent_threshold = context_tokens / 100 * 85 +
            ((context_tokens % 100) * 85 + 99) / 100;
    const size_t output_threshold = context_tokens > output_allowance_tokens
            ? context_tokens - output_allowance_tokens + 1
            : 0;

    if (percent_threshold <= output_threshold) {
        return prompt_tokens >= percent_threshold
                ? compaction_trigger::context_85_percent : compaction_trigger::none;
    }
    return prompt_tokens >= output_threshold
            ? compaction_trigger::output_reserve : compaction_trigger::none;
}

inline const char * trigger_name(const compaction_trigger trigger) noexcept {
    switch (trigger) {
        case compaction_trigger::context_85_percent: return "context_85_percent";
        case compaction_trigger::output_reserve: return "output_reserve";
        case compaction_trigger::context_overflow: return "context_overflow";
        case compaction_trigger::none: return "none";
    }
    return "none";
}

} // namespace server_context_budget
