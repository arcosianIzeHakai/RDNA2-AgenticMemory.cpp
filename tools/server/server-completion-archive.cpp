#include "server-completion-archive.h"

#include <limits>
#include <stdexcept>

namespace server_completion_archive {

aggregate::aggregate(size_t expected_choices) : expected_choices_(expected_choices) {
    if (expected_choices_ == 0) throw std::invalid_argument("completion archive needs at least one expected choice");
}

bool aggregate::add(size_t global_choice_index, metrics value, std::string & error) {
    if (global_choice_index >= expected_choices_) {
        error = "completion archive choice index exceeds the request's expected count";
        return false;
    }
    if (value.prompt_tokens < 0 || value.cached_tokens < 0 || value.generated_tokens < 0 ||
            value.cached_tokens > value.prompt_tokens) {
        error = "completion archive metrics are invalid";
        return false;
    }
    const auto existing = metrics_by_choice_.find(global_choice_index);
    if (existing != metrics_by_choice_.end()) {
        if (existing->second == value) return true;
        error = "completion archive choice was reported with conflicting metrics";
        return false;
    }
    metrics_by_choice_.emplace(global_choice_index, value);
    partial_choices_.erase(global_choice_index);
    return true;
}

void aggregate::mark_partial_choice(size_t global_choice_index) {
    if (global_choice_index >= expected_choices_ || metrics_by_choice_.count(global_choice_index)) return;
    partial_choices_.emplace(global_choice_index, true);
}

bool aggregate::complete() const noexcept {
    return metrics_by_choice_.size() == expected_choices_;
}

server_memory_archive::json aggregate::receipt_details() const {
    using server_memory_archive::json;
    if (!complete()) throw std::logic_error("completion receipt requested before all expected choices completed");
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t generated_tokens = 0;
    int64_t reprocessed_tokens = 0;
    for (const auto & item : metrics_by_choice_) {
        const auto & value = item.second;
        if (prompt_tokens > std::numeric_limits<int64_t>::max() - value.prompt_tokens ||
                cached_tokens > std::numeric_limits<int64_t>::max() - value.cached_tokens ||
                generated_tokens > std::numeric_limits<int64_t>::max() - value.generated_tokens ||
                reprocessed_tokens > std::numeric_limits<int64_t>::max() - (value.prompt_tokens - value.cached_tokens)) {
            throw std::overflow_error("aggregated completion metrics overflow");
        }
        prompt_tokens += value.prompt_tokens;
        cached_tokens += value.cached_tokens;
        generated_tokens += value.generated_tokens;
        reprocessed_tokens += value.prompt_tokens - value.cached_tokens;
    }
    return { {"prompt_tokens", prompt_tokens}, {"cached_tokens", cached_tokens},
        {"cache_n_after", cached_tokens}, {"reprocessed_tokens", reprocessed_tokens},
        {"generated_tokens", generated_tokens}, {"choice_count", expected_choices_} };
}

} // namespace server_completion_archive
