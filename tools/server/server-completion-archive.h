#pragma once

#include "server-memory-archive.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace server_completion_archive {

struct metrics {
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t generated_tokens = 0;

    bool operator==(const metrics & other) const {
        return prompt_tokens == other.prompt_tokens && cached_tokens == other.cached_tokens &&
                generated_tokens == other.generated_tokens;
    }
};

class aggregate {
public:
    explicit aggregate(size_t expected_choices);

    bool add(size_t global_choice_index, metrics value, std::string & error);
    void mark_partial_choice(size_t global_choice_index);
    bool complete() const noexcept;
    size_t expected_choices() const noexcept { return expected_choices_; }
    size_t completed_choices() const noexcept { return metrics_by_choice_.size(); }
    size_t partial_choices() const noexcept { return partial_choices_.size(); }
    server_memory_archive::json receipt_details() const;

private:
    size_t expected_choices_;
    std::map<size_t, metrics> metrics_by_choice_;
    std::map<size_t, bool> partial_choices_;
};

} // namespace server_completion_archive
