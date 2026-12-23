#pragma once

#include "common/chat.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace server_archive_stream_state {

enum class tool_classification { owned, external, unclassified };

struct usage_metrics {
    uint64_t prompt_tokens = 0;
    uint64_t cached_prompt_tokens = 0;
    uint64_t generated_tokens = 0;

    bool operator==(const usage_metrics & other) const {
        return prompt_tokens == other.prompt_tokens &&
                cached_prompt_tokens == other.cached_prompt_tokens &&
                generated_tokens == other.generated_tokens;
    }
};

struct decision {
    bool needs_internal_tools = false;
    bool choice_complete = false;
    std::vector<common_chat_tool_call> raw_owned_calls;
    std::vector<common_chat_tool_call> external_calls;
};

struct partial_delta {
    std::string content_delta;
    std::string reasoning_delta;
    std::string refusal_delta;
    size_t tool_call_index = std::string::npos;
    common_chat_tool_call tool_call_delta;
};

class controller {
public:
    static constexpr size_t DEFAULT_MAX_PAYLOAD_BYTES = 32u * 1024u * 1024u;

    explicit controller(size_t expected_choices, size_t max_rounds = 12,
            size_t max_calls_per_round = 8,
            size_t max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES);

    bool accept_native_final(size_t choice_index, size_t round,
            const common_chat_msg & message, const usage_metrics & usage,
            decision & result, std::string & error);

    bool begin_internal_dispatch(size_t choice_index, size_t round,
            std::vector<common_chat_tool_call> & calls, std::string & error);

    // The caller may acknowledge only after both the dispatch result and its
    // follow-up projection have been durably stored for this exact choice/round.
    bool acknowledge_durable(size_t choice_index, size_t round,
            const std::string & durable_receipt_id, const std::string & progress_key,
            std::string & error);

    bool can_continue(size_t choice_index, size_t next_round) const;
    bool progress_stalled(size_t choice_index) const noexcept;
    void stop() noexcept { stopped_ = true; }
    bool stopped() const noexcept { return stopped_; }

    std::vector<partial_delta> visible_partial_diffs(size_t choice_index, size_t round,
            const std::vector<partial_delta> & diffs,
            const std::function<tool_classification(const std::string &)> & classify_tool) const;

    bool total_usage(usage_metrics & result, std::string & error) const;
    bool choice_usage(size_t choice_index, usage_metrics & result) const;
    size_t captured_bytes() const noexcept { return captured_bytes_; }
    size_t expected_choices() const noexcept { return expected_choices_; }
    size_t max_rounds() const noexcept { return max_rounds_; }

private:
    struct round_state {
        common_chat_msg message;
        usage_metrics usage;
        bool needs_internal_tools = false;
        bool dispatch_started = false;
        std::string durable_receipt_id;
        size_t retained_bytes = 0;
    };
    struct retry_proof {
        size_t round = 0;
        common_chat_msg message;
        usage_metrics usage;
        std::string durable_receipt_id;
        std::string progress_key;
        size_t payload_bytes = 0;
    };
    struct choice_state {
        size_t next_round = 0;
        size_t base_bytes = 0;
        std::optional<round_state> pending;
        std::optional<retry_proof> prior_ack;
        std::vector<std::string> progress_keys;
        usage_metrics total_usage;
        bool stalled = false;
    };

    static bool same_message(const common_chat_msg & lhs, const common_chat_msg & rhs);
    static bool payload_bytes(const common_chat_msg & message, size_t & result);
    bool can_start_round(size_t choice_index, size_t round) const;
    static bool valid_progress_key(const std::string & key);
    static bool key_cycle_stalled(const std::vector<std::string> & keys);
    static void make_decision(const common_chat_msg & message, decision & result);

    size_t expected_choices_;
    size_t max_rounds_;
    size_t max_calls_per_round_;
    size_t max_payload_bytes_;
    size_t captured_bytes_ = 0;
    usage_metrics total_usage_;
    bool stopped_ = false;
    std::map<size_t, choice_state> choices_;
};

} // namespace server_archive_stream_state
