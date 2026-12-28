#include "server-archive-stream-state.h"

#include "server-memory-archive.h"
#include "server-runtime-hub.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace server_archive_stream_state {

controller::controller(size_t expected_choices, size_t max_rounds,
        size_t max_calls_per_round, size_t max_payload_bytes)
        : expected_choices_(expected_choices), max_rounds_(max_rounds),
          max_calls_per_round_(max_calls_per_round), max_payload_bytes_(max_payload_bytes) {}

bool controller::same_message(const common_chat_msg & lhs, const common_chat_msg & rhs) {
    return lhs.role == rhs.role && lhs.content == rhs.content &&
            lhs.content_parts == rhs.content_parts && lhs.tool_calls == rhs.tool_calls &&
            lhs.reasoning_content == rhs.reasoning_content && lhs.tool_name == rhs.tool_name &&
            lhs.tool_call_id == rhs.tool_call_id && lhs.extra_json == rhs.extra_json;
}

bool controller::payload_bytes(const common_chat_msg & message, size_t & result) {
    result = 0;
    auto add = [&](size_t n) {
        if (n > std::numeric_limits<size_t>::max() - result) return false;
        result += n;
        return true;
    };
    auto add_objects = [&](size_t count, size_t object_size) {
        if (object_size && count > std::numeric_limits<size_t>::max() / object_size) return false;
        return add(count * object_size);
    };
    constexpr size_t map_node_allowance = sizeof(size_t) + 4 * sizeof(void *);
    if (!add(sizeof(round_state)) || !add(sizeof(common_chat_msg)) || !add(map_node_allowance)) return false;
    if (!add(message.role.size()) || !add(message.content.size()) ||
            !add(message.reasoning_content.size()) || !add(message.tool_name.size()) ||
            !add(message.tool_call_id.size()) || !add(message.extra_json.size())) return false;
    if (!add_objects(message.content_parts.size(), sizeof(decltype(message.content_parts)::value_type))) return false;
    for (const auto & part : message.content_parts) {
        if (!add(part.type.size()) || !add(part.text.size()) || !add(part.name.size())) return false;
    }
    if (!add_objects(message.tool_calls.size(), sizeof(decltype(message.tool_calls)::value_type))) return false;
    for (const auto & call : message.tool_calls) {
        if (!add(call.name.size()) || !add(call.arguments.size()) || !add(call.id.size())) return false;
    }
    return true;
}

bool controller::can_start_round(size_t choice_index, size_t round) const {
    if (stopped_ || choice_index >= expected_choices_ ||
            (max_rounds_ != 0 && round >= max_rounds_)) return false;
    const auto found = choices_.find(choice_index);
    if (found == choices_.end()) return round == 0;
    const auto & choice = found->second;
    if (choice.stalled || choice.pending || round != choice.next_round) return false;
    return round == 0 || (choice.prior_ack && choice.prior_ack->round + 1 == round);
}

bool controller::valid_progress_key(const std::string & key) {
    if (key.size() != 64) return false;
    for (const char ch : key) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

bool controller::key_cycle_stalled(const std::vector<std::string> & keys) {
    for (size_t period = 1; period <= 4; ++period) {
        if (keys.size() < period * 4) continue;
        const size_t begin = keys.size() - period * 4;
        bool repeats = true;
        for (size_t i = period; i < period * 4 && repeats; ++i) {
            repeats = keys[begin + i] == keys[begin + (i % period)];
        }
        if (repeats) return true;
    }
    return false;
}

void controller::make_decision(const common_chat_msg & message, decision & result) {
    result = {};
    for (const auto & call : message.tool_calls) {
        if (server_runtime_hub::RuntimeHub::is_runtime_owned_tool(call.name)) result.raw_owned_calls.push_back(call);
        else result.external_calls.push_back(call);
    }
    result.needs_internal_tools = !result.raw_owned_calls.empty();
    result.choice_complete = !result.needs_internal_tools;
}

bool controller::accept_native_final(size_t choice_index, size_t round,
        const common_chat_msg & message, const usage_metrics & usage,
        decision & result, std::string & error) {
    error.clear();
    if (choice_index >= expected_choices_) {
        error = "archive stream choice index is outside the declared choice count";
        return false;
    }
    if (round == std::numeric_limits<size_t>::max()) {
        error = "archive stream round index overflow";
        return false;
    }
    auto existing = choices_.find(choice_index);
    if (existing != choices_.end()) {
        auto & choice = existing->second;
        if (choice.pending && round == choice.next_round) {
            if (!same_message(choice.pending->message, message) || !(choice.pending->usage == usage)) {
                error = "conflicting native final retry for an already accepted choice and round";
                return false;
            }
            make_decision(choice.pending->message, result);
            return true;
        }
        if (choice.prior_ack && round == choice.prior_ack->round) {
            if (!same_message(choice.prior_ack->message, message) || !(choice.prior_ack->usage == usage)) {
                error = "conflicting retry for the most recently acknowledged native final";
                return false;
            }
            make_decision(choice.prior_ack->message, result);
            return true;
        }
    }
    if (usage.cached_prompt_tokens > usage.prompt_tokens) {
        error = "cached prompt-token usage exceeds total prompt-token usage";
        return false;
    }
    if (!can_start_round(choice_index, round)) {
        error = stopped_ ? "archive stream is stopped" :
                "choice round is stale, stalled, or not authorized by a durable prior dispatch and projection";
        return false;
    }
    if (max_calls_per_round_ != 0 && message.tool_calls.size() > max_calls_per_round_) {
        error = "native final exceeds the per-round tool-call limit";
        return false;
    }
    size_t bytes = 0;
    if (!payload_bytes(message, bytes)) {
        error = "native final retained-payload size overflow";
        return false;
    }
    const bool new_choice = existing == choices_.end();
    size_t choice_base = 0;
    if (new_choice) {
        constexpr size_t choice_node_allowance = sizeof(size_t) + 4 * sizeof(void *);
        constexpr size_t key_window_storage = 16 * sizeof(std::string);
        choice_base = sizeof(choice_state) + choice_node_allowance + key_window_storage;
        if (choice_base > std::numeric_limits<size_t>::max() - bytes) {
            error = "native final retained-payload size overflow";
            return false;
        }
        bytes += choice_base;
    }
    if (bytes > max_payload_bytes_ || captured_bytes_ > max_payload_bytes_ - bytes) {
        error = "native final messages exceed the configured retained-payload budget";
        return false;
    }
    if (usage.prompt_tokens > std::numeric_limits<uint64_t>::max() - total_usage_.prompt_tokens ||
            usage.cached_prompt_tokens > std::numeric_limits<uint64_t>::max() - total_usage_.cached_prompt_tokens ||
            usage.generated_tokens > std::numeric_limits<uint64_t>::max() - total_usage_.generated_tokens) {
        error = "archive stream usage aggregation overflow";
        return false;
    }

    round_state pending;
    pending.message = message;
    pending.usage = usage;
    pending.retained_bytes = bytes - choice_base;
    decision candidate;
    make_decision(message, candidate);
    pending.needs_internal_tools = candidate.needs_internal_tools;
    auto inserted = choices_.try_emplace(choice_index);
    auto & choice = inserted.first->second;
    if (new_choice) {
        choice.base_bytes = choice_base;
        choice.progress_keys.reserve(16);
        captured_bytes_ += choice_base;
    }
    choice.pending = std::move(pending);
    captured_bytes_ += choice.pending->retained_bytes;
    total_usage_.prompt_tokens += usage.prompt_tokens;
    total_usage_.cached_prompt_tokens += usage.cached_prompt_tokens;
    total_usage_.generated_tokens += usage.generated_tokens;
    choice.total_usage.prompt_tokens += usage.prompt_tokens;
    choice.total_usage.cached_prompt_tokens += usage.cached_prompt_tokens;
    choice.total_usage.generated_tokens += usage.generated_tokens;
    result = std::move(candidate);
    return true;
}

bool controller::begin_internal_dispatch(size_t choice_index, size_t round,
        std::vector<common_chat_tool_call> & calls, std::string & error) {
    error.clear();
    if (stopped_) { error = "archive stream is stopped; internal dispatch is blocked"; return false; }
    const auto choice = choices_.find(choice_index);
    if (choice == choices_.end() || !choice->second.pending ||
            choice->second.next_round != round) {
        error = "native final choice round is not active for internal dispatch";
        return false;
    }
    auto & pending = *choice->second.pending;
    if (!pending.needs_internal_tools) { error = "choice round has no internal archive calls to dispatch"; return false; }
    if (pending.dispatch_started || !pending.durable_receipt_id.empty()) {
        error = "internal dispatch was already started or durably acknowledged";
        return false;
    }
    std::vector<common_chat_tool_call> selected;
    for (const auto & call : pending.message.tool_calls) {
        if (server_runtime_hub::RuntimeHub::is_runtime_owned_tool(call.name)) selected.push_back(call);
    }
    if (selected.empty()) { error = "accepted internal-call state has no owned calls"; return false; }
    calls = std::move(selected);
    pending.dispatch_started = true;
    return true;
}

bool controller::acknowledge_durable(size_t choice_index, size_t round,
        const std::string & durable_receipt_id, const std::string & progress_key,
        std::string & error) {
    error.clear();
    if (durable_receipt_id.empty() || durable_receipt_id.size() > 512) {
        error = "durable archive dispatch/projection receipt ID is invalid";
        return false;
    }
    if (round == std::numeric_limits<size_t>::max()) {
        error = "archive stream acknowledgement round index overflow";
        return false;
    }
    if (!valid_progress_key(progress_key)) {
        error = "archive progress key must be a lowercase SHA-256 digest";
        return false;
    }
    const auto found = choices_.find(choice_index);
    if (found == choices_.end()) { error = "choice round is not accepted for durable acknowledgement"; return false; }
    auto & choice = found->second;
    if (choice.prior_ack && choice.prior_ack->round == round) {
        if (choice.prior_ack->durable_receipt_id == durable_receipt_id &&
                choice.prior_ack->progress_key == progress_key) return true;
        error = "conflicting durable acknowledgement for this choice and round";
        return false;
    }
    if (!choice.pending || choice.next_round != round || !choice.pending->needs_internal_tools ||
            !choice.pending->dispatch_started) {
        error = "durable acknowledgement requires a started internal dispatch for this choice and round";
        return false;
    }
    constexpr size_t key_capacity = 16;
    const size_t proof_metadata_bytes = durable_receipt_id.size() + progress_key.size();
    const size_t added_bytes = proof_metadata_bytes + progress_key.size(); // proof plus bounded cycle window
    const size_t released_proof = choice.prior_ack ? choice.prior_ack->payload_bytes : 0;
    const size_t released_key = choice.progress_keys.size() == key_capacity ? 64 : 0;
    if (released_proof > captured_bytes_ || released_key > captured_bytes_ - released_proof) {
        error = "archive stream retained-payload accounting is inconsistent";
        return false;
    }
    const size_t retained_after_release = captured_bytes_ - released_proof - released_key;
    if (added_bytes > max_payload_bytes_ || retained_after_release > max_payload_bytes_ - added_bytes) {
        error = "durable progress metadata exceeds the configured retained-payload budget";
        return false;
    }
    retry_proof proof;
    proof.round = round;
    proof.message = std::move(choice.pending->message);
    proof.usage = choice.pending->usage;
    proof.durable_receipt_id = durable_receipt_id;
    proof.progress_key = progress_key;
    proof.payload_bytes = choice.pending->retained_bytes + proof_metadata_bytes;
    choice.pending.reset();
    choice.prior_ack = std::move(proof);
    choice.next_round = round + 1;
    captured_bytes_ = retained_after_release + added_bytes;
    if (choice.progress_keys.size() == key_capacity) choice.progress_keys.erase(choice.progress_keys.begin());
    choice.progress_keys.push_back(progress_key);
    choice.stalled = key_cycle_stalled(choice.progress_keys);
    return true;
}

bool controller::can_continue(size_t choice_index, size_t next_round) const {
    return next_round > 0 && can_start_round(choice_index, next_round);
}

bool controller::progress_stalled(size_t choice_index) const noexcept {
    const auto found = choices_.find(choice_index);
    return found != choices_.end() && found->second.stalled;
}

std::vector<partial_delta> controller::visible_partial_diffs(size_t choice_index, size_t round,
        const std::vector<partial_delta> & diffs,
        const std::function<tool_classification(const std::string &)> & classify_tool) const {
    std::vector<partial_delta> visible;
    if (stopped_ || choice_index >= expected_choices_ ||
            (max_rounds_ != 0 && round >= max_rounds_)) return visible;
    if (!can_start_round(choice_index, round)) return visible;
    for (const auto & diff : diffs) {
        partial_delta out;
        out.content_delta = diff.content_delta;
        out.reasoning_delta = diff.reasoning_delta;
        out.refusal_delta = diff.refusal_delta;
        if (diff.tool_call_index != std::string::npos && classify_tool &&
                classify_tool(diff.tool_call_delta.name) == tool_classification::external) {
            out.tool_call_index = diff.tool_call_index;
            out.tool_call_delta = diff.tool_call_delta;
        }
        if (!out.content_delta.empty() || !out.reasoning_delta.empty() || !out.refusal_delta.empty() ||
                out.tool_call_index != std::string::npos) visible.push_back(std::move(out));
    }
    return visible;
}

bool controller::total_usage(usage_metrics & result, std::string & error) const {
    error.clear();
    result = total_usage_;
    return true;
}

bool controller::choice_usage(size_t choice_index, usage_metrics & result) const {
    const auto found = choices_.find(choice_index);
    if (found == choices_.end()) return false;
    result = found->second.total_usage;
    return true;
}

} // namespace server_archive_stream_state
