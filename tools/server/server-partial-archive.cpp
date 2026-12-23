#include "server-partial-archive.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace server_partial_archive {
namespace {

size_t utf8_safe_prefix_bytes(const std::string & value, size_t requested) {
    size_t safe = std::min(requested, value.size());
    if (safe == value.size() || safe == 0) return safe;
    size_t start = safe - 1;
    const auto byte = [&value](size_t index) { return static_cast<unsigned char>(value[index]); };
    while (start > 0 && (byte(start) & 0xc0) == 0x80) --start;
    const unsigned char lead = byte(start);
    size_t width = 1;
    if ((lead & 0xe0) == 0xc0) width = 2;
    else if ((lead & 0xf0) == 0xe0) width = 3;
    else if ((lead & 0xf8) == 0xf0) width = 4;
    if (start + width > safe) return start;
    return safe;
}

} // namespace

bool choice_output::empty() const {
    if (truncated) return false;
    if (!content.empty() || !reasoning.empty()) return false;
    return std::all_of(tool_calls.begin(), tool_calls.end(), [](const common_chat_tool_call & call) {
        return call.name.empty() && call.arguments.empty() && call.id.empty();
    });
}

server_memory_archive::json choice_output::message(const std::string & terminal_status) const {
    using server_memory_archive::json;
    json result = {{"role", "assistant"}, {"content", content},
            {"partial_terminal_status", terminal_status}};
    if (!reasoning.empty()) result["reasoning_content"] = reasoning;
    json calls = json::array();
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto & call = tool_calls[i];
        if (call.name.empty() && call.arguments.empty() && call.id.empty()) continue;
        calls.push_back({{"index", i}, {"id", call.id}, {"type", "function"},
                {"function", {{"name", call.name}, {"arguments", call.arguments}}}});
    }
    if (!calls.empty()) result["tool_calls"] = std::move(calls);
    if (truncated) result["partial_capture_truncated"] = true;
    return result;
}

capture::capture(size_t expected_choices, size_t max_payload_bytes)
        : expected_choices_(expected_choices), max_payload_bytes_(max_payload_bytes) {
    if (expected_choices_ == 0 || max_payload_bytes_ == 0) {
        throw std::invalid_argument("partial archive capture requires positive choice and byte bounds");
    }
}

void capture::append_bounded(std::string & target, const std::string & delta, bool & choice_truncated) {
    if (delta.empty()) return;
    if (truncated_) {
        choice_truncated = true;
        return;
    }
    const size_t remaining = max_payload_bytes_ - std::min(captured_bytes_, max_payload_bytes_);
    const size_t requested = std::min(remaining, delta.size());
    const size_t take = requested < delta.size() ? utf8_safe_prefix_bytes(delta, requested) : requested;
    target.append(delta.data(), take);
    captured_bytes_ += take;
    if (take != delta.size()) {
        truncated_ = true;
        choice_truncated = true;
    }
}

void capture::observe(size_t choice_index, bool is_begin, bool is_progress,
        const std::string & fallback_content,
        const std::vector<common_chat_msg_diff> & diffs) {
    if (choice_index >= expected_choices_ || is_begin || is_progress) return;
    auto & state = choices_[choice_index];
    state.output.index = choice_index;
    if (!diffs.empty()) {
        for (const auto & diff : diffs) {
            append_bounded(state.output.content, diff.content_delta, state.output.truncated);
            append_bounded(state.output.reasoning, diff.reasoning_content_delta, state.output.truncated);
            if (diff.tool_call_index != std::string::npos && diff.tool_call_index < 32) {
                if (state.output.tool_calls.size() <= diff.tool_call_index) {
                    state.output.tool_calls.resize(diff.tool_call_index + 1);
                }
                auto & call = state.output.tool_calls[diff.tool_call_index];
                append_bounded(call.name, diff.tool_call_delta.name, state.output.truncated);
                append_bounded(call.arguments, diff.tool_call_delta.arguments, state.output.truncated);
                append_bounded(call.id, diff.tool_call_delta.id, state.output.truncated);
            }
        }
    } else {
        append_bounded(state.output.content, fallback_content, state.output.truncated);
    }
    if (state.output.empty()) choices_.erase(choice_index);
}

std::vector<choice_output> capture::active_choices() const {
    std::vector<choice_output> result;
    result.reserve(choices_.size());
    for (const auto & item : choices_) {
        if (!item.second.persisted && !item.second.completed && !item.second.output.empty()) result.push_back(item.second.output);
    }
    return result;
}

void capture::mark_completed(size_t choice_index) {
    if (choice_index >= expected_choices_) return;
    const auto it = choices_.find(choice_index);
    if (it != choices_.end()) it->second.completed = true;
}

size_t capture::content_bytes() const noexcept {
    size_t result = 0;
    for (const auto & item : choices_) result += item.second.output.content.size();
    return result;
}

size_t capture::reasoning_bytes() const noexcept {
    size_t result = 0;
    for (const auto & item : choices_) result += item.second.output.reasoning.size();
    return result;
}

size_t capture::tool_call_count() const noexcept {
    size_t result = 0;
    for (const auto & item : choices_) {
        for (const auto & call : item.second.output.tool_calls) {
            if (!call.name.empty() || !call.arguments.empty() || !call.id.empty()) ++result;
        }
    }
    return result;
}

bool capture::save_pending(const std::string & terminal_status, const save_fn & save, std::string & error) {
    if (!save) {
        error = "partial archive save callback is required";
        return false;
    }
    for (auto & item : choices_) {
        auto & state = item.second;
        if (state.persisted || state.completed || state.output.empty()) continue;
        if (!save(state.output, terminal_status, error)) return false;
        state.persisted = true;
    }
    return true;
}

std::string capture::dedupe_key(int64_t request_started_us, size_t choice_index) const {
    return "partial-assistant-output-v2:" + std::to_string(request_started_us) + ":" +
            std::to_string(choice_index);
}

} // namespace server_partial_archive
