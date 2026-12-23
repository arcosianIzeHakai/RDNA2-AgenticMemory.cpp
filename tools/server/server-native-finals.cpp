#include "server-native-finals.h"

#include <limits>

namespace server_native_finals {

store::store(size_t expected_choices, size_t max_payload_bytes)
        : expected_choices_(expected_choices), max_payload_bytes_(max_payload_bytes) {}

bool store::same_message(const common_chat_msg & lhs, const common_chat_msg & rhs) {
    return lhs.role == rhs.role &&
            lhs.content == rhs.content &&
            lhs.content_parts == rhs.content_parts &&
            lhs.tool_calls == rhs.tool_calls &&
            lhs.reasoning_content == rhs.reasoning_content &&
            lhs.tool_name == rhs.tool_name &&
            lhs.tool_call_id == rhs.tool_call_id &&
            lhs.extra_json == rhs.extra_json;
}

bool store::payload_bytes(const common_chat_msg & message, size_t & result) {
    // This is a logical retained-payload budget, not an estimate of process
    // RSS. Include native structs and conservative map-node overhead so the
    // fixed part of a record cannot dwarf its accounted string payload.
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
    if (!add(sizeof(common_chat_msg)) || !add(map_node_allowance)) return false;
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

bool store::record(size_t choice_index, const common_chat_msg & message, std::string & error) {
    error.clear();
    if (choice_index >= expected_choices_) {
        error = "native final choice index is outside the declared choice count";
        return false;
    }
    const auto existing = messages_.find(choice_index);
    if (existing != messages_.end()) {
        if (same_message(existing->second, message)) return true;
        error = "conflicting native final retry for an already recorded choice";
        return false;
    }

    size_t bytes = 0;
    if (!payload_bytes(message, bytes)) {
        error = "native final payload size overflow";
        return false;
    }
    if (bytes > max_payload_bytes_ || captured_bytes_ > max_payload_bytes_ - bytes) {
        error = "native final messages exceed the configured payload budget";
        return false;
    }

    messages_.emplace(choice_index, message);
    captured_bytes_ += bytes;
    return true;
}

bool store::assistant_message(size_t choice_index, json & result, std::string & error) const {
    error.clear();
    const auto found = messages_.find(choice_index);
    if (found == messages_.end()) {
        error = "native final message is not recorded for the requested choice";
        return false;
    }
    try {
        result = found->second.to_json_oaicompat();
    } catch (const std::exception & e) {
        error = std::string("failed to serialize retained native final message: ") + e.what();
        return false;
    }
    return true;
}

} // namespace server_native_finals
