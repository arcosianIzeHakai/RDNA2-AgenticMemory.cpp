#pragma once

#include "common/chat.h"

#include <cstddef>
#include <map>
#include <string>

namespace server_native_finals {

using json = common_json;

class store {
public:
    // Limits logical retained payload (native object sizes, bounded container
    // overhead, and owned string bytes), not process RSS.
    static constexpr size_t DEFAULT_MAX_PAYLOAD_BYTES = 32u * 1024u * 1024u;

    explicit store(size_t expected_choices,
            size_t max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES);

    // Records one completed native assistant message. Identical retries are
    // idempotent; a conflicting retry, unexpected index, or quota overflow
    // fails without replacing any previously retained message.
    bool record(size_t choice_index, const common_chat_msg & message, std::string & error);

    // Copies a retained native message into the Chat Completions shape while
    // preserving the original tool-argument strings byte-for-byte.
    bool assistant_message(size_t choice_index, json & result, std::string & error) const;

    size_t captured_bytes() const noexcept { return captured_bytes_; }
    size_t expected_choices() const noexcept { return expected_choices_; }
    size_t recorded_choices() const noexcept { return messages_.size(); }

private:
    static bool same_message(const common_chat_msg & lhs, const common_chat_msg & rhs);
    static bool payload_bytes(const common_chat_msg & message, size_t & result);

    size_t expected_choices_;
    size_t max_payload_bytes_;
    size_t captured_bytes_ = 0;
    std::map<size_t, common_chat_msg> messages_;
};

} // namespace server_native_finals
