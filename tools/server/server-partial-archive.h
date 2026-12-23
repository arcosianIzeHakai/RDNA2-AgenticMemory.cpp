#pragma once

#include "server-memory-archive.h"
#include "common/chat.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace server_partial_archive {

struct choice_output {
    size_t index = 0;
    std::string content;
    std::string reasoning;
    std::vector<common_chat_tool_call> tool_calls;
    bool truncated = false;

    bool empty() const;
    server_memory_archive::json message(const std::string & terminal_status = "interrupted") const;
};

class capture {
public:
    using save_fn = std::function<bool(const choice_output &, const std::string &, std::string &)>;

    // The request's validated choice count is the metadata bound. Payload
    // strings share a second hard bound so a client disconnect cannot cause
    // unbounded retained partial output.
    explicit capture(size_t expected_choices, size_t max_payload_bytes = 32u * 1024u * 1024u);

    void observe(size_t choice_index, bool is_begin, bool is_progress,
            const std::string & fallback_content,
            const std::vector<common_chat_msg_diff> & diffs);

    std::vector<choice_output> active_choices() const;
    void mark_completed(size_t choice_index);
    size_t captured_bytes() const noexcept { return captured_bytes_; }
    size_t content_bytes() const noexcept;
    size_t reasoning_bytes() const noexcept;
    size_t tool_call_count() const noexcept;
    size_t active_count() const noexcept { return choices_.size(); }
    bool truncated() const noexcept { return truncated_; }

    // A choice is marked persisted only after its callback succeeds. A failed
    // append/citation write can therefore be retried with the same stable key.
    bool save_pending(const std::string & terminal_status, const save_fn & save, std::string & error);
    std::string dedupe_key(int64_t request_started_us, size_t choice_index) const;

private:
    struct choice_state {
        choice_output output;
        bool persisted = false;
        bool completed = false;
    };

    void append_bounded(std::string & target, const std::string & delta, bool & choice_truncated);

    size_t expected_choices_;
    size_t max_payload_bytes_;
    size_t captured_bytes_ = 0;
    bool truncated_ = false;
    std::map<size_t, choice_state> choices_;
};

} // namespace server_partial_archive
