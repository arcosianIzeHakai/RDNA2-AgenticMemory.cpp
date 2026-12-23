#pragma once

#include "server-archive-stream-format.h"
#include "server-archive-stream-state.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace server_archive_stream_flow {

enum class event_kind { partial, final, heartbeat, compaction_receipt, error };

struct event {
    event_kind kind = event_kind::heartbeat;
    std::vector<common_chat_msg_diff> diffs;
    common_chat_msg final_message;
    server_archive_stream_state::usage_metrics usage;
    std::string finish_reason;
    common_json error_value;
    common_json native_metadata = common_json::object();
    // Out-of-band receipt for a durable compaction prepared before this turn.
    // Required keys: compaction_id, profile_id, conversation_id, branch_id.
    // The flow adds zero-based choice_index and round on the SSE comment.
    common_json compaction_receipt = common_json::object();
};

struct callbacks {
    std::function<bool()> should_stop;
    std::function<bool(size_t choice_index, size_t round, std::string & error)> start_turn;
    std::function<bool(event & next, std::string & error)> next_event;
    std::function<bool(size_t choice_index, size_t round, const common_chat_msg & message,
            const server_archive_stream_state::usage_metrics & usage, std::string & error)> journal_final;
    std::function<bool(size_t choice_index, size_t round,
            const std::vector<common_chat_tool_call> & owned_calls,
            std::string & durable_receipt_id, std::string & progress_key,
            std::string & error)> dispatch_and_project;
    std::function<bool(size_t choice_index, const common_chat_msg & visible_message,
            const std::string & status, std::string & error)> save_visible;
    std::function<bool(size_t choice_index, size_t round, std::string & error)> stop_pending;
};

enum class run_status { running, completed, stopped, failed };

struct result {
    std::vector<common_chat_msg> choice_messages;
    std::vector<common_chat_msg> native_final_messages;
    std::vector<std::string> finish_reasons;
    std::vector<common_json> choice_native_metadata;
    std::vector<server_archive_stream_state::usage_metrics> choice_usage;
    server_archive_stream_state::usage_metrics usage;
};

// Flatten supported text content for stream/projection offsets, preserving
// source order and adding no separators. Non-text parts or unsupported message
// metadata are rejected instead of being dropped.
bool native_text_content(const common_chat_msg & message, std::string & text, std::string & error);

class flow {
public:
    static constexpr size_t DEFAULT_MAX_PAYLOAD_BYTES = 32u * 1024u * 1024u;

    flow(size_t expected_choices, server_archive_stream_format::protocol protocol,
            std::string outer_id, std::string model, bool include_usage,
            callbacks handlers, size_t max_rounds = 12, // 0 enables progress-key-guarded unbounded rounds
            size_t max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES,
            bool emit_wire = true); // false collects native results without SSE formatting
    ~flow();

    flow(const flow &) = delete;
    flow & operator=(const flow &) = delete;

    // Returns one wire chunk at a time. False means the stream has terminated
    // or the caller stopped it; failures are represented by protocol error frames.
    bool next(std::string & output);
    const std::string & last_error() const noexcept;
    run_status status() const noexcept;
    bool get_result(result & output, std::string & error) const;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace server_archive_stream_flow
