#pragma once

#include "chat.h"
#include "json.h"

#include <cstddef>
#include <string>
#include <vector>

namespace server_archive_stream_format {

// Stateful formatter for one client-visible response spanning internal model
// rounds. Admission is bounded; an over-limit append fails before emitting
// any part of that append, and payload bytes are never silently truncated.
enum class protocol {
    native,
    chat,
    responses,
    anthropic,
};

class formatter {
public:
    formatter(protocol protocol, std::string outer_id, std::string model,
            size_t expected_choices, bool include_usage);
    ~formatter();

    bool begin(std::vector<std::string> & output, std::string & error);
    bool visible_partial(size_t choice_index, const std::vector<common_chat_msg_diff> & diffs,
            std::vector<std::string> & output, std::string & error,
            const common_json & native_metadata = common_json::object());
    bool external_tools(size_t choice_index, const std::vector<common_chat_tool_call> & calls,
            std::vector<std::string> & output, std::string & error);
    bool choice_done(size_t choice_index, const std::string & finish_reason,
            std::vector<std::string> & output, std::string & error,
            const common_json & native_metadata = common_json::object());
    bool finish(const common_json & aggregate_usage,
            std::vector<std::string> & output, std::string & error);
    bool error(const common_json & error_value,
            std::vector<std::string> & output, std::string & error);

private:
    struct choice_state;
    struct item_state;

    bool check_active(std::vector<std::string> & output, std::string & error);
    bool valid_choice(size_t choice_index, choice_state *& choice, std::string & error);
    bool admit_payload(size_t additional_bytes, std::string & error);
    bool has_item_capacity(size_t additional_items, std::string & error) const;
    std::string encode(const common_json & event) const;
    common_json chat_chunk(const common_json & choices) const;
    void emit_chat_delta(size_t choice_index, const common_json & delta,
            std::vector<std::string> & output, const common_json * native_metadata = nullptr) const;
    size_t add_response_item(size_t choice_index, const std::string & kind,
            const std::string & id, const std::string & name = {});
    size_t add_anthropic_block(size_t choice_index, const std::string & kind,
            const std::string & id = {}, const std::string & name = {});
    void emit_responses_event(const std::string & name, const common_json & data,
            std::vector<std::string> & output) const;
    common_json responses_output() const;
    void emit_anthropic_event(const std::string & name, const common_json & data,
            std::vector<std::string> & output) const;
    bool close_choice_items(size_t choice_index, std::vector<std::string> & output,
            std::string & error);
    std::string anthropic_stop_reason(const std::string & finish_reason) const;

    protocol protocol_;
    std::string outer_id_;
    std::string model_;
    size_t expected_choices_;
    bool include_usage_;
    bool started_ = false;
    bool terminal_ = false;
    size_t admitted_bytes_ = 0;
    size_t emitted_tool_calls_ = 0;
    size_t event_overhead_bytes_ = 0;
    int64_t created_at_ = 0;
    size_t next_response_output_index_ = 0;
    size_t next_anthropic_block_index_ = 0;
    std::vector<choice_state> choices_;
    std::vector<item_state> items_;
};

} // namespace server_archive_stream_format
