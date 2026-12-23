#include "server-archive-stream-format.h"
#include "server-runtime-hub.h"

#include "build-info.h"
#include "server-common.h"
#include "server-memory-archive.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>
#include <optional>
#include <utility>

namespace server_archive_stream_format {
namespace {

using json = common_json;
constexpr size_t k_max_admitted_bytes = 16 * 1024 * 1024;
constexpr size_t k_max_choices = 64;
constexpr size_t k_max_items = 4096;
constexpr size_t k_max_outer_metadata_bytes = 512;

bool add_size(size_t & total, size_t value) {
    if (value > std::numeric_limits<size_t>::max() - total) return false;
    total += value;
    return true;
}

bool add_event_cost(size_t & total, size_t event_count, size_t per_event) {
    for (size_t i = 0; i < event_count; ++i) {
        if (!add_size(total, per_event)) return false;
    }
    return true;
}

bool encoded_string_size(const std::string & value, size_t & result) {
    result = 2;
    for (const unsigned char ch : value) {
        size_t add = 1;
        if (ch == '"' || ch == '\\' || ch == '\b' || ch == '\f' || ch == '\n' || ch == '\r' || ch == '\t') {
            add = 2;
        } else if (ch < 0x20) {
            add = 6;
        }
        if (!add_size(result, add)) return false;
    }
    return true;
}

bool metadata_json_size(const json & value, size_t depth, size_t & total) {
    if (depth > 64 || !add_size(total, 1)) return false;
    if (value.is_string()) {
        size_t encoded = 0;
        const std::string text = value.get<std::string>();
        return encoded_string_size(text, encoded) && add_size(total, encoded);
    }
    if (value.is_number_float() && !std::isfinite(value.get<double>())) return false;
    if (value.is_array()) {
        if (!add_size(total, 2)) return false;
        for (const auto & item : value) {
            if (!add_size(total, 1) || !metadata_json_size(item, depth + 1, total)) return false;
        }
    } else if (value.is_object()) {
        if (!add_size(total, 2)) return false;
        for (auto it = value.begin(); it != value.end(); ++it) {
            size_t key_bytes = 0;
            if (!encoded_string_size(it.key(), key_bytes) || !add_size(total, key_bytes) ||
                    !add_size(total, 1) || !metadata_json_size(it.value(), depth + 1, total)) return false;
        }
    }
    return true;
}

bool validate_stream_metadata(protocol wire_protocol, const json & metadata, bool partial,
        size_t & bytes, std::string & error) {
    bytes = 0;
    if (metadata.is_null()) return true;
    if (!metadata.is_object()) {
        error = "native stream metadata must be an object";
        return false;
    }
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
        const std::string & key = it.key();
        bool accepted = false;
        bool object_type = false;
        if (wire_protocol == protocol::chat) {
            accepted = partial ? (key == "logprobs" || key == "prompt_progress" || key == "timings")
                    : (key == "loop_guard" || key == "__verbose" || key == "timings");
            object_type = accepted;
        } else if (wire_protocol == protocol::responses) {
            accepted = key == "timings" || (partial && key == "prompt_progress");
            object_type = accepted;
        } else if (wire_protocol == protocol::anthropic && !partial) {
            accepted = key == "timings" || key == "stop_sequence";
            object_type = key == "timings";
        }
        if (!accepted) {
            error = "native stream metadata contains an unsupported field: " + key;
            return false;
        }
        if ((object_type && !it.value().is_object()) ||
                (wire_protocol == protocol::anthropic && key == "stop_sequence" &&
                        !it.value().is_null() && !it.value().is_string())) {
            error = "native stream metadata field has an invalid type: " + key;
            return false;
        }
    }
    if (!metadata_json_size(metadata, 0, bytes) || bytes > k_max_admitted_bytes) {
        error = "native stream metadata exceeds the 16 MiB admission limit";
        return false;
    }
    return true;
}

json response_data(const std::string & id, const std::string & model,
        const std::string & status, int64_t created_at) {
    json response = json::object();
    response["id"] = id;
    response["object"] = "response";
    response["status"] = status;
    response["created_at"] = created_at;
    response["output"] = json::array();
    response["incomplete_details"] = nullptr;
    if (!model.empty()) response["model"] = model;
    return response;
}

int64_t usage_value(const json & usage, const char * preferred, const char * fallback) {
    if (usage.contains(preferred) && usage.at(preferred).is_number_integer()) {
        try { return usage.at(preferred).get<int64_t>(); } catch (...) {}
    }
    if (usage.contains(fallback) && usage.at(fallback).is_number_integer()) {
        try { return usage.at(fallback).get<int64_t>(); } catch (...) {}
    }
    return 0;
}

int64_t cached_input_tokens(const json & usage) {
    int64_t value = usage_value(usage, "cache_read_input_tokens", "cached_tokens");
    if (value != 0) return std::max<int64_t>(0, value);
    for (const char * key : {"prompt_tokens_details", "input_tokens_details"}) {
        if (usage.contains(key) && usage.at(key).is_object() &&
                usage.at(key).contains("cached_tokens") &&
                usage.at(key).at("cached_tokens").is_number_integer()) {
            try { return std::max<int64_t>(0, usage.at(key).at("cached_tokens").get<int64_t>()); }
            catch (...) { return 0; }
        }
    }
    return 0;
}

} // namespace

struct formatter::choice_state {
    bool done = false;
    bool external_tools_seen = false;
    std::string finish_reason;
    common_json final_metadata = common_json::object();
    std::optional<size_t> response_text_item;
    std::optional<size_t> response_reasoning_item;
    std::optional<size_t> anthropic_text_block;
    std::optional<size_t> anthropic_reasoning_block;
    std::vector<size_t> item_indices;
};

struct formatter::item_state {
    size_t choice_index = 0;
    size_t wire_index = 0;
    std::string kind;
    std::string id;
    std::string call_id;
    std::string name;
    std::string text;
    std::string arguments;
    bool closed = false;
};

formatter::formatter(protocol wire_protocol, std::string outer_id, std::string model,
        size_t expected_choices, bool include_usage)
    : protocol_(wire_protocol), outer_id_(std::move(outer_id)), model_(std::move(model)),
      expected_choices_(expected_choices), include_usage_(include_usage),
      created_at_(static_cast<int64_t>(std::time(nullptr))) {}

formatter::~formatter() = default;

std::string formatter::encode(const common_json & event) const {
    switch (protocol_) {
        case protocol::responses: return format_oai_resp_sse(event);
        case protocol::anthropic: return format_anthropic_sse(event);
        case protocol::native:
        case protocol::chat: return format_oai_sse(event);
    }
    return {};
}

common_json formatter::chat_chunk(const common_json & choices) const {
    json chunk = json::object();
    chunk["id"] = outer_id_;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = created_at_;
    chunk["model"] = model_;
    chunk["system_fingerprint"] = std::string(llama_build_info());
    chunk["choices"] = choices;
    return chunk;
}

void formatter::emit_chat_delta(size_t choice_index, const common_json & delta,
        std::vector<std::string> & output, const common_json * native_metadata) const {
    json choice = json::object();
    choice["index"] = choice_index;
    choice["finish_reason"] = nullptr;
    choice["delta"] = delta;
    json chunk = chat_chunk(json::array({choice}));
    if (native_metadata) {
        if (native_metadata->contains("logprobs")) chunk["choices"][0]["logprobs"] = native_metadata->at("logprobs");
        for (const char * key : {"timings", "prompt_progress"})
            if (native_metadata->contains(key)) chunk[key] = native_metadata->at(key);
    }
    output.push_back(format_oai_sse(chunk));
}

bool formatter::check_active(std::vector<std::string> & output, std::string & error_text) {
    error_text.clear();
    if (!started_) {
        error_text = "archive stream formatter has not begun";
        return false;
    }
    if (terminal_) {
        error_text = "archive stream formatter is already terminal";
        return false;
    }
    (void) output;
    return true;
}

bool formatter::valid_choice(size_t choice_index, choice_state *& choice, std::string & error_text) {
    if (choice_index >= choices_.size()) {
        error_text = "archive stream choice index is out of range";
        return false;
    }
    choice = &choices_[choice_index];
    if (choice->done) {
        error_text = "archive stream choice is already complete";
        return false;
    }
    return true;
}

bool formatter::admit_payload(size_t additional_bytes, std::string & error_text) {
    if (admitted_bytes_ > k_max_admitted_bytes ||
            additional_bytes > k_max_admitted_bytes - admitted_bytes_) {
        error_text = "archive stream retained payload exceeds the 16 MiB admission limit";
        return false;
    }
    admitted_bytes_ += additional_bytes;
    return true;
}

bool formatter::has_item_capacity(size_t additional_items, std::string & error_text) const {
    if (items_.size() > k_max_items || additional_items > k_max_items - items_.size()) {
        error_text = "archive stream item count exceeds the 4096 item limit";
        return false;
    }
    return true;
}

size_t formatter::add_response_item(size_t choice_index, const std::string & kind,
        const std::string & id, const std::string & name) {
    const size_t index = next_response_output_index_++;
    item_state item;
    item.choice_index = choice_index;
    item.wire_index = index;
    item.kind = kind;
    item.id = id;
    item.name = name;
    items_.push_back(std::move(item));
    choices_[choice_index].item_indices.push_back(items_.size() - 1);
    return items_.size() - 1;
}

size_t formatter::add_anthropic_block(size_t choice_index, const std::string & kind,
        const std::string & id, const std::string & name) {
    const size_t index = next_anthropic_block_index_++;
    item_state item;
    item.choice_index = choice_index;
    item.wire_index = index;
    item.kind = kind;
    item.id = id;
    item.name = name;
    items_.push_back(std::move(item));
    choices_[choice_index].item_indices.push_back(items_.size() - 1);
    return items_.size() - 1;
}

void formatter::emit_responses_event(const std::string & name, const common_json & data,
        std::vector<std::string> & output) const {
    output.push_back(format_oai_resp_sse({{"event", name}, {"data", data}}));
}

void formatter::emit_anthropic_event(const std::string & name, const common_json & data,
        std::vector<std::string> & output) const {
    output.push_back(format_anthropic_sse({{"event", name}, {"data", data}}));
}

common_json formatter::responses_output() const {
    json response_output = json::array();
    for (const auto & item : items_) {
        if (item.kind == "reasoning") {
            response_output.push_back({{"id", item.id}, {"summary", json::array()},
                    {"type", "reasoning"},
                    {"content", json::array({{{"type", "reasoning_text"}, {"text", item.text}}})},
                    {"encrypted_content", ""}});
        } else if (item.kind == "message") {
            json part = {{"type", "output_text"}, {"annotations", json::array()},
                    {"logprobs", json::array()}, {"text", item.text}};
            response_output.push_back({{"type", "message"}, {"status", "completed"},
                    {"id", item.id}, {"content", json::array({part})}, {"role", "assistant"}});
        } else {
            response_output.push_back({{"id", item.id}, {"type", "function_call"},
                    {"status", "completed"}, {"arguments", item.arguments},
                    {"call_id", item.call_id}, {"name", item.name}});
        }
    }
    return response_output;
}

bool formatter::begin(std::vector<std::string> & output, std::string & error_text) {
    error_text.clear();
    if (started_) {
        error_text = "archive stream formatter began more than once";
        return false;
    }
    if (expected_choices_ == 0) {
        error_text = "archive stream formatter requires at least one choice";
        return false;
    }
    if (expected_choices_ > k_max_choices) {
        error_text = "archive stream choice count exceeds the 64 choice limit";
        return false;
    }
    if (outer_id_.size() > k_max_outer_metadata_bytes || model_.size() > k_max_outer_metadata_bytes) {
        error_text = "archive stream ID or model exceeds the 512 byte metadata limit";
        return false;
    }
    if ((protocol_ == protocol::responses || protocol_ == protocol::anthropic) && expected_choices_ != 1) {
        error_text = "archive stream protocol supports exactly one choice";
        return false;
    }
    size_t initial_bytes = sizeof(choice_state) * expected_choices_;
    if (!add_size(initial_bytes, outer_id_.size()) || !add_size(initial_bytes, model_.size()) ||
            !add_size(event_overhead_bytes_, 512) ||
            !add_size(event_overhead_bytes_, 6 * (outer_id_.size() + model_.size()))) {
        error_text = "archive stream metadata size overflow";
        return false;
    }
    size_t initial_event_count = 0;
    if (protocol_ == protocol::chat) initial_event_count = expected_choices_;
    else if (protocol_ == protocol::responses) initial_event_count = 2;
    else if (protocol_ == protocol::anthropic) initial_event_count = 1;
    if (!add_event_cost(initial_bytes, initial_event_count, event_overhead_bytes_) ||
            !admit_payload(initial_bytes, error_text)) return false;
    choices_.resize(expected_choices_);
    started_ = true;
    if (protocol_ == protocol::chat) {
        for (size_t i = 0; i < expected_choices_; ++i) {
            json delta = json::object();
            delta["role"] = "assistant";
            emit_chat_delta(i, delta, output);
        }
    } else if (protocol_ == protocol::responses) {
        const json created = response_data(outer_id_, model_, "in_progress", created_at_);
        emit_responses_event("response.created", {{"type", "response.created"}, {"response", created}}, output);
        emit_responses_event("response.in_progress", {{"type", "response.in_progress"}, {"response", created}}, output);
    } else if (protocol_ == protocol::anthropic) {
        emit_anthropic_event("message_start", {{"type", "message_start"},
                {"message", {{"id", outer_id_}, {"type", "message"}, {"role", "assistant"},
                        {"content", json::array()}, {"model", model_}, {"stop_reason", nullptr},
                        {"stop_sequence", nullptr}, {"usage", {{"input_tokens", 0}, {"output_tokens", 0}}}}}}, output);
    }
    return true;
}

bool formatter::visible_partial(size_t choice_index, const std::vector<common_chat_msg_diff> & diffs,
        std::vector<std::string> & output, std::string & error_text, const common_json & native_metadata) {
    if (!check_active(output, error_text)) return false;
    choice_state * choice = nullptr;
    if (!valid_choice(choice_index, choice, error_text)) return false;

    size_t native_metadata_bytes = 0;
    if (!validate_stream_metadata(protocol_, native_metadata, true, native_metadata_bytes, error_text)) return false;

    size_t admitted_delta = 0;
    size_t new_items = 0;
    size_t event_count = 0;
    size_t last_visible_diff = std::string::npos;
    for (size_t i = 0; i < diffs.size(); ++i)
        if (!diffs[i].content_delta.empty() || !diffs[i].reasoning_content_delta.empty()) last_visible_diff = i;
    const bool metadata_without_text = !native_metadata.empty() && last_visible_diff == std::string::npos;
    const bool responses_metadata_event = protocol_ == protocol::responses && !native_metadata.empty();
    const bool chat_has_logprobs = protocol_ == protocol::chat && native_metadata.contains("logprobs");
    const bool chat_has_progress_metadata = protocol_ == protocol::chat &&
            (native_metadata.contains("timings") || native_metadata.contains("prompt_progress"));
    const bool chat_metadata_only_event = chat_has_logprobs ||
            (metadata_without_text && chat_has_progress_metadata);
    bool response_text_created = choice->response_text_item.has_value();
    bool response_reasoning_created = choice->response_reasoning_item.has_value();
    bool anthropic_text_created = choice->anthropic_text_block.has_value();
    bool anthropic_reasoning_created = choice->anthropic_reasoning_block.has_value();
    for (const auto & diff : diffs) {
        const size_t content_size = diff.content_delta.size();
        const size_t reasoning_size = diff.reasoning_content_delta.size();
        size_t content_wire = 0;
        size_t reasoning_wire = 0;
        if (!encoded_string_size(diff.content_delta, content_wire) ||
                !encoded_string_size(diff.reasoning_content_delta, reasoning_wire) ||
                (content_size && !add_size(admitted_delta, content_wire)) ||
                (reasoning_size && !add_size(admitted_delta, reasoning_wire))) {
            error_text = "archive stream payload size overflow";
            return false;
        }
        if (content_size || reasoning_size) {
            if (protocol_ == protocol::chat || protocol_ == protocol::native) {
                ++event_count;
            }
        }
        // Responses retains item text, builds a final JSON item, and serializes
        // the final SSE envelope; count those copies plus the admitted delta.
        if (protocol_ == protocol::responses) {
            if (!add_size(admitted_delta, content_size) || !add_size(admitted_delta, content_size) ||
                    (content_size && !add_size(admitted_delta, content_wire)) ||
                    !add_size(admitted_delta, reasoning_size) || !add_size(admitted_delta, reasoning_size) ||
                    (reasoning_size && !add_size(admitted_delta, reasoning_wire))) {
                error_text = "archive stream payload size overflow";
                return false;
            }
            if (reasoning_size && !response_reasoning_created) {
                ++event_count; // response.output_item.added
                response_reasoning_created = true;
                ++new_items;
                const std::string item_id = outer_id_ + "_reasoning_" + std::to_string(choice_index);
                if (!add_size(admitted_delta, sizeof(item_state)) ||
                        !add_size(admitted_delta, sizeof(size_t)) ||
                        !add_size(admitted_delta, std::string("reasoning").size()) ||
                        !add_size(admitted_delta, item_id.size())) {
                    error_text = "archive stream payload size overflow";
                    return false;
                }
            }
            if (reasoning_size) ++event_count; // response.reasoning_text.delta
            if (content_size && !response_text_created) {
                event_count += 2; // output_item.added and content_part.added
                response_text_created = true;
                ++new_items;
                const std::string item_id = outer_id_ + "_message_" + std::to_string(choice_index);
                if (!add_size(admitted_delta, sizeof(item_state)) ||
                        !add_size(admitted_delta, sizeof(size_t)) ||
                        !add_size(admitted_delta, std::string("message").size()) ||
                        !add_size(admitted_delta, item_id.size())) {
                    error_text = "archive stream payload size overflow";
                    return false;
                }
            }
            if (content_size) ++event_count; // response.output_text.delta
        } else if (protocol_ == protocol::anthropic) {
            if (reasoning_size && !anthropic_reasoning_created) {
                ++event_count; // content_block_start
                anthropic_reasoning_created = true;
                ++new_items;
                if (!add_size(admitted_delta, sizeof(item_state)) ||
                        !add_size(admitted_delta, sizeof(size_t)) ||
                        !add_size(admitted_delta, std::string("thinking").size())) {
                    error_text = "archive stream payload size overflow";
                    return false;
                }
            }
            if (reasoning_size) ++event_count; // thinking_delta
            if (content_size && !anthropic_text_created) {
                ++event_count; // content_block_start
                anthropic_text_created = true;
                ++new_items;
                if (!add_size(admitted_delta, sizeof(item_state)) ||
                        !add_size(admitted_delta, sizeof(size_t)) ||
                        !add_size(admitted_delta, std::string("text").size())) {
                    error_text = "archive stream payload size overflow";
                    return false;
                }
            }
            if (content_size) ++event_count; // text_delta
        }
    }
    if (!add_size(admitted_delta, native_metadata_bytes) ||
            !add_size(admitted_delta, native_metadata_bytes)) {
        error_text = "archive stream metadata size overflow";
        return false;
    }
    if (chat_metadata_only_event || responses_metadata_event) {
        ++event_count;
        if (!add_size(admitted_delta, 256)) {
            error_text = "archive stream metadata event size overflow";
            return false;
        }
    }
    if (!add_event_cost(admitted_delta, event_count, event_overhead_bytes_)) {
        error_text = "archive stream payload size overflow";
        return false;
    }
    if (!has_item_capacity(new_items, error_text) || !admit_payload(admitted_delta, error_text)) return false;

    for (size_t diff_index = 0; diff_index < diffs.size(); ++diff_index) {
        const auto & diff = diffs[diff_index];
        json delta = json::object();
        if (!diff.reasoning_content_delta.empty()) delta["reasoning_content"] = diff.reasoning_content_delta;
        if (!diff.content_delta.empty()) delta["content"] = diff.content_delta;
        // Tool fragments are withheld here. The controller releases only
        // complete external calls through external_tools() after the turn.
        if (delta.empty()) continue;

        if (protocol_ == protocol::chat) {
            json inline_metadata = json::object();
            if (native_metadata.contains("timings")) inline_metadata["timings"] = native_metadata.at("timings");
            if (native_metadata.contains("prompt_progress"))
                inline_metadata["prompt_progress"] = native_metadata.at("prompt_progress");
            const common_json * metadata = diff_index == last_visible_diff ? &inline_metadata : nullptr;
            emit_chat_delta(choice_index, delta, output, metadata);
        } else if (protocol_ == protocol::responses) {
            if (!diff.reasoning_content_delta.empty()) {
                if (!choice->response_reasoning_item) {
                    const std::string item_id = outer_id_ + "_reasoning_" + std::to_string(choice_index);
                    const size_t item_index = add_response_item(choice_index, "reasoning", item_id);
                    choice->response_reasoning_item = item_index;
                    emit_responses_event("response.output_item.added", {{"type", "response.output_item.added"},
                            {"output_index", items_[item_index].wire_index},
                            {"item", {{"id", item_id}, {"summary", json::array()}, {"type", "reasoning"},
                                    {"content", json::array()}, {"encrypted_content", ""}, {"status", "in_progress"}}}}, output);
                }
                auto & item = items_[*choice->response_reasoning_item];
                item.text += diff.reasoning_content_delta;
                emit_responses_event("response.reasoning_text.delta", {{"type", "response.reasoning_text.delta"},
                        {"output_index", item.wire_index}, {"content_index", 0},
                        {"item_id", item.id}, {"delta", diff.reasoning_content_delta}}, output);
            }
            if (!diff.content_delta.empty()) {
                if (!choice->response_text_item) {
                    const std::string item_id = outer_id_ + "_message_" + std::to_string(choice_index);
                    const size_t item_index = add_response_item(choice_index, "message", item_id);
                    choice->response_text_item = item_index;
                    emit_responses_event("response.output_item.added", {{"type", "response.output_item.added"},
                            {"output_index", items_[item_index].wire_index},
                            {"item", {{"content", json::array()}, {"id", item_id}, {"role", "assistant"},
                                    {"status", "in_progress"}, {"type", "message"}}}}, output);
                    emit_responses_event("response.content_part.added", {{"type", "response.content_part.added"},
                            {"item_id", item_id}, {"output_index", items_[item_index].wire_index},
                            {"content_index", 0}, {"part", {{"type", "output_text"}, {"text", ""}}}}, output);
                }
                auto & item = items_[*choice->response_text_item];
                item.text += diff.content_delta;
                emit_responses_event("response.output_text.delta", {{"type", "response.output_text.delta"},
                        {"item_id", item.id}, {"output_index", item.wire_index},
                        {"content_index", 0}, {"delta", diff.content_delta}}, output);
            }
        } else if (protocol_ == protocol::anthropic) {
            if (!diff.reasoning_content_delta.empty()) {
                if (!choice->anthropic_reasoning_block) {
                    const size_t block = add_anthropic_block(choice_index, "thinking");
                    choice->anthropic_reasoning_block = block;
                    emit_anthropic_event("content_block_start", {{"type", "content_block_start"},
                            {"index", items_[block].wire_index},
                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}, output);
                }
                emit_anthropic_event("content_block_delta", {{"type", "content_block_delta"},
                        {"index", items_[*choice->anthropic_reasoning_block].wire_index},
                        {"delta", {{"type", "thinking_delta"}, {"thinking", diff.reasoning_content_delta}}}}, output);
            }
            if (!diff.content_delta.empty()) {
                if (!choice->anthropic_text_block) {
                    const size_t block = add_anthropic_block(choice_index, "text");
                    choice->anthropic_text_block = block;
                    emit_anthropic_event("content_block_start", {{"type", "content_block_start"},
                            {"index", items_[block].wire_index},
                            {"content_block", {{"type", "text"}, {"text", ""}}}}, output);
                }
                emit_anthropic_event("content_block_delta", {{"type", "content_block_delta"},
                        {"index", items_[*choice->anthropic_text_block].wire_index},
                        {"delta", {{"type", "text_delta"}, {"text", diff.content_delta}}}}, output);
            }
        } else {
            json frame = {{"index", choice_index}, {"content", diff.content_delta}, {"stop", false}};
            if (!diff.reasoning_content_delta.empty()) frame["reasoning_content"] = diff.reasoning_content_delta;
            output.push_back(format_oai_sse(frame));
        }
    }
    if (chat_metadata_only_event) {
        json metadata = json::object();
        if (chat_has_logprobs) metadata["logprobs"] = native_metadata.at("logprobs");
        if (metadata_without_text) {
            if (native_metadata.contains("timings")) metadata["timings"] = native_metadata.at("timings");
            if (native_metadata.contains("prompt_progress"))
                metadata["prompt_progress"] = native_metadata.at("prompt_progress");
        }
        emit_chat_delta(choice_index, json::object(), output, &metadata);
    } else if (responses_metadata_event) {
        json response = response_data(outer_id_, model_, "in_progress", created_at_);
        json data = {{"type", "response.in_progress"}, {"response", std::move(response)}};
        for (const char * key : {"timings", "prompt_progress"})
            if (native_metadata.contains(key)) data[key] = native_metadata.at(key);
        emit_responses_event("response.in_progress", data, output);
    }
    return true;
}

bool formatter::external_tools(size_t choice_index, const std::vector<common_chat_tool_call> & calls,
        std::vector<std::string> & output, std::string & error_text) {
    if (!check_active(output, error_text)) return false;
    choice_state * choice = nullptr;
    if (!valid_choice(choice_index, choice, error_text)) return false;
    if (calls.empty()) return true;
    if (choice->external_tools_seen) {
        error_text = "archive stream choice external calls were already emitted";
        return false;
    }
    if (emitted_tool_calls_ > k_max_items || calls.size() > k_max_items - emitted_tool_calls_) {
        error_text = "archive stream tool call count exceeds the 4096 call limit";
        return false;
    }
    size_t admitted_delta = 0;
    size_t event_count = (protocol_ == protocol::chat || protocol_ == protocol::native) ? 1 : 0;
    for (size_t i = 0; i < calls.size(); ++i) {
        const auto & call = calls[i];
        if (call.id.empty() || call.name.empty()) {
            error_text = "archive stream external call requires a stable ID and name";
            return false;
        }
        if (server_runtime_hub::RuntimeHub::is_runtime_owned_tool(call.name)) {
            error_text = "runtime-owned archive tool calls cannot be emitted to the client";
            return false;
        }
        if (protocol_ == protocol::anthropic) {
            size_t validation_budget = admitted_delta;
            if (!add_size(validation_budget, call.id.size()) || !add_size(validation_budget, call.name.size()) ||
                    !add_size(validation_budget, call.arguments.size()) ||
                    !add_size(validation_budget, call.arguments.size()) ||
                    !add_size(validation_budget, call.arguments.size()) || !add_size(validation_budget, 256) ||
                    admitted_bytes_ > k_max_admitted_bytes ||
                    validation_budget > k_max_admitted_bytes - admitted_bytes_) {
                error_text = "archive stream tool payload exceeds the admission limit";
                return false;
            }
            try {
                const json input = json::parse(call.arguments);
                if (!input.is_object()) {
                    error_text = "Anthropic tool arguments must be a JSON object";
                    return false;
                }
            } catch (...) {
                error_text = "Anthropic tool arguments must be valid JSON objects";
                return false;
            }
        }
        for (size_t j = 0; j < i; ++j) {
            if (calls[j].id == call.id) {
                error_text = "archive stream external call IDs must be unique";
                return false;
            }
        }
        size_t id_wire = 0;
        size_t name_wire = 0;
        size_t arguments_wire = 0;
        if (!encoded_string_size(call.id, id_wire) || !encoded_string_size(call.name, name_wire) ||
                !encoded_string_size(call.arguments, arguments_wire)) {
            error_text = "archive stream tool payload size overflow";
            return false;
        }
        if (!add_size(admitted_delta, call.id.size()) || !add_size(admitted_delta, call.name.size()) ||
                !add_size(admitted_delta, call.arguments.size()) || !add_size(admitted_delta, id_wire) ||
                !add_size(admitted_delta, name_wire) || !add_size(admitted_delta, arguments_wire) ||
                !add_size(admitted_delta, 128)) {
            error_text = "archive stream tool payload size overflow";
            return false;
        }
        if (protocol_ == protocol::responses) {
            event_count += 1 + (call.arguments.empty() ? 0 : 1);
            const std::string item_id = "fc_" + call.id;
            // Retain the raw arguments, then materialize and serialize them
            // in the final response; count all copies in addition to the delta.
            if (!add_size(admitted_delta, call.arguments.size()) ||
                    !add_size(admitted_delta, call.arguments.size()) ||
                    !add_size(admitted_delta, arguments_wire) ||
                    !add_size(admitted_delta, arguments_wire) ||
                    !add_size(admitted_delta, arguments_wire) ||
                    !add_size(admitted_delta, sizeof(item_state)) ||
                    !add_size(admitted_delta, sizeof(size_t)) ||
                    !add_size(admitted_delta, std::string("function_call").size()) ||
                    !add_size(admitted_delta, item_id.size()) || !add_size(admitted_delta, call.id.size()) ||
                    !add_size(admitted_delta, call.name.size())) {
                error_text = "archive stream tool payload size overflow";
                return false;
            }
        } else if (protocol_ == protocol::anthropic) {
            event_count += 1 + (call.arguments.empty() ? 0 : 1);
            if (!add_size(admitted_delta, sizeof(item_state)) ||
                    !add_size(admitted_delta, sizeof(size_t)) ||
                    !add_size(admitted_delta, std::string("tool_use").size())) {
                error_text = "archive stream tool payload size overflow";
                return false;
            }
        }
    }
    if (!add_event_cost(admitted_delta, event_count, event_overhead_bytes_)) {
        error_text = "archive stream tool payload size overflow";
        return false;
    }
    const size_t retained_items = (protocol_ == protocol::responses || protocol_ == protocol::anthropic)
            ? calls.size() : 0;
    if (!has_item_capacity(retained_items, error_text) || !admit_payload(admitted_delta, error_text)) return false;
    emitted_tool_calls_ += calls.size();

    if (protocol_ == protocol::chat) {
        json tool_deltas = json::array();
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto & call = calls[i];
            tool_deltas.push_back({{"index", i}, {"id", call.id}, {"type", "function"},
                    {"function", {{"name", call.name}, {"arguments", call.arguments}}}});
        }
        json delta = json::object();
        delta["tool_calls"] = std::move(tool_deltas);
        emit_chat_delta(choice_index, delta, output);
    } else if (protocol_ == protocol::responses) {
        for (const auto & call : calls) {
            const std::string item_id = "fc_" + call.id;
            const size_t index = add_response_item(choice_index, "function_call", item_id, call.name);
            items_[index].call_id = call.id;
            items_[index].arguments = call.arguments;
            emit_responses_event("response.output_item.added", {{"type", "response.output_item.added"},
                    {"output_index", items_[index].wire_index},
                    {"item", {{"id", item_id}, {"arguments", ""}, {"call_id", call.id},
                            {"name", call.name}, {"type", "function_call"}, {"status", "in_progress"}}}}, output);
            if (!call.arguments.empty()) {
                emit_responses_event("response.function_call_arguments.delta", {{"type", "response.function_call_arguments.delta"},
                        {"delta", call.arguments}, {"item_id", item_id},
                        {"output_index", items_[index].wire_index}}, output);
            }
        }
    } else if (protocol_ == protocol::anthropic) {
        for (const auto & call : calls) {
            const size_t index = add_anthropic_block(choice_index, "tool_use");
            emit_anthropic_event("content_block_start", {{"type", "content_block_start"},
                    {"index", items_[index].wire_index},
                    {"content_block", {{"type", "tool_use"}, {"id", call.id}, {"name", call.name},
                            {"input", json::object()}}}}, output);
            if (!call.arguments.empty()) {
                emit_anthropic_event("content_block_delta", {{"type", "content_block_delta"},
                        {"index", items_[index].wire_index},
                        {"delta", {{"type", "input_json_delta"}, {"partial_json", call.arguments}}}}, output);
            }
        }
    } else {
        json tool_calls = json::array();
        for (size_t i = 0; i < calls.size(); ++i) {
            const auto & call = calls[i];
            tool_calls.push_back({{"index", i}, {"id", call.id}, {"type", "function"},
                    {"function", {{"name", call.name}, {"arguments", call.arguments}}}});
        }
        output.push_back(format_oai_sse({{"index", choice_index}, {"tool_calls", tool_calls}, {"stop", false}}));
    }
    choice->external_tools_seen = true;
    return true;
}

bool formatter::close_choice_items(size_t choice_index, std::vector<std::string> & output,
        std::string & error_text) {
    size_t close_bytes = 0;
    size_t close_events = 0;
    for (const size_t item_index : choices_[choice_index].item_indices) {
        const auto & item = items_[item_index];
        if (item.closed) continue;
        if (protocol_ == protocol::responses) {
            if (item.kind == "reasoning") {
                close_events += 2;
                size_t encoded = 0;
                if (!encoded_string_size(item.text, encoded) ||
                        !add_size(close_bytes, encoded) || !add_size(close_bytes, encoded)) {
                    error_text = "archive stream close payload size overflow";
                    return false;
                }
            } else if (item.kind == "message") {
                close_events += 3;
                size_t encoded = 0;
                if (!encoded_string_size(item.text, encoded) || !add_size(close_bytes, encoded) ||
                        !add_size(close_bytes, encoded) || !add_size(close_bytes, encoded)) {
                    error_text = "archive stream close payload size overflow";
                    return false;
                }
            } else {
                close_events += 2;
                size_t encoded = 0;
                if (!encoded_string_size(item.arguments, encoded) ||
                        !add_size(close_bytes, encoded) || !add_size(close_bytes, encoded)) {
                    error_text = "archive stream close payload size overflow";
                    return false;
                }
            }
        } else if (protocol_ == protocol::anthropic) {
            close_events += item.kind == "thinking" ? 2 : 1;
        }
    }
    if (!add_event_cost(close_bytes, close_events, event_overhead_bytes_) ||
            !admit_payload(close_bytes, error_text)) return false;
    for (const size_t item_index : choices_[choice_index].item_indices) {
        auto & item = items_[item_index];
        if (item.closed) continue;
        if (protocol_ == protocol::responses) {
            if (item.kind == "reasoning") {
                emit_responses_event("response.reasoning_text.done", {{"type", "response.reasoning_text.done"},
                        {"item_id", item.id}, {"output_index", item.wire_index},
                        {"content_index", 0}, {"text", item.text}}, output);
                json done_item = {{"id", item.id}, {"summary", json::array()}, {"type", "reasoning"},
                        {"content", json::array({{{"type", "reasoning_text"}, {"text", item.text}}})},
                        {"encrypted_content", ""}};
                emit_responses_event("response.output_item.done", {{"type", "response.output_item.done"},
                        {"output_index", item.wire_index}, {"item", done_item}}, output);
            } else if (item.kind == "message") {
                json part = {{"type", "output_text"}, {"annotations", json::array()},
                        {"logprobs", json::array()}, {"text", item.text}};
                emit_responses_event("response.output_text.done", {{"type", "response.output_text.done"},
                        {"item_id", item.id}, {"output_index", item.wire_index},
                        {"content_index", 0}, {"text", item.text}}, output);
                emit_responses_event("response.content_part.done", {{"type", "response.content_part.done"},
                        {"item_id", item.id}, {"output_index", item.wire_index},
                        {"content_index", 0}, {"part", part}}, output);
                emit_responses_event("response.output_item.done", {{"type", "response.output_item.done"},
                        {"output_index", item.wire_index},
                        {"item", {{"type", "message"}, {"status", "completed"}, {"id", item.id},
                                {"content", json::array({part})}, {"role", "assistant"}}}}, output);
            } else {
                emit_responses_event("response.function_call_arguments.done", {{"type", "response.function_call_arguments.done"},
                        {"item_id", item.id}, {"output_index", item.wire_index},
                        {"arguments", item.arguments}}, output);
                emit_responses_event("response.output_item.done", {{"type", "response.output_item.done"},
                        {"output_index", item.wire_index},
                        {"item", {{"id", item.id}, {"type", "function_call"}, {"status", "completed"},
                                {"arguments", item.arguments}, {"call_id", item.call_id}, {"name", item.name}}}}, output);
            }
        } else if (protocol_ == protocol::anthropic) {
            if (item.kind == "thinking") {
                emit_anthropic_event("content_block_delta", {{"type", "content_block_delta"},
                        {"index", item.wire_index},
                        {"delta", {{"type", "signature_delta"}, {"signature", ""}}}}, output);
            }
            emit_anthropic_event("content_block_stop", {{"type", "content_block_stop"},
                    {"index", item.wire_index}}, output);
        }
        item.closed = true;
    }
    return true;
}

bool formatter::choice_done(size_t choice_index, const std::string & finish_reason,
        std::vector<std::string> & output, std::string & error_text, const common_json & native_metadata) {
    if (!check_active(output, error_text)) return false;
    choice_state * choice = nullptr;
    if (!valid_choice(choice_index, choice, error_text)) return false;
    if (finish_reason.empty()) {
        error_text = "archive stream finish reason must be non-empty";
        return false;
    }
    size_t native_metadata_bytes = 0;
    if (!validate_stream_metadata(protocol_, native_metadata, false, native_metadata_bytes, error_text)) return false;
    size_t finish_bytes = finish_reason.size();
    const size_t finish_events = (protocol_ == protocol::chat || protocol_ == protocol::native) ? 1 : 0;
    if (!add_size(finish_bytes, native_metadata_bytes) ||
            !add_size(finish_bytes, native_metadata_bytes) ||
            !add_event_cost(finish_bytes, finish_events, event_overhead_bytes_) ||
            !admit_payload(finish_bytes, error_text)) return false;
    choice->finish_reason = finish_reason;
    if (protocol_ != protocol::chat) choice->final_metadata = native_metadata;
    if (protocol_ == protocol::chat) {
        json finish = json::object();
        finish["index"] = choice_index;
        finish["finish_reason"] = finish_reason;
        finish["delta"] = json::object();
        json chunk = chat_chunk(json::array({finish}));
        for (const char * key : {"loop_guard", "__verbose", "timings"})
            if (native_metadata.contains(key)) chunk[key] = native_metadata.at(key);
        output.push_back(format_oai_sse(chunk));
    } else if (protocol_ == protocol::native) {
        output.push_back(format_oai_sse({{"index", choice_index}, {"content", ""},
                {"stop", true}, {"stop_type", finish_reason}}));
    } else {
        close_choice_items(choice_index, output, error_text);
    }
    choice->done = true;
    return true;
}

std::string formatter::anthropic_stop_reason(const std::string & finish_reason) const {
    if (finish_reason == "length") return "max_tokens";
    if (finish_reason == "tool_calls") return "tool_use";
    if (finish_reason == "stop") return "end_turn";
    return finish_reason;
}

bool formatter::finish(const common_json & aggregate_usage,
        std::vector<std::string> & output, std::string & error_text) {
    if (!check_active(output, error_text)) return false;
    for (const auto & choice : choices_) {
        if (!choice.done) {
            error_text = "archive stream cannot finish before every choice is complete";
            return false;
        }
    }
    if (include_usage_ && !aggregate_usage.is_object()) {
        error_text = "archive stream aggregate usage must be an object";
        return false;
    }
    size_t finish_event_count = 0;
    if (protocol_ == protocol::chat) finish_event_count = include_usage_ ? 2 : 1;
    else if (protocol_ == protocol::responses) finish_event_count = 1;
    else if (protocol_ == protocol::anthropic) finish_event_count = 2;
    size_t finish_bytes = 0;
    if (!add_event_cost(finish_bytes, finish_event_count, event_overhead_bytes_)) {
        error_text = "archive stream finish size overflow";
        return false;
    }
    if (include_usage_) {
        const std::string usage_json = aggregate_usage.dump();
        if (!add_size(finish_bytes, usage_json.size()) || !add_size(finish_bytes, 256)) {
            error_text = "archive stream usage size overflow";
            return false;
        }
    }
    if (!admit_payload(finish_bytes, error_text)) return false;

    if (protocol_ == protocol::chat) {
        if (include_usage_) {
            json chunk = chat_chunk(json::array());
            chunk["usage"] = aggregate_usage;
            output.push_back(format_oai_sse(chunk));
        }
        output.emplace_back("data: [DONE]\n\n");
    } else if (protocol_ == protocol::responses) {
        const bool incomplete = choices_.front().finish_reason == "length";
        const std::string event_name = incomplete ? "response.incomplete" : "response.completed";
        json response = response_data(outer_id_, model_, incomplete ? "incomplete" : "completed", created_at_);
        response["completed_at"] = incomplete ? json(nullptr) : json(static_cast<int64_t>(std::time(nullptr)));
        response["incomplete_details"] = incomplete
                ? json{{"reason", "max_output_tokens"}} : json(nullptr);
        response["output"] = responses_output();
        if (include_usage_) response["usage"] = aggregate_usage;
        json event_data = {{"type", event_name}, {"response", response}};
        if (choices_.front().final_metadata.contains("timings"))
            event_data["timings"] = choices_.front().final_metadata.at("timings");
        emit_responses_event(event_name, event_data, output);
    } else if (protocol_ == protocol::anthropic) {
        const std::string stop_reason = anthropic_stop_reason(choices_.front().finish_reason);
        const auto & final_metadata = choices_.front().final_metadata;
        json delta = {{"type", "message_delta"},
                {"delta", {{"stop_reason", stop_reason},
                        {"stop_sequence", final_metadata.contains("stop_sequence")
                                ? final_metadata.at("stop_sequence") : json(nullptr)}}}};
        if (include_usage_) {
            const int64_t cached = cached_input_tokens(aggregate_usage);
            int64_t input_tokens = usage_value(aggregate_usage, "input_tokens", "prompt_tokens");
            const bool has_uncached_input = aggregate_usage.contains("input_tokens") &&
                    aggregate_usage.at("input_tokens").is_number_integer();
            if (!has_uncached_input && cached > 0) {
                input_tokens = input_tokens > cached ? input_tokens - cached : 0;
            }
            delta["usage"] = {{"input_tokens", input_tokens},
                    {"output_tokens", usage_value(aggregate_usage, "completion_tokens", "output_tokens")}};
            if (cached > 0) delta["usage"]["cache_read_input_tokens"] = cached;
        }
        if (final_metadata.contains("timings")) delta["timings"] = final_metadata.at("timings");
        emit_anthropic_event("message_delta", delta, output);
        emit_anthropic_event("message_stop", {{"type", "message_stop"}}, output);
    }
    terminal_ = true;
    return true;
}

bool formatter::error(const common_json & error_value,
        std::vector<std::string> & output, std::string & error_text) {
    if (!check_active(output, error_text)) return false;
    size_t error_bytes = 256;
    const size_t error_events = protocol_ == protocol::chat || protocol_ == protocol::anthropic ? 2 :
            protocol_ == protocol::native || protocol_ == protocol::responses ? 1 : 0;
    if (!add_size(error_bytes, error_value.dump().size()) ||
            !add_event_cost(error_bytes, error_events, event_overhead_bytes_) ||
            !admit_payload(error_bytes, error_text)) return false;
    if (protocol_ == protocol::chat || protocol_ == protocol::native) {
        json event = {{"error", error_value}};
        output.push_back(format_oai_sse(event));
        if (protocol_ == protocol::chat) output.emplace_back("data: [DONE]\n\n");
    } else if (protocol_ == protocol::responses) {
        for (size_t i = 0; i < choices_.size(); ++i) {
            if (!close_choice_items(i, output, error_text)) return false;
        }
        json response = response_data(outer_id_, model_, "failed", created_at_);
        response["completed_at"] = nullptr;
        response["incomplete_details"] = nullptr;
        response["output"] = responses_output();
        json response_error = error_value;
        if (response_error.is_object() && response_error.contains("code") &&
                response_error.at("code").is_number()) {
            response_error["code"] = "server_error";
        }
        response["error"] = response_error;
        emit_responses_event("response.failed", {{"type", "response.failed"},
                {"response", response}}, output);
    } else {
        for (auto & item : items_) {
            if (item.closed) continue;
            if (item.kind == "thinking") {
                emit_anthropic_event("content_block_delta", {{"type", "content_block_delta"},
                        {"index", item.wire_index},
                        {"delta", {{"type", "signature_delta"}, {"signature", ""}}}}, output);
            }
            emit_anthropic_event("content_block_stop", {{"type", "content_block_stop"},
                    {"index", item.wire_index}}, output);
            item.closed = true;
        }
        emit_anthropic_event("error", {{"type", "error"}, {"error", error_value}}, output);
        emit_anthropic_event("message_stop", {{"type", "message_stop"}}, output);
    }
    terminal_ = true;
    return true;
}

} // namespace server_archive_stream_format
