#include "server-archive-response.h"
#include "server-runtime-hub.h"

#include "build-info.h"
#include "server-memory-archive.h"
#include "server-task.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>
#include <set>
#include <utility>

namespace server_archive_response {
namespace {

using json = common_json;
constexpr size_t k_max_payload_bytes = 16 * 1024 * 1024;
constexpr size_t k_max_choices = 64;
constexpr size_t k_max_tool_calls = 4096;
constexpr size_t k_max_metadata_bytes = 512;
constexpr size_t k_max_metadata_depth = 64;

bool add_size(size_t & total, size_t value) {
    if (value > std::numeric_limits<size_t>::max() - total) return false;
    total += value;
    return true;
}

bool add_repeated(size_t & total, size_t value, size_t count) {
    for (size_t i = 0; i < count; ++i) if (!add_size(total, value)) return false;
    return true;
}

bool measure_json(const json & value, size_t depth, size_t & bytes) {
    if (depth > k_max_metadata_depth || !add_size(bytes, 1) || bytes > k_max_payload_bytes) return false;
    if (value.is_number_float() && !std::isfinite(value.get<double>())) return false;
    if (value.is_string()) return add_size(bytes, value.get<std::string>().size()) &&
            bytes <= k_max_payload_bytes;
    if (value.is_array()) {
        for (const auto & item : value) if (!measure_json(item, depth + 1, bytes)) return false;
        return true;
    }
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!add_size(bytes, it.key().size()) || bytes > k_max_payload_bytes ||
                    !measure_json(it.value(), depth + 1, bytes)) return false;
        }
    }
    return true;
}

bool validate_native_metadata(protocol wire_protocol, const json & metadata, size_t & bytes,
        std::string & error, bool partial = false) {
    bytes = 0;
    if (metadata.is_null()) return true;
    if (!metadata.is_object()) {
        error = "native response metadata must be an object";
        return false;
    }
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
        const std::string & key = it.key();
        bool accepted = false;
        bool expected_object = false;
        if (wire_protocol == protocol::chat) {
            accepted = key == "logprobs" || key == "loop_guard" || key == "__verbose" || key == "timings";
            if (partial) accepted = accepted || key == "prompt_progress";
            expected_object = accepted;
        } else if (wire_protocol == protocol::anthropic) {
            accepted = key == "timings" || key == "stop_sequence";
            expected_object = key == "timings";
        } else if (wire_protocol == protocol::responses) {
            accepted = key == "timings" || (partial && key == "prompt_progress");
            expected_object = accepted;
        }
        if (!accepted) {
            error = "native response metadata contains an unsupported field: " + key;
            return false;
        }
        if ((expected_object && !it.value().is_object()) ||
                (wire_protocol == protocol::anthropic && key == "stop_sequence" &&
                        !it.value().is_null() && !it.value().is_string())) {
            error = "native response metadata field has an invalid type: " + key;
            return false;
        }
    }
    if (!measure_json(metadata, 0, bytes) || bytes > k_max_payload_bytes) {
        error = "native response metadata exceeds the retained-payload limit";
        return false;
    }
    return true;
}

bool add_string_estimate(size_t & total, const std::string & value) {
    if (!add_size(total, 2)) return false;
    for (unsigned char c : value) {
        const size_t encoded = c < 0x20 ? 6 : (c == '"' || c == '\\') ? 2 : 1;
        if (!add_size(total, encoded) || total > k_max_payload_bytes) return false;
    }
    return total <= k_max_payload_bytes;
}

bool add_count_estimate(size_t & total, size_t count, size_t per_item) {
    if (count && per_item > std::numeric_limits<size_t>::max() / count) return false;
    return add_size(total, count * per_item) && total <= k_max_payload_bytes;
}

bool estimate_chat_wrapper(const ::server_task_result_cmpl_final & final, size_t & estimate) {
    estimate = 4096; // fixed response/message/metadata object overhead
    const common_chat_msg & message = final.oaicompat_msg;
    if (!add_string_estimate(estimate, final.oaicompat_model) || !add_string_estimate(estimate, final.oaicompat_cmpl_id) ||
            !add_string_estimate(estimate, message.role.empty() ? "assistant" : message.role) ||
            !add_string_estimate(estimate, message.empty() ? final.content.text : message.content) ||
            !add_string_estimate(estimate, message.reasoning_content) ||
            !add_string_estimate(estimate, message.tool_name) || !add_string_estimate(estimate, message.tool_call_id) ||
            !add_string_estimate(estimate, message.extra_json)) return false;
    for (const auto & part : message.content_parts) {
        if (!add_count_estimate(estimate, 1, 128) || !add_string_estimate(estimate, part.type) ||
                !add_string_estimate(estimate, part.text) || !add_string_estimate(estimate, part.name)) return false;
    }
    for (const auto & call : message.tool_calls) {
        if (!add_count_estimate(estimate, 1, 256) || !add_string_estimate(estimate, call.id) ||
                !add_string_estimate(estimate, call.name) || !add_string_estimate(estimate, call.arguments)) return false;
    }

    if (!final.stream) {
        for (const auto & item : final.probs_output) {
            if (!add_count_estimate(estimate, 1, 512) || !add_string_estimate(estimate, item.text_to_send) ||
                    !add_count_estimate(estimate, item.text_to_send.size(), 4)) return false; // JSON byte array
            for (const auto & top : item.probs) {
                if (!add_count_estimate(estimate, 1, 384) || !add_string_estimate(estimate, top.txt) ||
                        !add_count_estimate(estimate, top.txt.size(), 4)) return false;
            }
        }
    }
    if (final.verbose) {
        if (!add_count_estimate(estimate, final.tokens.size(), 16) ||
                !add_string_estimate(estimate, final.prompt) || !add_string_estimate(estimate, final.content.text) ||
                !add_string_estimate(estimate, final.stopping_word) || !add_string_estimate(estimate, final.stop_detail) ||
                !add_string_estimate(estimate, final.generation_params.sampling.generation_prompt) ||
                !add_string_estimate(estimate, final.generation_params.sampling.grammar.grammar) ||
                !add_string_estimate(estimate, final.generation_params.sampling.json_schema) ||
                !add_string_estimate(estimate, final.generation_params.sampling.reasoning_budget_message)) return false;
        const auto & params = final.generation_params;
        const auto & sampling = params.sampling;
        for (const auto & value : params.antiprompt) if (!add_string_estimate(estimate, value)) return false;
        for (const auto & value : params.response_fields) if (!add_string_estimate(estimate, value)) return false;
        for (const auto & value : sampling.dry_sequence_breakers) if (!add_string_estimate(estimate, value)) return false;
        for (const auto & trigger : sampling.grammar_triggers)
            if (!add_string_estimate(estimate, trigger.value) || !add_count_estimate(estimate, 1, 32)) return false;
        if (!add_count_estimate(estimate, sampling.samplers.size(), 64) ||
                !add_count_estimate(estimate, sampling.preserved_tokens.size(), 24) ||
                !add_count_estimate(estimate, sampling.logit_bias.size() + sampling.logit_bias_eog.size(), 64) ||
                !add_count_estimate(estimate, params.lora.size(), 48) ||
                !add_count_estimate(estimate, sampling.reasoning_budget_start.size(), 16) ||
                !add_count_estimate(estimate, sampling.reasoning_budget_forced.size(), 16)) return false;
        for (const auto & ending : sampling.reasoning_budget_end)
            if (!add_count_estimate(estimate, ending.size(), 16)) return false;
    }
    if (final.loop_guard_event.triggered &&
            (!add_string_estimate(estimate, final.loop_guard_event.region) ||
             !add_string_estimate(estimate, final.loop_guard_event.detector) ||
             !add_string_estimate(estimate, final.loop_guard_event.action) ||
             !add_string_estimate(estimate, final.loop_guard_event.token_piece) ||
             !add_string_estimate(estimate, final.loop_guard_event.reason))) return false;
    if (final.stats.is_set() &&
            (!add_string_estimate(estimate, final.stats.cache_source) ||
             !add_string_estimate(estimate, final.stats.cache_reason))) return false;
    return estimate <= k_max_payload_bytes;
}

bool estimate_partial_chat_wrapper(const ::server_task_result_cmpl_partial & partial, size_t & estimate) {
    estimate = 2048;
    if (!add_string_estimate(estimate, partial.oaicompat_cmpl_id) ||
            !add_string_estimate(estimate, partial.oaicompat_model)) return false;
    for (const auto & diff : partial.oaicompat_msg_diffs) {
        if (!add_string_estimate(estimate, diff.content_delta) ||
                !add_string_estimate(estimate, diff.reasoning_content_delta) ||
                !add_string_estimate(estimate, diff.tool_call_delta.id) ||
                !add_string_estimate(estimate, diff.tool_call_delta.name) ||
                !add_string_estimate(estimate, diff.tool_call_delta.arguments)) return false;
    }
    const auto & probability = partial.prob_output;
    if (!probability.probs.empty()) {
        if (!add_count_estimate(estimate, 1, 512) || !add_string_estimate(estimate, probability.text_to_send) ||
                !add_count_estimate(estimate, probability.text_to_send.size(), 4)) return false;
        for (const auto & top : probability.probs) {
            if (!add_count_estimate(estimate, 1, 384) || !add_string_estimate(estimate, top.txt) ||
                    !add_count_estimate(estimate, top.txt.size(), 4)) return false;
        }
    }
    if (partial.stats.is_set() && (!add_string_estimate(estimate, partial.stats.cache_source) ||
            !add_string_estimate(estimate, partial.stats.cache_reason))) return false;
    if (partial.is_progress && !add_count_estimate(estimate, 1, 128)) return false;
    return estimate <= k_max_payload_bytes;
}

std::string responses_message_id(const std::string & outer_id, size_t choice_index) {
    return "msg_" + outer_id + "_" + std::to_string(choice_index);
}

std::string responses_reasoning_id(const std::string & outer_id, size_t choice_index) {
    return "rs_" + outer_id + "_" + std::to_string(choice_index);
}

std::string anthropic_stop_reason(const choice & item) {
    if (item.finish_reason == "length") return "max_tokens";
    if (item.finish_reason == "tool_calls" || !item.message.tool_calls.empty()) return "tool_use";
    if (item.finish_reason == "content_filter") return "refusal";
    if (item.finish_reason == "stop") return "end_turn";
    return item.finish_reason.empty() ? "end_turn" : item.finish_reason;
}

} // namespace

bool capture_native_metadata(protocol wire_protocol, const ::server_task_result_cmpl_final & final,
        common_json & metadata, std::string & error) {
    error.clear();
    if (wire_protocol != protocol::chat && wire_protocol != protocol::responses &&
            wire_protocol != protocol::anthropic) {
        error = "native response metadata protocol is unsupported";
        return false;
    }
    json candidate = json::object();
    try {
        if (wire_protocol == protocol::chat) {
            size_t estimated_bytes = 0;
            if (!estimate_chat_wrapper(final, estimated_bytes)) {
                error = "native Chat metadata estimate exceeds the 16 MiB capture limit";
                return false;
            }
            ::server_task_result_cmpl_final native_final{};
            native_final.stream = final.stream;
            native_final.verbose = final.verbose;
            native_final.index = final.index;
            native_final.id_slot = final.id_slot;
            native_final.n_decoded = final.n_decoded;
            native_final.n_prompt_tokens = final.n_prompt_tokens;
            native_final.n_prompt_tokens_cache = final.n_prompt_tokens_cache;
            native_final.n_tokens_cached = final.n_tokens_cached;
            native_final.has_new_line = final.has_new_line;
            native_final.stop = final.stop;
            native_final.truncated = final.truncated;
            native_final.reasoning_output_tokens = final.reasoning_output_tokens;
            native_final.visible_output_tokens = final.visible_output_tokens;
            native_final.post_sampling_probs = final.post_sampling_probs;
            native_final.loop_guard_event = final.loop_guard_event;
            native_final.stats = final.stats;
            native_final.oaicompat_model = final.oaicompat_model;
            native_final.oaicompat_cmpl_id = final.oaicompat_cmpl_id;
            native_final.oaicompat_msg = final.oaicompat_msg;
            if (final.oaicompat_msg.empty() || final.verbose) native_final.content.text = final.content.text;
            if (!final.stream) native_final.probs_output = final.probs_output;
            if (final.verbose) {
                native_final.tokens = final.tokens;
                native_final.prompt = final.prompt;
                native_final.stopping_word = final.stopping_word;
                native_final.stop_detail = final.stop_detail;
                native_final.generation_params = final.generation_params;
                native_final.response_fields = final.response_fields;
            }
            const json native = native_final.to_json_oaicompat_chat();
            if (!native.is_object() || !native.contains("choices") || !native.at("choices").is_array() ||
                    native.at("choices").size() != 1 || !native.at("choices").front().is_object()) {
                error = "native Chat serializer returned an unexpected choice structure";
                return false;
            }
            const auto & native_choice = native.at("choices").front();
            if (native_choice.contains("logprobs")) candidate["logprobs"] = native_choice.at("logprobs");
            for (const char * key : {"loop_guard", "__verbose", "timings"})
                if (native.contains(key)) candidate[key] = native.at(key);
        } else if (wire_protocol == protocol::responses) {
            if (final.stream && final.stats.is_set()) candidate["timings"] = final.stats.to_json();
        } else if (wire_protocol == protocol::anthropic) {
            size_t estimate = 64;
            if (!add_string_estimate(estimate, final.stopping_word)) {
                error = "native Anthropic metadata estimate exceeds the 16 MiB capture limit";
                return false;
            }
            if (!final.stopping_word.empty()) candidate["stop_sequence"] = final.stopping_word;
            if (final.stats.is_set()) candidate["timings"] = final.stats.to_json();
        }
        size_t validated_bytes = 0;
        if (!validate_native_metadata(wire_protocol, candidate, validated_bytes, error)) return false;
    } catch (const std::exception & e) {
        error = std::string("native response metadata capture failed: ") + e.what();
        return false;
    } catch (...) {
        error = "native response metadata capture failed";
        return false;
    }
    metadata = std::move(candidate);
    return true;
}

bool capture_native_metadata(protocol wire_protocol, const ::server_task_result_cmpl_partial & partial,
        common_json & metadata, std::string & error) {
    error.clear();
    if (wire_protocol != protocol::chat && wire_protocol != protocol::responses &&
            wire_protocol != protocol::anthropic) {
        error = "native response metadata protocol is unsupported";
        return false;
    }
    json candidate = json::object();
    try {
        if (wire_protocol == protocol::chat) {
            size_t estimate = 0;
            if (!estimate_partial_chat_wrapper(partial, estimate)) {
                error = "native Chat partial metadata estimate exceeds the 16 MiB capture limit";
                return false;
            }
            ::server_task_result_cmpl_partial native_partial{};
            native_partial.n_decoded = partial.n_decoded;
            native_partial.index = partial.index;
            native_partial.is_progress = partial.is_progress;
            native_partial.post_sampling_probs = partial.post_sampling_probs;
            native_partial.stats = partial.stats;
            native_partial.progress = partial.progress;
            native_partial.oaicompat_model = partial.oaicompat_model;
            native_partial.oaicompat_cmpl_id = partial.oaicompat_cmpl_id;
            native_partial.oaicompat_msg_diffs = partial.oaicompat_msg_diffs;
            if (!partial.prob_output.probs.empty()) native_partial.prob_output = partial.prob_output;
            const json native = native_partial.to_json_oaicompat_chat();
            if (!native.is_array()) {
                error = "native Chat partial serializer returned an unexpected event structure";
                return false;
            }
            if (!native.empty()) {
                const auto & last = native.back();
                if (!last.is_object()) {
                    error = "native Chat partial serializer returned a malformed event";
                    return false;
                }
                if (last.contains("choices") && last.at("choices").is_array() &&
                        last.at("choices").size() == 1 && last.at("choices").front().is_object() &&
                        last.at("choices").front().contains("logprobs")) {
                    candidate["logprobs"] = last.at("choices").front().at("logprobs");
                }
                for (const char * key : {"timings", "prompt_progress"})
                    if (last.contains(key)) candidate[key] = last.at(key);
            }
        } else if (wire_protocol == protocol::responses) {
            const bool native_event_present = !partial.oai_resp_created || partial.is_progress ||
                    !partial.oaicompat_msg_diffs.empty();
            if (native_event_present && partial.stats.is_set()) candidate["timings"] = partial.stats.to_json();
            if (native_event_present && partial.is_progress) candidate["prompt_progress"] = partial.progress.to_json();
        }
        size_t validated_bytes = 0;
        if (!validate_native_metadata(wire_protocol, candidate, validated_bytes, error, true)) return false;
    } catch (const std::exception & e) {
        error = std::string("native partial response metadata capture failed: ") + e.what();
        return false;
    } catch (...) {
        error = "native partial response metadata capture failed";
        return false;
    }
    metadata = std::move(candidate);
    return true;
}

bool serialize(protocol wire_protocol, const std::string & outer_id, const std::string & model,
        const std::vector<choice> & choices, const usage & aggregate_usage,
        common_json & response, std::string & error) {
    error.clear();
    if (wire_protocol != protocol::chat && wire_protocol != protocol::responses &&
            wire_protocol != protocol::anthropic) {
        error = "archive response protocol is unsupported";
        return false;
    }
    if (choices.empty() || choices.size() > k_max_choices) {
        error = "archive response requires 1 to 64 choices";
        return false;
    }
    if ((wire_protocol == protocol::responses || wire_protocol == protocol::anthropic) && choices.size() != 1) {
        error = "Responses and Anthropic responses require exactly one choice";
        return false;
    }
    if (outer_id.empty() || outer_id.size() > k_max_metadata_bytes || model.size() > k_max_metadata_bytes) {
        error = "archive response ID or model exceeds the 512 byte metadata limit";
        return false;
    }
    if (aggregate_usage.cached_prompt_tokens > aggregate_usage.prompt_tokens) {
        error = "cached prompt tokens exceed total prompt tokens";
        return false;
    }
    if (aggregate_usage.generated_tokens > std::numeric_limits<uint64_t>::max() - aggregate_usage.prompt_tokens) {
        error = "aggregate response token usage overflow";
        return false;
    }

    size_t admitted = sizeof(choice) * choices.size() + outer_id.size() + model.size();
    size_t call_count = 0;
    const size_t copies = wire_protocol == protocol::responses ? 4 :
            wire_protocol == protocol::anthropic ? 4 : 2;
    std::set<size_t> choice_indices;
    std::vector<std::vector<json>> parsed_anthropic_tools;
    parsed_anthropic_tools.reserve(choices.size());
    for (const auto & item : choices) {
        if (!choice_indices.insert(item.index).second) {
            error = "archive response choice indexes must be unique";
            return false;
        }
        if (item.finish_reason.empty()) {
            error = "archive response finish reason must be non-empty";
            return false;
        }
        if (!item.message.content.empty() && !item.message.content_parts.empty()) {
            error = "archive response message cannot contain both content and content parts";
            return false;
        }
        if (wire_protocol != protocol::chat && (!item.message.tool_name.empty() ||
                !item.message.tool_call_id.empty() || !item.message.extra_json.empty())) {
            error = "archive response has native message fields unsupported by this protocol";
            return false;
        }
        size_t native_metadata_bytes = 0;
        if (!validate_native_metadata(wire_protocol, item.native_metadata, native_metadata_bytes, error) ||
                !add_size(admitted, native_metadata_bytes)) {
            if (error.empty()) error = "native response metadata size overflow";
            return false;
        }
        if (!add_size(admitted, sizeof(choice)) || !add_size(admitted, item.finish_reason.size()) ||
                !add_size(admitted, item.message.role.size()) || !add_size(admitted, item.message.content.size()) ||
                !add_size(admitted, item.message.reasoning_content.size())) {
            error = "archive response retained-payload size overflow";
            return false;
        }
        for (const auto & part : item.message.content_parts) {
            if (!add_size(admitted, sizeof(common_chat_msg_content_part)) ||
                    !add_size(admitted, part.type.size()) || !add_size(admitted, part.text.size()) ||
                    !add_size(admitted, part.name.size())) {
                error = "archive response retained-payload size overflow";
                return false;
            }
            // The native JSON response protocols in this serializer only map
            // text content. Refuse unsupported typed parts rather than drop them.
            if (part.type != "text") {
                error = "archive response cannot serialize non-text content parts without loss";
                return false;
            }
        }

        std::set<std::string> tool_ids;
        std::vector<json> parsed_tools;
        parsed_tools.reserve(item.message.tool_calls.size());
        for (const auto & call : item.message.tool_calls) {
            if (call.id.empty() || call.name.empty()) {
                error = "archive response tool calls require stable IDs and names";
                return false;
            }
            if (server_runtime_hub::RuntimeHub::is_runtime_owned_tool(call.name)) {
                error = "runtime-owned archive tool calls cannot be serialized to the client";
                return false;
            }
            if (!tool_ids.insert(call.id).second) {
                error = "archive response tool-call IDs must be unique within a choice";
                return false;
            }
            if (call_count == k_max_tool_calls) {
                error = "archive response tool-call count exceeds the 4096 call limit";
                return false;
            }
            ++call_count;
            if (!add_size(admitted, sizeof(common_chat_tool_call)) || !add_size(admitted, call.id.size()) ||
                    !add_size(admitted, call.name.size()) || !add_size(admitted, call.arguments.size())) {
                error = "archive response retained-payload size overflow";
                return false;
            }
            if (admitted > k_max_payload_bytes / copies) {
                error = "archive response payload exceeds the 16 MiB admission limit";
                return false;
            }
            if (wire_protocol == protocol::anthropic) {
                try {
                    json input = json::parse(call.arguments);
                    if (!input.is_object()) {
                        error = "Anthropic tool arguments must be a JSON object";
                        return false;
                    }
                    parsed_tools.push_back(std::move(input));
                } catch (...) {
                    error = "Anthropic tool arguments must be valid JSON objects";
                    return false;
                }
            }
        }
        parsed_anthropic_tools.push_back(std::move(parsed_tools));
    }

    // Budget conservative copies held by the native choice, protocol response,
    // and JSON serialization. Anthropic parsing can add a tree alongside raw args.
    size_t bounded_bytes = 0;
    if (!add_repeated(bounded_bytes, admitted, copies) || bounded_bytes > k_max_payload_bytes) {
        error = "archive response payload exceeds the 16 MiB admission limit";
        return false;
    }

    const uint64_t total_tokens = aggregate_usage.prompt_tokens + aggregate_usage.generated_tokens;
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    json candidate;
    if (wire_protocol == protocol::chat) {
        json output_choices = json::array();
        for (const auto & item : choices) {
            json message = item.message.to_json_oaicompat();
            json output_choice = {{"index", item.index}, {"message", std::move(message)},
                    {"finish_reason", item.finish_reason}};
            if (item.native_metadata.contains("logprobs"))
                output_choice["logprobs"] = item.native_metadata.at("logprobs");
            output_choices.push_back(std::move(output_choice));
        }
        candidate = {
            {"id", outer_id}, {"object", "chat.completion"}, {"created", created},
            {"model", model}, {"system_fingerprint", std::string(llama_build_info())},
            {"choices", std::move(output_choices)},
            {"usage", {{"prompt_tokens", aggregate_usage.prompt_tokens},
                    {"completion_tokens", aggregate_usage.generated_tokens}, {"total_tokens", total_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", aggregate_usage.cached_prompt_tokens}}}}},
        };
        const auto primary = std::find_if(choices.begin(), choices.end(),
                [](const choice & item) { return item.index == 0; });
        if (primary != choices.end()) {
            const auto & top_metadata = primary->native_metadata;
            for (const char * key : {"loop_guard", "__verbose", "timings"})
                if (top_metadata.contains(key)) candidate[key] = top_metadata.at(key);
        }
    } else if (wire_protocol == protocol::responses) {
        const choice & item = choices.front();
        json output = json::array();
        if (!item.message.reasoning_content.empty()) {
            output.push_back({{"id", responses_reasoning_id(outer_id, item.index)}, {"summary", json::array()},
                    {"type", "reasoning"},
                    {"content", json::array({{{"type", "reasoning_text"}, {"text", item.message.reasoning_content}}})},
                    {"encrypted_content", ""}, {"status", "completed"}});
        }
        json content = json::array();
        if (!item.message.content.empty()) {
            content.push_back({{"type", "output_text"}, {"annotations", json::array()},
                    {"logprobs", json::array()}, {"text", item.message.content}});
        }
        for (const auto & part : item.message.content_parts) {
            content.push_back({{"type", "output_text"}, {"annotations", json::array()},
                    {"logprobs", json::array()}, {"text", part.text}});
        }
        if (!content.empty()) {
            output.push_back({{"id", responses_message_id(outer_id, item.index)}, {"type", "message"},
                    {"status", "completed"}, {"role", item.message.role.empty() ? "assistant" : item.message.role},
                    {"content", std::move(content)}});
        }
        for (const auto & call : item.message.tool_calls) {
            output.push_back({{"id", "fc_" + call.id}, {"type", "function_call"}, {"status", "completed"},
                    {"arguments", call.arguments}, {"call_id", "call_" + call.id}, {"name", call.name}});
        }
        const bool incomplete = item.finish_reason == "length";
        candidate = {{"id", outer_id}, {"object", "response"}, {"created_at", created},
                {"completed_at", incomplete ? json(nullptr) : json(created)}, {"model", model},
                {"status", incomplete ? "incomplete" : "completed"},
                {"incomplete_details", incomplete ? json{{"reason", "max_output_tokens"}} : json(nullptr)},
                {"output", std::move(output)},
                {"usage", {{"input_tokens", aggregate_usage.prompt_tokens},
                        {"output_tokens", aggregate_usage.generated_tokens}, {"total_tokens", total_tokens},
                        {"input_tokens_details", {{"cached_tokens", aggregate_usage.cached_prompt_tokens}}}}}};
    } else {
        const choice & item = choices.front();
        json content = json::array();
        if (!item.message.reasoning_content.empty())
            content.push_back({{"type", "thinking"}, {"thinking", item.message.reasoning_content}});
        if (!item.message.content.empty())
            content.push_back({{"type", "text"}, {"text", item.message.content}});
        for (const auto & part : item.message.content_parts)
            content.push_back({{"type", "text"}, {"text", part.text}});
        for (size_t i = 0; i < item.message.tool_calls.size(); ++i) {
            content.push_back({{"type", "tool_use"}, {"id", item.message.tool_calls[i].id},
                    {"name", item.message.tool_calls[i].name}, {"input", parsed_anthropic_tools.front()[i]}});
        }
        std::string stop_reason = anthropic_stop_reason(item);
        const uint64_t uncached = aggregate_usage.prompt_tokens - aggregate_usage.cached_prompt_tokens;
        candidate = {{"id", outer_id}, {"type", "message"}, {"role", "assistant"}, {"model", model},
                {"content", std::move(content)}, {"stop_reason", stop_reason}, {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", uncached}, {"output_tokens", aggregate_usage.generated_tokens},
                        {"cache_read_input_tokens", aggregate_usage.cached_prompt_tokens}}}};
        const auto & metadata = choices.front().native_metadata;
        if (metadata.contains("stop_sequence")) candidate["stop_sequence"] = metadata.at("stop_sequence");
        if (metadata.contains("timings")) candidate["timings"] = metadata.at("timings");
    }

    response = std::move(candidate);
    return true;
}

} // namespace server_archive_response
