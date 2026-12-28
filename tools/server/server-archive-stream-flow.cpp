#include "server-archive-stream-flow.h"
#include "server-common.h"

#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

namespace server_archive_stream_flow {
namespace {

using controller = server_archive_stream_state::controller;
using usage_metrics = server_archive_stream_state::usage_metrics;
using tool_classification = server_archive_stream_state::tool_classification;
using format_protocol = server_archive_stream_format::protocol;
using formatter = server_archive_stream_format::formatter;
using json = common_json;
constexpr size_t k_max_compaction_receipt_bytes = 16 * 1024;

bool format_compaction_receipt(const json & supplied, size_t choice_index, size_t round,
        std::string & frame, std::string & error) {
    static constexpr const char * required[] = {
        "compaction_id", "profile_id", "conversation_id", "branch_id",
    };
    constexpr size_t required_count = sizeof(required) / sizeof(required[0]);
    if (!supplied.is_object() || supplied.size() != required_count) {
        error = "compaction receipt must contain exactly the four scoped receipt fields";
        return false;
    }
    json receipt = json::object();
    for (const auto * key : required) {
        if (!supplied.contains(key) || !supplied.at(key).is_string()) {
            error = std::string("compaction receipt has an invalid ") + key;
            return false;
        }
        const auto value = supplied.at(key).get<std::string>();
        if (value.empty() || value.size() > 4096) {
            error = std::string("compaction receipt has an empty or oversized ") + key;
            return false;
        }
        receipt[key] = value;
    }
    receipt["choice_index"] = choice_index;
    receipt["round"] = round;
    try {
        const std::string payload = receipt.dump(); // JSON escapes CR/LF, keeping this one SSE comment line.
        if (payload.size() > k_max_compaction_receipt_bytes) {
            error = "compaction receipt exceeds the 16 KiB wire limit";
            return false;
        }
        frame = ": llama-compaction " + payload + "\n\n";
    } catch (const std::exception &) {
        error = "compaction receipt could not be serialized";
        return false;
    }
    return true;
}

bool message_payload_bytes(const common_chat_msg & message, size_t & bytes) {
    bytes = sizeof(common_chat_msg) + sizeof(size_t) + 4 * sizeof(void *);
    auto add = [&](size_t amount) {
        if (amount > std::numeric_limits<size_t>::max() - bytes) return false;
        bytes += amount;
        return true;
    };
    if (!add(message.role.size()) || !add(message.content.size()) || !add(message.reasoning_content.size()) ||
            !add(message.tool_name.size()) || !add(message.tool_call_id.size()) || !add(message.extra_json.size())) return false;
    for (const auto & part : message.content_parts) {
        if (!add(sizeof(decltype(message.content_parts)::value_type)) || !add(part.type.size()) ||
                !add(part.text.size()) || !add(part.name.size())) return false;
    }
    for (const auto & call : message.tool_calls) {
        if (!add(sizeof(common_chat_tool_call)) || !add(call.name.size()) ||
                !add(call.arguments.size()) || !add(call.id.size())) return false;
    }
    return true;
}

json usage_for_protocol(format_protocol protocol, const usage_metrics & usage) {
    if (protocol == format_protocol::responses) {
        return {{"input_tokens", usage.prompt_tokens}, {"output_tokens", usage.generated_tokens},
                {"total_tokens", usage.prompt_tokens + usage.generated_tokens},
                {"input_tokens_details", {{"cached_tokens", usage.cached_prompt_tokens}}}};
    }
    if (protocol == format_protocol::anthropic) {
        const uint64_t uncached = usage.prompt_tokens - usage.cached_prompt_tokens;
        return {{"prompt_tokens", uncached}, {"input_tokens", uncached},
                {"cache_read_input_tokens", usage.cached_prompt_tokens},
                {"completion_tokens", usage.generated_tokens}, {"output_tokens", usage.generated_tokens}};
    }
    return {{"prompt_tokens", usage.prompt_tokens}, {"completion_tokens", usage.generated_tokens},
            {"total_tokens", usage.prompt_tokens + usage.generated_tokens},
            {"prompt_tokens_details", {{"cached_tokens", usage.cached_prompt_tokens}}}};
}

} // namespace

bool native_text_content(const common_chat_msg & message, std::string & text, std::string & error) {
    error.clear();
    if (!message.content.empty() && !message.content_parts.empty()) {
        error = "native final contains both string content and typed content parts";
        return false;
    }
    if (!message.extra_json.empty() || !message.tool_name.empty() || !message.tool_call_id.empty()) {
        error = "native final contains unsupported message metadata";
        return false;
    }
    std::string candidate = message.content;
    for (const auto & part : message.content_parts) {
        if (part.type != "text" || !part.name.empty()) {
            error = "native final contains unsupported content-part metadata";
            return false;
        }
        if (part.text.size() > std::numeric_limits<size_t>::max() - candidate.size()) {
            error = "native final text-part size overflow";
            return false;
        }
        candidate += part.text;
    }
    text = std::move(candidate);
    return true;
}

struct flow::impl {
    struct choice_state {
        common_chat_msg visible;
        std::string turn_text;
        std::string turn_reasoning;
        std::string finish_reason;
        common_json native_metadata = common_json::object();
        common_chat_msg native_final;
        size_t native_final_bytes = 0;
        bool visible_bytes = false;
        bool saved = false;
        bool complete = false;
    };

    size_t expected_choices;
    format_protocol protocol;
    std::string outer_id;
    std::string model;
    bool include_usage;
    callbacks handlers;
    size_t max_rounds;
    size_t max_payload_bytes;
    bool emit_wire;
    controller state;
    formatter format;
    std::vector<choice_state> choices;
    std::deque<std::string> output_queue;
    size_t active_choice = 0;
    size_t active_round = 0;
    size_t retained_visible_bytes = 0;
    bool started = false;
    bool turn_started = false;
    bool need_start_turn = true;
    bool terminal = false;
    run_status run_state = run_status::running;
    bool stop_finalized = false;
    std::string error_text;

    impl(size_t count, format_protocol wire_protocol, std::string id, std::string model_name,
            bool usage, callbacks cb, size_t rounds, size_t payload_cap, bool wire)
        : expected_choices(count), protocol(wire_protocol), outer_id(std::move(id)),
          model(std::move(model_name)), include_usage(usage), handlers(std::move(cb)),
          max_rounds(rounds), max_payload_bytes(payload_cap), emit_wire(wire),
          state(count, rounds, rounds == 0 ? 0 : 8, payload_cap),
          format(wire_protocol, outer_id, model, count, usage) {
        if (count == 0 || payload_cap == 0 || count > payload_cap / (sizeof(choice_state) + 64)) {
            throw std::invalid_argument("invalid archive stream choice count or retained-payload budget");
        }
        retained_visible_bytes = count * (sizeof(choice_state) + 64);
        choices.resize(count);
        for (auto & choice : choices) choice.visible.role = "assistant";
    }

    bool stopped() const {
        if (!handlers.should_stop) return false;
        try { return handlers.should_stop(); } catch (...) { return true; }
    }

    void enqueue(const std::vector<std::string> & frames) {
        for (const auto & frame : frames) output_queue.push_back(frame);
    }

    bool add_retained(size_t bytes) {
        const size_t captured = state.captured_bytes();
        if (captured > max_payload_bytes || bytes > max_payload_bytes - captured ||
                retained_visible_bytes > max_payload_bytes - captured - bytes) return false;
        retained_visible_bytes += bytes;
        return true;
    }

    bool append_visible(const std::string & text, bool reasoning) {
        if (text.empty()) return true;
        const size_t duplicate_count = reasoning ? 2 : 2;
        if (!reasoning && !choices[active_choice].visible.content_parts.empty()) {
            size_t bytes = 0;
            for (const auto & part : choices[active_choice].visible.content_parts) {
                if (part.text.size() > std::numeric_limits<size_t>::max() - bytes) return false;
                bytes += part.text.size();
            }
            if (!add_retained(bytes)) return false;
            for (const auto & part : choices[active_choice].visible.content_parts)
                choices[active_choice].visible.content += part.text;
            choices[active_choice].visible.content_parts.clear();
        }
        if (text.size() > std::numeric_limits<size_t>::max() / duplicate_count ||
                !add_retained(text.size() * duplicate_count)) return false;
        if (reasoning) {
            choices[active_choice].turn_reasoning += text;
            choices[active_choice].visible.reasoning_content += text;
        } else {
            choices[active_choice].turn_text += text;
            choices[active_choice].visible.content += text;
        }
        choices[active_choice].visible_bytes = true;
        return true;
    }

    bool emit_visible_diffs(const std::vector<common_chat_msg_diff> & diffs,
            const common_json & native_metadata, std::vector<std::string> & frames) {
        std::vector<server_archive_stream_state::partial_delta> raw;
        raw.reserve(diffs.size());
        for (const auto & diff : diffs) {
            server_archive_stream_state::partial_delta item;
            item.content_delta = diff.content_delta;
            item.reasoning_delta = diff.reasoning_content_delta;
            item.tool_call_index = diff.tool_call_index;
            item.tool_call_delta = diff.tool_call_delta;
            raw.push_back(std::move(item));
        }
        const auto visible = state.visible_partial_diffs(active_choice, active_round, raw,
                [](const std::string &) { return tool_classification::unclassified; });
        std::vector<common_chat_msg_diff> filtered;
        filtered.reserve(visible.size());
        for (const auto & item : visible) {
            if (!append_visible(item.content_delta, false) ||
                    !append_visible(item.reasoning_delta, true)) return false;
            common_chat_msg_diff diff;
            diff.content_delta = item.content_delta;
            diff.reasoning_content_delta = item.reasoning_delta;
            filtered.push_back(std::move(diff));
        }
        std::string format_error;
        if (!emit_wire) return true;
        if (!format.visible_partial(active_choice, filtered, frames, format_error, native_metadata)) {
            error_text = format_error;
            return false;
        }
        return true;
    }

    bool final_text_suffix(const std::string & final_text, const std::string & final_reasoning,
            std::string & missing_text,
            std::string & missing_reasoning) {
        auto suffix = [&](const std::string & full_text, const std::string & streamed, std::string & missing) {
            if (streamed.empty()) { missing = full_text; return true; }
            if (full_text == streamed) { missing.clear(); return true; }
            if (full_text.size() >= streamed.size() && full_text.compare(0, streamed.size(), streamed) == 0) {
                missing = full_text.substr(streamed.size());
                return true;
            }
            return false;
        };
        if (!suffix(final_text, choices[active_choice].turn_text, missing_text) ||
                !suffix(final_reasoning, choices[active_choice].turn_reasoning, missing_reasoning)) {
            error_text = "native final text does not match the streamed partial prefix";
            return false;
        }
        return true;
    }

    bool save_choice(size_t index, const std::string & status) {
        auto & choice = choices[index];
        if (choice.saved) return true;
        if (!handlers.save_visible) {
            error_text = "visible transcript save callback is not configured";
            return false;
        }
        std::string save_error;
        try {
            if (!handlers.save_visible(index, choice.visible, status, save_error)) {
                error_text = save_error.empty() ? "visible transcript save failed" : save_error;
                return false;
            }
        } catch (const std::exception & e) {
            error_text = std::string("visible transcript save threw: ") + e.what();
            return false;
        } catch (...) { error_text = "visible transcript save threw"; return false; }
        choice.saved = true;
        return true;
    }

    void finalize_stop() noexcept {
        if (stop_finalized) return;
        stop_finalized = true;
        terminal = true;
        run_state = run_status::stopped;
        output_queue.clear();
        state.stop();
        if (active_choice >= choices.size()) return;
        if (handlers.stop_pending) {
            std::string save_error;
            try {
                if (!handlers.stop_pending(active_choice, active_round, save_error)) {
                    error_text = "stopped native turn could not be durably saved: " + save_error;
                    SRV_ERR("%s\n", error_text.c_str());
                }
            } catch (const std::exception & e) {
                SRV_ERR("stopped native turn save threw: %s\n", e.what());
            } catch (...) { SRV_ERR("%s", "stopped native turn save threw\n"); }
        }
        if (choices[active_choice].visible_bytes) {
            try {
                if (!save_choice(active_choice, "stopped")) SRV_ERR("%s\n", error_text.c_str());
            } catch (...) { SRV_ERR("%s", "stopped visible transcript save threw\n"); }
        }
    }

    bool failure_frame(const std::string & reason, const json & supplied_error = json()) {
        error_text = reason;
        output_queue.clear();
        if (active_choice < choices.size()) {
            std::string persistence_error;
            if (handlers.stop_pending) {
                try {
                    if (!handlers.stop_pending(active_choice, active_round, persistence_error)) {
                        error_text += "; pending-turn save failed";
                        if (!persistence_error.empty()) error_text += ": " + persistence_error;
                    }
                } catch (...) { error_text += "; pending-turn save threw"; }
            }
            try {
                if (!save_choice(active_choice, "error")) error_text += "; visible transcript save failed";
            } catch (...) { error_text += "; visible transcript save threw"; }
            turn_started = false;
        }
        json value = supplied_error;
        if (value.is_null()) value = {{"type", "server_error"}, {"message", error_text}};
        else if (error_text != reason) value = {{"type", "server_error"}, {"message", error_text}, {"cause", value}};
        if (!emit_wire) {
            terminal = true;
            run_state = run_status::failed;
            return false;
        }
        if (!started) {
            if (protocol == format_protocol::responses) {
                output_queue.push_back("event: error\ndata: " + json({{"type", "error"}, {"error", value}}).dump() + "\n\n");
            } else if (protocol == format_protocol::anthropic) {
                output_queue.push_back("event: error\ndata: " + json({{"type", "error"},
                        {"error", {{"type", "api_error"}, {"message", json_value(value, "message", error_text)}}}}).dump() + "\n\n");
            } else {
                output_queue.push_back("data: " + json({{"error", value}}).dump() + "\n\n");
                if (protocol == format_protocol::chat) output_queue.emplace_back("data: [DONE]\n\n");
            }
            terminal = true;
            run_state = run_status::failed;
            return true;
        }
        std::vector<std::string> frames;
        std::string formatter_error;
        if (!format.error(value, frames, formatter_error)) {
            if (!formatter_error.empty()) error_text += "; formatter error: " + formatter_error;
            terminal = true;
            run_state = run_status::failed;
            return false;
        }
        enqueue(frames);
        terminal = true;
        run_state = run_status::failed;
        return true;
    }

    bool start_current_turn() {
        if (!need_start_turn) return true;
        if (active_choice >= expected_choices || active_round == std::numeric_limits<size_t>::max() ||
                (max_rounds != 0 && active_round >= max_rounds)) {
            error_text = "archive stream turn limit exceeded";
            return false;
        }
        if (!handlers.start_turn) {
            error_text = "native turn start callback is not configured";
            return false;
        }
        std::string start_error;
        try {
            if (!handlers.start_turn(active_choice, active_round, start_error)) {
                error_text = start_error.empty() ? "native turn start failed" : start_error;
                return false;
            }
        } catch (const std::exception & e) {
            error_text = std::string("native turn start threw: ") + e.what(); return false;
        } catch (...) { error_text = "native turn start threw"; return false; }
        need_start_turn = false;
        turn_started = true;
        return true;
    }

    bool handle_final(const event & incoming) {
        server_archive_stream_state::decision decision;
        if (!state.accept_native_final(active_choice, active_round, incoming.final_message,
                incoming.usage, decision, error_text)) return false;
        const bool final_is_visible = !decision.needs_internal_tools || !decision.external_calls.empty();
        if (final_is_visible && !incoming.native_metadata.is_null() && !incoming.native_metadata.empty()) {
            size_t metadata_bytes = 0;
            try { metadata_bytes = incoming.native_metadata.dump().size(); }
            catch (...) { error_text = "native final metadata could not be serialized for admission"; return false; }
            if (metadata_bytes > max_payload_bytes / 2 || !add_retained(metadata_bytes * 2)) {
                error_text = "native final metadata exceeds the retained-payload budget";
                return false;
            }
        }
        if (state.captured_bytes() > max_payload_bytes ||
                retained_visible_bytes > max_payload_bytes - state.captured_bytes()) {
            error_text = "combined archive stream state exceeds the retained-payload budget";
            return false;
        }
        size_t final_bytes = 0;
        if (!message_payload_bytes(incoming.final_message, final_bytes) ||
                choices[active_choice].native_final_bytes > retained_visible_bytes) {
            error_text = "native final result retained-payload size overflow";
            return false;
        }
        const size_t prior_final_bytes = choices[active_choice].native_final_bytes;
        retained_visible_bytes -= prior_final_bytes;
        if (!add_retained(final_bytes)) {
            retained_visible_bytes += prior_final_bytes;
            error_text = "native final result exceeds the retained-payload budget";
            return false;
        }
        choices[active_choice].native_final = incoming.final_message;
        choices[active_choice].native_final_bytes = final_bytes;
        if (!handlers.journal_final) {
            error_text = "native final journal callback is not configured";
            return false;
        }
        std::string journal_error;
        try {
            if (!handlers.journal_final(active_choice, active_round, incoming.final_message, incoming.usage, journal_error)) {
                error_text = journal_error.empty() ? "native final journal failed" : journal_error;
                return false;
            }
        } catch (const std::exception & e) { error_text = std::string("native final journal threw: ") + e.what(); return false; }
        catch (...) { error_text = "native final journal threw"; return false; }
        if (stopped()) { finalize_stop(); return true; }

        std::string final_text, missing_text, missing_reasoning, content_error;
        if (!native_text_content(incoming.final_message, final_text, content_error)) {
            error_text = content_error;
            return false;
        }
        if (!final_text_suffix(final_text, incoming.final_message.reasoning_content,
                missing_text, missing_reasoning)) return false;

        std::vector<std::string> frames;
        std::string stream_text = missing_text;
        const bool preserve_parts = !emit_wire && !incoming.final_message.content_parts.empty() &&
                choices[active_choice].visible.content.empty() &&
                choices[active_choice].visible.content_parts.empty() &&
                choices[active_choice].turn_text.empty();
        if (preserve_parts) {
            size_t part_bytes = 0;
            for (const auto & part : incoming.final_message.content_parts) {
                const size_t cost = sizeof(common_chat_msg_content_part) + part.type.size() +
                        part.text.size() + part.name.size();
                if (cost > std::numeric_limits<size_t>::max() - part_bytes) {
                    error_text = "native content-parts retained-payload size overflow";
                    return false;
                }
                part_bytes += cost;
            }
            if (!add_retained(part_bytes)) {
                error_text = "native content parts exceed the retained-payload budget";
                return false;
            }
            choices[active_choice].visible.content_parts = incoming.final_message.content_parts;
            choices[active_choice].visible_bytes = true;
            stream_text = final_text;
        } else if (!missing_text.empty() && !append_visible(missing_text, false)) {
            error_text = "native final text exceeds the retained-payload budget";
            return false;
        }
        if (!missing_reasoning.empty() && !append_visible(missing_reasoning, true)) {
            error_text = "native final reasoning exceeds the retained-payload budget";
            return false;
        }
        if (!stream_text.empty() || !missing_reasoning.empty()) {
            common_chat_msg_diff tail;
            tail.content_delta = std::move(stream_text);
            tail.reasoning_content_delta = missing_reasoning;
            if (emit_wire) {
                std::string format_error;
                if (!format.visible_partial(active_choice, {tail}, frames, format_error)) {
                    error_text = format_error;
                    return false;
                }
            }
        }
        enqueue(frames); // Final-only suffix is formatted only after the native final is durable.

        if (decision.needs_internal_tools) {
            std::vector<common_chat_tool_call> owned_calls;
            if (!state.begin_internal_dispatch(active_choice, active_round, owned_calls, error_text)) return false;
            if (!handlers.dispatch_and_project) {
                error_text = "internal dispatch/projection callback is not configured";
                return false;
            }
            std::string receipt, progress_key, dispatch_error;
            if (stopped()) { finalize_stop(); return true; }
            try {
                if (!handlers.dispatch_and_project(active_choice, active_round, owned_calls,
                        receipt, progress_key, dispatch_error)) {
                    // A guard-requested bounded stop is a clean stop, not an
                    // error: the reason was recorded by the dispatcher.
                    if (stopped()) { finalize_stop(); return true; }
                    error_text = dispatch_error.empty() ? "internal dispatch/projection failed" : dispatch_error;
                    return false;
                }
            } catch (const std::exception & e) { error_text = std::string("internal dispatch/projection threw: ") + e.what(); return false; }
            catch (...) { error_text = "internal dispatch/projection threw"; return false; }
            if (!state.acknowledge_durable(active_choice, active_round, receipt, progress_key, error_text)) return false;
            if (state.progress_stalled(active_choice)) {
                // 1153 - a repeated retrieval cycle is a bounded stop, never a
                // request failure: stop re-issuing the same call, keep what was
                // found and finish the turn normally (HTTP 200) instead of
                // aborting the whole request.
                SRV_WRN("%s", "archive retrieval detected a repeated result cycle; finishing the turn with the results found\n");
                append_visible("\n\n[archive retrieval stopped after a repeated result cycle; the results above are what was found.]", false);
                return finish_choice(incoming.finish_reason, {}, incoming.native_metadata);
            }
            if (!decision.external_calls.empty()) {
                return finish_choice(incoming.finish_reason, decision.external_calls, incoming.native_metadata);
            }
            if (stopped()) { finalize_stop(); return true; }
            ++active_round;
            turn_started = false;
            need_start_turn = true;
            choices[active_choice].turn_text.clear();
            choices[active_choice].turn_reasoning.clear();
            return true;
        }
        return finish_choice(incoming.finish_reason, decision.external_calls, incoming.native_metadata);
    }

    bool finish_choice(const std::string & finish_reason,
            const std::vector<common_chat_tool_call> & external_calls, const common_json & native_metadata) {
        if (stopped()) { finalize_stop(); return true; }
        if (!external_calls.empty()) {
            for (const auto & call : external_calls) {
                size_t cost = sizeof(common_chat_tool_call) + call.name.size() + call.arguments.size() + call.id.size();
                if (!add_retained(cost)) {
                    error_text = "visible external calls exceed the archive stream retained-payload budget";
                    return false;
                }
                choices[active_choice].visible.tool_calls.push_back(call);
            }
        }
        if (!save_choice(active_choice, "completed")) return false;
        choices[active_choice].finish_reason = finish_reason.empty() ? "stop" : finish_reason;
        choices[active_choice].native_metadata = native_metadata;
        std::vector<std::string> frames;
        std::string format_error;
        if (emit_wire && !external_calls.empty() &&
                !format.external_tools(active_choice, external_calls, frames, format_error)) {
            error_text = format_error;
            return false;
        }
        if (emit_wire && !format.choice_done(active_choice, choices[active_choice].finish_reason,
                frames, format_error, native_metadata)) {
            error_text = format_error;
            return false;
        }
        enqueue(frames);
        choices[active_choice].complete = true;
        turn_started = false;
        ++active_choice;
        active_round = 0;
        need_start_turn = active_choice < expected_choices;
        return true;
    }

    bool next(std::string & output) {
        output.clear();
        if (terminal) return drain(output);
        if (stopped()) {
            finalize_stop();
            return false;
        }
        if (!started) {
            std::vector<std::string> frames;
            std::string formatter_error;
            if (emit_wire && !format.begin(frames, formatter_error)) {
                failure_frame(formatter_error);
                return drain(output);
            }
            started = true;
            if (emit_wire) enqueue(frames);
        }
        if (!output_queue.empty()) return drain(output);

        while (!terminal) {
            if (stopped()) {
                finalize_stop();
                return false;
            }
            if (active_choice >= expected_choices) {
                usage_metrics total;
                if (!state.total_usage(total, error_text)) {
                    failure_frame(error_text);
                    return drain(output);
                }
                if (total.generated_tokens > std::numeric_limits<uint64_t>::max() - total.prompt_tokens) {
                    failure_frame("aggregate prompt and generated token count overflow");
                    return drain(output);
                }
                if (!emit_wire) {
                    terminal = true;
                    run_state = run_status::completed;
                    return false;
                }
                const json usage = usage_for_protocol(protocol, total);
                std::vector<std::string> frames;
                std::string formatter_error;
                if (!format.finish(usage, frames, formatter_error)) {
                    failure_frame(formatter_error);
                    return drain(output);
                }
                enqueue(frames);
                terminal = true;
                run_state = run_status::completed;
                return drain(output);
            }
            if (!start_current_turn()) {
                failure_frame(error_text);
                return drain(output);
            }
            if (!handlers.next_event) {
                failure_frame("native turn event callback is not configured");
                return drain(output);
            }
            event incoming;
            std::string event_error;
            bool have_event = false;
            try { have_event = handlers.next_event(incoming, event_error); }
            catch (const std::exception & e) { event_error = std::string("native turn event callback threw: ") + e.what(); }
            catch (...) { event_error = "native turn event callback threw"; }
            if (!have_event) {
                if (stopped()) { finalize_stop(); return false; }
                failure_frame(event_error.empty() ? "native turn ended without a final event" : event_error);
                return drain(output);
            }
            if (stopped()) { finalize_stop(); return false; }
            if (incoming.kind == event_kind::heartbeat) {
                if (!emit_wire) continue;
                output = ": ping\n\n";
                return true;
            }
            if (incoming.kind == event_kind::compaction_receipt) {
                if (!emit_wire) continue;
                std::string frame;
                if (!format_compaction_receipt(incoming.compaction_receipt, active_choice,
                        active_round, frame, error_text)) {
                    SRV_WRN("%s\n", "ignoring malformed or oversized compaction receipt notice");
                    error_text.clear();
                    continue;
                }
                if (stopped()) {
                    finalize_stop();
                    return false;
                }
                output = std::move(frame);
                return true;
            }
            if (incoming.kind == event_kind::error) {
                failure_frame("native turn failed", incoming.error_value);
                return drain(output);
            }
            if (incoming.kind == event_kind::partial) {
                std::vector<std::string> frames;
                if (!emit_visible_diffs(incoming.diffs, incoming.native_metadata, frames)) {
                    failure_frame(error_text);
                    return drain(output);
                }
                enqueue(frames);
                if (!output_queue.empty()) return drain(output);
                continue;
            }
            if (incoming.kind == event_kind::final) {
                if (!handle_final(incoming)) {
                    failure_frame(error_text.empty() ? "native final processing failed" : error_text);
                    return drain(output);
                }
                if (!output_queue.empty()) return drain(output);
                continue;
            }
            failure_frame("unknown native stream event kind");
            return drain(output);
        }
        return drain(output);
    }

    bool drain(std::string & output) {
        if (output_queue.empty()) return false;
        output = std::move(output_queue.front());
        output_queue.pop_front();
        return true;
    }
};

flow::flow(size_t expected_choices, server_archive_stream_format::protocol protocol,
        std::string outer_id, std::string model, bool include_usage,
        callbacks handlers, size_t max_rounds, size_t max_payload_bytes, bool emit_wire)
    : impl_(std::make_unique<impl>(expected_choices, protocol, std::move(outer_id), std::move(model),
            include_usage, std::move(handlers), max_rounds, max_payload_bytes, emit_wire)) {}

flow::~flow() {
    if (impl_ && !impl_->terminal) impl_->finalize_stop();
}

bool flow::next(std::string & output) {
    if (!impl_) return false;
    try {
        return impl_->next(output);
    } catch (const std::exception & e) {
        impl_->failure_frame(std::string("archive stream callback failed: ") + e.what());
        return impl_->drain(output);
    }
}

const std::string & flow::last_error() const noexcept {
    static const std::string empty;
    return impl_ ? impl_->error_text : empty;
}

run_status flow::status() const noexcept {
    return impl_ ? impl_->run_state : run_status::failed;
}

bool flow::get_result(result & output, std::string & error) const {
    error.clear();
    if (!impl_ || impl_->run_state != run_status::completed) {
        error = impl_ ? (impl_->error_text.empty() ? "archive stream has not completed" : impl_->error_text)
                      : "archive stream is unavailable";
        return false;
    }
    result candidate;
    candidate.choice_messages.reserve(impl_->choices.size());
    candidate.native_final_messages.reserve(impl_->choices.size());
    candidate.finish_reasons.reserve(impl_->choices.size());
    candidate.choice_native_metadata.reserve(impl_->choices.size());
    candidate.choice_usage.reserve(impl_->choices.size());
    for (size_t i = 0; i < impl_->choices.size(); ++i) {
        const auto & choice = impl_->choices[i];
        if (!choice.complete) {
            error = "archive stream result contains an incomplete choice";
            return false;
        }
        candidate.choice_messages.push_back(choice.visible);
        candidate.native_final_messages.push_back(choice.native_final);
        candidate.finish_reasons.push_back(choice.finish_reason);
        candidate.choice_native_metadata.push_back(choice.native_metadata);
        usage_metrics per_choice;
        if (!impl_->state.choice_usage(i, per_choice)) {
            error = "archive stream result is missing per-choice usage";
            return false;
        }
        candidate.choice_usage.push_back(per_choice);
    }
    if (!impl_->state.total_usage(candidate.usage, error)) return false;
    output = std::move(candidate);
    return true;
}

} // namespace server_archive_stream_flow
