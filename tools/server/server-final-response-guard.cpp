#include "server-final-response-guard.h"

#include <algorithm>
#include <sstream>

namespace server_final_response_guard {

namespace {

constexpr size_t kMaxFeedbackBytes = 16 * 1024;
constexpr size_t kMaxDetailItems   = 16;

std::string clip(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    return text.substr(0, end) + "...";
}

std::string json_text(const nlohmann::json & value, size_t max_bytes) {
    return clip(value.is_string() ? value.get<std::string>() : value.dump(), max_bytes);
}

} // namespace

nlohmann::json block::to_json() const {
    return {
        {"family", family},
        {"rule_id", rule_id},
        {"source_id", source_id},
        {"verbatim", verbatim},
        {"reason", reason},
        {"state", state},
    };
}

bool request_preset::operator==(const request_preset & other) const {
    return n_ctx == other.n_ctx && n_batch == other.n_batch && n_ubatch == other.n_ubatch &&
            n_predict == other.n_predict && n_parallel == other.n_parallel &&
            reasoning_budget_tokens == other.reasoning_budget_tokens;
}

nlohmann::json request_preset::to_json() const {
    return {
        {"n_ctx", n_ctx},
        {"n_batch", n_batch},
        {"n_ubatch", n_ubatch},
        {"n_predict", n_predict},
        {"n_parallel", n_parallel},
        {"reasoning_budget_tokens", reasoning_budget_tokens},
    };
}

const char * final_path_name(final_path value) {
    switch (value) {
        case final_path::ordinary_completion:        return "ordinary_completion";
        case final_path::multi_choice_turn:          return "multi_choice_turn";
        case final_path::audio_stream_end:            return "audio_stream_end";
        case final_path::empty_prompt:               return "empty_prompt";
        case final_path::speculative_replay_terminal: return "speculative_replay_terminal";
        case final_path::orchestration:              return "orchestration";
    }
    return "ordinary_completion";
}

const char * action_name(action value) {
    switch (value) {
        case action::allow:         return "allow";
        case action::continue_work: return "continue_work";
        case action::bounded_stop:  return "bounded_stop";
    }
    return "allow";
}

nlohmann::json decision::to_json() const {
    return {
        {"action", action_name(act)},
        {"feedback", feedback},
        {"stop_reason", stop_reason},
        {"preset", preset.to_json()},
        {"continue_until_complete", continue_until_complete},
        {"round", round},
        {"max_rounds", max_rounds},
        {"status", status},
    };
}

std::vector<block> collect(const server_standing_orders::violation & order,
        const server_definition_of_done::gate * dod,
        const std::string & dod_reason) {
    std::vector<block> blocks;
    if (order.blocked) {
        block b;
        b.family = "standing_orders";
        b.rule_id = order.rule_id;
        b.source_id = order.source_id;
        b.verbatim = order.verbatim;
        b.reason = order.reason;
        blocks.push_back(std::move(b));
    }
    if (!dod_reason.empty()) {
        block b;
        b.family = "definition_of_done";
        b.reason = dod_reason;
        if (dod) b.state = dod->to_json();
        blocks.push_back(std::move(b));
    }
    return blocks;
}

std::string format_feedback(const std::vector<block> & blocks,
        const std::vector<std::string> & open_tasks) {
    const std::string footer =
            "Continue working now. Complete the remaining tasks and verify the "
            "required criteria with evidence. Do not attempt another final response "
            "before all of them are done.\n";

    // The blocking rules are the load-bearing part of the message: the rule
    // text, its source id and the DoD reason are always emitted in full
    // (individually clipped), never truncated away by a long task list.
    std::ostringstream head;
    head << "The final response was refused because unfinished work remains. "
            "This is not an error and the turn continues: keep working until every "
            "open task and every required definition-of-done criterion is complete.\n";
    head << "Blocking rules:\n";
    for (const auto & b : blocks) {
        head << "- ";
        if (b.family == "standing_orders") {
            head << "standing order " << b.rule_id;
            if (!b.source_id.empty()) head << " [source " << b.source_id << "]";
            if (!b.verbatim.empty()) head << ": \"" << clip(b.verbatim, 1024) << "\"";
            if (!b.reason.empty()) head << " (" << clip(b.reason, 1024) << ")";
            head << "\n";
        } else {
            head << "definition of done: " << clip(b.reason, 1024) << "\n";
        }
    }

    // Only the detail section is budgeted: DoD task state and open tasks are
    // appended while they fit; the rest is reported as truncated.
    const std::string head_text = head.str();
    const size_t fixed = head_text.size() + footer.size();
    size_t budget = fixed < kMaxFeedbackBytes ? kMaxFeedbackBytes - fixed : 0;
    const std::string truncation_marker =
            "  - ... (more open work omitted; ask the runtime status for the full list)\n";
    const bool can_mark = budget > truncation_marker.size();
    if (can_mark) budget -= truncation_marker.size(); // reserved, never cut
    std::ostringstream details;
    bool truncated = false;
    auto append = [&](const std::string & line) {
        if (line.size() > budget) { truncated = true; return false; }
        details << line;
        budget -= line.size();
        return true;
    };

    for (const auto & b : blocks) {
        if (b.family != "definition_of_done") continue;
        if (!b.state.is_object() || !b.state.contains("tasks") || !b.state.at("tasks").is_array()) continue;
        size_t shown = 0;
        for (const auto & task : b.state.at("tasks")) {
            if (shown++ >= kMaxDetailItems) { truncated = true; break; }
            const std::string verdict = task.value("verdict", std::string("pending"));
            if (verdict == "complete") continue;
            std::ostringstream line;
            line << "  - task " << clip(task.value("task_id", std::string()), 256)
                 << " verdict=" << verdict;
            const std::string verifier = task.value("verifier", std::string());
            if (!verifier.empty()) line << " verifier=" << clip(verifier, 64);
            if (task.contains("criteria") && task.at("criteria").is_array()) {
                line << " criteria=[";
                size_t index = 0;
                for (const auto & c : task.at("criteria")) {
                    if (index++) line << "; ";
                    line << clip(c.value("id", std::string()), 128);
                    if (c.contains("text")) line << " (" << clip(c.value("text", std::string()), 240) << ")";
                    if (c.value("required", true)) line << " required";
                }
                line << "]";
            }
            if (task.contains("evidence") && task.at("evidence").is_array()) {
                line << " evidence=" << task.at("evidence").size();
            }
            line << "\n";
            if (!append(line.str())) break;
        }
    }

    if (!open_tasks.empty()) {
        if (!append("Open tasks:\n")) {
            // No room for even the header.
        } else {
            size_t shown = 0;
            for (const auto & task : open_tasks) {
                if (shown++ >= kMaxDetailItems) { truncated = true; break; }
                if (!append("- " + clip(task, 512) + "\n")) break;
            }
        }
    }
    if (truncated && can_mark) details << truncation_marker;

    return head_text + details.str() + footer;
}

decision evaluate(const std::vector<block> & blocks,
        const std::vector<std::string> & open_tasks,
        const stop_state & stop, const request_preset & preset, state & st, int64_t now_ms,
        const continue_policy & policy, const progress_snapshot & progress) {
    decision d;
    // The preset is copied through untouched: a continuation never changes
    // context, batch, generation or reasoning settings.
    d.preset = preset;
    d.continue_until_complete = policy.enabled;
    d.max_rounds = policy.enabled ? std::max(1, policy.max_rounds) : 0;
    if (blocks.empty()) {
        d.status = "allowed";
        return d; // allow
    }

    st.last_refusal_ms = now_ms;

    // Continue-until-complete applies only while a definition-of-done block is
    // actually open; a standing-orders-only refusal keeps the ordinary rules.
    bool dod_open = false;
    for (const auto & b : blocks) {
        if (b.family == "definition_of_done") { dod_open = true; break; }
    }
    const bool enforce = policy.enabled && dod_open;
    if (enforce) {
        if (!st.has_last_progress || st.last_progress != progress) {
            st.stalled_rounds = 0;
            st.last_progress = progress;
            st.has_last_progress = true;
        } else {
            ++st.stalled_rounds;
        }
    }

    // A loop-guard trip is the repetition bound: continuing would repeat the
    // same pathological output again.
    if (stop.loop_guard_tripped || stop.stop_detail == "reasoning_loop_guard") {
        d.act = action::bounded_stop;
        d.stop_reason = "loop_guard";
    } else if (!stop.can_continue_generation) {
        // The path itself cannot generate again (an empty prompt): this is the
        // only final path that keeps the bounded-stop net instead of a forced
        // continuation, and the reason names it.
        d.act = action::bounded_stop;
        d.stop_reason = std::string("final_path_without_continuation:") +
                final_path_name(stop.path);
    } else if (stop.context_full && !stop.ctx_shift_enabled) {
        // Auto-compact is disabled, so the continuation has nowhere to go.
        d.act = action::bounded_stop;
        d.stop_reason = "context_full_without_auto_compact";
    } else if (enforce && st.continuations >= std::max(1, policy.max_rounds)) {
        // The hard round bound: always terminates with a clear status even if
        // the gate never passes and the model keeps declaring itself done.
        d.act = action::bounded_stop;
        d.stop_reason = "continue_until_complete_round_bound";
    } else if (enforce && policy.max_stalled_rounds > 0 &&
            st.stalled_rounds >= policy.max_stalled_rounds) {
        // Progress bound: the DoD and the mission revision stopped moving, so
        // more rounds would just repeat the same stalled state.
        d.act = action::bounded_stop;
        d.stop_reason = "continue_until_complete_no_progress";
    } else if (stop.budget_exhausted && !enforce) {
        // The caller's own configured generation budget is spent. This is the
        // ordinary stop, not a bound added by the continuation. With
        // continue-until-complete on, the round bound replaces it.
        d.act = action::bounded_stop;
        d.stop_reason = "generation_budget_exhausted";
    } else {
        // Unbounded continuation: no token cut-off is imposed here.
        d.act = action::continue_work;
        d.feedback = format_feedback(blocks, open_tasks);
    }

    if (d.act == action::continue_work) {
        ++st.continuations;
        d.status = enforce ? "continued_until_complete" : "continued";
    } else if (d.act == action::bounded_stop) {
        ++st.bounded_stops;
        st.last_stop_reason = d.stop_reason;
        d.status = d.stop_reason;
    }
    d.round = st.continuations;
    return d;
}

} // namespace server_final_response_guard
