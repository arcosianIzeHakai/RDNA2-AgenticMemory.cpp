#pragma once
// 1166/1257 - final-response continuation guard.
//
// A refused final response (a standing order forbids ending the turn while
// tasks are open, or a declared definition of done is unverified) forces
// continued work; it never ends the turn with an error. The guard builds the
// blocking context from the real gates, decides whether the turn continues,
// and formats the system-role feedback message.
//
// Continuation has NO token budget of its own. The model keeps its configured
// preset: context, batch/ubatch, generation limit and reasoning budget are
// copied through the decision unchanged, never shrunk and never zeroed. A
// bounded stop is recorded only when continuing is genuinely impossible or
// when the caller's own configured budget (n_predict / time limit) is already
// exhausted - the ordinary stop, not an added continuation bound. Loop
// detection still terminates pathological repetition, and auto-compact
// (context shifting) keeps an oversized context working.

#include "server-definition-of-done.h"
#include "server-standing-orders.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace server_final_response_guard {

// One blocking rule with its verbatim text and source id.
struct block {
    std::string family;    // standing_orders | definition_of_done
    std::string rule_id;
    std::string source_id;
    std::string verbatim;
    std::string reason;
    nlohmann::json state = nlohmann::json::object(); // DoD verdict/evidence state

    nlohmann::json to_json() const;
};

// The final path that produced the attempt. Multi-choice turns run one native
// turn per choice through the ordinary decode path, so they are continuable;
// the audio end and the terminal speculative replay are too. An empty-prompt
// final has nothing to continue on and is the only non-continuable path.
enum class final_path : uint8_t {
    ordinary_completion = 0,
    multi_choice_turn,
    audio_stream_end,
    empty_prompt,
    speculative_replay_terminal,
    orchestration,
};

const char * final_path_name(final_path value);

// Why the attempted final response stopped generating.
struct stop_state {
    std::string stop_detail;          // slot stop detail at the refused attempt
    final_path path = final_path::ordinary_completion;
    // False only when this path genuinely cannot generate again. It is never
    // inferred from the stop detail: the caller that owns the path says so.
    bool can_continue_generation = true;
    bool loop_guard_tripped = false;   // server-loop-guard stopped repetition
    bool context_full = false;         // no space left in the configured context
    bool ctx_shift_enabled = true;     // auto-compact can make room
    bool budget_exhausted = false;     // the caller's own n_predict / time limit
};

// Continue-until-complete: what the owner's "Continue" setting means on the
// server. While a definition-of-done block is open, the turn cannot end on the
// model's say-so or on the ordinary generation budget; it ends when the gate
// passes or a hard bound below is reached. Both bounds are configurable and
// always terminate, so a mission that never verifies cannot loop forever.
struct continue_policy {
    bool enabled = false;
    int  max_rounds = 24;          // hard round bound (always enforced when enabled)
    int  max_stalled_rounds = 0;   // 0 = only the round bound; N = stop after N rounds without progress
};

// Monotonic revisions the caller observes (DoD revision, Argus step revision):
// any change between rounds is progress, an unchanged pair is not.
struct progress_snapshot {
    uint64_t dod_revision = 0;
    uint64_t mission_revision = 0;
    bool operator==(const progress_snapshot & other) const {
        return dod_revision == other.dod_revision && mission_revision == other.mission_revision;
    }
    bool operator!=(const progress_snapshot & other) const { return !(*this == other); }
};

// The configured request preset. The guard only copies it: a continuation
// never changes one of these values.
struct request_preset {
    int32_t n_ctx = -1;
    int32_t n_batch = -1;
    int32_t n_ubatch = -1;
    int32_t n_predict = -1;
    int32_t n_parallel = -1;
    int32_t reasoning_budget_tokens = -1;

    bool operator==(const request_preset & other) const;
    bool operator!=(const request_preset & other) const { return !(*this == other); }
    nlohmann::json to_json() const;
};

struct state {
    int continuations = 0;
    int bounded_stops = 0;
    int64_t last_refusal_ms = 0;
    std::string last_stop_reason;
    // Continue-until-complete bookkeeping, reset with the request.
    int stalled_rounds = 0;
    progress_snapshot last_progress;
    bool has_last_progress = false;
};

enum class action : uint8_t {
    allow = 0,
    continue_work = 1,
    bounded_stop = 2,
};

const char * action_name(action value);

struct decision {
    action act = action::allow;
    std::string feedback;    // system-role message content
    std::string stop_reason; // bounded stop only
    request_preset preset;   // echoed unchanged
    // Continue-until-complete status, always reported for a refused final.
    bool continue_until_complete = false;
    int  round = 0;          // rounds consumed after this decision
    int  max_rounds = 0;
    std::string status;      // allowed | continued | continued_until_complete | <stop reason>

    nlohmann::json to_json() const;
};

// Collects every blocking rule for an attempted final response. `order` is the
// standing-orders verdict (blocked or not); `dod` may be null when the path has
// no definition-of-done gate; `dod_reason` is non-empty when DoD blocks.
std::vector<block> collect(const server_standing_orders::violation & order,
        const server_definition_of_done::gate * dod,
        const std::string & dod_reason);

// Decides what a refused final response does. With no blocks the response is
// allowed. Otherwise the turn continues, unless continuing cannot work: the
// loop guard tripped, the context is full with context shifting disabled, or
// (with continue-until-complete off) the caller's own generation budget is
// already exhausted. Those record a bounded stop reason, never an error.
// With continue-until-complete on and a DoD block open, the ordinary budget
// stop is ignored and only the hard round bound (or the configured no-progress
// bound) terminates the turn.
decision evaluate(const std::vector<block> & blocks,
        const std::vector<std::string> & open_tasks,
        const stop_state & stop, const request_preset & preset,
        state & st, int64_t now_ms,
        const continue_policy & policy = continue_policy(),
        const progress_snapshot & progress = progress_snapshot());

// The system-role message fed back into the conversation.
std::string format_feedback(const std::vector<block> & blocks,
        const std::vector<std::string> & open_tasks);

} // namespace server_final_response_guard
