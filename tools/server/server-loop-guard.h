#pragma once

#include "common.h"
#include "llama.h"

#include "json.h"
#include "nlohmann/json.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// A replayed force-close changes the sampler but does not end the request.
// Finish the already accepted prefix and sample its forced closing token;
// truncating replay here would roll the same intervention back indefinitely.
static inline bool server_loop_guard_continue_replay(bool accepted, bool has_next_token) {
    return accepted || has_next_token;
}

enum server_loop_guard_region {
    SERVER_LOOP_REGION_REASONING,
    SERVER_LOOP_REGION_VISIBLE,
};

struct server_loop_guard_result {
    bool triggered = false;
    std::string kind;
    int32_t period = 0;
    int32_t coverage = 0;
    float score = 0.0f;
};

struct server_loop_guard_telemetry {
    bool triggered = false;
    std::string region;
    std::string detector;
    int32_t period = 0;
    int32_t coverage = 0;
    float score = 0.0f;
    int32_t interventions = 0;
    std::string action;
    int32_t decoded_token_index = 0;
    llama_token token = LLAMA_TOKEN_NULL;
    std::string token_piece;
    std::string reason;
};

class server_loop_guard {
public:
    explicit server_loop_guard(common_reasoning_loop_guard_params params = {});

    void configure(common_reasoning_loop_guard_params params);
    void reset();
    void accept(llama_token token, server_loop_guard_region region);
    bool should_check(server_loop_guard_region region, bool token_is_eog, bool forcing_reasoning_end) const;
    server_loop_guard_result check(server_loop_guard_region region) const;
    int32_t seen(server_loop_guard_region region) const;

private:
    common_reasoning_loop_guard_params params;
    std::vector<llama_token> reasoning_tail;
    std::vector<llama_token> visible_tail;
    int32_t reasoning_seen = 0;
    int32_t visible_seen = 0;

    std::vector<llama_token> & tail(server_loop_guard_region region);
    const std::vector<llama_token> & tail(server_loop_guard_region region) const;

    server_loop_guard_result check_periodic_tail(const std::vector<llama_token> & tokens) const;
    server_loop_guard_result check_ngram_dominance(const std::vector<llama_token> & tokens) const;
    server_loop_guard_result check_low_entropy(const std::vector<llama_token> & tokens) const;
};

// ---------------------------------------------------------------------------
// Step-level loop detection (tool rounds).
//
// The token detectors above stay unchanged. This adds three guards for a turn
// that may continue without a generation bound:
//
//  (a) tool-call signature repetition: name + canonicalized arguments. The
//      same signature repeated is only a SIGNAL - it never stops the model by
//      itself, because legitimate work repeats commands (a rebuild, a retried
//      test). A stop needs the repeated signature AND an identical result hash
//      AND no state delta in between.
//  (b) a no-progress counter keyed on STATE CHANGES, not wording: a delta is a
//      NEW value for a kind (new tool result hash, working-state revision,
//      new archive evidence, admitted artifact, checkpoint advance, a resolved
//      DoD/standing order). N steps without one is a loop regardless of text.
//  (c) an external stop outside the generation budget: a step cap and a wall
//      time cap for the turn, enforced by the caller (the hub's OmegaClaw
//      orchestration budget). Hitting it ends the turn as a bounded stop with
//      a recorded reason, never a crash.
//
// Every threshold is configurable and generous; a warn-level result is
// produced before any stop so the caller can record a diagnostic event.
// ---------------------------------------------------------------------------

struct server_step_guard_limits {
    size_t signature_repeat_warn = 3;
    size_t signature_repeat_stop = 5;
    size_t no_progress_warn      = 12;
    size_t no_progress_stop      = 24;
    size_t max_steps            = 512;
    int64_t max_wall_ms         = 3600000; // one hour
    // Collapse whitespace runs inside string arguments before hashing a tool
    // signature, so "make   build" and "make build" share one identity.
    bool   near_duplicate       = true;

    static server_step_guard_limits from_json(const nlohmann::json & config);
    nlohmann::json to_json() const;
};

enum class server_step_verdict : uint8_t {
    ok = 0,
    signature_loop,
    no_progress,
    step_cap,
    wall_time_cap,
};

const char * server_step_verdict_name(server_step_verdict value);

// Converts tool-call arguments held as common_json into the nlohmann value the
// step guard canonicalizes. common_json's implicit conversion targets a JSON
// *string*, so passing an object argument directly throws type_error.302 at
// the call site; round-tripping the serialized text keeps the shape.
nlohmann::json server_step_guard_arguments(const common_json & value);

struct server_step_guard_result {
    server_step_verdict verdict = server_step_verdict::ok;
    bool warn = false; // diagnostic before a stop; never a stop by itself
    std::string reason;
    std::string signature;
    size_t steps = 0;
    size_t no_progress_steps = 0;
    size_t signature_repeats = 0;
    bool identical_results = true;

    bool stop() const { return verdict != server_step_verdict::ok; }
    nlohmann::json to_json() const;
};

class server_step_guard {
public:
    using clock_fn = std::function<int64_t()>;

    explicit server_step_guard(server_step_guard_limits limits = {}, clock_fn clock = {});

    void configure(server_step_guard_limits limits);
    void reset(int64_t now_ms = -1);

    // Canonical identity of a tool call: name + normalized argument JSON.
    // `near_duplicate` enables whitespace canonicalization inside strings.
    static std::string canonical_signature(const std::string & tool, const nlohmann::json & args,
            bool near_duplicate = true);
    static std::string result_hash(const std::string & result);
    static std::string result_hash(const char * result) {
        return result_hash(std::string(result ? result : ""));
    }

    // The same signature repeated is only a signal; note_tool_result with an
    // identical hash and no state delta is what confirms the loop.
    server_step_guard_result note_tool_call(const std::string & tool, const nlohmann::json & args);
    server_step_guard_result note_tool_result(const std::string & signature, const std::string & result_hash);
    // A real delta. Only a value never seen before for `kind` counts, so a
    // cycle of the same results or revisions is not mistaken for progress.
    server_step_guard_result note_delta(const std::string & kind, const std::string & value);
    // One completed step: applies the external step and wall-time caps.
    server_step_guard_result note_step(int64_t now_ms = -1);
    // Current combined verdict without advancing a step.
    server_step_guard_result check() const;

    const server_step_guard_limits & limits() const { return limits_; }
    nlohmann::json status() const;

private:
    static constexpr size_t max_seen_values = 64;
    static constexpr size_t max_delta_kinds = 16;

    mutable std::mutex mutex_;
    server_step_guard_limits limits_;
    clock_fn clock_;
    int64_t started_ms_ = -1;
    size_t steps_ = 0;
    size_t no_progress_steps_ = 0;
    std::string last_signature_;
    std::string last_result_hash_;
    size_t signature_repeats_ = 0;
    bool identical_results_ = true;
    std::map<std::string, std::deque<std::string>> seen_delta_;
};
