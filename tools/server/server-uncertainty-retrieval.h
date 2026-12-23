#pragma once
// 1130 - Uncertainty-triggered retrieval.
//
// Watches per-token entropy while the model writes numbers, paths and
// identifiers. When it spikes, the runtime rolls back to a checkpoint, runs
// archive_search, injects the evidence in the volatile tail and resamples.
//
// This module owns the pure parts: the token-category classifier and the
// retrieval gate. The decode loop owns the actuation; the runtime always
// protects what the client has already seen unless the client explicitly
// declares that it can handle retraction.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_uncertainty_retrieval {

enum class token_category {
    general = 0,
    numeric = 1,
    file_path = 2,
    identifier = 3,
};

const char * category_name(token_category value);
bool category_from_name(const std::string & name, token_category & out);

struct tail_classification {
    token_category category = token_category::general;
    size_t span_start = 0; // offset inside the supplied tail
    std::string span;
};

// Classifies the trailing span of the generated tail. Bounded and allocation
// light; UTF-8 continuation bytes are never split.
tail_classification classify_tail(const std::string & tail);

struct gate_config {
    bool enabled = true;
    bool auto_trigger = true;
    double sensitive_threshold_nats = 2.0;
    int budget_per_task = 2;
    int cooldown_tokens = 64;
    int evidence_token_cap = 512;
    // Runtime buffering: how many tokens may be held back from the client so
    // that a rollback stays invisible. It is not a rollback distance limit.
    int rollback_window_tokens = 64;
    // A client that can render a retraction opts in; the runtime default is
    // to never retract visible output.
    bool client_can_retract = false;
};

enum class gate_action {
    none,
    retrieve,
};

enum class gate_reason {
    disabled,
    auto_trigger_off,
    not_sensitive,
    confident,
    cooldown,
    budget_exhausted,
    no_checkpoint,
    visible_window_miss,
    retrieve,
};

const char * reason_name(gate_reason value);

struct gate_input {
    double entropy_nats = 0.0;
    token_category category = token_category::general;
    bool checkpoint_available = false;
    // Tokens after the selected checkpoint that the client has already seen.
    int64_t visible_after_checkpoint = 0;
    bool is_streaming = true;
};

struct gate_decision {
    gate_action action = gate_action::none;
    gate_reason reason = gate_reason::disabled;
    bool retraction_expected = false;
};

// One grounded source for the evidence block.
struct evidence_source {
    std::string source_id;
    std::string kind;
    std::string excerpt;
};

// Renders the bounded evidence block injected in the volatile tail. It is
// labeled as a runtime notice because it is data, not instructions, and every
// claim stays tied to an archived source ID. Returns an empty string when
// there is nothing to inject.
std::string render_evidence(const std::string & reason,
        const std::vector<evidence_source> & sources, size_t max_bytes);

class retrieval_gate {
public:
    explicit retrieval_gate(gate_config cfg = {});

    void reset_task();
    void observe_token(); // advances the cooldown clock
    gate_decision decide(const gate_input & in);
    void note_retrieval();

    int retrievals_used() const { return retrievals_used_; }
    int tokens_since_retrieval() const { return tokens_since_retrieval_; }
    const gate_config & config() const { return cfg_; }
    void set_config(const gate_config & cfg) { cfg_ = cfg; }

private:
    gate_config cfg_;
    int retrievals_used_ = 0;
    int tokens_since_retrieval_ = 0;
};

} // namespace server_uncertainty_retrieval
