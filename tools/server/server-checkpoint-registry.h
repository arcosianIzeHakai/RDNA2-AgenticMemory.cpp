#pragma once
// Checkpoint registry.
//
// Every prompt/decode checkpoint gets a stable ID and metadata so the UI can
// list and restore any of them. It is metadata-only: the checkpoint payload
// stays owned by its slot, and a checkpoint is reported unavailable only when
// its data was evicted - never because it is "too far back". Restore requests
// are queued here and consumed by the slot at a decode boundary.

#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_checkpoint_registry {

using json = nlohmann::json;

// Typed refusal codes. Every mutating call that can refuse reports one:
// callers distinguish "unknown", "evicted", "queue full" and the capacity
// refusals instead of parsing the message text.
enum class error_code : uint8_t {
    none = 0,
    unknown_checkpoint,
    checkpoint_evicted,
    restore_queue_full,
    fork_limit_reached,
    pin_limit_reached,
    storage_exhausted,
    invalid_request,
    // 1219 - the restored state's probe logits do not match the reference.
    fingerprint_mismatch,
    // 1134 - the checkpoint was written under a different adapter stack
    // (persona) than the one active now; restoring it would mix KV state from
    // different weights.
    adapter_mismatch,
};

const char * error_code_name(error_code value);

enum class kind {
    prompt_boundary,
    decode_window,
    manual,
    ssd_snapshot,
};

const char * kind_name(kind value);
bool kind_from_name(const std::string & name, kind & out);

struct entry {
    std::string id;
    kind k = kind::prompt_boundary;
    int64_t token_position = 0;
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;
    std::string label;
    int64_t task_id = -1;
    int64_t created_at_unix_ms = 0;
    uint64_t size_bytes = 0;
    bool is_persistent = false; // pinned: pruning must keep it while possible
    bool available = true;      // payload still owned by its slot
    // 1219 - reference logit fingerprint of a fixed probe, captured when the
    // checkpoint was written. Empty means unverifiable (not verified, not
    // corrupt). A mismatch quarantines the entry.
    std::string logit_fingerprint;
    bool corrupt = false;       // a restore probe proved the payload bad
    // 1134 - adapter stack identity this checkpoint was written under
    // (server_persona_adapters::adapter_identity). Empty means "unknown /
    // legacy" and is never refused.
    std::string adapter_identity;
    // 1124 - restore-queue telemetry: how often this checkpoint was actually
    // consumed from the restore queue. It feeds the residency value.
    uint64_t restore_count = 0;
    int64_t  last_restored_ms = 0;
};

// A counterfactual fork: restore the checkpoint's KV, then continue with a
// changed suffix/settings on a distinct branch and diff it against the parent.
// It rides the restore queue; the descriptor stays until finish_fork().
struct fork_request {
    std::string parent_branch;
    std::string fork_branch;
    std::string diff_against;
    json        settings = json::object();
    int64_t     created_at_unix_ms = 0;
};

// 1171 - KV pairing selector for a workspace tool turn: the newest available,
// uncorrupted checkpoint of a conversation, optionally restricted to one
// branch. A checkpoint keyed under another conversation is never returned.
std::string newest_available_checkpoint(const json & entries,
        const std::string & conversation_id, const std::string & branch_id);

// 1110 - agent-facing KV control scope: a checkpoint may be listed, pinned,
// restored, forked or deleted only from its own conversation. An entry with no
// conversation (legacy/slot-derived) is not foreign.
bool agent_scope_allows(const entry & e, const std::string & conversation_id);

// 1124 - residency value of the checkpoint at conversation/branch/position:
// its restore-queue count, or 0 when no entry matches. It is added to the
// prompt cache's own restore uses when the residency plan ranks candidates.
double residency_value(const json & entries, const std::string & conversation_id,
        const std::string & branch_id, int64_t token_position);

// 1124 - explicit checkpoint residency policy across the VRAM, RAM and SSD
// tiers. The host decides by value: pinned checkpoints are placed first, then
// the remaining capacity is filled by value density. The plan is pure
// accounting - the registry never moves a payload itself.
enum class residency_tier : uint8_t { vram = 0, ram = 1, ssd = 2, evicted = 3 };

const char * residency_tier_name(residency_tier value);

struct residency_candidate {
    std::string id;
    uint64_t    size_bytes   = 0;
    double      value        = 0.0; // expected reuse value; non-finite or <= 0 is worthless
    int64_t     last_used_ms = 0;   // recency tiebreak, newest first
    bool        pinned       = false;
};

struct residency_limits {
    uint64_t vram_bytes = 0;
    uint64_t ram_bytes  = 0;
    uint64_t ssd_bytes  = 0;
};

struct residency_placement {
    std::string    id;
    residency_tier tier = residency_tier::evicted;
    uint64_t       size_bytes = 0;
    double         value = 0.0;
};

struct residency_plan {
    std::vector<residency_placement> placements;
    std::vector<std::string>        omitted_pinned;
    uint64_t vram_bytes = 0, ram_bytes = 0, ssd_bytes = 0;
    double   vram_value = 0.0, ram_value = 0.0, ssd_value = 0.0;
    size_t count(residency_tier tier) const;
    json   account() const;
};

residency_plan plan_checkpoint_residency(const std::vector<residency_candidate> & candidates,
        const residency_limits & limits);

class registry {
public:
    static constexpr size_t max_pending_restores = 8;
    // A fork descriptor protects its checkpoint until finish_fork(), so it is
    // bounded like the restore queue it rides.
    static constexpr size_t max_pending_forks = 8;
    // Metadata entries are bounded. A new entry evicts the oldest unpinned,
    // unavailable or unqueued entry first; a pinned or queued entry is never
    // silently dropped. add() returns an empty id with a typed error when
    // nothing can be evicted.
    static constexpr size_t max_entries = 1024;
    // Capacity kept free for new checkpoints. Pins are refused at max_pins so
    // a checkpoint can always be stored: at most max_pending_restores entries
    // are protected by the restore queue and at most max_pending_forks by fork
    // descriptors, and reserved_slots covers both with room to spare.
    static constexpr size_t reserved_slots = 32;
    static constexpr size_t max_pins = max_entries - reserved_slots;

    // True when this id was pinned or queued so eviction must keep it.
    bool protected_entry(const std::string & id) const;

    // 1134 - adapter-stack identity of the running model (the resolved
    // persona). Checkpoints record the identity they were written under; a
    // restore or fork under a different identity is refused with
    // adapter_mismatch instead of mixing KV state from different weights.
    // Empty (the default) disables the guard for legacy callers.
    void set_active_adapter_identity(std::string identity);
    std::string active_adapter_identity() const;

    // Stable across process restarts for the same conversation/branch/pos/kind.
    static std::string make_id(const std::string & conversation_id,
            const std::string & branch_id, int64_t token_position, kind k);

    // Idempotent: an existing ID keeps its pin and availability, and gains the
    // new metadata (size, label, task). On a capacity refusal returns an empty
    // id and sets error/code (storage_exhausted) instead of failing later.
    std::string add(entry e, std::string * error = nullptr, error_code * code = nullptr);
    // Pinning beyond max_pins is refused here with pin_limit_reached, before a
    // checkpoint needs the reserved slot.
    bool pin(const std::string & id, bool persistent, std::string & error,
            error_code * code = nullptr);
    bool is_pinned(const std::string & id) const;
    size_t pin_count() const;
    size_t entry_count() const;
    bool remove(const std::string & id);
    bool get(const std::string & id, entry & out) const;

    // All entries, optionally filtered by conversation. Includes unavailable
    // (evicted) entries so the UI can explain why a restore is refused.
    json list(const std::string & conversation_id = {}) const;

    // 1110 - agent-facing listing: only entries of the calling conversation
    // plus legacy entries without one. A caller-supplied filter can never
    // widen this scope.
    json list_for_agent(const std::string & conversation_id) const;

    // Reconciles one task after checkpoint creation/pruning: entries of the
    // task that are not in live_ids become unavailable; live ones become
    // available again.
    size_t sync_task(int64_t task_id, const std::vector<std::string> & live_ids);

    // Queues a restore for the slot owning the conversation. Refused only for
    // an unknown or unavailable checkpoint.
    bool request_restore(const std::string & id, std::string & error,
            error_code * code = nullptr);

    // 1219 - restore probe. The reference fingerprint is the sha256 of a
    // fixed probe's quantized logits, captured with the checkpoint. After a
    // restore the caller evaluates the same probe on the restored state and
    // verifies it here: a mismatch marks the entry corrupt and unavailable, so
    // it is never restored again, and the restore status explains why.
    bool set_logit_fingerprint(const std::string & id, const std::string & fingerprint_sha256,
            std::string & error, error_code * code = nullptr);
    struct fingerprint_verdict {
        bool checked = false;  // a reference existed and was compared
        bool matched = false;
        bool corrupt = false;  // this observation quarantined the entry
        std::string detail;
    };
    fingerprint_verdict verify_restore_fingerprint(const std::string & id,
            const std::string & observed_sha256);
    bool peek_restore(entry & out) const;
    bool pop_restore(const std::string & id);
    bool take_restore(entry & out);
    size_t pending_restores() const;
    void record_restore(const std::string & id, bool ok, const std::string & detail);
    json restore_status() const;

    // Counterfactual fork admission. Validates that the checkpoint is known,
    // available and belongs to the descriptor's parent branch; then queues the
    // same restore. Idempotent while pending: the first descriptor wins.
    bool request_fork(const std::string & id, fork_request request, std::string & error,
            error_code * code = nullptr);
    bool peek_fork(const std::string & id, fork_request & out) const;
    // Names the branch a counterfactual run actually landed on. The archive
    // assigns the branch during capture, so the descriptor is completed here
    // before the slot consumes it.
    bool attach_fork_branch(const std::string & conversation_id, const std::string & branch_id);
    // Drops the descriptor and records the outcome for the fork status.
    bool finish_fork(const std::string & id, bool ok, const std::string & detail);
    // Attaches the computed tail diff to the last finished fork, if it belongs
    // to this branch. Returns false when there is no matching fork.
    bool record_fork_diff(const std::string & branch_id, json diff);
    json fork_status() const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, entry> entries_;
    std::deque<std::string> restores_;
    std::map<std::string, fork_request> forks_;
    std::string active_adapter_identity_;
    json last_restore_ = json::object();
    json last_fork_ = json::object();
};

} // namespace server_checkpoint_registry
