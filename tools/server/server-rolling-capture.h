#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Metadata-only controller for a completed rolling snapshot. It never owns
// token, KV, model, or transcript data. Export remains on the model thread.
struct server_rolling_snapshot_id {
    uint64_t request_epoch = 0;
    uint64_t slot_epoch = 0;
    int slot_id = -1;
    std::string profile;
    std::string chat_id;
    std::string branch_id;
    uint64_t prefix_revision = 0;
    std::string prefix_hash;
    size_t token_count = 0;
    std::string tool_hash;
    std::string model_id;
    std::string fingerprint;

    bool operator==(const server_rolling_snapshot_id & other) const;
};

enum class server_rolling_capture_state {
    empty,
    queued,
    pending,
    exporting,
    committed,
    invalidated,
    cancelled,
};

enum class server_rolling_enqueue_result { queued, duplicate, rejected };
enum class server_rolling_claim_result { claimed, no_work, stale_identity, invalid_state };
enum class server_rolling_kind_result { durable_success, yielded, failed };
enum class server_rolling_record_result { pending, committed, stale_identity, invalid_ticket };
enum class server_rolling_mutation_result { no_drain_required, drain_required, fail_closed_mismatch };
enum class server_rolling_shutdown_action { nothing_to_drain, drain_pending };

struct server_rolling_capture_ticket {
    uint64_t serial = 0;
    std::string kind;
    explicit operator bool() const { return serial != 0; }
};

struct server_rolling_shutdown_plan {
    server_rolling_shutdown_action action = server_rolling_shutdown_action::nothing_to_drain;
    size_t max_attempts = 0;
};

class server_rolling_capture_controller {
public:
    static constexpr size_t MAX_KINDS = 16;
    static constexpr size_t MAX_PROFILE_BYTES = 512;
    static constexpr size_t MAX_CHAT_ID_BYTES = 1024;
    static constexpr size_t MAX_BRANCH_ID_BYTES = 512;
    static constexpr size_t MAX_MODEL_ID_BYTES = 1024;
    static constexpr size_t MAX_HASH_BYTES = 128;
    // rolling_kind() is "rolling_" plus a 64-character SHA-256 hex digest.
    static constexpr size_t MAX_KIND_BYTES = 72;
    static constexpr size_t MAX_METADATA_BYTES = 8192;

    // A candidate is not yet a durability obligation. It can be cancelled or
    // invalidated until the completed prefix has been sealed with mark_completed.
    server_rolling_enqueue_result begin_candidate(
            const server_rolling_snapshot_id & id, const std::vector<std::string> & kinds);
    bool mark_completed(const server_rolling_snapshot_id & id);
    bool cancel_candidate(const server_rolling_snapshot_id & id);
    bool invalidate_candidate(const server_rolling_snapshot_id & id);

    // Convenience for completed generation. Its durability obligation cannot
    // be cancelled by a later Stop or request arrival.
    server_rolling_enqueue_result enqueue_completed(
            const server_rolling_snapshot_id & id, const std::vector<std::string> & kinds);

    server_rolling_capture_state state() const;
    bool peek(server_rolling_snapshot_id & id, std::string & next_kind) const;
    server_rolling_claim_result claim(
            const server_rolling_snapshot_id & expected,
            const server_rolling_snapshot_id & live,
            server_rolling_capture_ticket & ticket);
    server_rolling_record_result record_kind(
            const server_rolling_capture_ticket & ticket,
            const server_rolling_snapshot_id & live,
            server_rolling_kind_result result);

    // The caller must drain before mutating/releasing the live KV state.
    server_rolling_mutation_result before_mutation(const server_rolling_snapshot_id & live) const;
    server_rolling_shutdown_plan shutdown_plan(size_t bounded_attempts) const;

    size_t remaining_kinds() const;
    size_t metadata_bytes() const;

private:
    struct kind_entry { std::string name; bool durable = false; };
    server_rolling_snapshot_id id_;
    std::vector<kind_entry> kinds_;
    server_rolling_capture_state state_ = server_rolling_capture_state::empty;
    uint64_t next_ticket_serial_ = 1;
    uint64_t active_ticket_serial_ = 0;
    size_t active_kind_ = 0;
    bool mandatory_drain_ = false;

    static bool valid_metadata(const server_rolling_snapshot_id & id,
                               const std::vector<std::string> & kinds,
                               size_t & metadata_bytes);
    bool same_entry(const server_rolling_snapshot_id & id) const;
    size_t next_pending_kind() const;
};
