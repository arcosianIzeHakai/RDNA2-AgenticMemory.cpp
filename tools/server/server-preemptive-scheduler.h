#pragma once
// 1218 - Preemptive scheduler.
//
// Inference leases {task_id, priority, state, checkpoint_ref}. A switch
// between leases happens only at a ubatch boundary: begin_ubatch() is the one
// safe point, so a running task is never preempted mid-ubatch. When a higher
// priority lease is ready, the running lease is checkpointed (through an
// installed save backend) and paused; the resumed lease restores its
// checkpoint before it continues.
//
// The scheduler is a pure state machine: checkpoint payloads belong to the
// caller's backends (the hub wires the checkpoint registry), so the scheduler
// never fabricates saved state.

#include "server-agent-safety.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_preemptive_scheduler {

enum class lease_state : uint8_t {
    running = 0,
    paused  = 1,
};

const char * lease_state_name(lease_state value);

struct lease {
    std::string task_id;
    int         priority = 0;      // higher runs first
    lease_state state    = lease_state::paused;
    std::string checkpoint_ref;
    uint64_t    ubatches_run   = 0;
    int64_t     tokens_processed = 0;
    int64_t     submitted_seq  = 0;
    int64_t     submitted_ms   = 0;
    int64_t     last_run_ms    = 0;
    // Last sign of life from the owner. A checkpointed lease whose owner stops
    // heartbeating is reclaimed after the lease timeout and its checkpoint is
    // released, so a dead owner cannot pin saved state forever.
    int64_t     last_heartbeat_ms = 0;
    // 1191 - TokenSpeed cache-ownership FSM. It is enforced, not descriptive:
    // INIT (fresh) -> PREFILL (first ownership) -> IDLE (resident, quiescent),
    // IDLE -> SAVE -> IDLE around a checkpoint write, IDLE -> RESTORE ->
    // PREFILL around a checkpoint read, and any owned state -> EVICTED. An
    // illegal transition refuses the operation (the refusals are counted and
    // the last reason is kept in status()), so a checkpoint can never be
    // restored twice, restored into a busy slot or overwritten while owned.
    server_agent_safety::TokenSpeedFSM cache;
};

struct ubatch_decision {
    bool        has_task = false;
    std::string task_id;
    bool        switched = false;          // a different lease takes this ubatch
    bool        checkpoint_required = false;
    std::string checkpoint_ref;
    std::string preempted_task_id;
    std::string error;
};

// The per-ubatch hook used by the generation loop.
enum class boundary_state : uint8_t {
    run = 0,     // the lease owns this ubatch
    parked = 1,  // checkpointed and paused; do not run this ubatch
    refused = 2, // no switch was possible; the caller keeps its current state
};

struct boundary_decision {
    boundary_state state = boundary_state::refused;
    std::string task_id;
    std::string preempted_by;
    std::string checkpoint_ref;
    std::string error;

    nlohmann::json to_json() const;
};

class scheduler {
public:
    using clock_fn   = std::function<int64_t()>;
    using save_fn    = std::function<bool(const std::string & task_id, std::string & checkpoint_ref,
                                         std::string & error)>;
    using restore_fn = std::function<bool(const std::string & task_id, const std::string & checkpoint_ref,
                                         std::string & error)>;
    using release_fn = std::function<bool(const std::string & task_id, const std::string & checkpoint_ref,
                                         std::string & error)>;

    static constexpr size_t max_leases = 32;
    static constexpr int64_t default_lease_timeout_ms = 300000; // 5 minutes

    explicit scheduler(clock_fn clock = {});

    void set_checkpoint_backends(save_fn save, restore_fn restore);
    // Releases the checkpoint payload of a reclaimed lease. Without it the
    // lease is still reclaimed but the checkpoint counts as unreleased.
    void set_checkpoint_release(release_fn release);
    // Owner liveness. Called by the runtime while a lease is parked; a lease
    // that stops heartbeating expires like a never-run one.
    bool heartbeat(const std::string & task_id, std::string * error = nullptr);
    // Runtime configuration (feature registry). The defaults are the
    // constants above; a value below 1 is ignored.
    void set_max_leases(size_t value);
    size_t max_leases_limit() const;
    // When false a running lease is never preempted by a higher priority one.
    void set_priority_preemption(bool enabled);
    bool priority_preemption() const;
    // A lease that never ran and has waited longer than this is dropped at
    // the next boundary read, so a leaked high-priority lease cannot park
    // generation forever. The same timeout is the heartbeat TTL of a
    // checkpointed lease: if its owner stops heartbeating it is reclaimed and
    // its checkpoint released.
    void set_lease_timeout_ms(int64_t value);
    int64_t lease_timeout_ms() const;

    // A new lease starts paused (queued); it takes the next ubatch only if it
    // wins at the boundary.
    bool submit(const std::string & task_id, int priority, std::string * error = nullptr);
    // Removes a finished/cancelled lease. Only outside a ubatch.
    bool complete(const std::string & task_id, std::string * error = nullptr);

    // The ubatch boundary: the only place a switch may happen. Calling it
    // while a ubatch is in flight is refused, never treated as a preemption.
    ubatch_decision begin_ubatch();
    // Ends the ubatch for its owner. A mismatched task id is refused.
    bool end_ubatch(const std::string & task_id, int64_t tokens_delta = 1,
            std::string * error = nullptr);

    bool pause(const std::string & task_id, std::string * error = nullptr);
    bool resume(const std::string & task_id, std::string * error = nullptr);

    // Generation-loop hook, called once per ubatch boundary:
    //  - the top lease takes the ubatch (run; a parked lease restores its
    //    checkpoint first through the installed restore backend)
    //  - any other lease is checkpointed through the save backend, paused and
    //    must not run this ubatch (parked)
    //  - a failed save/restore keeps the current state (refused), never a
    //    half-switched lease
    // boundary_end() must follow a `run` decision.
    boundary_decision boundary_begin(const std::string & task_id);
    bool boundary_end(const std::string & task_id, int64_t tokens_delta = 1,
            std::string * error = nullptr);

    // True when a new lease with this priority could take the boundary: no
    // ubatch in flight, no running lease, and it outranks every existing one.
    // Used by synchronous runtime units so they never disturb running work.
    bool can_take_boundary(int priority) const;
    // True when another lease outranks task_id at the boundary.
    bool outranked(const std::string & task_id) const;

    bool get(const std::string & task_id, lease & out) const;
    std::vector<lease> leases() const;
    size_t active_leases() const;
    std::string running_task() const;
    bool in_ubatch() const;
    nlohmann::json status() const;

private:
    struct entry {
        lease record;
    };
    entry * find_locked(const std::string & task_id);
    const entry * find_locked(const std::string & task_id) const;
    // Drops never-run leases older than the timeout and checkpointed leases
    // whose owner stopped heartbeating. Caller holds mutex_.
    void expire_stale_locked(int64_t now);
    bool stale_locked(const lease & record, int64_t now) const;
    void touch_locked(lease & record, int64_t now);
    // 1191 - one enforced cache-ownership transition. An illegal transition
    // increments cache_refusals_, records the reason and returns false.
    bool cache_transition_locked(lease & record, server_agent_safety::slot_fsm_state next,
            std::string * error);

    mutable std::mutex mutex_;
    std::map<std::string, entry> leases_;
    save_fn save_;
    restore_fn restore_;
    release_fn release_;
    clock_fn clock_;
    int64_t next_seq_ = 1;
    std::string running_;
    bool in_ubatch_ = false;
    size_t max_leases_ = max_leases;
    bool priority_preemption_ = true;
    int64_t lease_timeout_ms_ = default_lease_timeout_ms;
    size_t expired_leases_ = 0;
    size_t released_checkpoints_ = 0;
    size_t unreleased_checkpoints_ = 0;
    std::string last_release_error_;
    size_t cache_refusals_ = 0;
    std::string last_cache_error_;
};

} // namespace server_preemptive_scheduler
