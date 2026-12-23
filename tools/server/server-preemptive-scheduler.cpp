#include "server-preemptive-scheduler.h"

#include <algorithm>
#include <chrono>

namespace server_preemptive_scheduler {

namespace {

int64_t default_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

const char * lease_state_name(lease_state value) {
    return value == lease_state::running ? "running" : "paused";
}

scheduler::scheduler(clock_fn clock) : clock_(std::move(clock)) {
    if (!clock_) clock_ = default_now_ms;
}

void scheduler::set_checkpoint_backends(save_fn save, restore_fn restore) {
    std::lock_guard<std::mutex> lock(mutex_);
    save_ = std::move(save);
    restore_ = std::move(restore);
}

void scheduler::set_checkpoint_release(release_fn release) {
    std::lock_guard<std::mutex> lock(mutex_);
    release_ = std::move(release);
}

bool scheduler::heartbeat(const std::string & task_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    entry * e = find_locked(task_id);
    if (!e) {
        if (error) *error = "unknown task: " + task_id;
        return false;
    }
    touch_locked(e->record, clock_());
    return true;
}

void scheduler::touch_locked(lease & record, int64_t now) {
    record.last_heartbeat_ms = now;
}

bool scheduler::cache_transition_locked(lease & record,
        server_agent_safety::slot_fsm_state next, std::string * error) {
    std::string why;
    if (!record.cache.transition(next, &why)) {
        ++cache_refusals_;
        last_cache_error_ = record.task_id + ": " + why;
        if (error) *error = last_cache_error_;
        return false;
    }
    return true;
}

bool scheduler::stale_locked(const lease & record, int64_t now) const {
    const bool active = record.state == lease_state::running ||
            (in_ubatch_ && running_ == record.task_id);
    if (active) return false;
    // submitted_ms is always set by submit(), even when the clock starts at 0,
    // so the anchor is never "unknown".
    const int64_t anchor = record.last_heartbeat_ms > 0 ? record.last_heartbeat_ms :
            (record.last_run_ms > 0 ? record.last_run_ms : record.submitted_ms);
    return now - anchor > lease_timeout_ms_;
}

void scheduler::set_max_leases(size_t value) {
    if (value < 1) return;
    std::lock_guard<std::mutex> lock(mutex_);
    max_leases_ = value;
}

size_t scheduler::max_leases_limit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_leases_;
}

void scheduler::set_priority_preemption(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    priority_preemption_ = enabled;
}

bool scheduler::priority_preemption() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return priority_preemption_;
}

void scheduler::set_lease_timeout_ms(int64_t value) {
    if (value < 1) return;
    std::lock_guard<std::mutex> lock(mutex_);
    lease_timeout_ms_ = value;
}

int64_t scheduler::lease_timeout_ms() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lease_timeout_ms_;
}

void scheduler::expire_stale_locked(int64_t now) {
    for (auto it = leases_.begin(); it != leases_.end();) {
        lease & record = it->second.record;
        if (!stale_locked(record, now)) {
            ++it;
            continue;
        }
        // A stale lease is reclaimed: its owner is gone. A saved checkpoint is
        // released through the installed backend so the KV payload does not
        // leak; when no backend exists (or it fails) the lease is still
        // reclaimed but the checkpoint is reported as unreleased.
        if (!record.checkpoint_ref.empty()) {
            bool released = false;
            if (release_) {
                std::string release_error;
                released = release_(record.task_id, record.checkpoint_ref, release_error);
                if (!released) last_release_error_ = release_error;
            }
            if (released) ++released_checkpoints_;
            else ++unreleased_checkpoints_;
        }
        // The lease is being reclaimed: release its cache ownership too. This
        // cannot fail for a submitted lease (every non-terminal state has an
        // EVICTED transition), but a failure is recorded, never hidden, and
        // the reclaim still proceeds because the owner is gone.
        std::string evict_error;
        cache_transition_locked(record, server_agent_safety::slot_fsm_state::EVICTED, &evict_error);
        if (running_ == record.task_id) running_.clear();
        it = leases_.erase(it);
        ++expired_leases_;
    }
}

scheduler::entry * scheduler::find_locked(const std::string & task_id) {
    const auto it = leases_.find(task_id);
    return it == leases_.end() ? nullptr : &it->second;
}

const scheduler::entry * scheduler::find_locked(const std::string & task_id) const {
    const auto it = leases_.find(task_id);
    return it == leases_.end() ? nullptr : &it->second;
}

bool scheduler::submit(const std::string & task_id, int priority, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (task_id.empty() || task_id.size() > 256) {
        if (error) *error = "task_id must be 1..256 bytes";
        return false;
    }
    if (leases_.count(task_id)) {
        if (error) *error = "task is already scheduled: " + task_id;
        return false;
    }
    if (leases_.size() >= max_leases_) {
        if (error) *error = "lease limit reached";
        return false;
    }
    entry e;
    e.record.task_id = task_id;
    e.record.priority = priority;
    e.record.state = lease_state::paused;
    e.record.submitted_seq = next_seq_++;
    e.record.submitted_ms = clock_();
    // 1191 - a lease enters the cache-ownership FSM explicitly; a reused task
    // id can never inherit the cache state of an earlier lease.
    if (!cache_transition_locked(e.record, server_agent_safety::slot_fsm_state::PREFILL, error)) {
        return false;
    }
    leases_.emplace(task_id, std::move(e));
    return true;
}

bool scheduler::complete(const std::string & task_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = leases_.find(task_id);
    if (it == leases_.end()) {
        if (error) *error = "unknown task: " + task_id;
        return false;
    }
    // A paused lease can be retired while another lease owns the in-flight
    // ubatch; only the owner itself must wait for its boundary.
    if (in_ubatch_ && running_ == task_id) {
        if (error) *error = "a lease cannot be completed mid-ubatch";
        return false;
    }
    lease & record = it->second.record;
    // 1191 - a completed lease must not leave owned KV behind: its checkpoint
    // is released through the installed backend before the ownership is
    // evicted. A failure is reported and counted, never silently dropped.
    if (!record.checkpoint_ref.empty()) {
        bool released = false;
        if (release_) {
            std::string release_error;
            released = release_(record.task_id, record.checkpoint_ref, release_error);
            if (!released) last_release_error_ = release_error;
        }
        if (released) ++released_checkpoints_;
        else ++unreleased_checkpoints_;
        record.checkpoint_ref.clear();
    }
    std::string evict_error;
    if (!cache_transition_locked(record, server_agent_safety::slot_fsm_state::EVICTED, &evict_error)) {
        // The lease is being retired; a failed bookkeeping transition is
        // recorded but cannot resurrect it.
    }
    leases_.erase(it);
    if (running_ == task_id) running_.clear();
    return true;
}

ubatch_decision scheduler::begin_ubatch() {
    std::lock_guard<std::mutex> lock(mutex_);
    ubatch_decision decision;
    expire_stale_locked(clock_());
    if (in_ubatch_) {
        // Never a mid-ubatch switch: the same owner continues and the caller
        // is told that a preemption is not possible here.
        decision.has_task = !running_.empty();
        decision.task_id = running_;
        decision.error = "a ubatch is already in flight; switches happen only at a boundary";
        return decision;
    }

    entry * winner = nullptr;
    for (auto & item : leases_) {
        entry & e = item.second;
        if (winner == nullptr ||
                e.record.priority > winner->record.priority ||
                (e.record.priority == winner->record.priority &&
                 e.record.submitted_seq < winner->record.submitted_seq)) {
            winner = &e;
        }
    }
    if (winner == nullptr) return decision;

    entry * current = running_.empty() ? nullptr : find_locked(running_);
    if (current == winner || (current != nullptr && !priority_preemption_)) {
        // Priority preemption disabled: the running lease keeps the ubatch.
        if (!current->record.checkpoint_ref.empty()) {
            // 1191 - a lease that owns a saved checkpoint is not silently run
            // on top of it, which would orphan the saved KV and desync the
            // owner from its checkpoint.
            decision.has_task = true;
            decision.task_id = current->record.task_id;
            decision.error = "current lease still owns a checkpoint; restore it at a boundary first";
            in_ubatch_ = true;
            return decision;
        }
        current->record.state = lease_state::running;
        in_ubatch_ = true;
        decision.has_task = true;
        decision.task_id = current->record.task_id;
        return decision;
    }

    // Checkpoint the running lease before anything switches; a preemption
    // without a durable checkpoint would corrupt the paused work.
    if (current != nullptr) {
        if (!save_) {
            decision.has_task = true;
            decision.task_id = current->record.task_id;
            decision.error = "no checkpoint backend installed; keeping the current lease";
            in_ubatch_ = true;
            return decision;
        }
        if (!current->record.checkpoint_ref.empty()) {
            decision.has_task = true;
            decision.task_id = current->record.task_id;
            decision.error = "current lease already owns a checkpoint; keeping it";
            in_ubatch_ = true;
            return decision;
        }
        std::string fsm_error;
        if (!cache_transition_locked(current->record,
                    server_agent_safety::slot_fsm_state::SAVE, &fsm_error)) {
            decision.has_task = true;
            decision.task_id = current->record.task_id;
            decision.error = "cache ownership refused the save: " + fsm_error;
            in_ubatch_ = true;
            return decision;
        }
        std::string ref;
        std::string save_error;
        if (!save_(current->record.task_id, ref, save_error)) {
            // A failed write returns ownership to the same lease.
            cache_transition_locked(current->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            decision.has_task = true;
            decision.task_id = current->record.task_id;
            decision.error = "checkpoint save failed; keeping the current lease: " + save_error;
            in_ubatch_ = true;
            return decision;
        }
        cache_transition_locked(current->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
        current->record.checkpoint_ref = ref;
        current->record.state = lease_state::paused;
        decision.preempted_task_id = current->record.task_id;
        decision.checkpoint_required = true;
        decision.checkpoint_ref = ref;
    }

    // Restore the winner's checkpoint before it continues.
    if (!winner->record.checkpoint_ref.empty()) {
        std::string fsm_error;
        if (!cache_transition_locked(winner->record,
                    server_agent_safety::slot_fsm_state::RESTORE, &fsm_error)) {
            winner->record.state = lease_state::paused;
            if (current != nullptr) {
                current->record.state = lease_state::running;
                decision.has_task = true;
                decision.task_id = current->record.task_id;
                in_ubatch_ = true;
            }
            decision.error = "cache ownership refused the restore: " + fsm_error;
            return decision;
        }
        std::string restore_error;
        const std::string ref = winner->record.checkpoint_ref;
        if (!restore_ || !restore_(winner->record.task_id, ref, restore_error)) {
            // The read failed: ownership returns to the paused lease, which
            // keeps its checkpoint for a retry.
            cache_transition_locked(winner->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            winner->record.state = lease_state::paused;
            if (current != nullptr) {
                // The current lease's KV was saved before this attempt. It
                // cannot simply keep running while still owning that saved
                // state, so the checkpoint is released before it resumes.
                if (release_) {
                    std::string release_error;
                    if (!release_(current->record.task_id, current->record.checkpoint_ref, release_error)) {
                        last_release_error_ = release_error;
                    }
                }
                current->record.checkpoint_ref.clear();
                current->record.state = lease_state::running;
                decision.has_task = true;
                decision.task_id = current->record.task_id;
                in_ubatch_ = true;
            }
            decision.error = "checkpoint restore failed: " + restore_error;
            return decision;
        }
        cache_transition_locked(winner->record, server_agent_safety::slot_fsm_state::PREFILL, nullptr);
        winner->record.checkpoint_ref.clear();
    }

    winner->record.state = lease_state::running;
    winner->record.last_run_ms = clock_();
    touch_locked(winner->record, winner->record.last_run_ms);
    running_ = winner->record.task_id;
    in_ubatch_ = true;
    decision.has_task = true;
    decision.task_id = winner->record.task_id;
    decision.switched = current != nullptr;
    return decision;
}

nlohmann::json boundary_decision::to_json() const {
    const char * state_name = state == boundary_state::run ? "run" :
            (state == boundary_state::parked ? "parked" : "refused");
    return {
        {"state", state_name},
        {"task_id", task_id},
        {"preempted_by", preempted_by},
        {"checkpoint_ref", checkpoint_ref},
        {"error", error},
    };
}

bool scheduler::end_ubatch(const std::string & task_id, int64_t tokens_delta, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!in_ubatch_) {
        if (error) *error = "no ubatch is in flight";
        return false;
    }
    if (task_id != running_) {
        if (error) *error = "task does not own the in-flight ubatch: " + task_id;
        return false;
    }
    entry * e = find_locked(task_id);
    if (!e) {
        if (error) *error = "running lease disappeared: " + task_id;
        in_ubatch_ = false;
        running_.clear();
        return false;
    }
    e->record.ubatches_run += 1;
    e->record.tokens_processed += std::max<int64_t>(0, tokens_delta);
    e->record.last_run_ms = clock_();
    touch_locked(e->record, e->record.last_run_ms);
    // 1191 - the first executed ubatch ends the initial prefill ownership; a
    // continuing lease is already IDLE and keeps its cache.
    if (e->record.cache.state() == server_agent_safety::slot_fsm_state::PREFILL) {
        cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
    }
    in_ubatch_ = false;
    return true;
}

boundary_decision scheduler::boundary_begin(const std::string & task_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    boundary_decision decision;
    decision.task_id = task_id;
    expire_stale_locked(clock_());
    if (in_ubatch_) {
        decision.state = boundary_state::refused;
        decision.error = "a ubatch is already in flight";
        return decision;
    }
    entry * self = find_locked(task_id);
    if (!self) {
        decision.state = boundary_state::refused;
        decision.error = "unknown task: " + task_id;
        return decision;
    }
    entry * winner = nullptr;
    for (auto & item : leases_) {
        entry & e = item.second;
        if (winner == nullptr ||
                e.record.priority > winner->record.priority ||
                (e.record.priority == winner->record.priority &&
                 e.record.submitted_seq < winner->record.submitted_seq)) {
            winner = &e;
        }
    }
    if (winner != self && priority_preemption_) {
        decision.preempted_by = winner ? winner->record.task_id : std::string();
        if (!save_) {
            decision.state = boundary_state::refused;
            decision.error = "no checkpoint backend installed; keeping the current lease";
            return decision;
        }
        if (!self->record.checkpoint_ref.empty()) {
            decision.state = boundary_state::refused;
            decision.error = "current lease already owns a checkpoint; keeping it";
            return decision;
        }
        std::string fsm_error;
        if (!cache_transition_locked(self->record,
                    server_agent_safety::slot_fsm_state::SAVE, &fsm_error)) {
            decision.state = boundary_state::refused;
            decision.error = "cache ownership refused the save: " + fsm_error;
            return decision;
        }
        std::string ref;
        std::string save_error;
        if (!save_(task_id, ref, save_error)) {
            cache_transition_locked(self->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            decision.state = boundary_state::refused;
            decision.error = "checkpoint save failed; keeping the current lease: " + save_error;
            return decision;
        }
        cache_transition_locked(self->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
        self->record.checkpoint_ref = ref;
        self->record.state = lease_state::paused;
        touch_locked(self->record, clock_());
        if (running_ == task_id) running_.clear();
        decision.state = boundary_state::parked;
        decision.checkpoint_ref = ref;
        return decision;
    }
    // The top lease takes the ubatch; a parked lease restores its checkpoint
    // before it continues.
    if (!self->record.checkpoint_ref.empty()) {
        std::string fsm_error;
        if (!cache_transition_locked(self->record,
                    server_agent_safety::slot_fsm_state::RESTORE, &fsm_error)) {
            decision.state = boundary_state::refused;
            decision.error = "cache ownership refused the restore: " + fsm_error;
            return decision;
        }
        std::string restore_error;
        const std::string ref = self->record.checkpoint_ref;
        if (!restore_ || !restore_(task_id, ref, restore_error)) {
            cache_transition_locked(self->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            decision.state = boundary_state::refused;
            decision.error = "checkpoint restore failed: " + restore_error;
            return decision;
        }
        cache_transition_locked(self->record, server_agent_safety::slot_fsm_state::PREFILL, nullptr);
        self->record.checkpoint_ref.clear();
    }
    self->record.state = lease_state::running;
    self->record.last_run_ms = clock_();
    touch_locked(self->record, self->record.last_run_ms);
    running_ = task_id;
    in_ubatch_ = true;
    decision.state = boundary_state::run;
    return decision;
}

bool scheduler::boundary_end(const std::string & task_id, int64_t tokens_delta, std::string * error) {
    return end_ubatch(task_id, tokens_delta, error);
}

bool scheduler::can_take_boundary(int priority) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (in_ubatch_ || !running_.empty()) return false;
    const int64_t now = clock_();
    for (const auto & item : leases_) {
        if (stale_locked(item.second.record, now)) continue;
        if (item.second.record.priority >= priority) return false;
    }
    return true;
}

bool scheduler::outranked(const std::string & task_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (in_ubatch_ || !priority_preemption_) return false;
    const entry * self = find_locked(task_id);
    if (!self) return false;
    const int64_t now = clock_();
    for (const auto & item : leases_) {
        const lease & record = item.second.record;
        if (record.task_id == task_id) continue;
        if (stale_locked(record, now)) continue;
        if (record.priority > self->record.priority ||
                (record.priority == self->record.priority &&
                 record.submitted_seq < self->record.submitted_seq)) {
            return true;
        }
    }
    return false;
}

bool scheduler::pause(const std::string & task_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (in_ubatch_) {
        if (error) *error = "pause is only allowed at a ubatch boundary";
        return false;
    }
    entry * e = find_locked(task_id);
    if (!e) {
        if (error) *error = "unknown task: " + task_id;
        return false;
    }
    if (e->record.state == lease_state::paused) return true;
    // 1191 - only a lease that actually ran (IDLE: resident cache) can be
    // checkpointed. A never-run lease (PREFILL) has no KV to save, so it is
    // simply parked instead of fabricating an empty checkpoint.
    const bool owns_cache = e->record.cache.state() == server_agent_safety::slot_fsm_state::IDLE;
    if (save_ && owns_cache && e->record.checkpoint_ref.empty()) {
        std::string fsm_error;
        if (!cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::SAVE, &fsm_error)) {
            if (error) *error = "cache ownership refused the save: " + fsm_error;
            return false;
        }
        std::string ref;
        std::string save_error;
        if (!save_(task_id, ref, save_error)) {
            cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            if (error) *error = "checkpoint save failed: " + save_error;
            return false;
        }
        cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
        e->record.checkpoint_ref = ref;
    }
    e->record.state = lease_state::paused;
    touch_locked(e->record, clock_());
    if (running_ == task_id) running_.clear();
    return true;
}

bool scheduler::resume(const std::string & task_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (in_ubatch_) {
        if (error) *error = "resume is only allowed at a ubatch boundary";
        return false;
    }
    entry * e = find_locked(task_id);
    if (!e) {
        if (error) *error = "unknown task: " + task_id;
        return false;
    }
    if (e->record.state == lease_state::running) return true;
    // 1191 - a checkpoint restore writes into the slot's KV. It is only safe
    // while no other lease owns the slot; otherwise two live KV states would
    // silently overwrite each other.
    if (!e->record.checkpoint_ref.empty() && !running_.empty() && running_ != task_id) {
        ++cache_refusals_;
        last_cache_error_ = task_id + ": cannot restore while another lease is running: " + running_;
        if (error) *error = last_cache_error_;
        return false;
    }
    touch_locked(e->record, clock_());
    if (!e->record.checkpoint_ref.empty()) {
        std::string fsm_error;
        if (!cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::RESTORE, &fsm_error)) {
            if (error) *error = "cache ownership refused the restore: " + fsm_error;
            return false;
        }
        std::string restore_error;
        if (!restore_ || !restore_(task_id, e->record.checkpoint_ref, restore_error)) {
            cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::IDLE, nullptr);
            if (error) *error = "checkpoint restore failed: " + restore_error;
            return false;
        }
        cache_transition_locked(e->record, server_agent_safety::slot_fsm_state::PREFILL, nullptr);
        e->record.checkpoint_ref.clear();
    }
    // Stays paused until the boundary picks it; this only makes it ready.
    return true;
}

bool scheduler::get(const std::string & task_id, lease & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const entry * e = find_locked(task_id);
    if (!e) return false;
    out = e->record;
    return true;
}

std::vector<lease> scheduler::leases() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<lease> out;
    out.reserve(leases_.size());
    for (const auto & item : leases_) out.push_back(item.second.record);
    return out;
}

size_t scheduler::active_leases() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return leases_.size();
}

std::string scheduler::running_task() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_;
}

bool scheduler::in_ubatch() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return in_ubatch_;
}

nlohmann::json scheduler::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json items = nlohmann::json::array();
    for (const auto & item : leases_) {
        const auto & r = item.second.record;
        items.push_back({
            {"task_id", r.task_id},
            {"priority", r.priority},
            {"state", lease_state_name(r.state)},
            {"cache_state", server_agent_safety::to_string(r.cache.state())},
            {"checkpoint_ref", r.checkpoint_ref},
            {"ubatches_run", r.ubatches_run},
            {"tokens_processed", r.tokens_processed},
            {"submitted_seq", r.submitted_seq},
            {"last_run_ms", r.last_run_ms},
            {"last_heartbeat_ms", r.last_heartbeat_ms},
        });
    }
    return {
        {"lease_count", leases_.size()},
        {"max_leases", max_leases_},
        {"priority_preemption", priority_preemption_},
        {"lease_timeout_ms", lease_timeout_ms_},
        {"expired_leases", expired_leases_},
        {"released_checkpoints", released_checkpoints_},
        {"unreleased_checkpoints", unreleased_checkpoints_},
        {"last_release_error", last_release_error_},
        {"cache_ownership_refusals", cache_refusals_},
        {"last_cache_ownership_error", last_cache_error_},
        {"running", running_},
        {"in_ubatch", in_ubatch_},
        {"leases", std::move(items)},
    };
}

} // namespace server_preemptive_scheduler
