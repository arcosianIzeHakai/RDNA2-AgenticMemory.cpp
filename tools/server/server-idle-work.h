#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

enum class server_idle_work_kind {
    speculative_precompaction,
    model_state_export,
    advisory_plan,
};

struct server_idle_work_key {
    std::string profile;
    std::string chat_id;
    std::string branch_id;
    uint64_t prefix_revision = 0;

    bool operator==(const server_idle_work_key & other) const {
        return profile == other.profile && chat_id == other.chat_id && branch_id == other.branch_id &&
               prefix_revision == other.prefix_revision;
    }
};

// The scheduler owns an immutable bounded copy of the source identifiers and
// hash. The callback must read archived originals by these IDs, never a mutable
// working transcript.
struct server_idle_archive_snapshot {
    uint64_t prefix_revision = 0;
    std::vector<std::string> source_ids;
    std::string source_hash;
};

enum class server_idle_step_result {
    progress, // one bounded unit completed; call again at a later idle boundary
    complete, // result is ready for a revision-checked commit
    failed,   // existing durable state remains authoritative
};

struct server_idle_work_request {
    server_idle_work_kind kind = server_idle_work_kind::speculative_precompaction;
    server_idle_work_key key;
    server_idle_archive_snapshot archive;

    // Called on the model thread only from the queue's all-slots-idle hook.
    // Do one bounded unit and poll should_yield at safe boundaries. Keep any
    // scratch result in the callback closure, not in live slot/KV state. The
    // immutable key/snapshot are passed by const reference to avoid duplicate
    // archive metadata copies. Callbacks must read archived payloads by source
    // ID and retain only bounded incremental state, never a full transcript
    // copy or a reference into mutable working history.
    std::function<server_idle_step_result(
        const server_idle_work_key &, const server_idle_archive_snapshot &,
        const std::function<bool()> & should_yield)> step;

    // Checks current chat/branch/revision/archive hash. It is called before
    // work and before commit. The commit callback must check atomically again
    // and retain events appended after archive.prefix_revision.
    std::function<bool(const server_idle_work_key &, const server_idle_archive_snapshot &)> is_current;
    std::function<void(const server_idle_work_key &, const server_idle_archive_snapshot &)> commit;
    std::function<void(std::exception_ptr)> on_error;
};

enum class server_idle_enqueue_result {
    queued,
    duplicate,
    rejected,
};

struct server_idle_visible_stage_result {
    bool projection_persisted = false;
    bool staging_attempted = false;
    bool staging_failed = false;
};

// Bounded cooperative idle-work scheduler. It does not create threads and
// never waits for a job; its owner calls run_one_step() at safe model-thread
// quiescent boundaries.
class server_idle_work {
public:
    static constexpr size_t MAX_JOBS = 32;
    static constexpr size_t MAX_SOURCE_IDS = 8192;
    static constexpr size_t MAX_SOURCE_BYTES = 2 * 1024 * 1024;
    static constexpr size_t MAX_ID_BYTES = 256;
    static constexpr size_t MAX_KEY_FIELD_BYTES = 256;
    static constexpr size_t MAX_HASH_BYTES = 128;

    // Append one source identifier only when the resulting immutable archive
    // snapshot remains within scheduler bounds. Rejection leaves `source_ids`
    // unchanged so optional staging cannot create a partial snapshot.
    static bool append_source_id_if_bounded(std::vector<std::string> & source_ids,
            const std::string & source_id);

    // Persist the visible projection before offering its new source to
    // optional idle staging. The visible response remains valid if bounded
    // metadata allocation or idle queue submission fails.
    template<typename PersistFn, typename StageFn>
    static server_idle_visible_stage_result persist_visible_then_stage(
            std::vector<std::string> & source_ids, const std::string & source_id,
            PersistFn && persist_projection, StageFn && stage_snapshot) {
        server_idle_visible_stage_result result;
        bool appended = false;
        try {
            appended = append_source_id_if_bounded(source_ids, source_id);
        } catch (...) {
            result.staging_failed = true;
        }

        result.projection_persisted = persist_projection();
        if (!result.projection_persisted || !appended) return result;

        result.staging_attempted = true;
        try {
            stage_snapshot(source_ids);
        } catch (...) {
            result.staging_failed = true;
        }
        return result;
    }

    server_idle_enqueue_result enqueue(server_idle_work_request request);

    // Cancels stale jobs for this chat, including branch switches. A running
    // callback observes cancellation through its next should_yield poll.
    size_t invalidate_chat(const std::string & profile, const std::string & chat_id,
                           const std::string & active_branch, uint64_t current_revision,
                           const std::string & current_source_hash = {});
    size_t cancel_chat(const std::string & profile, const std::string & chat_id);
    // Cancels every queued or running job of this kind without affecting
    // independent work for the same chat. Running callbacks observe the
    // cancellation through should_yield at their next safe boundary.
    size_t cancel_kind(server_idle_work_kind kind);
    void cancel_all();

    // Runs at most one step or one ready commit. should_yield must include
    // queued requests and server termination. Returns true if work was tried.
    bool run_one_step(const std::function<bool()> & should_yield);

    size_t size() const;
    size_t source_bytes() const;

private:
    struct node {
        server_idle_work_request request;
        std::atomic<bool> cancelled{false};
        bool ready_to_commit = false;
        size_t source_bytes = 0;
    };

    mutable std::mutex mutex_;
    std::deque<std::shared_ptr<node>> jobs_;
    size_t source_bytes_ = 0;
    bool running_ = false;

    static bool valid_request(const server_idle_work_request & request, size_t & source_bytes);
    static bool same_identity(const server_idle_work_request & a, const server_idle_work_request & b);
    void erase_cancelled_locked();
};
