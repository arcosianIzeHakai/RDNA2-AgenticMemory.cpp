#pragma once
// 1207 - Duplex interruption.
//
// A response is a duplex stream: the user can interrupt it while it is being
// produced. On a barge-in the session
//
//   1. stops the live stream (no further output is accepted),
//   2. snapshots the partial output through the existing partial-response
//      archive path (server_partial_archive::capture::save_pending),
//   3. pauses the inference lease through the preemptive scheduler, and
//   4. merges the new user input with the partial answer for the resumed turn.
//
// resume() re-submits/resumes the lease and starts a new response id; the
// caller renders `resume_prompt()` as the tail of the next turn. The partial is
// never lost: a failed archive is reported with its error and can be retried
// with the same stable response id.

#include "nlohmann/json.hpp"
#include "server-preemptive-scheduler.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace server_partial_archive {
class capture;
}

namespace server_duplex {

using json = nlohmann::json;

struct config {
    size_t max_partial_bytes     = 1024 * 1024;
    size_t max_merged_input_bytes = 64 * 1024;
};

enum class state {
    idle,
    streaming,
    interrupted,
    resumed,
    finished,
};

const char * state_name(state value);

// The partial-response sink: exact content/reasoning and the terminal status.
// Returning false keeps the snapshot pending so it can be retried.
using partial_save_fn = std::function<bool(const std::string & content,
        const std::string & reasoning, const std::string & terminal_status,
        std::string & error)>;

struct barge_in_receipt {
    bool        stopped = false;
    bool        lease_paused = false;
    bool        partial_archived = false;
    std::string response_id;
    std::string partial_sha256;
    size_t      partial_bytes = 0;
    std::string merged_input;
    std::string archive_error;
    std::string lease_error;
    json to_json() const;
};

class session {
public:
    explicit session(server_preemptive_scheduler::scheduler * scheduler,
            config cfg = {});
    ~session();
    session(const session &) = delete;
    session & operator=(const session &) = delete;

    // A caller may replace the scheduler or the partial-archive sink; both are
    // seams so the session is testable without a live model.
    void set_scheduler(server_preemptive_scheduler::scheduler * scheduler);
    void set_partial_save(partial_save_fn save);

    // Starts a new streaming response bound to one inference lease.
    bool begin(const std::string & response_id, const std::string & lease_task_id,
            int lease_priority, const std::string & initial_input,
            std::string * error = nullptr);

    // Appends streamed output. Refused once interrupted: a stopped stream can
    // never be extended.
    bool append_output(const std::string & delta, std::string * error = nullptr);

    // Stops the stream, archives the partial and pauses the lease.
    barge_in_receipt barge_in(const std::string & user_input);

    // Resumes with a new response id. The caller renders resume_prompt().
    bool resume(const std::string & new_response_id, std::string * error = nullptr);

    bool finish(std::string * error = nullptr);

    state current_state() const { return state_; }
    const std::string & response_id() const { return response_id_; }
    const std::string & partial() const { return partial_; }
    const std::string & merged_input() const { return merged_input_; }
    const std::string & lease_task_id() const { return lease_task_id_; }
    std::string resume_prompt() const;
    json status() const;

private:
    server_preemptive_scheduler::scheduler * scheduler_ = nullptr;
    std::unique_ptr<server_partial_archive::capture> capture_;
    partial_save_fn   save_;
    config        cfg_;
    state         state_ = state::idle;
    std::string   response_id_;
    std::string   lease_task_id_;
    int           lease_priority_ = 0;
    std::string   initial_input_;
    std::string   partial_;
    std::string   merged_input_;
    size_t        interruptions_ = 0;
    bool          truncated_ = false;
};

} // namespace server_duplex
