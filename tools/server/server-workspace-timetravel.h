#pragma once

// 1171 - workspace time travel.
//
// A turn is a paired checkpoint: a shadow copy of every workspace file the
// turn touches on disk, plus the id of the KV checkpoint that holds the model
// state at the same boundary. Rewinding restores the files exactly and returns
// the KV checkpoint id so the caller can queue the matching model-state
// restore - the two halves are never restored independently by this module.
//
// Pre-images are copied before the first modification of each path in a turn
// (the first copy wins, so a later record can never overwrite the true
// pre-image). A path that did not exist is recorded as absent and removed on
// rewind. Copies and the number of retained turns are bounded; exceeding a
// bound refuses the record instead of silently keeping a partial pre-image.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_workspace_timetravel {

struct file_record {
    std::string path;          // absolute, canonical
    bool        existed = false;
    std::string before_sha256;
    std::string after_sha256;   // set at commit
    uint64_t    before_bytes = 0;
    std::string shadow_path;    // copy of the pre-image (empty when absent)
};

struct turn {
    std::string id;            // "tt-<seq>"
    std::string conversation_id;
    std::string branch_id;
    std::string kv_checkpoint_id;
    int64_t     started_at_ms = 0;
    int64_t     committed_at_ms = 0;
    bool        committed = false;
    bool        rewound = false;
    std::vector<file_record> files;
};

struct rewind_result {
    bool        ok = false;
    std::string error;
    size_t      restored = 0;   // pre-images written back
    size_t      removed = 0;    // files that did not exist before the turn
    size_t      overwritten_after_turn = 0; // files changed after the turn's commit
    std::string kv_checkpoint_id; // the paired model-state checkpoint to restore
};

// Bounds of the shadow journal (also used as the feature config shape).
struct limits {
    size_t   max_turns        = 0; // 0 = unlimited
    uint64_t max_file_bytes   = 0; // 0 = unlimited
    uint64_t max_shadow_bytes = 0; // 0 = unlimited
};

class journal {
public:
    using limits = server_workspace_timetravel::limits;

    // shadow_root receives one directory per turn with the pre-image copies.
    explicit journal(std::string shadow_root, limits bounds = {});

    void set_workspace_root(const std::string & root);
    void set_limits(const limits & bounds);

    // Opens a turn. At most one turn is open at a time; `kv_checkpoint_id`
    // pairs the workspace state with an existing model-state checkpoint.
    std::string begin(const std::string & conversation_id, const std::string & branch_id,
            const std::string & kv_checkpoint_id, std::string * error);

    // Records the pre-image of `path` before it is modified. Idempotent per
    // path inside a turn for the automatic observer (the first pre-image
    // wins). With `replace`, an explicit caller-driven record updates an
    // already recorded pre-image instead of being silently ignored.
    bool record(const std::string & turn_id, const std::string & path, std::string * error, bool replace = false);
    // Records into the currently open turn (the edit journal's observer). A
    // no-op success when no turn is open.
    bool record_active(const std::string & path, std::string * error = nullptr);

    // Seals the turn: after-images are hashed and the shadow copies stay until
    // rewind or discard.
    bool commit(const std::string & turn_id, std::string * error);

    // Restores every pre-image. The returned KV checkpoint id is the caller's
    // obligation to restore; this module never touches model state itself.
    rewind_result rewind(const std::string & turn_id);

    // Drops the shadow copies of a turn (it can no longer be rewound).
    bool discard(const std::string & turn_id, std::string * error);

    nlohmann::json list() const;
    std::string active_turn_id() const;

private:
    turn * find_locked(const std::string & id);
    const turn * find_locked(const std::string & id) const;
    void evict_locked();
    std::string shadow_dir_locked(const std::string & turn_id) const;
    bool within_workspace_locked(const std::string & path) const;

    mutable std::mutex mu_;
    std::string shadow_root_;
    std::string workspace_root_;
    limits bounds_;
    std::map<std::string, turn> turns_;
    std::deque<std::string> order_; // oldest first
    std::string active_;
    uint64_t seq_ = 0;
    uint64_t shadow_seq_ = 0; // unique shadow names for replaced pre-images
    uint64_t shadow_bytes_ = 0;
};

} // namespace server_workspace_timetravel
