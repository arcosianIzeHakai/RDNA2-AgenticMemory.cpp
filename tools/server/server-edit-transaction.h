#pragma once

// 1172 - two-phase edits.
//
// Every edit is planned first: the file is read, each exact replacement must
// occur exactly once in the original content, overlapping edits are refused,
// and the resulting content plus a bounded unified diff are computed without
// touching the file. Commit writes the planned content atomically and keeps
// the pre-image as an automatic undo point. Undo restores that pre-image and
// refuses when the file changed after the commit.
//
// Exact matching only: this layer never guesses. The edit_file tool's fuzzy
// normalizer resolves a match before staging; the transaction itself is exact.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_edit_transaction {

struct edit_op {
    std::string old_text;
    std::string new_text;
};

// Line-based unified diff with context lines, output bounded by max_bytes.
std::string unified_diff(const std::string & path,
        const std::string & before, const std::string & after,
        size_t context = 3, size_t max_bytes = 64 * 1024);

struct plan_result {
    bool        ok = false;
    std::string error;
    std::string plan_id;
    std::string path;
    std::string preview;      // unified diff
    std::string before_sha256;
    std::string after_sha256;
    uint64_t    before_bytes = 0;
    uint64_t    after_bytes = 0;
    size_t      applied = 0;
};

struct commit_result {
    bool        ok = false;
    std::string error;
    std::string undo_id;
    std::string path;
    std::string after_sha256;
    uint64_t    written_bytes = 0;
};

class journal {
public:
    explicit journal(size_t max_entries = 64);

    // Phase 1: read + validate + diff. Nothing on disk changes.
    plan_result plan(const std::string & path, const std::vector<edit_op> & edits);

    // Stages already-resolved content. The edit_file tool's fuzzy normalizer
    // resolves the matches; the transition is still validated against the file
    // on disk before it can be committed.
    plan_result stage(const std::string & path, const std::string & after_content);

    // Phase 2: write the planned content and record the undo point. The plan
    // id (or its undo id) is consumed by undo().
    commit_result commit(const std::string & plan_id);

    // Restores the pre-image. Refuses when the file no longer matches the
    // committed content unless force is set.
    bool undo(const std::string & id, bool force, std::string * error = nullptr);

    // The last committed undo point for a path, or empty.
    std::string last_undo_id_for(const std::string & path) const;
    nlohmann::json list() const;

    // Bounded retention (from the two_phase_edits feature config).
    void set_max_entries(size_t value);

    // Called with the pre-image still on disk, right before a successful
    // commit replaces it. Returning false refuses the commit. The workspace
    // time-travel journal uses it to keep the pre-image of every edit inside
    // an open turn.
    void set_commit_observer(std::function<bool(const std::string &)> observer);

private:
    struct entry {
        plan_result plan;
        std::string before_content;
        std::string after_content;
        bool        committed = false;
        std::string undo_id;
        int64_t     staged_at_ms = 0;
        int64_t     committed_at_ms = 0;
    };
    std::string next_id(const char * prefix);
    void evict_locked();

    mutable std::mutex mu_;
    std::map<std::string, entry> entries_;
    std::vector<std::string> order_; // oldest first
    size_t max_entries_ = 64;
    uint64_t seq_ = 0;
    std::function<bool(const std::string &)> commit_observer_;
};

// Scoped workspace plans survive process restart. Each mutation records its intent
// durably before replacing the source, then records completion. Retrying an
// interrupted mutation reconciles the source hashes instead of repeating it.
class durable_journal {
public:
    explicit durable_journal(std::string directory);
    nlohmann::json plan(const std::string & scope, const std::string & workspace,
            const std::string & path, const std::vector<edit_op> & edits);
    nlohmann::json transition(const std::string & id, const std::string & scope,
            const std::string & workspace, const std::string & path,
            const std::string & before_sha256, const std::string & after_sha256,
            bool undo = false, std::function<bool(const std::string &)> observer = {});
private:
    std::string directory_;
};

// The process-wide journal shared by the edit_file tool and /v1/runtime/edit.
journal & shared_journal();

} // namespace server_edit_transaction
