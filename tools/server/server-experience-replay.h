#pragma once

// 1260 - experience replay.
//
// Successful and failed completions are recorded with the archive sources
// that fed them. Selection is source-ranked: a source's quality is a measured
// Wilson lower bound over its recorded uses (a source that was never observed
// has quality 0, never an assumed default), and an example is only eligible
// when its source clears the configured floor. The final block is bounded and
// labelled as data, not instructions, so replayed examples cannot pose as a
// new system message.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

namespace server_experience_replay {

// Exact owner boundary, including branch. Cross-task means different tasks
// inside this boundary; it never grants access to another conversation.
struct scope {
    std::string profile_id, conversation_id, branch_id;
    bool operator==(const scope & other) const {
        return profile_id == other.profile_id && conversation_id == other.conversation_id && branch_id == other.branch_id;
    }
};

struct example {
    std::string source_id;
    std::string kind;   // user | assistant | tool | document
    std::string text;
};

struct experience {
    std::string id;
    std::string query;             // the task text the examples were useful for
    bool        success = false;
    double      outcome_score = 0.0; // eligible only after an explicit receipt
    int64_t     recorded_at_ms = 0;
    std::vector<example> examples;
    scope owner;
    std::string outcome_receipt;
};

class store {
public:
    struct limits {
        size_t max_entries        = 128;
        size_t max_examples       = 3;
        size_t token_budget       = 256;
        double min_source_quality = 0.0;
        double recency_half_life_ms = 7.0 * 24 * 3600 * 1000;
    };

    store() = default;
    // Attach one runtime-owned durable snapshot before recording. A corrupt
    // existing snapshot is rejected and left intact. Calls are one-writer.
    bool open(const std::string & path, std::string * error);
    void set_limits(const limits & value);

    // Optional semantic similarity (the runtime's embedding path). When it is
    // installed, cross-task ranking compares query meaning instead of only
    // word overlap; a failing embedder is reported in the selection basis,
    // never silently presented as semantic. Setting a new embedder clears the
    // cached query vectors (a different model has different vectors).
    using embedder = std::function<bool(const std::string & text, std::vector<float> & out)>;
    void set_embedder(embedder fn);
    bool has_embedder() const;

    // Appends one experience (the oldest is evicted past max_entries).
    bool record(experience e, std::string * error, std::string * id = nullptr);
    // Trusted caller supplies an observed outcome, never completion alone.
    // Receipts are immutable and idempotent; conflicting reuse is rejected.
    bool verify(const scope & owner, const std::string & id, const std::string & receipt,
            bool success, double score, std::string * error);
    std::vector<experience> history(const scope & owner) const;

    // One measured observation for a source: helped or not.
    void observe_source(const std::string & source_id, bool helped, const scope & owner = {});
    double source_quality(const std::string & source_id, const scope & owner = {}) const;

    struct selection {
        std::vector<example> examples;
        size_t considered = 0;
        size_t skipped_quality = 0;
        size_t skipped_budget = 0;
        std::string basis;
        std::vector<nlohmann::json> receipts;
        std::string error;
    };
    // Ranks experiences by query similarity x source quality x outcome x
    // recency and collects eligible examples under the token budget.
    selection select(const std::string & query, const scope & owner = {}) const;

    // The bounded tail block, or empty when nothing qualifies.
    std::string render(const std::string & query, const scope & owner = {}) const;
    static std::string render_verified_selection(const selection & selected);

    nlohmann::json status(const scope & owner = {}) const;

    static double wilson_lower_bound(size_t wins, size_t samples, double z = 1.96);

private:
    struct source_stats {
        size_t used = 0;
        size_t helped = 0;
        int64_t last_ms = 0;
    };

    mutable std::mutex mu_;
    limits limits_;
    mutable std::deque<experience> entries_;
    mutable std::map<std::string, source_stats> sources_;
    // Query text -> embedding, bounded; re-derived when the embedder changes.
    mutable std::map<std::string, std::vector<float>> query_vectors_;
    embedder embedder_;
    mutable uint64_t seq_ = 0;
    static std::string source_key(const scope & owner, const std::string & source);
    bool persist_locked(std::string * error) const;
    std::string snapshot_path_;
    mutable bool snapshot_seen_ = false;
    mutable std::string refresh_error_;
    struct disk_lock;
    std::unique_ptr<disk_lock> lock_snapshot() const;
    bool refresh_locked(bool allow_legacy, std::string * error) const;
};

} // namespace server_experience_replay
