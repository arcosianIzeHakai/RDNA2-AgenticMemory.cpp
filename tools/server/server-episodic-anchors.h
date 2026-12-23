#pragma once
// 1183 PIA & DMA - episodic-anchor ingestion slice.
//
// Related 1183 code in the tree: tools/server/server-identity-profile.{h,cpp}
// (the five-layer identity store whose "episodic" layer is a plain key/value
// map) and tools/server/server-dma-scheduler.{h,cpp} (the dual-pulse
// scheduler). This slice fills the episodic layer: a conversation transcript
// is parsed into anchored episodes (a distinctive marker plus its surrounding
// window), anchors are scored and deduplicated, and the ordered episode list
// supports retrieval by bag-of-words similarity. Deterministic, validated,
// no I/O.

#include <cstddef>
#include <string>
#include <vector>

#include "server-dma-scheduler.h"
#include "server-identity-profile.h"

namespace server_episodic {

struct turn {
    std::string speaker;
    std::string text;
};

struct config {
    size_t window_before = 1;  // turns kept before an anchor
    size_t window_after  = 1;  // turns kept after an anchor
    size_t max_episodes  = 256; // bounded store
};

struct episode {
    size_t id = 0;             // index in the ordered list
    std::string key;           // normalized anchor (dedup key)
    std::string anchor;        // display form of the first occurrence
    size_t first_turn = 0;     // window union bounds over all occurrences
    size_t last_turn = 0;
    size_t occurrences = 1;    // merged repeats
    size_t quoted = 0;         // occurrences that came from a quoted span
    double score = 0.0;        // occurrences + 0.5 per quoted occurrence
    std::vector<size_t> turns; // window turns, ascending and deduplicated
    std::string text;         // concatenated window text
};

// An anchor is a distinctive marker detected by deterministic rules:
//   - a span inside double quotes (multi-word allowed),
//   - a token containing a digit (numbers, dates, times),
//   - a capitalized token (length >= 2) that is not a stop word.
// Anchors are deduplicated case-insensitively; the first surface form is kept.
class episode_store {
public:
    bool ingest(const std::vector<turn> & transcript, const config & cfg,
            std::string * error = nullptr);

    const std::vector<episode> & episodes() const { return episodes_; }

    // Top-k episodes by cosine similarity over weighted token bags (anchor
    // tokens weigh 2, window text tokens 1). Ties on id. An empty query or
    // top_k 0 returns nothing; min_similarity is clamped to [0, 1].
    std::vector<size_t> retrieve(const std::string & query, size_t top_k,
            double min_similarity = 0.0) const;

    // Replaces the list with a previously persisted one after the same
    // coherence checks used on load.
    bool restore(const std::vector<episode> & episodes, std::string * error = nullptr);

    void clear() { episodes_.clear(); }

private:
    std::vector<episode> episodes_;
};

// ---- persistence into the identity store's episodic layer ----
// The payload is versioned JSON:
//   {"schema":"episodic_anchors_v1","count":N,"episodes":[...]}
std::string serialize_episodes(const std::vector<episode> & episodes);

// Coherence check on load: matching schema, count equal to the number of
// episodes (a partially written payload is refused), dense ordered ids, unique
// non-empty keys, sane counters and windows. Corrupt text is refused.
bool parse_episodes(const std::string & text, std::vector<episode> & out,
        std::string * error = nullptr);

// Bridge to the identity store's "episodic" layer under one key.
bool save_to_identity(server_identity::profile_store & store,
        const std::vector<episode> & episodes, std::string * error = nullptr);
bool load_from_identity(const server_identity::profile_store & store,
        std::vector<episode> & out, std::string * error = nullptr);

// ---- session-to-session continuity ----
// One durable episodic store per conversation scope. The identity profile's
// episodic layer holds the payload; `path` is its durable serialized copy and
// a corrupt copy is refused on load. Persistence runs as a directed pulse of
// the DMA scheduler: the scheduler is pure (no thread, no clock), so the pulse
// is executed synchronously at the persistence boundary by observe().
struct session_config {
    bool enabled = false;  // default off: observe/retrieve are no-ops
    config ingest;
    server_dma::config dma;
};

class session_store {
public:
    // Loads `path` (a missing file is an empty store). When disabled the store
    // is inert: nothing is read, written or retrieved.
    bool open(const std::string & path, const session_config & cfg, std::string * error = nullptr);

    // Ingests the full turn transcript (the latest transcript wins, matching
    // episode_store::ingest) and runs the persistence pulse.
    bool observe(const std::vector<turn> & transcript, std::string * error = nullptr);

    // Top-k episodes of this scope for a related query (empty when disabled).
    std::vector<episode> retrieve(const std::string & query, size_t top_k,
            double min_similarity = 0.0) const;

    bool enabled() const { return enabled_; }
    const std::vector<episode> & episodes() const { return episodes_.episodes(); }
    const server_identity::profile_store & identity() const { return identity_; }
    size_t persistence_pulses() const { return persistence_pulses_; }

private:
    bool persist(std::string * error);

    bool enabled_ = false;
    std::string path_;
    session_config cfg_;
    server_identity::profile_store identity_;
    episode_store episodes_;
    server_dma::scheduler dma_;
    size_t persistence_pulses_ = 0;
};

} // namespace server_episodic
