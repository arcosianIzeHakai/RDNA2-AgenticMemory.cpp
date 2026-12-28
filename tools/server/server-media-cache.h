#pragma once
// 1116 - Vision and audio embedding cache.
//
// Encoder outputs are keyed by encoder identity, media content hash and chunk
// shape, then kept on SSD with a bounded in-memory LRU in front. This is pure
// cache: every failure is a miss, never a request failure. Entries are
// rebuildable by re-encoding, so the in-memory tier may shrink to zero under
// memory pressure while the SSD tier keeps the work.
//
// The media cache has its own lifecycle and directory (<auto-ssd root>/media),
// separate from per-model snapshots (<auto-ssd root>/data): clearing a model's
// snapshots never removes media embeddings, and clearing media never removes
// snapshots. Its SSD budget is dedicated and separate from the snapshot
// free-space floor; every write still keeps that floor.
//
// The in-memory tier is counted inside the runtime RAM ceiling, not allocated
// beyond it. It starts at zero, grows by demand, and shrinks (possibly to zero)
// whenever the RAM guard reports pressure - it is the first thing sacrificed.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <list>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_media_cache {

using json = nlohmann::json;

constexpr uint32_t schema = 1;
constexpr const char * directory_name = "media";
constexpr const char * schema_marker_name = "cache.json";
// Launcher-overridable defaults, not device limits: the release build reads
// the real values from the policy file or the environment.
constexpr uint64_t default_ssd_limit_bytes = 0ull; // 0 = unlimited
constexpr uint64_t default_memory_limit_bytes = 128ull * 1024 * 1024;
constexpr uint64_t memory_grow_step_bytes = 4ull * 1024 * 1024;
constexpr uint64_t max_entry_bytes = 0ull; // 0 = unlimited
constexpr size_t max_scan_entries = 4096;

// Strong identity for an encoder file: a streaming SHA-256 over the entire
// file (bounded memory), so any content change - including a same-size,
// same-timestamp mid-file rewrite - changes the identity. Production
// callers compute it once per loaded context and cache it, tying cache
// entries to the encoder that was actually loaded.
std::string encoder_identity(const std::string & encoder_path);

// A cache key is (encoder identity, content hash) plus the shape of the chunk
// that was encoded. The content hash is the mtmd bitmap ID, already a SHA-256
// of the raw media bytes; it is never a perceptual hash.
struct chunk_key {
    std::string encoder_id;
    std::string content_id;
    uint32_t chunk_type = 0;
    uint32_t ordinal = 0; // input-local position among the chunks of one media input
    uint64_t n_tokens = 0;
    uint64_t n_embd = 0;
    // 9.3 - geometry / pixel-format discriminator (e.g. "image:1920x1080:npos=64"
    // or "rgb24:1920x1080"). Identical byte content under different geometry
    // must never collide. Empty for legacy byte-artifact keys whose content
    // hash already frames the payload (PNG bytes carry their own header).
    std::string geometry;

    bool valid() const;
    std::string hex() const;
};

struct config {
    std::string ssd_dir; // <auto-ssd root>/media
    uint64_t ssd_limit_bytes = default_ssd_limit_bytes;
    uint64_t memory_limit_bytes = default_memory_limit_bytes;
    uint64_t disk_reserve_bytes = 0; // snapshot free-space floor, from policy
    uint64_t ram_floor_bytes = 0;    // runtime reserve + I/O workspace
    uint64_t process_limit_bytes = 0; // runtime RAM ceiling
    std::function<uint64_t()> available_ram;
    std::function<uint64_t()> process_ram;
    std::function<uint64_t()> available_disk;
};

struct status {
    std::string dir;
    uint64_t ssd_limit_bytes = 0, ssd_bytes = 0, ssd_entries = 0;
    uint64_t memory_limit_bytes = 0, memory_target_bytes = 0, memory_bytes = 0;
    size_t memory_entries = 0;
    uint64_t hits = 0, misses = 0, memory_hits = 0, stores = 0, evictions = 0, errors = 0;
    uint64_t stored_payload_bytes = 0, stored_disk_bytes = 0;

    json to_json() const;
};

class cache {
public:
    explicit cache(config cfg);
    ~cache();
    cache(const cache &) = delete;
    cache & operator=(const cache &) = delete;

    bool enabled() const { return enabled_; }

    // Memory tier first, then SSD. A hit fills rows with n_tokens*n_embd
    // floats.
    bool lookup(const chunk_key & key, std::vector<float> & rows);

    // Best effort. Never throws; a failure leaves any existing entry intact.
    void store(const chunk_key & key, const float * rows, size_t n_floats);

    // 9.3 - single-flight encode sharing. Concurrent requests for the same
    // key run `work` exactly once (the leader); followers wait for the
    // leader's outcome instead of encoding a duplicate. Outcomes:
    //   leader_ran_ok      - this caller ran work() and it succeeded
    //   leader_ran_failed  - this caller ran work() and it failed; nothing
    //                        was published and a later call may retry
    //   follower_shared_ok - another caller encoded successfully; the
    //                        result is now in the cache (lookup will hit)
    //   follower_shared_failed - the leader failed; nothing was published,
    //                        the caller may make one direct attempt of its own
    // The flight registration is always cleaned up, success or failure, so
    // a failed encode can never wedge future requests for the key.
    enum class flight_outcome {
        leader_ran_ok,
        leader_ran_failed,
        follower_shared_ok,
        follower_shared_failed,
    };
    flight_outcome run_single_flight(const chunk_key & key, const std::function<bool()> & work);

    // Byte artifacts (an encoded image payload, a preprocessed form): the same
    // storage as the embedding rows. The caller owns the content hash in
    // content_id and verifies it on a hit; n_tokens * n_embd floats must cover
    // the bytes exactly (a multiple of sizeof(float)). A shape or size
    // mismatch is a miss, never a partial read.
    bool lookup_bytes(const chunk_key & key, std::vector<uint8_t> & bytes);
    void store_bytes(const chunk_key & key, const uint8_t * bytes, size_t n_bytes);

    // Shrinks the in-memory tier under pressure. It can reach zero because
    // every entry is rebuildable from SSD or a fresh encode.
    void rebalance_memory();

    // Clears the media directory only. Snapshot generations are never touched.
    void clear();

    // Removes entries written by encoders that are no longer installed. The
    // dashboard exposes this as an explicit action; nothing is invalidated
    // eagerly.
    size_t clear_orphans(const std::set<std::string> & live_encoder_ids);

    status snapshot() const;

private:
    struct memory_entry {
        std::vector<float> rows;
        std::list<std::string>::iterator order;
    };

    void rebalance_memory_locked();
    void memory_insert_locked(const std::string & key, std::vector<float> rows);
    void memory_trim_locked(uint64_t target);
    bool read_entry_locked(const std::string & key_hex, const chunk_key & key, std::vector<float> & rows);
    void write_entry_locked(const std::string & key_hex, const chunk_key & key,
            const float * rows, size_t n_floats);
    void scan_ssd_locked();
    void evict_ssd_locked(uint64_t incoming, const std::string & keep_name);
    uint64_t available_disk_locked() const;
    uint64_t available_ram_locked() const;
    uint64_t process_ram_locked() const;
    void publish_schema_marker_locked();

    struct flight_state {
        std::mutex              mu;
        std::condition_variable cv;
        bool                    done = false;
        bool                    ok = false;
    };
    std::unordered_map<std::string, std::shared_ptr<flight_state>> flights_;
    mutable std::mutex flights_mu_;

    config cfg_;
    bool enabled_ = false;
    mutable std::mutex mutex_;

    std::list<std::string> memory_order_; // front = most recently used
    std::unordered_map<std::string, memory_entry> memory_;
    uint64_t memory_bytes_ = 0;
    uint64_t memory_target_ = 0; // allowed now, grown on demand
    uint64_t memory_cap_ = 0;    // pressure-derived ceiling for this instant

    uint64_t ssd_bytes_ = 0;
    bool ssd_scanned_ = false;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t memory_hits_ = 0;
    uint64_t stores_ = 0;
    uint64_t evictions_ = 0;
    uint64_t errors_ = 0;
    uint64_t stored_payload_bytes_ = 0;
    uint64_t stored_disk_bytes_ = 0;
};

// 128 - byte-exact PNG artifact caching for the screenshot tools (the lookup
// belongs to the tool, not only to the vision-encode path). The key is the PNG
// content hash plus the framed payload shape, so two identical screenshots hit
// on the second call. `png_out` receives the verified stored bytes on a hit.
// Returns "hit", "miss" or "off" (cache disabled or empty input).
std::string cache_png(cache & media, const std::vector<uint8_t> & png, std::vector<uint8_t> * png_out = nullptr);

} // namespace server_media_cache
