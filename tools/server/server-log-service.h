#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <vector>

// In-app, per-feature, levelled runtime logs served by /v1/runtime?op=logs.
//
// A bounded thread-safe ring holds the newest entries (cap on entries AND
// bytes; the oldest are dropped and counted). Entries are tagged with one of
// the feature names below - explicitly through a scope tag at a subsystem
// entry point, or inferred from the message text for the existing macro
// families - and with a level mapped from the ggml log level.
namespace server_log_service {

enum class level : int { trace = 0, debug = 1, info = 2, warn = 3, error = 4 };

const char * level_name(level value);
bool parse_level(const std::string & text, level & out);

// The feature names the endpoint contract allows. Several (ssd, storage, spec,
// moe, computer-use) are produced only by explicit scope tags at subsystem
// entry points; infer_feature recognizes hip, kv, kvarn, server and model.
const std::vector<std::string> & feature_names();
bool known_feature(const std::string & name);

// Feature tag of the current thread (empty when untagged).
const std::string & current_feature();
// RAII tag: sets the feature for the current scope and restores the previous
// one on destruction. Used at subsystem entry points.
struct scope {
    explicit scope(const char * feature);
    ~scope();
    scope(const scope &) = delete;
    scope & operator=(const scope &) = delete;
private:
    std::string previous;
};

struct entry {
    uint64_t    seq = 0;
    int64_t     ts_ms = 0;
    level       lvl = level::info;
    std::string feature;
    std::string text;
};

struct filter {
    std::set<std::string> features; // empty = every feature
    level  min_level = level::debug;
    uint64_t after_seq = 0;
    size_t limit = 200;
};

struct query_result {
    std::vector<entry> entries;
    uint64_t next_seq = 0;
    uint64_t dropped = 0;
};

// Bounded ring buffer. Independent of the server so it can be unit tested.
// The byte bound is soft: at least one entry is always retained, so a single
// entry may exceed max_bytes, and bytes() counts stored sizes (not string
// capacity), so real memory can exceed the reported figure. query() copies at
// most filter::limit entries, holding mu_ for that bounded copy only.
class ring_buffer {
public:
    explicit ring_buffer(size_t max_entries = 20000, size_t max_bytes = 8ull * 1024 * 1024);

    void add(level lvl, const std::string & feature, const std::string & text);
    query_result query(const filter & f) const;
    void clear();

    size_t  size() const;
    size_t  bytes() const;
    uint64_t dropped() const;
    uint64_t last_seq() const;

    static constexpr size_t max_text_chars = 8192;

private:
    void drop_oldest_locked();
    size_t bytes_locked() const;

    mutable std::mutex mu_;
    std::deque<entry>  entries_;
    size_t    max_entries_;
    size_t    max_bytes_;
    size_t    bytes_ = 0;
    uint64_t  next_seq_ = 1;
    uint64_t  dropped_ = 0;
};

ring_buffer & buffer();

// The feature a message belongs to when no scope tag is active.
std::string infer_feature(const std::string & text);

} // namespace server_log_service
