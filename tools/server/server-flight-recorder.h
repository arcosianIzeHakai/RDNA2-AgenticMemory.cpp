#pragma once

#include "json.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Small in-memory recorder for anomaly diagnostics. It deliberately has no
// arbitrary text or JSON input: callers can only supply hashes, enums, and
// numeric measurements, so prompts, tool arguments, generated text, paths,
// and credentials cannot enter the ring accidentally. Persistence is owned
// by the caller, which can take a scope-filtered snapshot only on anomaly.
namespace server_flight_recorder {

using json = common_json;

constexpr size_t max_entries = 128;
constexpr size_t max_snapshot_bytes = 128 * 1024;

enum class stage : uint8_t {
    request,
    prefix_check,
    cache_restore,
    cache_admission,
    compaction,
    archive_io,
    completion,
    anomaly,
    tool_preflight,
    tool_dispatch,
};

enum class admission : uint8_t {
    not_applicable,
    admitted,
    refused,
    restored,
    miss,
    fallback,
};

enum class reason : uint8_t {
    none,
    prefix_drift,
    memory_pressure,
    cache_miss,
    archive_error,
    model_error,
    cancelled,
    citation_unverified,
    worker_rejected,
    other,
    tool_schema_invalid,
    ast_rejected,
    capability_denied,
    formal_violation,
    circuit_breaker,
    tool_error,
};

struct record_fields {
    // SHA-256 over the profile, conversation, and branch identifiers. Raw
    // identifiers are intentionally not accepted by this interface.
    std::string scope_hash;
    std::string prefix_hash;
    // Optional generated operation ID: cit-<sha256> or req-<sha256>.
    std::string operation_id;
    stage where = stage::request;
    admission decision = admission::not_applicable;
    reason why = reason::none;
    int64_t duration_ms = -1;
    int64_t prompt_tokens = -1;
    int64_t generated_tokens = -1;
    int64_t cache_tokens = -1;
    int64_t available_memory_bytes = -1;
    int64_t required_memory_bytes = -1;
    int64_t payload_bytes = -1;
    int64_t workspace_available_bytes = -1;
    int64_t workspace_required_bytes = -1;
};

class flight_recorder {
public:
    // Capacity is constructor-configurable for focused unit tests and is
    // always clamped to [1, max_entries]. Production uses the default.
    explicit flight_recorder(size_t capacity = max_entries)
            : capacity_(std::max<size_t>(1, std::min(capacity, max_entries))),
              entries_(capacity_) {}

    // Returns zero and records nothing if any identifier is malformed.
    // Sequence IDs are monotonic for the lifetime of this recorder.
    uint64_t record(const record_fields & fields) {
        if (!is_sha256(fields.scope_hash) ||
                (!fields.prefix_hash.empty() && !is_sha256(fields.prefix_hash)) ||
                (!fields.operation_id.empty() && !is_operation_id(fields.operation_id)) ||
                !valid_enum(fields.where) || !valid_enum(fields.decision) || !valid_enum(fields.why)) {
            return 0;
        }

        entry value;
        value.scope_hash = fields.scope_hash;
        value.prefix_hash = fields.prefix_hash;
        value.operation_id = fields.operation_id;
        value.where = fields.where;
        value.decision = fields.decision;
        value.why = fields.why;
        value.duration_ms = bounded(fields.duration_ms, max_duration_ms);
        value.prompt_tokens = bounded(fields.prompt_tokens, max_count);
        value.generated_tokens = bounded(fields.generated_tokens, max_count);
        value.cache_tokens = bounded(fields.cache_tokens, max_count);
        value.available_memory_bytes = bounded(fields.available_memory_bytes, max_count);
        value.required_memory_bytes = bounded(fields.required_memory_bytes, max_count);
        value.payload_bytes = bounded(fields.payload_bytes, max_count);
        value.workspace_available_bytes = bounded(fields.workspace_available_bytes, max_count);
        value.workspace_required_bytes = bounded(fields.workspace_required_bytes, max_count);

        std::lock_guard<std::mutex> lock(mutex_);
        value.sequence = next_sequence_++;
        entries_[next_slot_] = std::move(value);
        next_slot_ = (next_slot_ + 1) % capacity_;
        if (count_ < capacity_) ++count_;
        return next_sequence_ - 1;
    }

    // Returns only entries belonging to the supplied scope hash, in
    // increasing sequence order. No disk I/O or asynchronous queue is used.
    json snapshot(const std::string & scope_hash) const {
        json result = json::object();
        result["schema"] = 1;
        result["scope_hash"] = is_sha256(scope_hash) ? scope_hash : std::string();
        result["entries"] = json::array();
        if (!is_sha256(scope_hash)) return result;

        std::lock_guard<std::mutex> lock(mutex_);
        const size_t oldest = (next_slot_ + capacity_ - count_) % capacity_;
        for (size_t i = 0; i < count_; ++i) {
            const auto & value = entries_[(oldest + i) % capacity_];
            if (value.scope_hash != scope_hash) continue;
            json item = json::object();
            item["sequence"] = value.sequence;
            item["scope_hash"] = value.scope_hash;
            if (!value.prefix_hash.empty()) item["prefix_hash"] = value.prefix_hash;
            if (!value.operation_id.empty()) item["operation_id"] = value.operation_id;
            item["stage"] = stage_name(value.where);
            item["admission"] = admission_name(value.decision);
            item["reason"] = reason_name(value.why);
            if (value.duration_ms >= 0) item["duration_ms"] = value.duration_ms;
            if (value.prompt_tokens >= 0) item["prompt_tokens"] = value.prompt_tokens;
            if (value.generated_tokens >= 0) item["generated_tokens"] = value.generated_tokens;
            if (value.cache_tokens >= 0) item["cache_tokens"] = value.cache_tokens;
            if (value.available_memory_bytes >= 0) item["available_memory_bytes"] = value.available_memory_bytes;
            if (value.required_memory_bytes >= 0) item["required_memory_bytes"] = value.required_memory_bytes;
            if (value.payload_bytes >= 0) item["payload_bytes"] = value.payload_bytes;
            if (value.workspace_available_bytes >= 0) item["workspace_available_bytes"] = value.workspace_available_bytes;
            if (value.workspace_required_bytes >= 0) item["workspace_required_bytes"] = value.workspace_required_bytes;
            result["entries"].push_back(item);
        }
        return result;
    }

    size_t capacity() const { return capacity_; }

private:
    struct entry {
        uint64_t sequence = 0;
        std::string scope_hash;
        std::string prefix_hash;
        std::string operation_id;
        stage where = stage::request;
        admission decision = admission::not_applicable;
        reason why = reason::none;
        int64_t duration_ms = -1;
        int64_t prompt_tokens = -1;
        int64_t generated_tokens = -1;
        int64_t cache_tokens = -1;
        int64_t available_memory_bytes = -1;
        int64_t required_memory_bytes = -1;
        int64_t payload_bytes = -1;
        int64_t workspace_available_bytes = -1;
        int64_t workspace_required_bytes = -1;
    };

    static constexpr int64_t max_duration_ms = 7LL * 24 * 60 * 60 * 1000;
    static constexpr int64_t max_count = std::numeric_limits<int64_t>::max();

    static int64_t bounded(int64_t value, int64_t maximum) {
        if (value < 0) return -1;
        return std::min(value, maximum);
    }

    static bool is_sha256(const std::string & value) {
        return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        });
    }

    static bool is_operation_id(const std::string & value) {
        if (value.size() != 68 || (value.compare(0, 4, "cit-") != 0 && value.compare(0, 4, "req-") != 0)) return false;
        return is_sha256(value.substr(4));
    }

    static bool valid_enum(stage value) { return value <= stage::tool_dispatch; }
    static bool valid_enum(admission value) { return value <= admission::fallback; }
    static bool valid_enum(reason value) { return value <= reason::tool_error; }

    static const char * stage_name(stage value) {
        switch (value) {
            case stage::request: return "request";
            case stage::prefix_check: return "prefix_check";
            case stage::cache_restore: return "cache_restore";
            case stage::cache_admission: return "cache_admission";
            case stage::compaction: return "compaction";
            case stage::archive_io: return "archive_io";
            case stage::completion: return "completion";
            case stage::anomaly: return "anomaly";
            case stage::tool_preflight: return "tool_preflight";
            case stage::tool_dispatch: return "tool_dispatch";
        }
        return "invalid";
    }

    static const char * admission_name(admission value) {
        switch (value) {
            case admission::not_applicable: return "not_applicable";
            case admission::admitted: return "admitted";
            case admission::refused: return "refused";
            case admission::restored: return "restored";
            case admission::miss: return "miss";
            case admission::fallback: return "fallback";
        }
        return "invalid";
    }

    static const char * reason_name(reason value) {
        switch (value) {
            case reason::none: return "none";
            case reason::prefix_drift: return "prefix_drift";
            case reason::memory_pressure: return "memory_pressure";
            case reason::cache_miss: return "cache_miss";
            case reason::archive_error: return "archive_error";
            case reason::model_error: return "model_error";
            case reason::cancelled: return "cancelled";
            case reason::citation_unverified: return "citation_unverified";
            case reason::worker_rejected: return "worker_rejected";
            case reason::other: return "other";
            case reason::tool_schema_invalid: return "tool_schema_invalid";
            case reason::ast_rejected: return "ast_rejected";
            case reason::capability_denied: return "capability_denied";
            case reason::formal_violation: return "formal_violation";
            case reason::circuit_breaker: return "circuit_breaker";
            case reason::tool_error: return "tool_error";
        }
        return "invalid";
    }

    const size_t capacity_;
    mutable std::mutex mutex_;
    std::vector<entry> entries_;
    size_t next_slot_ = 0;
    size_t count_ = 0;
    uint64_t next_sequence_ = 1;
};

// Shared bounded ring so the model request path and native /tools dispatcher
// contribute to one process-local anomaly timeline without storing raw input.
inline flight_recorder & shared_recorder() {
    static flight_recorder recorder;
    return recorder;
}

// Successful-path recording stays in RAM. The caller owns the durable sink
// and its error policy; only anomaly paths construct and submit a snapshot.
template<class Sink>
uint64_t record_and_maybe_dump(flight_recorder & recorder, const record_fields & fields,
        bool anomaly, Sink && sink) {
    const auto sequence = recorder.record(fields);
    if (sequence && anomaly) {
        const auto snapshot = recorder.snapshot(fields.scope_hash);
        if (snapshot.dump().size() > max_snapshot_bytes) {
            throw std::length_error("flight recorder snapshot exceeds its bounded limit");
        }
        sink(sequence, snapshot);
    }
    return sequence;
}

} // namespace server_flight_recorder
