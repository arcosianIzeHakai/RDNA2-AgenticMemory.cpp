#pragma once
#include "server-memory-archive.h"
#include <chrono>
#include <atomic>
#include <functional>

// Exact equality metadata, never causal attribution or a rewrite of output.
namespace server_output_origin_tags {
struct source_field {
    std::string source_id;
    std::string json_pointer; // RFC 6901 pointer to ONE archived scalar string
    bool tool_result_view = false; // decode only the exact reserved result wrapper
};
struct limits {
    size_t max_fields = 32;
    size_t max_source_json_bytes = 1024 * 1024;
    size_t max_total_text_bytes = 256 * 1024;
    size_t max_output_bytes = 256 * 1024;
    size_t min_match_bytes = 16;
    size_t max_work = 32 * 1024 * 1024;
    size_t max_spans = 4096;
};
struct span {
    size_t output_byte_offset = 0;
    size_t byte_length = 0;
    bool verified_verbatim_match = false;
    std::string source_id;
    std::string json_pointer;
    size_t source_byte_offset = 0; // within decoded scalar UTF-8 string, not raw JSON
    std::string source_payload_sha256;
    std::string source_text_sha256;
    bool tool_result_view = false;
};
struct result {
    std::string profile_id, conversation_id, branch_id;
    std::string output_sha256;
    size_t output_bytes = 0;
    std::string source_set_sha256;
    std::string archive_revision_sha256;
    size_t min_match_bytes = 0;
    std::vector<span> spans;
    server_memory_archive::json to_json() const;
};

// Host supplies only in-scope IDs/pointers, never asserted verified bytes.
// All admitted sources are fully integrity checked by archive reads and a
// branch-source snapshot. Every span begins/ends at a UTF-8 boundary. At each
// output position choose the longest exact match; ties use source ID, pointer,
// view, then lowest source offset. Separate fields never concatenate for matching.
// An unmatched span means no qualifying match in THIS admitted set/policy;
// it is not evidence of original generation or absence from other sources.
// On any corruption/admission/work failure, result is empty; output is const
// and unchanged. Caller must publish metadata separately from final text.
bool tag(server_memory_archive::archive &, const server_memory_archive::identity &,
        const std::string & branch, const std::string & output_utf8,
        const std::vector<source_field> &, result &, std::string & error, const limits & = {},
        const std::function<bool()> & cancelled = {});

struct output_job {
    std::filesystem::path archive_root;
    uint64_t quota_bytes = 0, reserve_bytes = 0;
    server_memory_archive::identity id;
    std::string branch, output_source_id, output_json_pointer, exact_visible_utf8;
    std::string operation_id, status;
    // Native host completion knowledge for legacy completed finals whose
    // immutable archive status was "unknown". Never intake from public JSON.
    bool visible_completed = false;
    size_t choice_index = 0;
    std::vector<std::string> visible_source_ids, retrieved_source_ids;
    limits tag_limits;
};
struct queue_limits {
    size_t max_jobs = 4;
    size_t max_pending_bytes = 2 * 1024 * 1024;
    size_t max_source_ids = 64;
    size_t max_sidecar_bytes = 1024 * 1024;
};
struct telemetry {
    uint64_t accepted = 0, completed = 0, refused = 0, failed = 0, cancelled = 0;
    size_t queued = 0, in_flight = 0, pending_bytes = 0;
    std::string last_error, last_sidecar_source_id;
};
std::string sidecar_key(const output_job &);

// Own one worker for the runtime lifetime, never one per response. Enqueue
// only copies bounded data; no archive I/O happens on the response thread.
// Shutdown drops queued work, cancels current derived work, then joins it.
// No request/context/hub references are retained. Failure only updates telemetry.
class worker {
    struct impl;
    std::unique_ptr<impl> state_;
    std::atomic<uint64_t> unavailable_refusals_{0};
public:
    explicit worker(const queue_limits & = {}) noexcept;
    ~worker();
    worker(const worker &) = delete;
    worker & operator=(const worker &) = delete;
    bool enqueue_output_tags(const output_job &, std::string * error = nullptr) noexcept;
    void record_refusal(const std::string & reason) noexcept;
    telemetry snapshot() const;
    bool wait_idle_for_tests(std::chrono::milliseconds timeout);
};
worker & runtime_worker();
}
