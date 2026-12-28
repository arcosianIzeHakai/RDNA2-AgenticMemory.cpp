#pragma once
// Private runtime/server storage engine. No JSON/common dependency.
#include "llama-storage-workspace.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>

namespace llama_storage {
using digest32=std::array<unsigned char,32>;
constexpr uint64_t unknown_logical_bytes=UINT64_MAX;
inline constexpr char workspace_busy_prefix[]="llama_storage.workspace_busy:";
class workspace_busy_error : public std::runtime_error {
public:
    explicit workspace_busy_error(const std::string & detail)
        : std::runtime_error(std::string(workspace_busy_prefix)+detail) {}
};
inline bool is_workspace_busy(const std::exception & error) noexcept {
    const char * message=error.what();
    return message && std::strncmp(message,workspace_busy_prefix,sizeof(workspace_busy_prefix)-1)==0;
}
using staging_register_callback=bool(*)(void *,size_t);
using staging_unregister_callback=void(*)(void *);
enum storage_trace_stage : uint32_t { storage_trace_read=1,storage_trace_hash=2,storage_trace_copy=3,storage_trace_raw_read=4 };
using storage_trace_sink=void(*)(void *,uint32_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t) noexcept;
#ifdef LLAMA_STORAGE_TESTING
// Standalone CPU-test seam only; absent from the native DLL/public C API.
void test_cancel_next_accepted_submission() noexcept;
void test_before_next_ready_wait(void (*callback)(void *),void *data) noexcept;
#endif
struct stream_options {
    std::string cache_root; // Stable existing root shared by all model/archive callers.
    uint64_t logical_bytes=unknown_logical_bytes;
    uint64_t maximum_logical_bytes=maximum_file_offset;
    uint64_t reserve_disk_bytes=0; // Optional device policy above the admitted generation.
    uint64_t integrity_chunk_bytes=8ull*1024*1024;
    unsigned hash_workers=0; // Automatic bounded choice; never edits model sampler/thread settings.
    llama_storage_abort_callback abort=nullptr;
    void * abort_data=nullptr;
    bool reserve_extents=true; // Known-size owned writes reserve NTFS extents (no VDL/privilege changes).
    bool reuse_ring_buffers=false; // Diagnostic opt-in; one charged idle ring.
    bool buffer_metadata=false; // Diagnostic opt-in; buffered footer/table probe.
    storage_trace_sink trace_sink=nullptr;
    void * trace_data=nullptr;
    bool presize_file=false; // Diagnostic exact EOF only; never changes valid-data length.
    bool sparse_presize=false; // Diagnostic fresh known-size sparse EOF; all bytes still written.
};
struct mutable_buffer {unsigned char * data=nullptr;size_t capacity=0;};
// Fixed diagnostic storage: no per-submit allocation or extra system queries.
struct write_submit_record {
    uint64_t offset=0,bytes=0,pending_before=0;
    double wall_ms=0; // Existing WriteFile API-entry/return wall interval, not CPU.
};
struct write_file_standard_sample {
    bool queried=false,valid=false;
    uint32_t error=0;
    uint64_t allocation_bytes=0,eof_bytes=0;
};
struct write_submit_diagnostics {
    bool active=false;
    uint32_t first_count=0,top_count=0;
    uint64_t calls=0,count_at_least_20ms=0;
    double maximum_ms=0;
    std::array<write_submit_record,8> first{},top{}; // top: descending wall time.
    write_file_standard_sample before_first_write{},after_payload_drain{};
    bool priorities_queried=false,process_priority_valid=false,thread_priority_valid=false;
    uint32_t process_priority_class=0,process_priority_error=0,thread_priority_error=0;
    int32_t thread_priority=0; // CPU scheduling priority, not file/driver I/O policy.
};
struct stream_metrics {
    uint64_t ring_buffer_reuse_count=0; // This operation reused its exact-size ring (0/1).
    bool staging_pin_attempted=false,staging_pin_succeeded=false,staging_pin_fallback=false;
    uint64_t staging_pinned_bytes=0;double staging_pin_ms=0;
    uint64_t logical_bytes=0,physical_bytes=0,read_bytes=0,written_bytes=0;
    uint64_t workspace_peak_bytes=0;
    uint32_t io_mode=0,io_block_bytes=0,io_queue_depth=0;
    double total_ms=0,setup_ms=0,read_io_ms=0,write_io_ms=0,hash_cpu_ms=std::numeric_limits<double>::quiet_NaN(),hash_wait_ms=0,flush_ms=0,verify_ms=0,copy_ms=0;
    uint64_t io_requests=0,io_peak_outstanding=0,guard_checks=0,metadata_write_count=0,metadata_table_write_bytes=0,metadata_footer_write_bytes=0;
    // SET success only. This is a per-file hint, not proof of driver policy.
    bool normal_io_priority_set_succeeded=false;
    uint32_t normal_io_priority_error=0;
    uint64_t hash_backpressure_events=0;
    uint64_t hash_notifications_before_wait=0;
    // Stream-engine software in-flight weighting; not physical device/controller queue depth.
    double io_mean_outstanding=0,io_qd_holes_ms=0,io_ready_holes_ms=0,io_empty_ms=0,guard_query_ms=0,io_submit_api_ms=0,io_completion_wait_ms=0;
    double chunk_to_submit_mean_ms=0,chunk_to_submit_max_ms=0,hash_completion_mean_ms=0,hash_completion_max_ms=0,producer_wait_ms=0,producer_wait_hash_ms=0,producer_wait_io_ms=0;
    double producer_wait_both_ms=0,hash_backpressure_wait_ms=0;
    double hash_leaf_work_wall_sum_ms=0; // Parallel worker wall sums, NOT CPU/critical path.
    // Once-per-constructor wall intervals, not CPU. Named stages are disjoint
    // but omit minor geometry/bookkeeping; they need not sum to setup_ms.
    double setup_path_pin_ms=0,setup_profile_lookup_ms=0,setup_pool_metadata_ms=0,setup_open_validate_ms=0;
    double setup_queue_create_ms=0,setup_frame_io_ms=0,setup_table_verify_ms=0,setup_worker_start_ms=0;
    // Reader only, available after every leaf authenticates AND current jobs
    // are ready/quiescent (including duplicate rereads): positive
    // gap from last payload completion-packet processing to final leaf auth.
    double authentication_tail_ms=std::numeric_limits<double>::quiet_NaN();
    double io_submit_mutex_wait_ms=0,io_submit_mutex_wait_max_ms=0,io_error_mutex_wait_ms=0,io_error_mutex_wait_max_ms=0,io_relock_wait_ms=0;
    double io_submission_start_span_ms=0; // First API entry through last completion; old span retained.
    uint64_t io_submit_mutex_acquisitions=0,io_error_mutex_acquisitions=0,io_sync_failed_requests=0,io_completion_packets=0,io_job_callbacks=0;
    uint64_t io_cancel_during_submit=0,io_post_accept_cancelled=0,io_peak_submitting=0;
    uint64_t io_pending_requests=0,io_submitting_requests=0,io_sync_accepted_requests=0,io_async_accepted_requests=0;
    uint64_t read_unique_bytes=0,read_reread_bytes=0; // Completed payload (padding included), excludes metadata.
    uint64_t read_at_calls=0,visit_verified_calls=0;
    double slot_wait_ms=0,verified_leaf_wait_ms=0;
    uint64_t slot_wait_events=0,verified_leaf_wait_events=0;
    // Repeated lookahead opportunities, not unique leaves or physical-device stalls.
    uint64_t prefetch_no_slot_events=0,prefetch_scheduled_leaves=0,prefetch_busy_at_refusal_max=0,prime_no_slot_events=0;
    uint64_t prefetch_view_reclaimed_slots=0;
    // Disjoint reader frame substages; guard time is NESTED in frame read.
    // Discovery/bootstrap work remains only in the existing aggregate timer.
    double setup_frame_aux_allocate_ms=0,setup_frame_read_ms=0,setup_frame_validate_ms=0,setup_frame_read_guard_ms=0;
    bool reserve_extents_attempted=false,reserve_extents_succeeded=false;
    uint32_t reserve_extents_error=0;
    uint64_t reserve_extents_bytes=0;
    double reserve_extents_ms=0; // Timed inside constructor/save, never outside total.
    bool presize_file_attempted=false,presize_file_succeeded=false;
    uint32_t presize_file_error=0;
    uint64_t presize_file_bytes=0;
    double presize_file_ms=0;
    bool sparse_presize_attempted=false,sparse_presize_succeeded=false,sparse_presize_attributes_valid=false;
    uint32_t sparse_presize_error=0,sparse_presize_file_attributes=0;
    double sparse_presize_ms=0;
    bool metadata_buffered_attempted=false,metadata_buffered_succeeded=false;
    uint32_t metadata_buffered_reopen_error=0,metadata_io_mode=0;
    uint64_t metadata_buffered_read_bytes=0;
    write_submit_diagnostics write_submit;
    // CPU sums overlap; they must not be added to derive elapsed wall time.
    llama_storage_profile profile={};
};
struct stream_result {
    uint32_t format_version=1,integrity_algorithm=1; // Explicit SHA256-Merkle-v1, NOT SHA256(file).
    uint32_t alignment_bytes=0;
    uint64_t logical_bytes=0,physical_bytes=0,chunk_bytes=0,leaf_count=0;
    digest32 root={};
    stream_metrics metrics;
};
// A user file's self-described checksum is consistency evidence, never an
// externally trusted model/cache identity or authority to import a snapshot.
enum class stream_provenance { expected_root, self_checked_user_file };
// Bounded physical framing upper bound; uses the actual volume profile geometry.
// Does not create a payload file or claim that compression reaches this bound.
LLAMA_API uint64_t stream_physical_size_bound(uint64_t maximum_logical_bytes,const stream_options &);

class write_sink {
public:
    virtual ~write_sink() = default;
    // Optional boundary hint. The logical byte stream stays unchanged.
    virtual void begin_segment() {}
    virtual mutable_buffer acquire_buffer() = 0;
    virtual bool pin_staging(staging_register_callback,staging_unregister_callback) = 0;
    virtual void commit_buffer(size_t) = 0;
    virtual void append(const void *,size_t) = 0;
};

class stream_writer : public write_sink {
    struct impl;std::unique_ptr<impl> state;
    explicit stream_writer(std::unique_ptr<impl>);
public:
    // One producer thread; abort callbacks may also run on I/O/hash workers
    // and must be thread-safe. Destruction/cancel must not race producer calls.
    // CREATE_NEW only; directory ancestors pinned. This is the caller's NEW
    // temporary generation, not an existing destination. Atomic final manifest
    // publication remains the caller's transaction after finish succeeds.
    LLAMA_API static std::unique_ptr<stream_writer> create(const std::string & path,const stream_options &);
    LLAMA_API ~stream_writer();
    // Borrowed aligned storage. Fill directly (e.g. tensor_get), then commit.
    // Pointer remains valid through commit_buffer; no further access afterward.
    LLAMA_API mutable_buffer acquire_buffer();
    LLAMA_API bool pin_staging(staging_register_callback,staging_unregister_callback);
    LLAMA_API void commit_buffer(size_t filled_bytes);
    LLAMA_API void append(const void *,size_t);
    // Drain hash+I/O, write authenticated table/frame, final durable flush.
    // Unknown-length streams bind their ACTUAL length here. Never succeeds on
    // partial data, provider failure, cancellation or mismatched known length.
    LLAMA_API stream_result finish();
    // After successful finish, atomically rename the STILL-OPEN generation
    // within the SAME pinned directory, without replacement, then close it.
    // Caller publishes the manifest LAST. Existing/foreign targets are untouched.
    LLAMA_API void publish_as(const std::string & final_path);
    // Cancels and drains before releasing buffers; discards only this owned
    // incomplete generation via held handle, never pathname deletion.
    LLAMA_API void cancel_and_drain() noexcept;
};

// Logical authenticated source shared by contiguous and prefix-chain stores.
// Consumers never assume that logical bytes occupy one physical file.
class verified_reader {
public:
    using verified_consumer=std::function<void(uint64_t,const unsigned char *,size_t)>;
    virtual ~verified_reader() = default;
    virtual uint64_t logical_size() const noexcept = 0;
    virtual stream_result descriptor() const = 0;
    virtual stream_provenance provenance() const noexcept = 0;
    virtual void read_at(uint64_t,void *,size_t) = 0;
    virtual void visit_verified(uint64_t,uint64_t,const verified_consumer &) = 0;
    virtual void visit_verified_sequential(uint64_t,uint64_t,uint64_t,uint64_t,const verified_consumer &) = 0;
    virtual void prefetch_view_begin(uint64_t,uint64_t) = 0;
    virtual stream_metrics verify_all() = 0;
    virtual stream_metrics diagnostic_raw_read() = 0;
    virtual stream_metrics metrics() const = 0;
    virtual bool pin_staging(staging_register_callback,staging_unregister_callback) = 0;
    virtual void cancel_and_drain() noexcept = 0;
};

class stream_reader : public verified_reader {
    struct impl;std::unique_ptr<impl> state;
    explicit stream_reader(std::unique_ptr<impl>);
public:
    // Single consumer/parser thread. Internal I/O/hash workers are concurrent;
    // callers must not race read/visit/verify/cancel on the same reader object.
    // Pinned immutable source; authenticate bounded frame/leaf table against
    // caller's trusted expected root BEFORE using leaf digests for verification.
    LLAMA_API static std::unique_ptr<stream_reader> open(const std::string & path,const stream_result & expected,const stream_options &);
    // Bounded footer discovery under a continuous strict DATA pin. The leaf
    // table/root must agree before consumers run; every payload leaf still
    // verifies before delivery. The caller must additionally validate its
    // native header/views and fully verify before publishing restored state.
    LLAMA_API static std::unique_ptr<stream_reader> open_self_checked_user_file(
        const std::string & path,const stream_options &);
    LLAMA_API ~stream_reader();
    LLAMA_API uint64_t logical_size() const noexcept;
    LLAMA_API stream_result descriptor() const;
    LLAMA_API stream_provenance provenance() const noexcept;
    // Logical offsets exclude physical alignment padding/table/footer. Covered
    // leaves verify before bytes are returned to metadata parsers.
    LLAMA_API void read_at(uint64_t offset,void * destination,size_t bytes);
    // Synchronous consumer finishes using each borrowed span before returning;
    // engine overlaps I/O and hashing with a dedicated ordered copy consumer.
    // This DOES NOT authorize writes to live KV. Caller must provide physically
    // isolated unpublished destinations or use full verify-before-commit.
    LLAMA_API void visit_verified(uint64_t offset,uint64_t bytes,const verified_consumer &);
    // Explicit read-only sequential-view hint. The requested consumer span
    // must remain inside [view_begin,view_end); only complete future leaves
    // inside that view may be prefetched. A demanded boundary leaf still needs
    // full-leaf authentication. No bytes outside the request reach consumer.
    // This is NOT permission to write published KV; epoch rules above remain.
    LLAMA_API void visit_verified_sequential(uint64_t offset,uint64_t bytes,
        uint64_t view_begin,uint64_t view_end,const verified_consumer &);
    // Opportunistic nonblocking initial read-ahead for an already validated
    // private restore view. Only complete contained leaves use idle slots;
    // no eviction, consumer delivery, or verification-success declaration.
    LLAMA_API void prefetch_view_begin(uint64_t view_begin,uint64_t view_end);
    LLAMA_API stream_metrics verify_all();
    // Diagnostic only: raw unbuffered scan of this reader's pinned generation; no hash/verify/consumer.
    LLAMA_API stream_metrics diagnostic_raw_read();
    LLAMA_API stream_metrics metrics() const;
    LLAMA_API bool pin_staging(staging_register_callback,staging_unregister_callback);
    LLAMA_API void cancel_and_drain() noexcept;
};
}
