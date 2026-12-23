#pragma once

// Internal C++ API for the native server/storage pipeline. This does not
// change the serialized sequence-state layout or the public slot-file API.
#include "llama.h"
#include <memory>

class llama_io_write_i;
namespace llama_storage { class verified_reader; }

struct llama_storage_restore_stats {
    double prepare_ms = 0;
    // Parser/metadata wall time excludes blocking source/tensor API calls.
    // These are measured intervals, not CPU-cycle attribution.
    double deserialize_ms = 0;
    double source_access_ms = 0;
    double tensor_copy_ms = 0;
    uint64_t tensor_copy_bytes = 0;
};

// Serialize one legacy-compatible sequence frame into a caller-owned sink.
// The caller retains its I/O, workspace and publication lifetime. Appendices
// may follow in that same sink, so the complete generation can be hashed and
// written once rather than reread after each producer closes a separate file.
// Returns only the bytes emitted by this call; errors return zero. A failed
// sink must be discarded, never published as a complete generation.
LLAMA_API size_t llama_state_seq_write_stream(
        llama_context * ctx, llama_seq_id seq_id,
        const llama_token * tokens, size_t n_token_count,
        llama_io_write_i & sink);

// The caller must exclusively own a quiesced context epoch from this check
// through prepare/verification/publication or abort. This is an all-physical-
// destinations capability, not a check that one sequence happens to be empty.
LLAMA_API bool llama_state_storage_can_write_empty(llama_context * ctx);

// Failure-only cleanup for an epoch that is STILL globally unpublished.
// Refuses a published/aliased context. False means the caller must poison/reset
// the epoch rather than resuming inference with potentially dirty storage.
LLAMA_API bool llama_state_storage_discard_empty(llama_context * ctx);

// Prepare a logical sequence frame within an authenticated storage generation.
// Target and owned-draft views can share one pinned reader. Empty-private
// writes require the exclusive epoch contract above; all publications are
// deferred. Nonempty destinations use verified two-pass compatibility I/O.
LLAMA_API llama_state_seq_restore_plan * llama_state_seq_prepare_stream(
        llama_context * ctx, const std::shared_ptr<llama_storage::verified_reader> & reader,
        const char * source_path, llama_seq_id seq_id,
        llama_token * tokens_out, size_t n_token_capacity,
        size_t * n_token_count_out, size_t * n_bytes_out,
        uint64_t offset, uint64_t frame_bytes, bool private_empty);

// Complete all remaining verification/device synchronization for EVERY plan
// in the paired epoch before the first restore_plan_commit. Private logical
// publication then performs only preallocated, no-throw metadata swaps.
LLAMA_API bool llama_state_seq_stream_prepare_publication(llama_state_seq_restore_plan * plan);
LLAMA_API llama_storage_restore_stats llama_state_seq_stream_get_metrics(const llama_state_seq_restore_plan * plan);

// Checked, budgeted legacy snapshot reader. The public slot-file API retains
// its existing behavior; native SSD compatibility reserves its fixed reader
// buffers and additional model metadata in the same shared storage workspace.
LLAMA_API llama_state_seq_restore_plan * llama_state_seq_prepare_storage_legacy_file(
        llama_context * ctx, const char * filepath, llama_seq_id seq_id,
        llama_token * tokens_out, size_t n_token_capacity,
        size_t * n_token_count_out, size_t * n_bytes_out);

// Legacy v1 draft payload uses the private buffer-state header, not the slot
// file envelope. Parse a checked file subrange without materializing its raw KV.
LLAMA_API llama_state_seq_restore_plan * llama_state_seq_prepare_storage_legacy_buffer_file(
        llama_context * ctx, const char * filepath, llama_seq_id seq_id,
        uint64_t offset, uint64_t bytes);
