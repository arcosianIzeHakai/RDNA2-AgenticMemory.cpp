#pragma once
// Private C++ integrity API. This is not ordinary SHA256(file), an object ID,
// publication authority, or permission to mutate a live restore destination.
#include "llama-storage-workspace.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace llama_storage_integrity {
using digest32 = std::array<unsigned char, 32>;
constexpr uint64_t maximum_logical_bytes = llama_storage::maximum_file_offset;
constexpr uint64_t minimum_chunk_bytes = 64ull * 1024;
constexpr uint64_t maximum_chunk_bytes = 64ull * 1024 * 1024;
// In-memory builder ONLY, never valid in a persisted specification/table.
constexpr uint64_t streaming_unknown_size = UINT64_MAX;

enum class status {
    ok, backpressure, cancelled, invalid_argument, integrity_mismatch,
    unavailable, out_of_memory, backend_error, incomplete, closed, read_error,
};
struct specification {
    uint32_t version = 1;
    uint32_t algorithm = 1; // SHA-256, domain-separated Merkle format v1
    uint64_t chunk_bytes = 1024 * 1024;
    uint64_t logical_bytes = 0;
};
struct borrowed_chunk {
    const void * data = nullptr;
    size_t bytes = 0;
    uint64_t index = 0;
    uint64_t offset = 0;
    // Caller keeps this ticket AND backing bytes alive/immutable until completion.
    // A larger caller ring ticket can cover several disjoint borrowed spans.
    const llama_storage::workspace_ticket * reservation = nullptr;
};
struct digest_source {
    uint64_t count = 0;
    bool (*read)(void *, uint64_t index, digest32 & out) noexcept = nullptr;
    void * user_data = nullptr;
    // Covers actual caller table/stream-reader storage, not necessarily count*32.
    const llama_storage::workspace_ticket * reservation = nullptr;
};
struct options {
    uint32_t workers = 1;
    uint32_t queue_limit = 8;
    // May run concurrently on hash workers; callback must be thread-safe and
    // bounded. Exceptions are treated as cancellation, never propagated.
    llama_storage_abort_callback abort = nullptr;
    void * abort_data = nullptr;
};
struct result {
    status code = status::incomplete;
    digest32 root{}; // zero on failure; never publish a failure result
    uint64_t leaf_count = 0;
    uint64_t bytes_hashed = 0;
};
// Callback executes once for each ACCEPTED submission, outside internal locks.
// May be out of order. Digest pointer is valid ONLY for this callback and only on
// status::ok. Persist by index to a bounded streamed table; do not retain pointer.
// Callback must be bounded, nonthrowing, and must not reenter the builder.
using leaf_completion = void (*)(void *, status, uint64_t, const digest32 *) noexcept;

LLAMA_API bool valid_specification(const specification &) noexcept;
LLAMA_API uint64_t leaf_count(const specification &) noexcept;
LLAMA_API bool constant_time_equal(const digest32 &, const digest32 &) noexcept;
// Ordinary SHA-256 for existing content-addressed blocks. This does not use
// Merkle domain tags and does not change any persisted digest format. Input is
// borrowed for this synchronous call; the caller owns/accounts for its storage.
// All provider/context allocations are charged to the supplied workspace.
LLAMA_API status hash_raw(const void *, size_t, llama_storage::workspace &, digest32 &,
    llama_storage_abort_callback = nullptr, void * = nullptr) noexcept;
LLAMA_API status hash_leaf(const specification &, const borrowed_chunk &,
    llama_storage::workspace &, digest32 &, llama_storage_abort_callback = nullptr, void * = nullptr) noexcept;
// Single-owner synchronous worker context. Provider/object allocations remain
// ticketed until destruction; each call validates the complete leaf exactly as
// hash_leaf does. Never use one instance concurrently on multiple workers.
class LLAMA_API leaf_hasher {
public:
    static std::unique_ptr<leaf_hasher> create(const specification &, llama_storage::workspace &, status &) noexcept;
    ~leaf_hasher();
    leaf_hasher(const leaf_hasher &) = delete;
    leaf_hasher & operator=(const leaf_hasher &) = delete;
    status hash(const borrowed_chunk &, digest32 &, llama_storage_abort_callback = nullptr, void * = nullptr) noexcept;
private:
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit leaf_hasher(std::unique_ptr<implementation>) noexcept;
};
// The table is NOT validated merely by reducing it. Reader must compare against
// its trusted manifest root using verify_leaf_table BEFORE private-target copy.
LLAMA_API status root_from_leaf_digests(const specification &, const digest_source &,
    llama_storage::workspace &, digest32 &, llama_storage_abort_callback = nullptr, void * = nullptr) noexcept;
LLAMA_API status verify_leaf_table(const specification &, const digest_source &, const digest32 & expected_root,
    llama_storage::workspace &, llama_storage_abort_callback = nullptr, void * = nullptr) noexcept;

class LLAMA_API builder {
public:
    static std::unique_ptr<builder> create(const specification &, llama_storage::workspace &,
        const options &, status & out_status) noexcept;
    ~builder();
    builder(const builder &) = delete;
    builder & operator=(const builder &) = delete;
    // One producer; exact sequential indices. Rejected submissions borrow nothing.
    status try_submit(const borrowed_chunk &, leaf_completion, void *) noexcept;
    // finish/cancel/destruction are single-owner operations, not concurrent with
    // producer calls. Both drain/join all workers and callbacks before returning.
    result finish() noexcept;
    // Unknown-length archive stream: caller supplies the actual serialized bytes,
    // not an admission estimate or alignment padding. Known-size builders require
    // the exact original length. A partial chunk must be the final submission.
    result finish(uint64_t actual_logical_bytes) noexcept;
    void cancel_and_drain() noexcept;
    // Sum of wall nanoseconds spent inside leaf work across parallel workers.
    // Not CPU time and not a non-overlapping critical-path duration.
    uint64_t leaf_work_wall_ns() const noexcept;
private:
    struct implementation;
    std::unique_ptr<implementation> impl;
    explicit builder(std::unique_ptr<implementation>) noexcept;
};
} // namespace llama_storage_integrity
