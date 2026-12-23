#pragma once
// Private fresh-file helper only. No overwrites, migration or public C API hook.
#include "llama-storage-standalone.h"
#include "llama-storage-stream.h"
#include <memory>
#include <string>

namespace llama_storage_standalone {
class fresh_file_writer {
    llama_storage::workspace_ticket overhead_;
    header header_;
    std::string final_path_;
    std::unique_ptr<llama_storage::stream_writer> writer_;
    size_t current_ = 0, borrowed_capacity_ = 0;
    uint64_t view_written_ = 0;
    bool borrowed_ = false, closed_ = false;
    fresh_file_writer(llama_storage::workspace_ticket, const header &, std::string,
        std::unique_ptr<llama_storage::stream_writer>);
    void require_view(size_t);
public:
    // Both explicit absolute paths must have the SAME lexical parent and distinct
    // safe basenames. Engine pins/validates actual ancestors, CREATE_NEWs only
    // the temporary and NOreplace-publishes the requested public path.
    LLAMA_API static std::unique_ptr<fresh_file_writer> create(const std::string & owned_temporary_path,
        const std::string & final_path, const header &, const llama_storage::stream_options &);
    LLAMA_API ~fresh_file_writer();
    fresh_file_writer(const fresh_file_writer &) = delete;
    fresh_file_writer & operator=(const fresh_file_writer &) = delete;
    // Views are consumed in header order. Borrowed capacity never crosses a view.
    LLAMA_API llama_storage::mutable_buffer acquire_buffer(size_t view_index);
    LLAMA_API void commit_buffer(size_t bytes);
    LLAMA_API void append(size_t view_index, const void *, size_t bytes);
    // Hashes every input leaf, drains complete writes, durable flush, NOreplace.
    // DOES NOT physically reread newly saved bytes. Restore must verify before
    // native state/output commit. Destructive overwrite is a later lifecycle.
    LLAMA_API llama_storage::stream_result finish_and_publish();
    LLAMA_API void cancel_and_drain() noexcept;
};

class managed_file_reader {
    llama_storage::workspace_ticket overhead_;
    header header_;
    std::unique_ptr<llama_storage::stream_reader> reader_;
    managed_file_reader(llama_storage::workspace_ticket, const header &,
        std::unique_ptr<llama_storage::stream_reader>);
    logical_view checked_range(size_t, uint64_t relative_offset, uint64_t bytes) const;
public:
    // Engine retains continuous strict DATA protection through bootstrap, safe
    // same-identity mode handoff, table/root validation and payload reads. No
    // pathname reopen here; no protection gap during an engine ReOpenFile handoff.
    LLAMA_API static std::unique_ptr<managed_file_reader> open(const std::string &,
        const llama_storage::stream_options &);
    LLAMA_API ~managed_file_reader();
    managed_file_reader(const managed_file_reader &) = delete;
    managed_file_reader & operator=(const managed_file_reader &) = delete;
    const header & layout() const noexcept { return header_; }
    trust provenance() const noexcept { return trust::self_checked_user_file; }
    LLAMA_API llama_storage::stream_result descriptor() const;
    LLAMA_API void read_at(size_t view_index, uint64_t relative_offset, void *, size_t bytes);
    // Consumer offsets are relative to the selected view, not physical offsets.
    LLAMA_API void visit_verified(size_t view_index, uint64_t relative_offset, uint64_t bytes,
        const llama_storage::stream_reader::verified_consumer &);
    // Mandatory before restored-state/output publication, even if parser visits
    // did not consume every optional view. This is verification, NOT state commit.
    LLAMA_API llama_storage::stream_metrics verify_all();
    LLAMA_API llama_storage::stream_metrics metrics() const;
    LLAMA_API void cancel_and_drain() noexcept;
};
} // namespace llama_storage_standalone
