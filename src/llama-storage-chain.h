#pragma once

#include "llama-storage-stream.h"

#include <memory>
#include <string>
#include <vector>

// Immutable, content-addressed blocks for opaque native snapshots. Nodes hold
// block-index overrides over a semantic prefix-hash parent; the parent is not
// assumed to be a byte prefix of the current serialized snapshot.
namespace llama_storage_chain {

struct identity {
    std::string profile_id;
    std::string model_id;
    std::string config_id;
    std::string conversation_id;
};

struct options {
    llama_storage::stream_options stream;
    uint64_t block_bytes = 8ull * 1024 * 1024;
    uint64_t maximum_logical_bytes = llama_storage::maximum_file_offset;
    uint64_t maximum_storage_bytes = UINT64_MAX;
    uint64_t preexisting_storage_bytes = 0;
    uint32_t maximum_chain_depth = 256;
    bool segment_boundaries = false;
    // Versioned content-block compression. Readers always accept both the
    // legacy uncompressed node format and the compression format (recorded as
    // schema 3 in the node header); a writer stores a block compressed only
    // when this option is enabled and the compressed form is smaller. The
    // caller-supplied prefix hash is unaffected by the payload representation.
    bool compress_blocks = false;
    uint32_t compression_level = 6;
};

// Filesystem-presence hint for generation classification only. This checks
// that the exact scoped head path is an owned regular file; it does not parse
// or validate the head or any snapshot payload. Readers remain authoritative.
LLAMA_API bool head_exists(const std::string & root, const identity & expected_identity,
        const std::string & branch_id);

struct node_info {
    std::string node_id;
    std::string parent_node_id;
    std::string prefix_hash;
    uint64_t logical_bytes = 0;
    uint64_t block_bytes = 0;
    uint64_t block_count = 0;
    uint32_t chain_depth = 1;
    uint64_t reachable_pack_bytes = 0;
    uint64_t new_pack_bytes = 0;
    llama_storage::stream_metrics pack_metrics;
    std::string user_metadata;
};

struct descriptor {
    uint32_t format_version = 2;
    uint32_t integrity_algorithm = 1;
    std::string node_id;
    std::string prefix_hash;
    uint64_t logical_bytes = 0;
    uint64_t reachable_pack_bytes = 0;
    uint64_t block_bytes = 0;
    uint64_t block_count = 0;
    // 0 for the legacy uncompressed node format, 1 when any reachable node
    // stores deflate-compressed content blocks (schema 3 node header).
    uint32_t compression_format = 0;
};

class writer : public llama_storage::write_sink {
    struct impl;
    std::unique_ptr<impl> state;
    explicit writer(std::unique_ptr<impl>);
public:
    // shareable_prefix is permitted only for a root node with an empty
    // conversation ID. Descendants may reference it only when profile/model/
    // config and the exact parent prefix hash match.
    LLAMA_API static std::unique_ptr<writer> create(
            const std::string & root,
            const identity &,
            const std::string & branch_id,
            const std::string & parent_node_id,
            const std::string & expected_branch_head,
            const std::string & expected_parent_prefix_hash,
            const std::string & current_prefix_hash,
            uint64_t logical_bytes,
            const options &,
            bool shareable_prefix = false,
            const std::string & user_metadata = {});
    LLAMA_API ~writer() override;
    writer(const writer &) = delete;
    writer & operator=(const writer &) = delete;

    // Input is the entire current opaque snapshot, in order. It is chunked,
    // hashed, and compared with the parent block map as it arrives.
    LLAMA_API void begin_segment() override;
    LLAMA_API llama_storage::mutable_buffer acquire_buffer() override;
    LLAMA_API bool pin_staging(llama_storage::staging_register_callback, llama_storage::staging_unregister_callback) override;
    LLAMA_API void commit_buffer(size_t bytes) override;
    LLAMA_API void append(const void * data, size_t bytes) override;
    LLAMA_API node_info finish_and_publish();
    LLAMA_API void cancel_and_drain() noexcept;
};

class reader : public llama_storage::verified_reader {
    struct impl;
    std::unique_ptr<impl> state;
    explicit reader(std::unique_ptr<impl>);
public:
    LLAMA_API static std::unique_ptr<reader> open(
            const std::string & root,
            const identity & expected_identity,
            const std::string & branch_id,
            const std::string & node_id,
            const options &);
    LLAMA_API static std::unique_ptr<reader> open_head(
            const std::string & root,
            const identity & expected_identity,
            const std::string & branch_id,
            const options &);
    // Returns null only for a genuinely absent head. Existing unreadable,
    // malformed or foreign heads throw rather than permitting legacy fallback.
    LLAMA_API static std::unique_ptr<reader> try_open_head(
            const std::string & root,
            const identity & expected_identity,
            const std::string & branch_id,
            const options &);
    LLAMA_API ~reader() override;
    reader(const reader &) = delete;
    reader & operator=(const reader &) = delete;

    LLAMA_API const node_info & info() const noexcept;
    LLAMA_API const llama_storage_chain::descriptor & storage_descriptor() const noexcept;
    LLAMA_API const std::string & user_metadata() const noexcept;
    LLAMA_API llama_storage::stream_result descriptor() const override;
    LLAMA_API uint64_t logical_size() const noexcept override;
    LLAMA_API llama_storage::stream_provenance provenance() const noexcept override;
    // Single-consumer API. No bytes reach the caller until the containing
    // content block and its framed Merkle leaves have both verified.
    LLAMA_API void read_at(uint64_t offset, void * destination, size_t bytes) override;
    using verified_consumer = llama_storage::verified_reader::verified_consumer;
    LLAMA_API void visit_verified(uint64_t offset, uint64_t bytes, const verified_consumer &) override;
    LLAMA_API void visit_verified_sequential(uint64_t offset, uint64_t bytes,
            uint64_t view_begin, uint64_t view_end, const verified_consumer &) override;
    LLAMA_API void prefetch_view_begin(uint64_t view_begin, uint64_t view_end) override;
    LLAMA_API llama_storage::stream_metrics verify_all() override;
    LLAMA_API llama_storage::stream_metrics metrics() const override;
    LLAMA_API bool pin_staging(llama_storage::staging_register_callback, llama_storage::staging_unregister_callback) override;
    LLAMA_API llama_storage::stream_metrics diagnostic_raw_read() override;
    LLAMA_API void cancel_and_drain() noexcept override;
};

} // namespace llama_storage_chain
