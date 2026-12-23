#pragma once

#include "server-memory-archive.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Exact, append-only working-state records. Prompt projections are derived
// views and are never accepted by these durable-state APIs.
class server_working_state_v2 {
public:
    using json = server_memory_archive::json;
    using identity = server_memory_archive::identity;

    enum class field {
        goal,
        decision,
        constraint,
        open_item,
        key_value,
        current_step,
    };

    struct frontier {
        std::string sha256;
        uint64_t count = 0;
    };

    struct exact_claim {
        field name = field::key_value;
        std::string value_utf8;
        std::string source_id;
        // If has_source_slice is true, this exact byte range in the archived
        // message's user-visible text must match value_utf8 byte-for-byte.
        bool has_source_slice = false;
        uint64_t source_byte_offset = 0;
    };

    struct head {
        uint32_t schema = 2;
        std::string source_id;
        std::string revision_sha256;
        std::string previous_source_id;
        std::string previous_revision_sha256;
        frontier transcript_frontier;
        std::vector<std::string> delta_page_source_ids;
        std::vector<std::string> latest_entry_source_ids;
        std::vector<uint64_t> field_entry_counts;
        std::vector<uint64_t> field_omission_counts;
        // Absent on legacy v2 heads; new heads commit the exact activity pages.
        bool has_activity_metadata = false;
        uint64_t activity_entry_count = 0;
        uint64_t activity_delta_count = 0;
        std::vector<std::string> activity_page_source_ids;
    };

    struct entry_ref {
        field name = field::key_value;
        std::string source_id;
        std::string role;
        uint64_t ordinal = 0;
        uint64_t value_bytes = 0;
        std::string value_sha256;
        std::string provenance_source_id;
        bool has_source_slice = false;
        uint64_t source_byte_offset = 0;
        uint32_t chunk_index_format = 0;
        std::vector<std::string> chunk_source_ids;
        std::vector<std::string> chunk_sha256;
        std::vector<uint64_t> chunk_byte_lengths;
        std::vector<uint64_t> chunk_byte_offsets;
    };

    struct value_page {
        entry_ref entry;
        uint64_t byte_offset = 0;
        uint64_t next_offset = 0;
        uint64_t total_bytes = 0;
        std::string text;
    };

    enum class activity_kind { command, file_operation, search, identifier, tool_call, tool_result };

    struct activity_entry {
        activity_kind kind = activity_kind::tool_result;
        std::string tool_name;
        std::string call_id;
        std::string call_source_id;
        std::string result_source_id;
        std::string status;
        bool result_is_error = false;
        bool has_result_is_error = false;
        std::string value_field;
        std::string value_utf8;
        // Optional, integrity-bound receipt from a reviewed read-only
        // dispatcher. The source stays in the archive; the manifest stores
        // only its immutable ID and hash.
        std::string replay_receipt_source_id;
        std::string replay_receipt_sha256;
        // Canonical exact-value and record identities, filled by
        // canonicalize_activity_manifest before publication.
        std::string value_sha256;
        std::string record_sha256;
    };

    // A bounded reference to one exact activity value. Use read_value_page on
    // value to retrieve long commands/paths without copying an entire manifest.
    struct activity_ref {
        std::string source_id;
        activity_entry metadata;
        entry_ref value;
    };

    static constexpr size_t CHUNK_BYTES = 16 * 1024;
    static constexpr size_t MAX_CLAIM_BYTES = 256 * 1024 * 1024;
    static constexpr size_t MAX_CLAIMS_PER_REVISION = 65536;
    static constexpr size_t MAX_ENTRIES_PER_PAGE = 128;
    static constexpr size_t MAX_VALUE_PAGE_BYTES = 64 * 1024;
    static constexpr size_t MAX_ACTIVITY_PER_REVISION = 65536;

    // Appends immutable chunks and entry pages first, then atomically advances
    // the head with a database compare-and-append. A failed publication leaves
    // the previous head authoritative and is safe to retry with the same input.
    // Incomplete staged chunks/pages are append-only and remain quota-charged;
    // this API never deletes or garbage-collects them.
    static bool publish_revision(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::string & expected_previous_source_id,
            const frontier & transcript_frontier,
            const std::vector<exact_claim> & delta,
            head & published,
            std::string & error,
            bool reset_lineage = false,
            const std::vector<activity_entry> & activity_delta = {});

    // Derives exact source slices from one verified archived original. The
    // caller invokes this incrementally over a new suffix, or over all active
    // sources when intentionally starting a new lineage after an edit.
    static bool derive_claims_for_source(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::string & source_id,
            std::vector<exact_claim> & claims,
            std::string & error);

    // Extracts every journal-backed tool call and result from verified
    // archived originals, plus classified command, file-operation, and search
    // fields. The generic tool_call entry preserves the exact archived
    // argument representation even when no classifier recognizes a tool.
    // No preview caps are applied; exceeding a bound is an error, never truncation.
    static bool derive_activity_for_sources(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::vector<std::string> & source_ids,
            std::vector<activity_entry> & result,
            std::string & error,
            size_t first_source_index = 0);

    // Computes stable identities for exact command/file/search/result records
    // and removes byte-identical duplicates while preserving source order.
    // No path, command, or query text is normalized or discarded.
    static bool canonicalize_activity_manifest(
            std::vector<activity_entry> & entries,
            std::string & error);

    static bool load_latest_head(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            head & result,
            std::string & error);

    static bool load_head(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::string & head_source_id,
            head & result,
            std::string & error);

    // Pages one immutable revision's claim references. Each returned value is
    // still fetched separately so callers never need a transcript-sized copy.
    static bool read_revision_entries(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const head & revision,
            size_t page_index,
            std::vector<entry_ref> & entries,
            std::string & error);

    // Pages immutable activity descriptors; the exact value bytes are read
    // separately through read_value_page(activity_ref.value, ...).
    static bool read_activity_page(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const head & revision,
            size_t page_index,
            std::vector<activity_ref> & entries,
            std::string & error);

    // Reads a bounded UTF-8-safe byte page and checks each selected chunk
    // against the published entry commitment. Publication verifies the full
    // value hash and provenance slice before making the entry reachable.
    static bool read_value_page(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const entry_ref & entry,
            uint64_t byte_offset,
            size_t max_bytes,
            value_page & result,
            std::string & error);

    // Archive-get adapter: reserved v2 sources are decoded from their stored
    // event kind, never guessed from payload shape. `handled=false` is only for
    // ordinary archive sources; recognized v2 corruption or foreign lineage
    // is a hard error and must not fall back to flattened JSON text.
    static bool read_recall_range(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::string & source_id,
            uint64_t byte_offset,
            size_t max_bytes,
            server_memory_archive::text_range & result,
            bool & handled,
            std::string & error);

    // A pure, bounded view for prompt-tail use. Durable head/entry data is
    // passed const and cannot be changed by projection pruning.
    static json make_bounded_projection(
            const head & durable_head,
            const std::vector<entry_ref> & recent_entries,
            size_t max_bytes,
            size_t max_entries);

    // Builds a bounded model-tail view from v1 previews plus exact v2 pointers.
    // The archive records remain authoritative; this view may omit previews but
    // always retains the durable event/head/revision/frontier references.
    static json runtime_tail_view(
            const json & legacy_state,
            const std::string & durable_state_source_id,
            size_t max_bytes);

    static const char * field_name(field value);
};
