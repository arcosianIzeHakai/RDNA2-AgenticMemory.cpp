#pragma once
// Private, allocation-free wire parsers. No file publication or C API integration.
#include "llama-storage-integrity.h"
#include <array>
#include <cstddef>
#include <cstdint>

namespace llama_storage_standalone {
constexpr size_t header_bytes = 256;
constexpr size_t maximum_footer_bytes = 65536;
using digest32 = llama_storage_integrity::digest32;
struct bytes { const unsigned char * data = nullptr; size_t size = 0; };
enum class kind : uint32_t { full = 1, sequence = 2, slot = 3, legacy_backup = 4 };
enum class classification { invalid, standalone_v1, legacy_full_v11, legacy_sequence_v4 };
enum class status { ok, invalid, truncated, integrity_mismatch, resource_failure };
enum class trust { self_checked_user_file }; // Never AUTO_CACHE_EXPECTED_ROOT.
struct logical_view { uint64_t offset = 0, length = 0; };
struct header {
    kind type = kind::sequence;
    std::array<unsigned char, 16> name_space{}, nonce{};
    uint64_t logical_bytes = 0; // Header plus all views, excludes engine padding.
    // Target, SCKP, owned draft, SPEC, opaque legacy backup, in this order.
    std::array<logical_view, 5> views{};
};
// Untrusted geometry until parse_footer succeeds, then still only a candidate:
// verify_metadata must check the table before this becomes self-checked metadata.
struct frame_descriptor {
    uint32_t alignment_bytes = 0;
    uint64_t logical_bytes = 0, physical_bytes = 0, chunk_bytes = 0, leaf_count = 0;
    uint64_t table_offset = 0, table_bytes = 0, footer_offset = 0;
    digest32 root{};
};
class self_checked_descriptor {
    frame_descriptor value_{};
    bool valid_ = false;
    friend status verify_metadata(const frame_descriptor &, bytes,
        const llama_storage::workspace_ticket &, self_checked_descriptor &) noexcept;
public:
    bool valid() const noexcept { return valid_; }
    trust provenance() const noexcept { return trust::self_checked_user_file; }
    const frame_descriptor & frame() const noexcept { return value_; }
    // This proves only footer/table/root consistency. Payload leaves and native
    // parser must still verify BEFORE publishing any destination or outputs.
};
LLAMA_API classification classify(bytes prefix) noexcept;
LLAMA_API bool valid_header(const header &) noexcept;
LLAMA_API status encode_header(const header &, std::array<unsigned char, header_bytes> &) noexcept;
LLAMA_API status decode_header(bytes, header &) noexcept;
// Footer is exactly one alignment sector. Geometry is recomputed, not trusted.
LLAMA_API status parse_footer(bytes footer, uint64_t actual_physical_bytes,
    frame_descriptor &) noexcept;
// Tail is EXACTLY min(actual file bytes,65536), provided by caller without I/O here.
// Refuse ambiguous candidates. No malformed-new -> legacy fallback exists.
LLAMA_API status discover_footer(bytes tail, uint64_t actual_physical_bytes,
    frame_descriptor &) noexcept;
// metadata is exactly [table_offset, physical_bytes), including padded table and
// footer, borrowed under caller's shared ticket. No payload copies or allocations.
LLAMA_API status verify_metadata(const frame_descriptor &, bytes metadata,
    const llama_storage::workspace_ticket &, self_checked_descriptor &) noexcept;
} // namespace llama_storage_standalone
