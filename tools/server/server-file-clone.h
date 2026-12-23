#pragma once

#include <cstdint>
#include <string>

namespace server_speculative_ext {

// ---------------------------------------------------------------------------
// ReFS block cloning
// ---------------------------------------------------------------------------
struct VolumeCloneCapabilities {
    bool        probed                      = false;
    bool        supports_block_ref_counting  = false;
    uint32_t    cluster_size_bytes          = 0;
    uint32_t    win32_error                 = 0;
    std::string filesystem_name;
    std::string note;
};

struct BlockCloneResult {
    bool        supported     = false;
    bool        cloned_via_refs = false;
    bool        fallback_used = false;
    uint64_t    bytes_cloned  = 0;
    uint32_t    win32_error   = 0;
    std::string message;
};

class ReFSBlockCloneHelper {
public:
    static VolumeCloneCapabilities probe_path(const std::string & path);

    static BlockCloneResult clone_file_extents(
            const std::string & src_path,
            const std::string & dst_path,
            uint64_t src_offset,
            uint64_t dst_offset,
            uint64_t byte_count,
            bool allow_copy_fallback = false);
};

} // namespace server_speculative_ext
