#pragma once
// 1179 - tool-output shaper.
//
// Large tool outputs are projected as a bounded view plus a handle, and the
// rest is paged in by range. The handle is a content-addressed key into a
// bounded process-local spool; an evicted handle is an explicit error, never a
// silent short read.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace server_tool_output_shaper {

using json = nlohmann::json;

struct limits {
    size_t view_bytes = 64 * 1024;  // what the model sees immediately
    size_t page_bytes = 64 * 1024;  // maximum bytes per paging call
    size_t spool_bytes = 64 * 1024 * 1024; // process-wide retained output
};

// Retains `output` and returns the first bounded page. The handle is
// content-addressed, so identical output reuses one spool entry.
json shape(const std::string & output, const limits & bounds = {});

// Returns one page for a handle. `offset` must be inside [0, total_bytes].
// The result carries {source_id, view_offset, view_bytes, total_bytes,
// next_offset, has_more, text} or {error, ...} when the handle is unknown.
json page(const std::string & source_id, uint64_t offset, uint64_t max_bytes,
        const limits & bounds = {});

// Test seam: drops every spool entry.
void clear();

} // namespace server_tool_output_shaper
