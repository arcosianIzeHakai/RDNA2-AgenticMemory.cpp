#include "server-tool-output-shaper.h"

#include "hash/hash.h"

#include <algorithm>
#include <map>
#include <mutex>

namespace server_tool_output_shaper {

namespace {

struct spool_entry {
    std::string data;
    uint64_t last_used = 0;
};

std::mutex g_mutex;
std::map<std::string, spool_entry> g_spool;
size_t g_spool_bytes = 0;
uint64_t g_clock = 0;

// Keeps the total retained output bounded; oldest handles are evicted first
// and a later page for them reports the eviction explicitly.
void evict_locked(size_t cap) {
    while (g_spool_bytes > cap && g_spool.size() > 1) {
        auto oldest = g_spool.begin();
        for (auto it = g_spool.begin(); it != g_spool.end(); ++it) {
            if (it->second.last_used < oldest->second.last_used) oldest = it;
        }
        g_spool_bytes -= oldest->second.data.size();
        g_spool.erase(oldest);
    }
}

// Longest prefix that ends on a UTF-8 code point boundary.
size_t utf8_prefix(const std::string & value, size_t limit) {
    size_t length = std::min(value.size(), limit);
    if (length == value.size()) return length;
    size_t start = length;
    while (start > 0 && (static_cast<unsigned char>(value[start]) & 0xc0) == 0x80) --start;
    if (start < length) length = start;
    return length;
}

json envelope(const std::string & source_id, uint64_t offset, const std::string & text,
        uint64_t total, const limits & bounds) {
    const uint64_t end = offset + text.size();
    const bool more = end < total;
    json out = {
        {"source_id", source_id},
        {"view_offset", offset},
        {"view_bytes", text.size()},
        {"total_bytes", total},
        {"next_offset", more ? end : total},
        {"has_more", more},
    };
    if (bounds.page_bytes) out["max_page_bytes"] = bounds.page_bytes;
    out["text"] = text;
    return out;
}

} // namespace

json shape(const std::string & output, const limits & bounds) {
    const std::string source_id = "toolout-" + hash_sha256_hex(output.data(), output.size());
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto & entry = g_spool[source_id];
        if (entry.data.empty() && !output.empty()) {
            entry.data = output;
            g_spool_bytes += output.size();
        }
        entry.last_used = ++g_clock;
        evict_locked(bounds.spool_bytes);
    }
    return page(source_id, 0, bounds.view_bytes, bounds);
}

json page(const std::string & source_id, uint64_t offset, uint64_t max_bytes, const limits & bounds) {
    max_bytes = std::clamp<uint64_t>(max_bytes, 1, std::max<uint64_t>(1, bounds.page_bytes));
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = g_spool.find(source_id);
    if (it == g_spool.end()) {
        return {{"error", "tool output is no longer retained; re-run the tool"},
                {"source_id", source_id}, {"evicted", true}};
    }
    it->second.last_used = ++g_clock;
    const std::string & data = it->second.data;
    if (offset > data.size()) {
        return {{"error", "offset is past the end of the retained output"},
                {"source_id", source_id}, {"total_bytes", data.size()}};
    }
    const size_t length = utf8_prefix(data.substr(static_cast<size_t>(offset)), static_cast<size_t>(
            std::min<uint64_t>(max_bytes, data.size() - offset)));
    return envelope(source_id, offset, data.substr(static_cast<size_t>(offset), length), data.size(), bounds);
}

void clear() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_spool.clear();
    g_spool_bytes = 0;
    g_clock = 0;
}

} // namespace server_tool_output_shaper
