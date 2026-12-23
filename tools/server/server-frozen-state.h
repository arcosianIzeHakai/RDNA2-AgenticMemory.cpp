#pragma once

#include "../../common/json.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace server_frozen_state {

enum class mode { bounded_preview, archive_only };
struct result { bool valid = false; mode projection = mode::archive_only; common_json state; std::string error; };
constexpr size_t MAX_WITHOUT_REVISION_BYTES = 8064; // reserve 128 bytes for caller's revision_sha256 field

inline size_t utf8_prefix(const std::string & text, size_t limit) {
    size_t end = std::min(limit, text.size());
    if (end == text.size()) return end;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) --end;
    return end;
}

inline result bound(common_json state) {
    result out;
    if (!state.is_object() || !state.contains("schema") || !state.at("schema").is_number_integer() ||
            state.at("schema").dump() != "1" || !state.contains("frontier") || !state.at("frontier").is_object()) {
        out.error = "frozen working state has no valid schema/frontier"; return out;
    }
    const common_json frontier = state.at("frontier");
    if (!frontier.contains("sha256") || !frontier.at("sha256").is_string() ||
            !frontier.contains("count") || !frontier.at("count").is_number_integer()) {
        out.error = "frozen working-state frontier metadata is incomplete"; return out;
    }
    const std::string hash = frontier.at("sha256").get<std::string>();
    const std::string count = frontier.at("count").dump();
    if (hash.size() != 64 || count.empty() || count == "0" || count.front() == '-' ||
            !std::all_of(count.begin(), count.end(), [](unsigned char c) { return std::isdigit(c) != 0; }) ||
            !std::all_of(hash.begin(), hash.end(), [](unsigned char c) { return std::isxdigit(c) != 0; })) {
        out.error = "frozen working-state frontier metadata is invalid"; return out;
    }

    const std::vector<std::string> prune_order = {
        "tool_activity_manifest", "identifier_ledger", "key_values", "tool_activity",
        "open_items", "decisions", "constraints"
    };
    try {
        for (const auto & field : prune_order) {
            while (state.dump().size() > MAX_WITHOUT_REVISION_BYTES && state.contains(field) &&
                    state[field].is_array() && !state[field].empty()) state[field].erase(size_t(0));
            if (state.dump().size() > MAX_WITHOUT_REVISION_BYTES && field == "tool_activity_manifest" &&
                    state.contains(field) && state[field].is_object()) {
                for (auto it = state[field].begin(); it != state[field].end(); ++it) {
                    if (it.value().is_array()) it.value() = common_json::array();
                }
            }
        }
        for (const auto * field : {"goal", "current_step"}) {
            if (!state.contains(field) || !state[field].is_object() || !state[field].contains("text") ||
                    !state[field]["text"].is_string()) continue;
            const std::string text = state[field]["text"].get<std::string>();
            if (text.size() > 1024) state[field]["text"] = text.substr(0, utf8_prefix(text, 1024));
        }
        state.erase("revision_sha256");
        if (state.dump().size() <= MAX_WITHOUT_REVISION_BYTES) {
            out.valid = true; out.projection = mode::bounded_preview; out.state = std::move(state); return out;
        }
    } catch (const common_json_error & error) {
        out.error = std::string("frozen working-state preview is not valid JSON text: ") + error.what();
        return out;
    }

    // Large unknown fields and their escaped JSON representation never make
    // summary construction fatal; exact originals and source IDs live outside
    // this preview. Keep only the validated frontier metadata.
    common_json minimal_frontier = {{"sha256", hash}, {"count", frontier.at("count")}};
    common_json fallback = {{"schema", 1}, {"projection_mode", "archive_only"}, {"frontier", minimal_frontier}};
    if (fallback.dump().size() > 4096) {
        out.error = "archive-only frozen frontier exceeded its fixed size bound"; return out;
    }
    out.valid = true; out.projection = mode::archive_only; out.state = std::move(fallback); return out;
}

} // namespace server_frozen_state
