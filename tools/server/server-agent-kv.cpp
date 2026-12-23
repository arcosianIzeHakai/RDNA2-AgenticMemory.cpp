#include "server-agent-kv.h"

#include <algorithm>

namespace server_agent_kv {

const char * action_name(action value) {
    switch (value) {
        case action::list:    return "list";
        case action::pin:     return "pin";
        case action::unpin:   return "unpin";
        case action::restore: return "restore";
        case action::fork:    return "fork";
        case action::remove:  return "delete";
        case action::query:   return "query";
        default:              return "invalid";
    }
}

bool parse_request(const json & args, request & out, std::string & error) {
    out = {};
    error.clear();
    if (!args.is_object()) {
        error = "the kv_checkpoint arguments must be an object";
        return false;
    }
    const std::string name = args.value("action", std::string("list"));
    if (name == "list") out.act = action::list;
    else if (name == "pin") out.act = action::pin;
    else if (name == "unpin") out.act = action::unpin;
    else if (name == "restore") out.act = action::restore;
    else if (name == "fork") out.act = action::fork;
    else if (name == "delete") out.act = action::remove;
    else if (name == "query") out.act = action::query;
    else {
        error = "unknown kv_checkpoint action";
        return false;
    }
    if (out.act == action::list || out.act == action::query) {
        return true;
    }
    if (!args.contains("id") || !args.at("id").is_string()) {
        error = "this kv_checkpoint action requires a string id";
        return false;
    }
    out.id = args.at("id").get<std::string>();
    if (out.id.empty() || out.id.size() > 256) {
        error = "the KV checkpoint id is empty or too long";
        return false;
    }
    return true;
}

summary summarize(const json & entries) {
    summary out;
    if (!entries.is_array()) return out;
    for (const auto & item : entries) {
        if (!item.is_object()) continue;
        ++out.total;
        const bool available = item.value("available", true);
        if (available) ++out.available;
        if (item.value("is_persistent", false)) ++out.pinned;
        if (item.value("corrupt", false)) ++out.corrupt;
        if (item.contains("size_bytes") && item.at("size_bytes").is_number_unsigned()) {
            out.bytes += item.at("size_bytes").get<uint64_t>();
        }
        const int64_t position = item.value("token_position", int64_t(-1));
        if (available && position > out.newest_available_position) {
            out.newest_available_position = position;
            out.newest_available_id = item.value("id", std::string());
        }
    }
    return out;
}

bool can_remove(const json & entries, const std::string & id, std::string & reason) {
    reason.clear();
    if (!entries.is_array()) {
        reason = "the checkpoint list is unavailable";
        return false;
    }
    const json * found = nullptr;
    for (const auto & item : entries) {
        if (item.is_object() && item.value("id", std::string()) == id) {
            found = &item;
            break;
        }
    }
    if (found == nullptr) {
        reason = "unknown KV checkpoint";
        return false;
    }
    if (found->value("is_persistent", false)) {
        reason = "the KV checkpoint is pinned";
        return false;
    }
    const summary s = summarize(entries);
    if (id == s.newest_available_id) {
        reason = "the newest available KV checkpoint is kept for restore";
        return false;
    }
    return true;
}

const char * kv_op_name(kv_op::kind value) {
    switch (value) {
        case kv_op::kind::pin:     return "pin";
        case kv_op::kind::unpin:   return "unpin";
        case kv_op::kind::query:   return "query";
        case kv_op::kind::evict_to: return "evict_to";
        default:                  return "invalid";
    }
}

bool parse_kv_op(const json & body, kv_op & out, std::string & error) {
    out = {};
    error.clear();
    if (!body.is_object()) {
        error = "the KV control body must be an object";
        return false;
    }
    const std::string op = body.value("op", std::string());
    if (op == "pin") out.op = kv_op::kind::pin;
    else if (op == "unpin") out.op = kv_op::kind::unpin;
    else if (op == "query") out.op = kv_op::kind::query;
    else if (op == "evict_to") out.op = kv_op::kind::evict_to;
    else {
        error = "unknown KV control op (pin, unpin, query, evict_to)";
        return false;
    }
    if (out.op == kv_op::kind::query) {
        return true;
    }
    if (out.op == kv_op::kind::evict_to) {
        if (!body.contains("position") || !body.at("position").is_number_integer() || body.at("position").get<int64_t>() <= 0) {
            error = "evict_to requires a positive integer position";
            return false;
        }
        out.position = body.at("position").get<int64_t>();
        return true;
    }
    if (!body.contains("begin") || !body.contains("end") ||
            !body.at("begin").is_number_integer() || !body.at("end").is_number_integer()) {
        error = "pin/unpin require integer begin and end";
        return false;
    }
    out.begin = body.at("begin").get<int64_t>();
    out.end = body.at("end").get<int64_t>();
    if (out.begin < 0 || out.end <= out.begin) {
        error = "the pinned range must be non-empty and non-negative";
        return false;
    }
    return true;
}

bool add_pin(std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end,
        int64_t limit, std::string & error) {
    error.clear();
    if (begin < 0 || end <= begin || end > limit) {
        error = "the pinned range is outside the slot's KV extent";
        return false;
    }
    pins.push_back({ begin, end });
    std::sort(pins.begin(), pins.end());
    std::vector<std::pair<int64_t, int64_t>> merged;
    for (const auto & range : pins) {
        if (!merged.empty() && range.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, range.second);
        } else {
            merged.push_back(range);
        }
    }
    pins = std::move(merged);
    if (pins.size() > kMaxPins) {
        pins.pop_back(); // fail closed: the request is refused, the old set kept
        error = "the pin set is full";
        return false;
    }
    return true;
}

bool remove_pin(std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end) {
    bool touched = false;
    std::vector<std::pair<int64_t, int64_t>> next;
    for (const auto & range : pins) {
        if (range.second <= begin || range.first >= end) {
            next.push_back(range);
            continue;
        }
        touched = true;
        if (range.first < begin) next.push_back({ range.first, begin });
        if (range.second > end) next.push_back({ end, range.second });
    }
    pins = std::move(next);
    return touched;
}

bool pin_overlaps(const std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end) {
    for (const auto & range : pins) {
        if (range.first < end && range.second > begin) return true;
    }
    return false;
}

} // namespace server_agent_kv
