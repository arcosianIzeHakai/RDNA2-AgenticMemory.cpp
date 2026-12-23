#pragma once
// 1110 - agent-controlled KV: the bounded policy of the agent-facing KV surface.
//
// The `kv_checkpoint` tool (server-runtime-hub.cpp) is the agent's handle on
// this conversation's KV checkpoints. This module is the pure policy it
// applies - request parsing (fail closed on unknown actions and malformed ids),
// a query summary of the registry, and the deletion guard that keeps an agent
// from destroying the checkpoint a later restore would use. No backend, no
// model.

#include <cstdint>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_agent_kv {

using json = nlohmann::json;

enum class action : uint8_t { list, pin, unpin, restore, fork, remove, query, invalid };

const char * action_name(action value);

struct request {
    action act = action::list;
    std::string id; // required for every action but list/query
};

// Parses the tool arguments. Refuses unknown actions, a missing id for the
// id-taking actions, and ids longer than 256 characters (the registry ids are
// short hex strings). Never throws.
bool parse_request(const json & args, request & out, std::string & error);

// Aggregate view of one conversation's checkpoints (the `query` action).
struct summary {
    size_t total = 0;
    size_t available = 0;
    size_t pinned = 0;
    size_t corrupt = 0;
    uint64_t bytes = 0;
    std::string newest_available_id;
    int64_t newest_available_position = -1;
};

// entries is the registry's list_for_agent() array.
summary summarize(const json & entries);

// The deletion guard: an agent may remove an entry only when it exists, is
// not pinned, and is not the newest available checkpoint of the conversation
// (the one a later restore would use). Returns false with the reason.
bool can_remove(const json & entries, const std::string & id, std::string & reason);

// ---- slot-bound raw-KV control (v1: pin residency + causal suffix eviction) ----
//
// A pin is a half-open position range [begin, end) of a slot's KV cells that no
// eviction may touch. Ranges are kept merged and bounded (kMaxPins). Suffix
// eviction (drop every cell at position >= p) is causal-safe by construction;
// it is refused when it would cross a pinned range or a live checkpoint.
constexpr size_t kMaxPins = 8;

struct kv_op {
    enum class kind : uint8_t { pin, unpin, query, evict_to, invalid } op = kind::invalid;
    int64_t begin = 0;
    int64_t end = 0;
    int64_t position = 0;
};

const char * kv_op_name(kv_op::kind value);

// Parses {"op":"pin"|"unpin"|"query"|"evict_to","begin":..,"end":..,"position":..}.
// Bounds against the slot's live extent are checked by the caller; this only
// validates the shape and non-negative ranges.
bool parse_kv_op(const json & body, kv_op & out, std::string & error);

// Adds [begin, end) to the pin set (merged). Refuses invalid ranges, a full
// set, and ranges outside [0, limit).
bool add_pin(std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end,
        int64_t limit, std::string & error);

// Removes/shrinks a pinned range; returns false when nothing overlaps.
bool remove_pin(std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end);

// True when any pinned range intersects [begin, end).
bool pin_overlaps(const std::vector<std::pair<int64_t, int64_t>> & pins, int64_t begin, int64_t end);

} // namespace server_agent_kv
