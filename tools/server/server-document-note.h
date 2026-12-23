#pragma once

#include "../../common/json.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace server_document_note {

using json = common_json;

struct request {
    std::string source_id;
    size_t chunk_index = 0;
    size_t byte_start = 0;
    size_t byte_end = 0;
    std::string setup_sha256;
    std::string note_dedupe_key;
    size_t prompt_tokens = 0;
};

// A separate, deterministic archive/rolling-cache namespace owned by the
// internal document worker. It never inherits the user's chat/branch IDs.
struct worker_cache_scope {
    std::string profile_id;
    std::string conversation_id;
    std::string branch_id;
    std::string rolling_kind;
};

// Derive a private worker namespace from model identity, leading static
// instructions, tools, and template-affecting request options. Chunk/user
// content, late constraints, and client cache hints are deliberately ignored.
worker_cache_scope make_worker_cache_scope(const std::string & profile_id, const json & body);

struct callbacks {
    std::function<bool(const std::string &, const json &, std::string &, std::string &)> persist_attempt;
    std::function<bool(const std::string &, const json &, std::string &, std::string &)> persist_note;
};

struct outcome {
    bool ok = false;
    bool accepted = false;
    bool cancelled = false;
    bool fallback_used = false;
    double worker_wall_ms = 0.0;
    std::string note_text;
    std::string attempt_source_id;
    std::string note_source_id;
    std::string error;
    json worker_outcome;
    json attempt_payload;
    json note_payload;
};

using worker_call = std::function<json()>;
using stop_check = std::function<bool()>;
using note_validator = std::function<bool(const std::string &)>;
using fallback_note = std::function<std::string()>;

// Used only after the exact original source is durable and an existing note
// lookup missed. The helper owns the archive-first attempt/fallback/note order.
outcome run_attempt_and_persist(const request & input,
        const worker_call & run_worker,
        const stop_check & should_stop,
        const note_validator & is_valid_note,
        const fallback_note & make_fallback,
        const callbacks & io);

} // namespace server_document_note
