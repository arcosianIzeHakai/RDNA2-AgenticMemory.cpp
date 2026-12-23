#pragma once

#include "json.h"

#include <cstddef>
#include <string>
#include <vector>

struct common_chat_msg;

namespace server_prompt_projection {

using json = common_json;

enum class load_status {
    reused,
    transcript_mismatch,
    invalid,
};

struct load_result {
    load_status status = load_status::invalid;
    json messages = json::array();
    std::vector<std::string> source_ids;
    json compaction_receipt;
    size_t appended = 0;
    size_t first_mismatch = 0;
    std::string error;
};

// Apply the reader's source-ID contract before publishing a projection.
bool validate_source_ids(const std::vector<std::string> & ids, std::string & error);

// One durable bound shared by the producer (working-tail assembly) and the
// consumer (projection reuse validation). The attachment rides the persisted
// prompt projection, so a producer that exceeds this makes every later request
// in the conversation fail validation.
constexpr size_t MAX_WORKING_TAIL_NOTE_BYTES = 8192;
constexpr size_t MAX_WORKING_TAIL_SOURCE_ID_BYTES = 128;

struct bounded_note {
    std::string note;
    bool        truncated = false;
    size_t      kept = 0;
    size_t      omitted = 0;
    size_t      full_bytes = 0;
};

// Bound a working-tail note to MAX_WORKING_TAIL_NOTE_BYTES. A note that already
// fits is returned unchanged. Otherwise the longest UTF-8-safe prefix is kept
// and an explicit marker names `reference`, where the exact omitted text
// remains retrievable. The returned note is always within the bound.
bounded_note bound_working_tail_note(const std::string & note, const std::string & reference);

// The schema-1 attachment contract shared by the producer and the consumer.
bool valid_working_tail_attachment(const json & attachment, std::string & error);

// Validate an archived schema-1/2 projection and stitch the exact current raw
// transcript suffix onto its projected messages. Schema 1 is accepted for
// compatibility with already-persisted projections; schema 2 may pin hashes.
// Archive read failures are handled by the caller before this pure helper runs.
load_result load(const json & saved_projection,
        const std::vector<std::string> & captured_raw_source_ids,
        const json & raw_messages,
        const std::string & expected_prefix_sha256 = {},
        const std::string & expected_tool_manifest_sha256 = {});

// Build the client-visible suffix not already represented by hidden native
// turns in the active projection. Unexecuted tool calls are deliberately
// omitted; an empty suffix returns JSON null. False means invalid offsets.
bool visible_suffix(const common_chat_msg & aggregate,
        size_t text_offset, size_t reasoning_offset, json & tail, std::string & error);

// Remove one exact, trusted `\n\n`-prefixed working-state note. Later runtime
// retrieval text and other content parts stay intact. Missing/ambiguous notes
// leave the entire message unchanged; raw client markers confer no authority.
bool remove_working_tail(json & message, const std::string & expected_note);

enum class attachment_removal { removed, absent, ambiguous };
// Remove one exact server-owned note. `absent` means no note bytes remain in
// visible text; `ambiguous` means note-like bytes exist but cannot be matched
// uniquely at an owned delimiter. Both outcomes leave the message unchanged.
attachment_removal remove_trusted_attachment(json & message, const std::string & expected_note);

} // namespace server_prompt_projection
