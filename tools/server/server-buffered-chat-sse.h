#pragma once

#include "json.h"

#include <string>
#include <vector>

namespace server_buffered_chat_sse {

// Converts a completed OpenAI Chat Completion into buffered SSE events.
// Validation is completed before any chunks are returned. On failure, chunks
// is empty and error describes the malformed completion.
bool make_chunks(const common_json & response, bool include_usage,
        std::vector<std::string> & chunks, std::string & error);

} // namespace server_buffered_chat_sse
