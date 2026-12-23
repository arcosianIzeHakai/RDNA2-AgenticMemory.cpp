#pragma once

#include "chat.h"
#include "json.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct server_task_result_cmpl_final;
struct server_task_result_cmpl_partial;

namespace server_archive_response {

enum class protocol { chat, responses, anthropic };

struct choice {
    size_t index = 0;
    common_chat_msg message;
    std::string finish_reason;
    // Approved protocol-native fields captured from the engine final result.
    // The serializer validates a narrow per-protocol whitelist before use.
    common_json native_metadata;
};

struct usage {
    uint64_t prompt_tokens = 0;
    uint64_t cached_prompt_tokens = 0;
    uint64_t generated_tokens = 0;
};

// Capture only approved native-final compatibility fields. The metadata is
// bounded before calling the native Chat serializer, which can materialize
// verbose diagnostics and per-token probability arrays.
bool capture_native_metadata(protocol protocol, const ::server_task_result_cmpl_final & final,
        common_json & metadata, std::string & error);
bool capture_native_metadata(protocol protocol, const ::server_task_result_cmpl_partial & partial,
        common_json & metadata, std::string & error);

// Builds one native JSON completion response from already collected native
// messages. On failure, response is left unchanged and no payload is truncated.
bool serialize(protocol protocol, const std::string & outer_id, const std::string & model,
        const std::vector<choice> & choices, const usage & aggregate_usage,
        common_json & response, std::string & error);

} // namespace server_archive_response
