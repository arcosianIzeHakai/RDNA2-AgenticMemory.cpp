#include "server-buffered-chat-sse.h"

#include "server-common.h"
#include "build-info.h"

#include <set>
#include <utility>

namespace server_buffered_chat_sse {
namespace {

using json = common_json;

bool nonnegative_integer(const json & value, int64_t & result) {
    if (!value.is_number_integer()) return false;
    try {
        result = value.get<int64_t>();
        return result >= 0;
    } catch (...) {
        return false;
    }
}

bool string_or_null(const json & value) {
    return value.is_null() || value.is_string();
}

struct buffered_choice {
    json index;
    json delta;
    json finish_reason;
};

bool optional_metadata(const json & response, const char * key,
        const std::string & fallback, json & output, std::string & error) {
    if (!response.contains(key)) {
        output = fallback;
        return true;
    }
    if (!response.at(key).is_string()) {
        error = std::string("buffered Chat response has invalid ") + key;
        return false;
    }
    output = response.at(key);
    return true;
}

bool validate_choice(const json & choice, buffered_choice & output,
        std::set<int64_t> & choice_indexes, std::string & error) {
    if (!choice.is_object() || !choice.contains("index") || !choice.contains("finish_reason") ||
            !choice.contains("message") || !choice.at("message").is_object()) {
        error = "buffered Chat response contains a malformed choice";
        return false;
    }

    int64_t choice_index = -1;
    if (!nonnegative_integer(choice.at("index"), choice_index) ||
            !choice_indexes.insert(choice_index).second) {
        error = "buffered Chat response contains an invalid or duplicate choice index";
        return false;
    }
    const auto & message = choice.at("message");
    if (!message.contains("role") || !message.at("role").is_string()) {
        error = "buffered Chat choice has no valid message role";
        return false;
    }
    if (!choice.at("finish_reason").is_null() && !choice.at("finish_reason").is_string()) {
        error = "buffered Chat choice has an invalid finish reason";
        return false;
    }

    output.index = choice.at("index");
    output.finish_reason = choice.at("finish_reason");
    output.delta = json::object();
    output.delta["role"] = message.at("role");
    for (const char * key : {"content", "reasoning_content", "refusal"}) {
        if (!message.contains(key)) continue;
        const auto & value = message.at(key);
        const bool valid = std::string(key) == "content"
                ? (value.is_null() || value.is_string() || value.is_array())
                : string_or_null(value);
        if (!valid) {
            error = std::string("buffered Chat choice has invalid message field ") + key;
            return false;
        }
        output.delta[key] = value;
    }

    if (message.contains("tool_calls")) {
        const auto & calls = message.at("tool_calls");
        if (!calls.is_array()) {
            error = "buffered Chat choice tool_calls is not an array";
            return false;
        }
        json delta_calls = json::array();
        std::set<int64_t> tool_indexes;
        for (size_t position = 0; position < calls.size(); ++position) {
            const auto & call = calls.at(position);
            if (!call.is_object() || !call.contains("id") || !call.at("id").is_string() ||
                    !call.contains("type") || !call.at("type").is_string() ||
                    !call.contains("function") || !call.at("function").is_object()) {
                error = "buffered Chat choice contains a malformed tool call";
                return false;
            }
            const auto & function = call.at("function");
            if (!function.contains("name") || !function.at("name").is_string() ||
                    !function.contains("arguments") || !function.at("arguments").is_string()) {
                error = "buffered Chat tool call has invalid function name or raw arguments";
                return false;
            }

            int64_t tool_index = static_cast<int64_t>(position);
            if (call.contains("index") && !nonnegative_integer(call.at("index"), tool_index)) {
                error = "buffered Chat tool call has an invalid index";
                return false;
            }
            if (!tool_indexes.insert(tool_index).second) {
                error = "buffered Chat choice contains duplicate tool indexes";
                return false;
            }

            json delta_call = json::object();
            delta_call["index"] = tool_index;
            delta_call["id"] = call.at("id");
            delta_call["type"] = call.at("type");
            json delta_function = json::object();
            delta_function["name"] = function.at("name");
            // Keep the model's original JSON argument bytes. Do not parse or
            // serialize this string as an object.
            delta_function["arguments"] = function.at("arguments");
            delta_call["function"] = std::move(delta_function);
            delta_calls.push_back(std::move(delta_call));
        }
        output.delta["tool_calls"] = std::move(delta_calls);
    }
    return true;
}

} // namespace

bool make_chunks(const common_json & response, bool include_usage,
        std::vector<std::string> & chunks, std::string & error) {
    chunks.clear();
    error.clear();
    if (!response.is_object() || !response.contains("choices") || !response.at("choices").is_array() ||
            response.at("choices").empty()) {
        error = "buffered Chat response must contain a non-empty choices array";
        return false;
    }

    json id, model, fingerprint;
    json created = int64_t(0);
    if (!optional_metadata(response, "id", std::string(), id, error) ||
            !optional_metadata(response, "model", std::string(), model, error) ||
            !optional_metadata(response, "system_fingerprint", std::string(llama_build_info()), fingerprint, error)) {
        return false;
    }
    if (response.contains("created")) {
        int64_t created_value = 0;
        if (!nonnegative_integer(response.at("created"), created_value)) {
            error = "buffered Chat response has invalid created timestamp";
            return false;
        }
        created = response.at("created");
    }
    if (include_usage && (!response.contains("usage") || !response.at("usage").is_object())) {
        error = "buffered Chat response has no valid aggregate usage object";
        return false;
    }

    std::vector<buffered_choice> validated;
    validated.reserve(response.at("choices").size());
    std::set<int64_t> choice_indexes;
    for (const auto & choice : response.at("choices")) {
        buffered_choice item;
        if (!validate_choice(choice, item, choice_indexes, error)) return false;
        validated.push_back(std::move(item));
    }

    std::vector<std::string> staged;
    staged.reserve(validated.size() * 2 + (include_usage ? 1 : 0) + 1);
    auto chunk_base = [&]() {
        json item = json::object();
        item["id"] = id;
        item["object"] = "chat.completion.chunk";
        item["created"] = created;
        item["model"] = model;
        item["system_fingerprint"] = fingerprint;
        return item;
    };

    try {
        for (const auto & choice : validated) {
            json delta_chunk = chunk_base();
            json delta_choice = json::object();
            delta_choice["finish_reason"] = nullptr;
            delta_choice["index"] = choice.index;
            delta_choice["delta"] = choice.delta;
            delta_chunk["choices"] = json::array({delta_choice});
            staged.push_back(format_oai_sse(delta_chunk));

            json finish_chunk = chunk_base();
            json finish_choice = json::object();
            finish_choice["finish_reason"] = choice.finish_reason;
            finish_choice["index"] = choice.index;
            finish_choice["delta"] = json::object();
            finish_chunk["choices"] = json::array({finish_choice});
            staged.push_back(format_oai_sse(finish_chunk));
        }
        if (include_usage) {
            json usage_chunk = chunk_base();
            usage_chunk["choices"] = json::array();
            usage_chunk["usage"] = response.at("usage");
            staged.push_back(format_oai_sse(usage_chunk));
        }
        staged.emplace_back("data: [DONE]\n\n");
    } catch (const std::exception & e) {
        error = std::string("buffered Chat SSE serialization failed: ") + e.what();
        return false;
    }

    chunks = std::move(staged);
    return true;
}

} // namespace server_buffered_chat_sse
