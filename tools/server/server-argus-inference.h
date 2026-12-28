#pragma once

#include "server-http.h"
#include <nlohmann/json.hpp>
#include <functional>
#include <string>

namespace server_argus_inference {
using json = nlohmann::json;
using stop_fn = std::function<bool()>;
using progress_fn = std::function<void(const json &)>;
using catalog_fn = std::function<json()>;
using generate_fn = std::function<json(const std::string &, const json &, const stop_fn &, const progress_fn &)>;
using tool_fn = std::function<json(const json &, const std::string &, const json &, const stop_fn &)>;
using tool_guard_fn = std::function<std::string(const std::string &, const json &, const json &)>;
using tool_guard_factory = std::function<tool_guard_fn()>;

void set_backend(catalog_fn catalog, generate_fn generate);
void set_tool_backend(catalog_fn catalog, tool_fn invoke, tool_guard_factory guard = {});
void reset_backend();
bool ready();
json available_models();
// OpenAI-style definitions for every tool in the dispatch catalog (server
// tools registry + hub runtime tools), for member-generation tool lists.
json available_tool_definitions();
json generate(const std::string & model, const json & request, const stop_fn & stop = {}, const progress_fn & progress = {});

// Construct an ordinary chat request with the same identity headers used by HTTP clients.
server_http_req chat_request(const json & body, const stop_fn & stop);
// Consume an ordinary streaming chat response, including opted-in runtime tool receipts.
json consume_chat(server_http_res_ptr response, const stop_fn & stop, const progress_fn & progress);
}
