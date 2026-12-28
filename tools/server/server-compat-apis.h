#pragma once

#include "server-context.h"
#include "server-http.h"
#include "server-tools.h"

struct common_params;

// Registers non-conflicting protocol-compatibility endpoints on the SAME
// HTTP server, port, auth layer, and inference/memory/tool pipelines:
//
//   Ollama API:
//     GET  /api/version
//     GET  /api/tags
//     POST /api/show
//     POST /api/chat
//     POST /api/generate
//     POST /api/embed
//     POST /api/embeddings
//
//   Google Gemini REST API:
//     GET  /v1beta/models
//     POST /v1beta/models/:model_action   (:generateContent, :streamGenerateContent, :countTokens)
//
//   OpenAI Images API (delegates to /v1/runtime media.generate_image):
//     POST /v1/images/generations
//
//   MCP Streamable HTTP (delegates to existing /tools registry & dispatch):
//     POST   /mcp
//     GET    /mcp   (405 Method Not Allowed — stateless server)
//     DELETE /mcp   (204 No Content)
//
// Intentionally excluded: OpenAI Assistants / Threads (deprecated upstream in
// favor of /v1/responses, which is already registered natively).
//
// Every endpoint speaks only its own native wire envelope and delegates to
// the already-registered single-model or router handlers in `routes` / `tools`.
void server_register_compat_apis(
        server_http_context & ctx_http,
        const server_routes & routes,
        const common_params & params,
        server_tools & tools);
