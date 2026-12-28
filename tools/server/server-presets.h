#pragma once

#include "server-common.h"
#include "server-http.h"

#include <string>

// Shared custom-preset store (user-data/custom-presets.json) behind
// /rdna2/presets. The launcher (RDNA2.Launcher.ps1) derives the data
// directory with Get-Rdna2DataDirectory; the server derives the same
// directory as the parent of LLAMA_MEMORY_ARCHIVE_DIR, so the WinForms GUI,
// the console launcher and this HTTP API all read/write one store.
//
// Validation ranges mirror Test-Rdna2CustomPreset in RDNA2.Launcher.ps1,
// which in turn mirrors this fork's argument acceptance in common/arg.cpp
// and common/speculative.cpp. Catalog (built-in) presets are read-only here.
namespace server_presets {

    server_http_context::handler_t make_list_handler(bool loopback_only, bool has_api_keys);
    server_http_context::handler_t make_create_handler(bool loopback_only, bool has_api_keys);
    server_http_context::handler_t make_update_handler(bool loopback_only, bool has_api_keys);
    server_http_context::handler_t make_delete_handler(bool loopback_only, bool has_api_keys);

    // Absolute path of the shared store, or empty when
    // LLAMA_MEMORY_ARCHIVE_DIR is not set (store unavailable).
    std::string store_path();

    // Full custom-preset validation (shape, ranges, placeholders, files).
    // Exposed for unit tests. `paths` carries model/projector/template/
    // ple/draft file paths; file checks use the real filesystem.
    bool validate_custom_preset(const json & preset, const json & paths, std::string & error);

} // namespace server_presets
