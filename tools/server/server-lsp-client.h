#pragma once

// 1182 - minimal, bounded Language Server Protocol client.
//
// One session: spawn the configured language server (no console window), send
// initialize/initialized, open one document, collect the diagnostics it
// publishes for that document, then shut the server down. The server is an
// untrusted child: every message is bounded, server-to-client requests are
// answered generically, and the process is terminated if it ignores shutdown.

#include "server-workspace-index.h"

#include <cstdint>
#include <string>
#include <vector>

namespace server_lsp {

struct config {
    std::string command;               // language server executable
    std::vector<std::string> arguments; // extra argv entries
    std::string root_path;             // workspace root advertised to the server
    std::string language_id;           // e.g. "cpp", "python"
    std::string file_path;             // absolute path of the opened document
    int timeout_ms = 15000;            // whole session bound
    size_t max_message_bytes = 16ull * 1024 * 1024;
};

struct diagnostic {
    int64_t line = 0;       // 0-based, as LSP reports it
    int64_t character = 0;
    int severity = 0;
    std::string source;
    std::string message;
};

struct result {
    bool ok = false;
    // Nothing to run: no language server was found for the file. This is the
    // normal state on a host without language servers, not a failure.
    bool unavailable = false;
    std::string error;
    std::vector<diagnostic> diagnostics;
    size_t messages = 0;
    bool initialized = false;
    bool shutdown_clean = false;
};

// A language server found by the lookup below.
struct server_info {
    std::string command;
    std::vector<std::string> arguments;
    std::string language_id;
    // Where it was found: "env:<NAME>", "path" or "dir:<directory>".
    std::string source;
};

// Documented lookup order for one language id ("c"/"cpp" -> clangd, "python"
// -> pyright-langserver, "typescript"/"javascript" -> typescript-language-server),
// first hit wins:
//   1. the LLAMA_LSP_<LANG> environment variable (an executable path or name),
//   2. each directory of PATH,
//   3. the known install directories (%ProgramFiles%\LLVM\bin and
//      %ProgramFiles%\AMD\ROCm\*\lib\llvm\bin for clangd, %APPDATA%\npm for the
//      npm servers), then every directory in extra_search_dirs.
// Returns false with a reason starting "unavailable:" when nothing is found.
bool find_server(const std::string & language_id,
        const std::vector<std::string> & extra_search_dirs,
        server_info & out, std::string & reason);

// Maps a file extension to a language id, or "" when no server is known.
std::string language_for_path(const std::string & file_path);

// Fills a session config for one file (file_path/root_path always, the
// command/arguments/language_id from find_server when they are empty).
// Returns false with an "unavailable:" reason when no server is found.
bool configure_for_file(const std::string & file_path, const std::string & root_path,
        const std::vector<std::string> & extra_search_dirs,
        config & out, std::string & reason);

// Runs one bounded LSP session. Never throws: failures are reported in
// result.error. A config without a command discovers a server for the file;
// when none exists the result is ok=false with unavailable=true.
result collect(const config & value);

// Runs a session for one file and stores its diagnostics in the workspace
// index (prefixed with "lsp:", rewritten on every run for that file).
bool bridge_file(server_workspace_index::WorkspaceIndexer & indexer, const config & value, std::string & error);

} // namespace server_lsp
