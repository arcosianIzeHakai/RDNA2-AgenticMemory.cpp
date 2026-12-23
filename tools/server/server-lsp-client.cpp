#include "server-lsp-client.h"

#include "subproc.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace server_lsp {
namespace {
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;

struct candidate_spec {
    const char * language;
    const char * command;
    const char * env;
    std::vector<const char *> arguments;
};

const candidate_spec * spec_for(const std::string & language_id) {
    static const candidate_spec specs[] = {
        {"c", "clangd", "LLAMA_LSP_CLANGD", {}},
        {"cpp", "clangd", "LLAMA_LSP_CLANGD", {}},
        {"python", "pyright-langserver", "LLAMA_LSP_PYRIGHT", {"--stdio"}},
        {"typescript", "typescript-language-server", "LLAMA_LSP_TYPESCRIPT", {"--stdio"}},
        {"javascript", "typescript-language-server", "LLAMA_LSP_TYPESCRIPT", {"--stdio"}},
    };
    for (const auto & spec : specs) {
        if (language_id == spec.language) return &spec;
    }
    return nullptr;
}

bool is_file(const std::string & path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

// Executable suffixes tried in a directory, most specific first.
const std::vector<std::string> & exe_suffixes() {
#if defined(_WIN32)
    static const std::vector<std::string> suffixes{".exe", ".cmd", ".bat", ""};
#else
    static const std::vector<std::string> suffixes{""};
#endif
    return suffixes;
}

std::vector<std::string> path_dirs() {
    std::vector<std::string> dirs;
    const char * path = std::getenv("PATH");
    if (!path) return dirs;
    const std::string value = path;
#if defined(_WIN32)
    const char separator = ';';
#else
    const char separator = ':';
#endif
    size_t begin = 0;
    while (begin <= value.size()) {
        const size_t end = value.find(separator, begin);
        const std::string dir = value.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        if (!dir.empty()) dirs.push_back(dir);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return dirs;
}

// The install directories a server from this project's toolchain may live in.
std::vector<std::string> known_dirs(const std::string & command) {
    namespace fs = std::filesystem;
    std::vector<std::string> dirs;
    std::error_code ec;
    if (command == "clangd") {
        if (const char * program_files = std::getenv("ProgramFiles")) {
            dirs.push_back(std::string(program_files) + "\\LLVM\\bin");
            const fs::path rocm = fs::path(program_files) / "AMD" / "ROCm";
            if (fs::is_directory(rocm, ec)) {
                for (const auto & entry : fs::directory_iterator(rocm, ec)) {
                    if (entry.is_directory(ec)) dirs.push_back((entry.path() / "lib" / "llvm" / "bin").string());
                }
            }
        }
    } else if (const char * appdata = std::getenv("APPDATA")) {
        dirs.push_back(std::string(appdata) + "\\npm");
    }
    return dirs;
}

bool resolve_command(const std::string & command, const std::vector<std::string> & dirs,
        std::string & found, std::string & found_dir) {
    namespace fs = std::filesystem;
    for (const auto & dir : dirs) {
        for (const auto & suffix : exe_suffixes()) {
            const fs::path candidate = fs::path(dir) / (command + suffix);
            if (is_file(candidate.string())) {
                found = candidate.string();
                found_dir = dir;
                return true;
            }
        }
    }
    return false;
}

std::string file_uri(const std::string & path) {
    std::string normalized = path;
    for (char & c : normalized) {
        if (c == '\\') c = '/';
    }
    if (normalized.rfind("file://", 0) == 0) return normalized;
    if (normalized.empty() || normalized[0] != '/') normalized = "/" + normalized;
    return "file://" + normalized;
}

bool write_message(FILE * stream, const json & message) {
    const std::string body = message.dump();
    const std::string header = "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    if (std::fwrite(header.data(), 1, header.size(), stream) != header.size()) return false;
    if (std::fwrite(body.data(), 1, body.size(), stream) != body.size()) return false;
    return std::fflush(stream) == 0;
}

bool read_line(FILE * stream, std::string & line) {
    line.clear();
    for (;;) {
        const int c = std::fgetc(stream);
        if (c == EOF) return false;
        if (c == '\n') {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        }
        line.push_back(static_cast<char>(c));
        if (line.size() > 4096) return false; // header line bound
    }
}

bool read_message(FILE * stream, json & message, size_t max_bytes) {
    size_t content_length = 0;
    bool have_length = false;
    std::string line;
    while (read_line(stream, line)) {
        if (line.empty()) break;
        if (line.rfind("Content-Length:", 0) == 0) {
            try {
                content_length = std::stoull(line.substr(15));
            } catch (...) {
                return false;
            }
            have_length = true;
        }
    }
    if (!have_length || content_length == 0 || content_length > max_bytes) return false;
    std::string body(content_length, '\0');
    if (std::fread(body.data(), 1, content_length, stream) != content_length) return false;
    try {
        message = json::parse(body);
    } catch (...) {
        return false;
    }
    return true;
}

// Blocking framing reader on its own thread so the session deadline stays real:
// a silent server is abandoned by terminating it, which closes the pipe and
// releases the reader.
struct inbox {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<json> messages;
    bool done = false;
};
} // namespace

bool find_server(const std::string & language_id,
        const std::vector<std::string> & extra_search_dirs,
        server_info & out, std::string & reason) {
    out = server_info{};
    reason.clear();
    const candidate_spec * spec = spec_for(language_id);
    if (!spec) {
        reason = "unavailable: no language server is known for '" + language_id + "'";
        return false;
    }
    out.language_id = language_id;
    for (const char * argument : spec->arguments) out.arguments.push_back(argument);
    // 1. Explicit override.
    if (const char * env = std::getenv(spec->env)) {
        if (*env) {
            out.command = env;
            out.source = std::string("env:") + spec->env;
            return true;
        }
    }
    // 2. PATH.
    std::string found;
    std::string found_dir;
    if (resolve_command(spec->command, path_dirs(), found, found_dir)) {
        out.command = found;
        out.source = "path";
        return true;
    }
    // 3. Known install directories, then the caller's.
    std::vector<std::string> dirs = known_dirs(spec->command);
    dirs.insert(dirs.end(), extra_search_dirs.begin(), extra_search_dirs.end());
    if (resolve_command(spec->command, dirs, found, found_dir)) {
        out.command = found;
        out.source = "dir:" + found_dir;
        return true;
    }
    reason = "unavailable: " + std::string(spec->command) + " was not found for '" + language_id +
            "' (looked in " + spec->env + ", PATH and the known install directories)";
    return false;
}

std::string language_for_path(const std::string & file_path) {
    const size_t dot = file_path.rfind('.');
    if (dot == std::string::npos) return {};
    std::string ext = file_path.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".c" || ext == ".h") return "c";
    if (ext == ".cpp" || ext == ".cc" || ext == ".cxx" ||
            ext == ".hpp" || ext == ".hh" || ext == ".hxx") return "cpp";
    if (ext == ".py") return "python";
    if (ext == ".ts" || ext == ".tsx") return "typescript";
    if (ext == ".js" || ext == ".jsx" || ext == ".mjs") return "javascript";
    return {};
}

bool configure_for_file(const std::string & file_path, const std::string & root_path,
        const std::vector<std::string> & extra_search_dirs,
        config & out, std::string & reason) {
    reason.clear();
    out.file_path = file_path;
    if (!root_path.empty()) out.root_path = root_path;
    const std::string language = language_for_path(file_path);
    if (language.empty()) {
        reason = "unavailable: no language server is known for the extension of '" + file_path + "'";
        return false;
    }
    server_info info;
    if (!find_server(language, extra_search_dirs, info, reason)) {
        return false;
    }
    if (out.command.empty()) out.command = info.command;
    if (out.arguments.empty()) out.arguments = info.arguments;
    if (out.language_id.empty()) out.language_id = info.language_id;
    return true;
}

result collect(const config & value_in) {
    result out;
    config value = value_in;
    if (value.file_path.empty()) {
        out.error = "one file is required";
        return out;
    }
    if (value.command.empty()) {
        std::string reason;
        if (!configure_for_file(value.file_path, value.root_path, {}, value, reason)) {
            out.unavailable = true;
            out.error = reason;
            return out;
        }
    }
    if (value.command.empty()) {
        out.error = "a language server command and one file are required";
        return out;
    }
    if (!common_subproc::is_supported()) {
        out.error = "subprocess support is disabled in this build";
        return out;
    }
    common_subproc proc;
    std::vector<std::string> args{value.command};
    args.insert(args.end(), value.arguments.begin(), value.arguments.end());
    if (!proc.create(args, subprocess_option_no_window | subprocess_option_inherit_environment, {},
                value.root_path.empty() ? nullptr : value.root_path.c_str())) {
        out.error = "the language server could not be started";
        return out;
    }
    FILE * in = proc.stdin_file();
    FILE * from = proc.stdout_file();
    if (!in || !from) {
        proc.terminate();
        proc.join();
        out.error = "the language server pipes are unavailable";
        return out;
    }
    inbox box;
    std::thread reader([&] {
        for (;;) {
            json message;
            if (!read_message(from, message, value.max_message_bytes)) break;
            {
                std::lock_guard<std::mutex> lock(box.mu);
                box.messages.push_back(std::move(message));
            }
            box.cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock(box.mu);
            box.done = true;
        }
        box.cv.notify_all();
    });
    const auto deadline = clock_type::now() + std::chrono::milliseconds(std::max(100, value.timeout_ms));
    const std::string uri = file_uri(value.file_path);
    int64_t next_id = 1;
    const int64_t initialize_id = next_id++;
    bool opened = false;
    if (!write_message(in, {{"jsonrpc", "2.0"}, {"id", initialize_id}, {"method", "initialize"},
            {"params", {{"processId", nullptr}, {"clientInfo", {{"name", "rdna2-runtime"}}},
                    {"rootUri", value.root_path.empty() ? json(nullptr) : json(file_uri(value.root_path))},
                    {"capabilities", {{"textDocument", {{"publishDiagnostics", {{"relatedInformation", false}}}}}}}}}})) {
        out.error = "initialize could not be sent";
    }
    while (out.error.empty()) {
        json message;
        {
            std::unique_lock<std::mutex> lock(box.mu);
            if (!box.cv.wait_until(lock, deadline, [&] { return !box.messages.empty() || box.done; })) {
                out.error = (opened ? "no diagnostics arrived before the session deadline"
                                    : "the language server did not initialize before the deadline") +
                        std::string(" (messages read: ") + std::to_string(out.messages) + ")";
                break;
            }
            if (box.messages.empty()) {
                out.error = opened ? "the language server closed before publishing diagnostics"
                                   : "the language server exited before initialize";
                break;
            }
            message = std::move(box.messages.front());
            box.messages.pop_front();
        }
        ++out.messages;
        if (!message.is_object()) continue;
        if (message.contains("method") && message.contains("id")) {
            // Server-to-client request: answer generically so it never blocks.
            write_message(in, {{"jsonrpc", "2.0"}, {"id", message.at("id")}, {"result", nullptr}});
            continue;
        }
        if (message.contains("method")) {
            const std::string method = message.value("method", std::string());
            if (method == "textDocument/publishDiagnostics") {
                const auto & params = message.at("params");
                if (params.value("uri", std::string()) != uri) continue;
                for (const auto & item : params.value("diagnostics", json::array())) {
                    if (!item.is_object()) continue;
                    diagnostic d;
                    const auto range = item.contains("range") ? item.at("range") : json::object();
                    const auto start = range.contains("start") ? range.at("start") : json::object();
                    d.line = start.value("line", int64_t(0));
                    d.character = start.value("character", int64_t(0));
                    d.severity = item.value("severity", 0);
                    d.source = item.value("source", std::string());
                    d.message = item.value("message", std::string());
                    out.diagnostics.push_back(std::move(d));
                }
                if (opened) {
                    out.ok = true;
                    break;
                }
            }
            continue;
        }
        // A response: the initialize answer carries our id.
        if (message.value("id", int64_t(0)) == initialize_id && !opened) {
            if (message.contains("error")) {
                out.error = "the language server refused initialize";
                break;
            }
            out.initialized = true;
            write_message(in, {{"jsonrpc", "2.0"}, {"method", "initialized"}, {"params", json::object()}});
            std::string text;
            {
                std::ifstream file(value.file_path, std::ios::binary);
                if (!file) {
                    out.error = "the document cannot be read";
                    break;
                }
                text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            }
            if (!write_message(in, {{"jsonrpc", "2.0"}, {"method", "textDocument/didOpen"},
                    {"params", {{"textDocument", {{"uri", uri}, {"languageId", value.language_id},
                            {"version", 1}, {"text", std::move(text)}}}}}})) {
                out.error = "didOpen could not be sent";
                break;
            }
            opened = true;
        }
    }
    // Best-effort orderly shutdown; a server that ignores it is terminated.
    if (out.initialized) {
        write_message(in, {{"jsonrpc", "2.0"}, {"id", next_id++}, {"method", "shutdown"}, {"params", json(nullptr)}});
        write_message(in, {{"jsonrpc", "2.0"}, {"method", "exit"}, {"params", json(nullptr)}});
    }
    proc.close_stdin();
    for (int i = 0; i < 100 && proc.alive(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const bool exited = !proc.alive();
    if (!exited) proc.terminate();
    reader.join();
    proc.join();
    out.shutdown_clean = exited;
    return out;
}

bool bridge_file(server_workspace_index::WorkspaceIndexer & indexer, const config & value, std::string & error) {
    error.clear();
    const auto collected = collect(value);
    if (!collected.ok) {
        error = collected.error;
        return false;
    }
    std::vector<server_workspace_index::FileDiagnostic> diagnostics;
    diagnostics.reserve(collected.diagnostics.size());
    for (const auto & item : collected.diagnostics) {
        server_workspace_index::FileDiagnostic d;
        d.line = item.line + 1; // stored 1-based like the parser rows
        d.message = item.message;
        diagnostics.push_back(std::move(d));
    }
    return indexer.set_external_diagnostics(value.file_path, "lsp", diagnostics, &error);
}

} // namespace server_lsp
