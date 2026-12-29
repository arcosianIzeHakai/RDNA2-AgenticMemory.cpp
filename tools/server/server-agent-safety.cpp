#include "server-agent-safety.h"

#include "hash/hash.h"
#include "server-argument-domain.h"
#include "subproc.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <regex>
#include <set>
#include <sstream>
#include <stack>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   include <windows.h>
#   include <bcrypt.h>
#elif defined(__linux__)
#   include <fcntl.h>
#   include <sys/random.h>
#   include <unistd.h>
#endif

namespace server_agent_safety {

namespace fs = std::filesystem;

// Defined below; used by the schema-to-GBNF emitter in the anonymous namespace.
std::string build_argument_domain_gbnf(const std::string & rule_name,
        const std::vector<std::string> & exact_paths,
        const std::vector<std::string> & open_dirs,
        const std::vector<std::string> & enum_values);
using json = nlohmann::json;

namespace {

constexpr size_t POWERSHELL_PARSE_MAX_SOURCE_BYTES = 256u * 1024u;
constexpr auto POWERSHELL_PARSE_TIMEOUT = std::chrono::seconds(3);
constexpr auto CODE_AST_PARSE_TIMEOUT = std::chrono::seconds(3);

std::string base64_encode_utf8(const std::string & input) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    encoded.reserve(((input.size() + 2) / 3) * 4);
    for (size_t i = 0; i < input.size(); i += 3) {
        const uint32_t a = static_cast<unsigned char>(input[i]);
        const uint32_t b = i + 1 < input.size() ? static_cast<unsigned char>(input[i + 1]) : 0;
        const uint32_t c = i + 2 < input.size() ? static_cast<unsigned char>(input[i + 2]) : 0;
        const uint32_t triple = (a << 16) | (b << 8) | c;
        encoded.push_back(alphabet[(triple >> 18) & 0x3f]);
        encoded.push_back(alphabet[(triple >> 12) & 0x3f]);
        encoded.push_back(i + 1 < input.size() ? alphabet[(triple >> 6) & 0x3f] : '=');
        encoded.push_back(i + 2 < input.size() ? alphabet[triple & 0x3f] : '=');
    }
    return encoded;
}

bool parse_powershell_syntax(const std::string & source, std::string & diagnostic) {
#if defined(_WIN32) && defined(LLAMA_SUBPROCESS)
    if (source.size() > POWERSHELL_PARSE_MAX_SOURCE_BYTES) {
        diagnostic = "PowerShell source exceeds the parser input limit";
        return false;
    }

    // The payload is base64 UTF-8 on stdin. It is never interpolated into the
    // PowerShell command line; the static script calls Parser.ParseInput and
    // does not invoke, dot-source, or otherwise execute the supplied text.
    std::wstring system_dir(32768, L'\0');
    const UINT system_dir_len = GetSystemDirectoryW(system_dir.data(), static_cast<UINT>(system_dir.size()));
    if (system_dir_len == 0 || system_dir_len >= system_dir.size()) {
        diagnostic = "Could not locate the Windows system directory for PowerShell parser";
        return false;
    }
    system_dir.resize(system_dir_len);
    const std::wstring executable = system_dir + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
    const int executable_utf8_len = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, executable.data(),
            static_cast<int>(executable.size()), nullptr, 0, nullptr, nullptr);
    if (executable_utf8_len <= 0) {
        diagnostic = "Could not encode the PowerShell parser path";
        return false;
    }
    std::string executable_utf8(static_cast<size_t>(executable_utf8_len), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, executable.data(), static_cast<int>(executable.size()),
            executable_utf8.data(), executable_utf8_len, nullptr, nullptr);

    static const std::string parser_script =
            "$ErrorActionPreference='Stop'; "
            "$b=[Console]::In.ReadToEnd(); "
            "$s=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b)); "
            "$t=$null; $e=$null; "
            "[void][System.Management.Automation.Language.Parser]::ParseInput($s,[ref]$t,[ref]$e); "
            "if($e.Count -gt 0){exit 2}; exit 0";
    common_subproc process;
    if (!process.create({executable_utf8, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", parser_script},
            subprocess_option_no_window | subprocess_option_combined_stdout_stderr | subprocess_option_inherit_environment)) {
        diagnostic = "PowerShell parser process could not be started";
        return false;
    }

    FILE * child_stdin = process.stdin_file();
    const std::string encoded = base64_encode_utf8(source);
    size_t offset = 0;
    while (child_stdin && offset < encoded.size()) {
        const size_t written = std::fwrite(encoded.data() + offset, 1, encoded.size() - offset, child_stdin);
        if (written == 0) break;
        offset += written;
    }
    if (offset != encoded.size() || !child_stdin || std::fflush(child_stdin) != 0) {
        process.terminate();
        process.join();
        diagnostic = "PowerShell parser input pipe failed";
        return false;
    }
    process.close_stdin();

    const auto deadline = std::chrono::steady_clock::now() + POWERSHELL_PARSE_TIMEOUT;
    while (process.alive() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (process.alive()) {
        process.terminate();
        process.join();
        diagnostic = "PowerShell parser process timed out";
        return false;
    }
    const int exit_code = process.join();
    if (exit_code != 0) {
        diagnostic = exit_code == 2 ? "PowerShell parser reported syntax errors" : "PowerShell parser failed";
        return false;
    }
    return true;
#else
    (void) source;
    diagnostic = "PowerShell parser is unavailable in this build or platform";
    return false;
#endif
}

bool parse_external_code_syntax(const std::string & language, const std::string & source, std::string & diagnostic) {
#if defined(LLAMA_SUBPROCESS)
    if (source.size() > POWERSHELL_PARSE_MAX_SOURCE_BYTES) {
        diagnostic = "code exceeds the 256 KiB parser input limit";
        return false;
    }

    const char * override_env = nullptr;
    std::vector<std::string> args;
    if (language == "python") {
        override_env = std::getenv("LLAMA_RUNTIME_PYTHON_PARSER");
#if defined(_WIN32)
        const char * parser_default = "python.exe";
#else
        const char * parser_default = "python3";
#endif
        args = {override_env && *override_env ? override_env : parser_default, "-I", "-c",
                "import ast,sys; ast.parse(sys.stdin.buffer.read().decode('utf-8'))"};
    } else if (language == "javascript" || language == "js") {
        override_env = std::getenv("LLAMA_RUNTIME_NODE_PARSER");
#if defined(_WIN32)
        const char * parser_default = "node.exe";
#else
        const char * parser_default = "node";
#endif
        args = {override_env && *override_env ? override_env : parser_default, "--input-type=module", "--check"};
    } else if (language == "cpp" || language == "c++") {
        override_env = std::getenv("LLAMA_RUNTIME_CXX_PARSER");
        std::string cxx_parser;
        if (override_env && *override_env) {
            cxx_parser = override_env;
        } else {
#if defined(_WIN32)
            cxx_parser = "clang++.exe";
            // No machine-specific path here: the exe-relative toolchain search
            // below covers the local ROCm toolchain, then PATH/well-known dirs.
            static const char * kWinFallbackCxx[] = {
                "C:\\Program Files\\LLVM\\bin\\clang++.exe",
                "C:\\Program Files (x86)\\Microsoft Visual Studio\\18\\BuildTools\\VC\\Tools\\Llvm\\x64\\bin\\clang++.exe",
                "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Tools\\Llvm\\x64\\bin\\clang++.exe",
                "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Tools\\Llvm\\x64\\bin\\clang++.exe",
            };
            // Check exe-relative toolchain paths first, then PATH/well-known locations.
            // Layouts: legacy <root>/toolchain/rocm-10.2.0-gfx103x/lib/llvm/bin and
            // current <ws>/deps/rocm-10.2/lib/llvm/bin (workspace root is an
            // ancestor of build\<cfg>\bin, within the 5-up search below).
            char exe_buf[MAX_PATH] = {};
            const DWORD exe_len = GetModuleFileNameA(nullptr, exe_buf, MAX_PATH);
            bool found_local = false;
            if (exe_len > 0 && exe_len < MAX_PATH) {
                std::error_code ec;
                fs::path p = fs::path(exe_buf).parent_path();
                for (int up = 0; up < 5 && !p.empty() && !found_local; ++up, p = p.parent_path()) {
                    const fs::path candidates[] = {
                        p / "toolchain" / "rocm-10.2.0-gfx103x" / "lib" / "llvm" / "bin" / "clang++.exe",
                        p / "deps" / "rocm-10.2" / "lib" / "llvm" / "bin" / "clang++.exe",
                    };
                    for (const fs::path & cand : candidates) {
                        ec.clear();
                        if (fs::exists(cand, ec) && !ec) {
                            cxx_parser = cand.string();
                            found_local = true;
                            break;
                        }
                    }
                }
            }
            if (!found_local) {
                // Only override default PATH lookup if clang++.exe is not resolvable on PATH
                const char * path_env = std::getenv("PATH");
                bool on_path = false;
                if (path_env) {
                    std::stringstream ss(path_env);
                    std::string dir;
                    std::error_code ec;
                    while (std::getline(ss, dir, ';')) {
                        if (!dir.empty() && fs::exists(fs::path(dir) / "clang++.exe", ec) && !ec) {
                            on_path = true;
                            break;
                        }
                    }
                }
                if (!on_path) {
                    std::error_code ec;
                    for (const char * cand : kWinFallbackCxx) {
                        if (fs::exists(cand, ec) && !ec) {
                            cxx_parser = cand;
                            break;
                        }
                    }
                }
            }
#else
            cxx_parser = "clang++";
#endif
        }
        args = {cxx_parser, "-fsyntax-only", "-x", "c++", "-std=c++17", "-"};
    } else {
        diagnostic = "no syntax parser is configured for this language";
        return false;
    }

    common_subproc process;
    const int options = subprocess_option_no_window | subprocess_option_combined_stdout_stderr |
                        subprocess_option_inherit_environment | subprocess_option_search_user_path;
    if (!process.create(args, options)) {
        diagnostic = language + " syntax parser could not be started; configure its parser executable or PATH";
        return false;
    }

    // Drain diagnostics concurrently and retain only a bounded prefix. A
    // malformed generated source file must not block the caller on a full
    // child-process pipe.
    std::string parser_output;
    FILE * child_output = process.stdout_file();
    std::thread output_reader;
    if (child_output) {
        output_reader = std::thread([&parser_output, child_output]() {
            std::array<char, 1024> buffer{};
            while (true) {
                const size_t count = std::fread(buffer.data(), 1, buffer.size(), child_output);
                if (count == 0) break;
                if (parser_output.size() < 4096) {
                    const size_t keep = std::min(count, 4096 - parser_output.size());
                    parser_output.append(buffer.data(), keep);
                }
            }
        });
    }

    auto finish_reader = [&]() {
        if (output_reader.joinable()) output_reader.join();
    };
    FILE * child_stdin = process.stdin_file();
    size_t offset = 0;
    while (child_stdin && offset < source.size()) {
        const size_t written = std::fwrite(source.data() + offset, 1, source.size() - offset, child_stdin);
        if (written == 0) break;
        offset += written;
    }
    if (offset != source.size() || !child_stdin || std::fflush(child_stdin) != 0) {
        process.terminate();
        process.join();
        finish_reader();
        diagnostic = language + " syntax parser input pipe failed";
        return false;
    }
    process.close_stdin();

    const auto deadline = std::chrono::steady_clock::now() + CODE_AST_PARSE_TIMEOUT;
    while (process.alive() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (process.alive()) {
        process.terminate();
        process.join();
        finish_reader();
        diagnostic = language + " syntax parser timed out";
        return false;
    }

    finish_reader();
    const int exit_code = process.join();
    if (exit_code != 0) {
        diagnostic = language + " AST/syntax parser rejected the source";
        if (!parser_output.empty()) diagnostic += ": " + parser_output;
        return false;
    }
    diagnostic.clear();
    return true;
#else
    (void) source;
    diagnostic = language + " AST/syntax parser is unavailable in this build";
    return false;
#endif
}

void set_error(std::string * out, const std::string & msg) {
    if (out != nullptr) {
        *out = msg;
    }
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string sha256_str(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

bool secure_random_hex(std::string & out, size_t bytes) {
    std::vector<unsigned char> raw(bytes);
#if defined(_WIN32)
    if (BCryptGenRandom(nullptr, raw.data(), static_cast<ULONG>(raw.size()), BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0) return false;
#elif defined(__linux__)
    size_t offset = 0;
    while (offset < raw.size()) {
        const ssize_t got = getrandom(raw.data() + offset, raw.size() - offset, 0);
        if (got <= 0) return false;
        offset += static_cast<size_t>(got);
    }
#else
    return false;
#endif
    static constexpr char hex[] = "0123456789abcdef";
    out.clear();
    out.reserve(raw.size() * 2);
    for (unsigned char byte : raw) {
        out.push_back(hex[byte >> 4]);
        out.push_back(hex[byte & 15]);
    }
    return true;
}

std::string repair_stable_args_hash(json args) {
    if (!args.is_object()) return {};
    args.erase("code");
    args.erase("crepair_ticket");
    return sha256_str(args.dump());
}

bool constant_time_equal(const std::string & left, const std::string & right) {
    const size_t n = std::max(left.size(), right.size());
    unsigned char diff = static_cast<unsigned char>(left.size() ^ right.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char a = i < left.size() ? static_cast<unsigned char>(left[i]) : 0;
        const unsigned char b = i < right.size() ? static_cast<unsigned char>(right[i]) : 0;
        diff = static_cast<unsigned char>(diff | (a ^ b));
    }
    return diff == 0;
}

std::string gbnf_escape_literal(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

struct domain_emit_context {
    server_argument_domain::resolver * resolver = nullptr;
    std::ostringstream * rules = nullptr; // extra rules are appended here
    std::string tool_name;
};

// Emits a domain-constrained rule when the property has a resolved domain.
// Returns true when the caller should stop and use the emitted rule.
bool emit_domain_rule(const std::string & rule_name, const json & schema,
        std::ostringstream & oss, domain_emit_context * domain,
        const std::string & property_name) {
    if (!domain || !domain->resolver || !domain->rules) return false;
    const auto resolved = domain->resolver->resolve(domain->tool_name, property_name, schema);
    if (!resolved.constrained) return false;

    const std::string cache_key = server_argument_domain::grammar_cache_key(resolved, schema);
    std::string grammar;
    if (server_argument_domain::grammar_cache_lookup(cache_key, grammar)) {
        *domain->rules << grammar;
        oss << rule_name << " ::= " << rule_name << "-domain\n";
        return true;
    }
    size_t path_bytes = 0;
    for (const auto & value : resolved.exact_paths) path_bytes += value.size();
    const bool truncated = path_bytes > resolved.grammar_node_cap;
    const auto started = std::chrono::steady_clock::now();
    grammar = build_argument_domain_gbnf(rule_name + "-domain",
            truncated ? std::vector<std::string>{} : resolved.exact_paths,
            resolved.open_dirs, resolved.enum_values);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    const bool timed_out = elapsed_ms > double(resolved.compile_budget_ms);
    domain->resolver->note_compilation(elapsed_ms, timed_out, truncated);
    if (grammar.empty() || timed_out) return false;
    server_argument_domain::grammar_cache_store(cache_key, grammar);
    *domain->rules << grammar;
    oss << rule_name << " ::= " << rule_name << "-domain\n";
    return true;
}

void emit_json_schema_gbnf_rule(
        const std::string & rule_name,
        const json & schema,
        std::ostringstream & oss,
        int depth = 0,
        domain_emit_context * domain = nullptr,
        const std::string & property_name = {}) {
    if (depth > 8 || !schema.is_object()) {
        oss << rule_name << " ::= json-value\n";
        return;
    }
    // A resolved domain (filesystem trie or live enum) overrides both the
    // static enum and the generic string rule.
    if (emit_domain_rule(rule_name, schema, oss, domain, property_name)) {
        return;
    }
    if (schema.contains("enum") && schema["enum"].is_array() && !schema["enum"].empty()) {
        oss << rule_name << " ::= ";
        for (size_t i = 0; i < schema["enum"].size(); ++i) {
            if (i > 0) oss << " | ";
            oss << "\"" << gbnf_escape_literal(schema["enum"][i].dump()) << "\"";
        }
        oss << "\n";
        return;
    }

    const std::string type = schema.value("type", "");
    if (type == "string") {
        oss << rule_name << " ::= json-string\n";
    } else if (type == "integer") {
        oss << rule_name << " ::= json-integer\n";
    } else if (type == "number") {
        oss << rule_name << " ::= json-number\n";
    } else if (type == "boolean") {
        oss << rule_name << " ::= \"true\" | \"false\"\n";
    } else if (type == "array") {
        const std::string item_rule = rule_name + "-item";
        if (schema.contains("items")) {
            emit_json_schema_gbnf_rule(item_rule, schema["items"], oss, depth + 1);
        } else {
            oss << item_rule << " ::= json-value\n";
        }
        oss << rule_name << " ::= \"[\" ws (" << item_rule << " (\",\" ws " << item_rule << ")*)? ws \"]\"\n";
    } else if (type == "object") {
        if (!schema.contains("properties") || !schema["properties"].is_object() || schema["properties"].empty()) {
            oss << rule_name << " ::= json-object\n";
            return;
        }
        const auto & props = schema["properties"];
        std::vector<std::string> keys;
        for (auto it = props.begin(); it != props.end(); ++it) {
            keys.push_back(it.key());
        }
        std::sort(keys.begin(), keys.end());
        for (size_t i = 0; i < keys.size(); ++i) {
            emit_json_schema_gbnf_rule(rule_name + "-p" + std::to_string(i), props[keys[i]], oss, depth + 1, domain, keys[i]);
        }
        oss << rule_name << " ::= \"{\" ws ";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) {
                oss << " \",\" ws ";
            }
            oss << "\"\\\"" << gbnf_escape_literal(keys[i]) << "\\\"\" ws \":\" ws "
                << rule_name << "-p" << i << " ws";
        }
        oss << " \"}\"\n";
    } else {
        oss << rule_name << " ::= json-value\n";
    }
}

void emit_common_json_gbnf(std::ostringstream & oss) {
    oss << "ws ::= [ \\t\\n\\r]*\n";
    oss << "json-string ::= \"\\\"\" ([^\"\\\\\\x00-\\x1f] | \"\\\\\" [\"\\\\/bfnrt])* \"\\\"\"\n";
    oss << "json-integer ::= \"-\"? (\"0\" | [1-9] [0-9]*)\n";
    oss << "json-number ::= json-integer (\".\" [0-9]+)? ([eE] [+-]? [0-9]+)?\n";
    oss << "json-value ::= json-string | json-number | \"true\" | \"false\" | \"null\" | json-array | json-object\n";
    oss << "json-array ::= \"[\" ws (json-value (\",\" ws json-value)*)? ws \"]\"\n";
    oss << "json-object ::= \"{\" ws (json-string ws \":\" ws json-value (\",\" ws json-string ws \":\" ws json-value)*)? ws \"}\"\n";
}

struct fs_trie_node {
    bool terminal = false;
    std::map<char, int> children;
};

void emit_trie_rule(
        const std::vector<fs_trie_node> & nodes,
        int node_idx,
        std::ostringstream & oss,
        std::set<int> & emitted,
        const std::string & node_prefix = "fs-node-") {
    if (!emitted.insert(node_idx).second) {
        return;
    }
    const auto & node = nodes[static_cast<size_t>(node_idx)];
    std::vector<std::string> alts;

    if (node.terminal) {
        alts.push_back("\"\"");
    }

    std::vector<int> child_targets;
    for (const auto & kv : node.children) {
        // Compress deterministic linear chains into a single string literal.
        std::string seg(1, kv.first);
        int cur = kv.second;
        while (!nodes[static_cast<size_t>(cur)].terminal &&
               nodes[static_cast<size_t>(cur)].children.size() == 1) {
            const auto & only = *nodes[static_cast<size_t>(cur)].children.begin();
            seg.push_back(only.first);
            cur = only.second;
        }
        const std::string esc = gbnf_escape_literal(seg);
        if (nodes[static_cast<size_t>(cur)].children.empty()) {
            alts.push_back("\"" + esc + "\"");
        } else {
            alts.push_back("\"" + esc + "\" " + node_prefix + std::to_string(cur));
            child_targets.push_back(cur);
        }
    }

    oss << node_prefix << node_idx << " ::= ";
    if (alts.empty()) {
        oss << "\"\"";
    } else {
        for (size_t i = 0; i < alts.size(); ++i) {
            if (i > 0) oss << " | ";
            oss << alts[i];
        }
    }
    oss << "\n";

    for (int target : child_targets) {
        emit_trie_rule(nodes, target, oss, emitted, node_prefix);
    }
}

bool is_path_field_name(const std::string & name) {
    const std::string low = to_lower_ascii(name);
    return low == "path" || low == "file" || low == "file_path" || low == "filepath" ||
           low == "dir" || low == "directory" || low == "cwd" || low == "target" ||
           low == "source" || low == "dest" || low == "destination" || low == "output_path";
}

bool check_path_safety(
        const std::string & raw_path,
        const std::string & sandbox_root,
        bool allow_outside_sandbox,
        std::string & reason,
        std::string & hint) {
    if (raw_path.find('\0') != std::string::npos) {
        reason = "path contains embedded NUL byte";
        hint = "Remove NUL bytes from path";
        return false;
    }

    // Reject UNC / Windows device namespaces.
    if (raw_path.rfind("\\\\", 0) == 0 || raw_path.rfind("//", 0) == 0) {
        reason = "UNC or device path namespace is forbidden";
        hint = "Use a normalized path inside the workspace sandbox";
        return false;
    }

    // Reject explicit '..' traversal segments anywhere in the path.
    {
        std::string seg;
        for (size_t i = 0; i <= raw_path.size(); ++i) {
            const char c = (i < raw_path.size()) ? raw_path[i] : '/';
            if (c == '/' || c == '\\') {
                if (seg == "..") {
                    reason = "path traversal segment '..' is forbidden";
                    hint = "Resolve path canonically inside sandbox without '..'";
                    return false;
                }
                seg.clear();
            } else {
                seg.push_back(c);
            }
        }
    }

    if (!sandbox_root.empty() && !allow_outside_sandbox) {
        auto normalize_slashes = [](std::string s) {
            for (char & c : s) {
                if (c == '\\') c = '/';
            }
            return s;
        };

        const fs::path root_p = fs::path(normalize_slashes(sandbox_root)).lexically_normal();
        const fs::path raw_p  = fs::path(normalize_slashes(raw_path));
        const fs::path resolved = (raw_p.is_absolute() ? raw_p : (root_p / raw_p)).lexically_normal();

        std::string root_s = normalize_slashes(root_p.string());
        std::string res_s  = normalize_slashes(resolved.string());
        while (root_s.size() > 1 && root_s.back() == '/') root_s.pop_back();
        while (res_s.size() > 1 && res_s.back() == '/') res_s.pop_back();

#if defined(_WIN32)
        root_s = to_lower_ascii(root_s);
        res_s  = to_lower_ascii(res_s);
#endif
        const bool inside = (res_s == root_s) ||
            (res_s.size() > root_s.size() && res_s.compare(0, root_s.size(), root_s) == 0 && res_s[root_s.size()] == '/');
        if (!inside) {
            reason = "path escapes sandbox_root '" + sandbox_root + "'";
            hint = "Provide a relative path inside '" + sandbox_root + "'";
            return false;
        }
    }
    return true;
}

bool try_parse_i64_strict(const std::string & s, int64_t & out) {
    const std::string t = trim_ascii(s);
    if (t.empty()) return false;
    char * end = nullptr;
    const long long val = std::strtoll(t.c_str(), &end, 10);
    if (end == t.c_str() || *end != '\0') return false;
    out = static_cast<int64_t>(val);
    return true;
}

bool try_parse_double_strict(const std::string & s, double & out) {
    const std::string t = trim_ascii(s);
    if (t.empty()) return false;
    char * end = nullptr;
    const double val = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

void validate_schema_node(
        const json & schema,
        const json & val,
        const std::string & field_path,
        const std::string & field_name,
        const std::string & sandbox_root,
        bool allow_outside_sandbox,
        json & out_val,
        bool & any_repaired,
        std::vector<vigil_diagnostic> & diags) {
    out_val = val;
    if (!schema.is_object()) {
        return;
    }

    const std::string expected_type = schema.value("type", "");
    if (!expected_type.empty()) {
        if (expected_type == "integer") {
            if (val.is_string()) {
                int64_t parsed = 0;
                if (try_parse_i64_strict(val.get<std::string>(), parsed)) {
                    out_val = parsed;
                    any_repaired = true;
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected integer, got numeric string '" + val.get<std::string>() + "'",
                        "Coerce string '" + val.get<std::string>() + "' to integer " + std::to_string(parsed),
                        true, out_val
                    });
                } else {
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected integer, got non-numeric string",
                        "Provide an integer value (e.g., 10)",
                        false, json()
                    });
                    return;
                }
            } else if (!val.is_number_integer()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected integer, got " + std::string(val.type_name()),
                    "Provide an integer value",
                    false, json()
                });
                return;
            }
        } else if (expected_type == "number") {
            if (val.is_string()) {
                double parsed = 0.0;
                if (try_parse_double_strict(val.get<std::string>(), parsed)) {
                    out_val = parsed;
                    any_repaired = true;
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected number, got numeric string",
                        "Coerce string to number",
                        true, out_val
                    });
                } else {
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected number, got non-numeric string",
                        "Provide a finite number",
                        false, json()
                    });
                    return;
                }
            } else if (!val.is_number()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected number, got " + std::string(val.type_name()),
                    "Provide a numeric value",
                    false, json()
                });
                return;
            }
        } else if (expected_type == "boolean") {
            if (val.is_string()) {
                const std::string low = to_lower_ascii(trim_ascii(val.get<std::string>()));
                if (low == "true" || low == "false") {
                    out_val = (low == "true");
                    any_repaired = true;
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected boolean, got string '" + low + "'",
                        "Coerce string '" + low + "' to boolean " + low,
                        true, out_val
                    });
                } else {
                    diags.push_back({
                        field_path, "type_mismatch",
                        "Expected boolean",
                        "Provide true or false",
                        false, json()
                    });
                    return;
                }
            } else if (!val.is_boolean()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected boolean",
                    "Provide true or false",
                    false, json()
                });
                return;
            }
        } else if (expected_type == "string") {
            if (!val.is_string()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected string, got " + std::string(val.type_name()),
                    "Wrap value as a JSON string",
                    false, json()
                });
                return;
            }
        } else if (expected_type == "array") {
            if (!val.is_array()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected array",
                    "Provide a JSON array",
                    false, json()
                });
                return;
            }
        } else if (expected_type == "object") {
            if (!val.is_object()) {
                diags.push_back({
                    field_path, "type_mismatch",
                    "Expected object",
                    "Provide a JSON object",
                    false, json()
                });
                return;
            }
        }
    }

    // Numeric range checks (against possibly coerced out_val).
    if (out_val.is_number()) {
        const double num = out_val.get<double>();
        if (schema.contains("minimum") && schema["minimum"].is_number()) {
            const double mn = schema["minimum"].get<double>();
            if (num < mn) {
                diags.push_back({
                    field_path, "range_violation",
                    "Value " + out_val.dump() + " is below minimum " + schema["minimum"].dump(),
                    "Use a value >= " + schema["minimum"].dump(),
                    false, json()
                });
            }
        }
        if (schema.contains("maximum") && schema["maximum"].is_number()) {
            const double mx = schema["maximum"].get<double>();
            if (num > mx) {
                diags.push_back({
                    field_path, "range_violation",
                    "Value " + out_val.dump() + " exceeds maximum " + schema["maximum"].dump(),
                    "Use a value <= " + schema["maximum"].dump(),
                    false, json()
                });
            }
        }
    }

    // Enum check.
    if (schema.contains("enum") && schema["enum"].is_array()) {
        bool found = false;
        for (const auto & item : schema["enum"]) {
            if (item == out_val) {
                found = true;
                break;
            }
        }
        if (!found) {
            diags.push_back({
                field_path, "enum_violation",
                "Value " + out_val.dump() + " is not in enum " + schema["enum"].dump(),
                "Choose one of: " + schema["enum"].dump(),
                false, json()
            });
        }
    }

    // Path traversal / sandbox check for path strings.
    if (out_val.is_string()) {
        const bool is_path = (schema.value("format", "") == "path") || is_path_field_name(field_name);
        if (is_path) {
            std::string reason;
            std::string hint;
            if (!check_path_safety(out_val.get<std::string>(), sandbox_root, allow_outside_sandbox, reason, hint)) {
                diags.push_back({field_path, "path_traversal", reason, hint, false, json()});
            }
        }
    }

    // Recurse into object properties.
    if (out_val.is_object()) {
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto & req : schema["required"]) {
                if (req.is_string()) {
                    const std::string k = req.get<std::string>();
                    if (!out_val.contains(k)) {
                        diags.push_back({
                            field_path + "." + k, "missing_required",
                            "Missing required property '" + k + "'",
                            "Add required key '" + k + "'",
                            false, json()
                        });
                    }
                }
            }
        }
        if (schema.contains("properties") && schema["properties"].is_object()) {
            const auto & props = schema["properties"];
            for (auto it = out_val.begin(); it != out_val.end(); ++it) {
                if (props.contains(it.key())) {
                    json child_repaired;
                    validate_schema_node(
                        props[it.key()], it.value(),
                        field_path + "." + it.key(), it.key(),
                        sandbox_root, allow_outside_sandbox,
                        child_repaired, any_repaired, diags);
                    it.value() = child_repaired;
                }
            }
        }
    }

    // Recurse into array items.
    if (out_val.is_array() && schema.contains("items")) {
        for (size_t i = 0; i < out_val.size(); ++i) {
            json item_repaired;
            validate_schema_node(
                schema["items"], out_val[i],
                field_path + "[" + std::to_string(i) + "]", field_name,
                sandbox_root, allow_outside_sandbox,
                item_repaired, any_repaired, diags);
            out_val[i] = item_repaired;
        }
    }
}

bool strict_type_matches(const json & value, const std::string & type) {
    if (type == "null") return value.is_null();
    if (type == "boolean") return value.is_boolean();
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "integer") return value.is_number_integer();
    if (type == "number") return value.is_number();
    if (type == "string") return value.is_string();
    return false;
}

size_t utf8_codepoint_count(const std::string & text, bool & valid) {
    size_t count = 0;
    valid = true;
    for (size_t i = 0; i < text.size(); ++count) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t width = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF ? 2 : (c >= 0xE0 && c <= 0xEF ? 3 : (c >= 0xF0 && c <= 0xF4 ? 4 : 0)));
        if (width == 0 || width > text.size() - i) { valid = false; return 0; }
        for (size_t j = 1; j < width; ++j) {
            if ((static_cast<unsigned char>(text[i + j]) & 0xC0) != 0x80) { valid = false; return 0; }
        }
        if (width == 3) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            if ((c == 0xE0 && b1 < 0xA0) || (c == 0xED && b1 >= 0xA0)) { valid = false; return 0; }
        } else if (width == 4) {
            const auto b1 = static_cast<unsigned char>(text[i + 1]);
            if ((c == 0xF0 && b1 < 0x90) || (c == 0xF4 && b1 >= 0x90)) { valid = false; return 0; }
        }
        i += width;
    }
    return count;
}

bool strict_schema_shape(const json & schema, const std::string & path,
        std::vector<vigil_diagnostic> & diagnostics, size_t depth) {
    auto reject = [&](const std::string & code, const std::string & message) {
        diagnostics.push_back({path, code, message, "Correct the registered tool schema before execution", false, json()});
        return false;
    };
    if (depth > 32) return reject("schema_depth", "Tool schema nesting exceeds the supported depth");
    if (!schema.is_object()) return reject("invalid_schema", "Tool argument schema must be an object");
    static const std::set<std::string> supported = {
        "$schema", "$id", "$comment", "title", "description", "default", "examples", "deprecated",
        "readOnly", "writeOnly", "type", "enum", "const", "properties", "required", "additionalProperties",
        "items", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minLength", "maxLength", "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties",
        "format", "contentEncoding", "contentMediaType"
    };
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        if (!supported.count(it.key())) return reject("unsupported_schema_keyword", "Unsupported tool schema keyword: " + it.key());
    }
    if (schema.contains("type")) {
        if (!schema.at("type").is_string()) return reject("unsupported_schema_type", "Tool schema type must be one string");
        const auto type = schema.at("type").get<std::string>();
        static const std::set<std::string> types = {"null", "boolean", "object", "array", "integer", "number", "string"};
        if (!types.count(type)) return reject("unsupported_schema_type", "Unsupported tool schema type: " + type);
    }
    for (const char * key : {"title", "description", "format", "contentEncoding", "contentMediaType", "$schema", "$id", "$comment"}) {
        if (schema.contains(key) && !schema.at(key).is_string()) return reject("invalid_schema", std::string(key) + " must be a string");
    }
    for (const char * key : {"deprecated", "readOnly", "writeOnly", "uniqueItems"}) {
        if (schema.contains(key) && !schema.at(key).is_boolean()) return reject("invalid_schema", std::string(key) + " must be boolean");
    }
    for (const char * key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}) {
        if (schema.contains(key) && (!schema.at(key).is_number() || !std::isfinite(schema.at(key).get<double>())))
            return reject("invalid_schema_bound", std::string(key) + " must be a finite number");
    }
    if (schema.contains("multipleOf") && schema.at("multipleOf").get<double>() <= 0.0)
        return reject("invalid_schema_bound", "multipleOf must be positive");
    for (const char * key : {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}) {
        if (!schema.contains(key)) continue;
        const auto & bound = schema.at(key);
        if (!bound.is_number_integer() || (!bound.is_number_unsigned() && bound.get<int64_t>() < 0) ||
                (bound.is_number_unsigned() && bound.get<uint64_t>() > uint64_t(std::numeric_limits<int64_t>::max())))
            return reject("invalid_schema_bound", std::string(key) + " must be a non-negative integer");
    }
    if (schema.contains("enum") && (!schema.at("enum").is_array() || schema.at("enum").empty()))
        return reject("invalid_schema_enum", "Tool schema enum must be a non-empty array");
    if (schema.contains("required")) {
        if (!schema.at("required").is_array()) return reject("invalid_schema_required", "required must be an array");
        std::set<std::string> names;
        for (const auto & name : schema.at("required")) {
            if (!name.is_string() || !names.insert(name.get<std::string>()).second)
                return reject("invalid_schema_required", "required entries must be unique strings");
        }
    }
    if (schema.contains("properties")) {
        if (!schema.at("properties").is_object()) return reject("invalid_schema_properties", "properties must be an object");
        for (auto it = schema.at("properties").begin(); it != schema.at("properties").end(); ++it) {
            if (!strict_schema_shape(it.value(), path + "." + it.key(), diagnostics, depth + 1)) return false;
        }
    }
    if (schema.contains("items") && !strict_schema_shape(schema.at("items"), path + "[]", diagnostics, depth + 1)) return false;
    if (schema.contains("additionalProperties")) {
        const auto & extra = schema.at("additionalProperties");
        if (extra.is_object()) {
            if (!strict_schema_shape(extra, path + ".*", diagnostics, depth + 1)) return false;
        } else if (!extra.is_boolean()) {
            return reject("invalid_schema", "additionalProperties must be boolean or a schema object");
        }
    }
    return true;
}

bool strict_schema_node(const json & schema, const json & value, const std::string & path,
        const std::string & field_name, const std::string & sandbox_root,
        std::vector<vigil_diagnostic> & diagnostics, size_t depth) {
    auto reject = [&](const std::string & code, const std::string & message) {
        diagnostics.push_back({path, code, message, "Correct the tool schema or arguments before execution", false, json()});
        return false;
    };
    if (depth > 32) return reject("schema_depth", "Tool schema nesting exceeds the supported depth");
    if (!schema.is_object()) return reject("invalid_schema", "Tool argument schema must be an object");

    static const std::set<std::string> supported = {
        "$schema", "$id", "$comment", "title", "description", "default", "examples", "deprecated",
        "readOnly", "writeOnly", "type", "enum", "const", "properties", "required", "additionalProperties",
        "items", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minLength", "maxLength", "minItems", "maxItems", "uniqueItems",
        "minProperties", "maxProperties", "format", "contentEncoding", "contentMediaType"
    };
    for (auto it = schema.begin(); it != schema.end(); ++it) {
        if (!supported.count(it.key())) return reject("unsupported_schema_keyword", "Unsupported tool schema keyword: " + it.key());
    }

    if (schema.contains("type")) {
        if (!schema.at("type").is_string()) return reject("unsupported_schema_type", "Tool schema type must be one string");
        const auto type = schema.at("type").get<std::string>();
        static const std::set<std::string> types = {"null", "boolean", "object", "array", "integer", "number", "string"};
        if (!types.count(type)) return reject("unsupported_schema_type", "Unsupported tool schema type: " + type);
        if (!strict_type_matches(value, type)) return reject("type_mismatch", "Tool argument does not match required type " + type);
    }
    if (schema.contains("enum")) {
        const auto & values = schema.at("enum");
        if (!values.is_array() || values.empty()) return reject("invalid_schema_enum", "Tool schema enum must be a non-empty array");
        bool found = false;
        for (const auto & candidate : values) found = found || candidate == value;
        if (!found) return reject("enum_violation", "Tool argument value is not in the declared enum");
    }
    if (schema.contains("const") && schema.at("const") != value) return reject("const_violation", "Tool argument does not match the declared constant");

    auto number_value = [&](const char * key, double & out) {
        if (!schema.contains(key)) return true;
        const auto & bound = schema.at(key);
        if (!bound.is_number()) return false;
        out = bound.get<double>();
        return std::isfinite(out);
    };
    if (value.is_number()) {
        const double number = value.get<double>();
        if (!std::isfinite(number)) return reject("non_finite_number", "Non-finite tool argument numbers are not allowed");
        double bound = 0.0;
        if (!number_value("minimum", bound)) return reject("invalid_schema_bound", "minimum must be a finite number");
        if (schema.contains("minimum") && number < bound) return reject("range_violation", "Tool argument is below minimum");
        if (!number_value("maximum", bound)) return reject("invalid_schema_bound", "maximum must be a finite number");
        if (schema.contains("maximum") && number > bound) return reject("range_violation", "Tool argument exceeds maximum");
        if (!number_value("exclusiveMinimum", bound)) return reject("invalid_schema_bound", "exclusiveMinimum must be a finite number");
        if (schema.contains("exclusiveMinimum") && number <= bound) return reject("range_violation", "Tool argument is not above exclusiveMinimum");
        if (!number_value("exclusiveMaximum", bound)) return reject("invalid_schema_bound", "exclusiveMaximum must be a finite number");
        if (schema.contains("exclusiveMaximum") && number >= bound) return reject("range_violation", "Tool argument is not below exclusiveMaximum");
        if (!number_value("multipleOf", bound) || (schema.contains("multipleOf") && bound <= 0.0)) return reject("invalid_schema_bound", "multipleOf must be a positive finite number");
        if (schema.contains("multipleOf") && std::abs(number / bound - std::round(number / bound)) > 1e-9) return reject("multiple_of_violation", "Tool argument is not a multiple of the declared value");
    }

    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        bool valid_utf8 = false;
        const size_t length = utf8_codepoint_count(text, valid_utf8);
        if (!valid_utf8) return reject("invalid_utf8", "Tool string argument is not valid UTF-8");
        for (const char * key : {"minLength", "maxLength"}) {
            if (!schema.contains(key)) continue;
            if (!schema.at(key).is_number_unsigned() && !schema.at(key).is_number_integer()) return reject("invalid_schema_bound", std::string(key) + " must be an integer");
            const int64_t bound = schema.at(key).get<int64_t>();
            if (bound < 0) return reject("invalid_schema_bound", std::string(key) + " cannot be negative");
            if (key[0] == 'm' && std::string(key) == "minLength" && length < static_cast<size_t>(bound)) return reject("length_violation", "Tool string is shorter than minLength");
            if (std::string(key) == "maxLength" && length > static_cast<size_t>(bound)) return reject("length_violation", "Tool string is longer than maxLength");
        }
        const bool is_path = (schema.value("format", std::string()) == "path") || is_path_field_name(field_name);
        if (is_path) {
            std::string reason, hint;
            if (!check_path_safety(text, sandbox_root, false, reason, hint)) return reject("path_traversal", reason);
        }
    }

    if (value.is_array()) {
        for (const char * key : {"minItems", "maxItems"}) {
            if (!schema.contains(key)) continue;
            if (!schema.at(key).is_number_integer()) return reject("invalid_schema_bound", std::string(key) + " must be an integer");
            const int64_t bound = schema.at(key).get<int64_t>();
            if (bound < 0) return reject("invalid_schema_bound", std::string(key) + " cannot be negative");
            if (std::string(key) == "minItems" && value.size() < static_cast<size_t>(bound)) return reject("array_size_violation", "Tool array is shorter than minItems");
            if (std::string(key) == "maxItems" && value.size() > static_cast<size_t>(bound)) return reject("array_size_violation", "Tool array exceeds maxItems");
        }
        if (schema.contains("uniqueItems")) {
            if (!schema.at("uniqueItems").is_boolean()) return reject("invalid_schema", "uniqueItems must be boolean");
            if (!schema.at("uniqueItems").get<bool>()) {
                // The JSON Schema keyword is present and explicitly false.
            } else {
            std::set<std::string> unique;
            for (const auto & item : value) if (!unique.insert(item.dump()).second) return reject("unique_items_violation", "Tool array contains duplicate values");
            }
        }
        if (schema.contains("items")) {
            for (size_t i = 0; i < value.size(); ++i) {
                if (!strict_schema_node(schema.at("items"), value[i], path + "[" + std::to_string(i) + "]", field_name, sandbox_root, diagnostics, depth + 1)) return false;
            }
        }
    }

    if (value.is_object()) {
        for (const char * key : {"minProperties", "maxProperties"}) {
            if (!schema.contains(key)) continue;
            if (!schema.at(key).is_number_integer()) return reject("invalid_schema_bound", std::string(key) + " must be an integer");
            const int64_t bound = schema.at(key).get<int64_t>();
            if (bound < 0) return reject("invalid_schema_bound", std::string(key) + " cannot be negative");
            if (std::string(key) == "minProperties" && value.size() < static_cast<size_t>(bound)) return reject("object_size_violation", "Tool object has fewer than minProperties");
            if (std::string(key) == "maxProperties" && value.size() > static_cast<size_t>(bound)) return reject("object_size_violation", "Tool object exceeds maxProperties");
        }
        const json properties = schema.value("properties", json::object());
        if (!properties.is_object()) return reject("invalid_schema_properties", "properties must be an object");
        std::set<std::string> required;
        if (schema.contains("required")) {
            if (!schema.at("required").is_array()) return reject("invalid_schema_required", "required must be an array");
            for (const auto & name : schema.at("required")) {
                if (!name.is_string()) return reject("invalid_schema_required", "required entries must be strings");
                if (!required.insert(name.get<std::string>()).second) return reject("invalid_schema_required", "required entries must be unique");
                if (!value.contains(name.get<std::string>())) return reject("missing_required", "Required tool argument is missing: " + name.get<std::string>());
            }
        }
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (properties.contains(it.key())) {
                if (!strict_schema_node(properties.at(it.key()), it.value(), path + "." + it.key(), it.key(), sandbox_root, diagnostics, depth + 1)) return false;
            } else if (schema.contains("additionalProperties")) {
                const auto & extra = schema.at("additionalProperties");
                if (extra.is_boolean() && !extra.get<bool>()) return reject("additional_property", "Undeclared tool argument is not allowed: " + it.key());
                if (extra.is_object() && !strict_schema_node(extra, it.value(), path + "." + it.key(), it.key(), sandbox_root, diagnostics, depth + 1)) return false;
                if (!extra.is_boolean() && !extra.is_object()) return reject("invalid_schema", "additionalProperties must be boolean or a schema object");
            }
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. TTPE + GBNF
// ---------------------------------------------------------------------------

bool ttpe_state::begin_pass1(const std::vector<std::string> & tools, const json & schemas) {
    if (tools.empty()) {
        return false;
    }
    pass = ttpe_pass::pass1_envelope;
    allowed_tools = tools;
    selected_tool.clear();
    tool_schemas = schemas;
    active_gbnf = generate_tool_envelope_gbnf(tools, false, schemas);
    return true;
}

bool ttpe_state::on_tool_name_selected(const std::string & tool_name, std::string * error) {
    if (pass != ttpe_pass::pass1_envelope) {
        set_error(error, "TTPE state error: not in pass1_envelope");
        return false;
    }
    if (std::find(allowed_tools.begin(), allowed_tools.end(), tool_name) == allowed_tools.end()) {
        set_error(error, "TTPE rejected unknown tool name: " + tool_name);
        return false;
    }
    selected_tool = tool_name;
    pass = ttpe_pass::pass2_arguments;
    active_gbnf = generate_tool_envelope_gbnf({tool_name}, true, tool_schemas);
    return true;
}

bool ttpe_state::complete(std::string * error) {
    if (pass != ttpe_pass::pass2_arguments) {
        set_error(error, "TTPE state error: must be in pass2_arguments before completing");
        return false;
    }
    pass = ttpe_pass::completed;
    return true;
}

std::string generate_tool_envelope_gbnf(
        const std::vector<std::string> & tool_names,
        bool include_pass2_full_schema,
        const json & tool_schemas,
        server_argument_domain::resolver * domain_resolver) {
    std::ostringstream oss;
    if (tool_names.empty()) {
        return "root ::= \"{}\"\n";
    }

    if (!include_pass2_full_schema) {
        oss << "root ::= \"{\" ws \"\\\"name\\\"\" ws \":\" ws tool-name \",\" ws \"\\\"arguments\\\"\" ws \":\"\n";
        oss << "tool-name ::= ";
        for (size_t i = 0; i < tool_names.size(); ++i) {
            if (i > 0) oss << " | ";
            oss << "\"\\\"\" \"" << gbnf_escape_literal(tool_names[i]) << "\" \"\\\"\"";
        }
        oss << "\n";
        oss << "ws ::= [ \\t\\n\\r]*\n";
        return oss.str();
    }

    oss << "root ::= ";
    for (size_t i = 0; i < tool_names.size(); ++i) {
        if (i > 0) oss << " | ";
        oss << "tool-call-" << i;
    }
    oss << "\n";

    for (size_t i = 0; i < tool_names.size(); ++i) {
        const std::string & tname = tool_names[i];
        const std::string arg_rule = "tool-args-" + std::to_string(i);
        oss << "tool-call-" << i << " ::= \"{\" ws \"\\\"name\\\"\" ws \":\" ws "
            << "\"\\\"" << gbnf_escape_literal(tname) << "\\\"\" "
            << "\",\" ws \"\\\"arguments\\\"\" ws \":\" ws " << arg_rule << " ws \"}\"\n";
        if (tool_schemas.is_object() && tool_schemas.contains(tname)) {
            std::ostringstream domain_rules;
            domain_emit_context domain;
            domain.resolver = domain_resolver;
            domain.rules = &domain_rules;
            domain.tool_name = tname;
            emit_json_schema_gbnf_rule(arg_rule, tool_schemas[tname], oss, 0, &domain);
            oss << domain_rules.str();
        } else {
            oss << arg_rule << " ::= json-object\n";
        }
    }
    emit_common_json_gbnf(oss);
    return oss.str();
}

std::vector<fs_trie_node> trie_nodes(const std::vector<std::string> & paths) {
    std::vector<fs_trie_node> nodes(1);
    std::vector<std::string> sorted = paths;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    for (const auto & p : sorted) {
        int cur = 0;
        for (char c : p) {
            auto it = nodes[static_cast<size_t>(cur)].children.find(c);
            if (it == nodes[static_cast<size_t>(cur)].children.end()) {
                const int next_id = static_cast<int>(nodes.size());
                nodes.emplace_back();
                nodes[static_cast<size_t>(cur)].children[c] = next_id;
                cur = next_id;
            } else {
                cur = it->second;
            }
        }
        nodes[static_cast<size_t>(cur)].terminal = true;
    }
    return nodes;
}

std::string build_filesystem_trie_gbnf(const std::vector<std::string> & paths) {
    return build_filesystem_trie_gbnf(paths, "root", "fs-node-");
}

std::string build_filesystem_trie_gbnf(
        const std::vector<std::string> & paths,
        const std::string & root_rule,
        const std::string & node_prefix) {
    if (paths.empty()) {
        return root_rule + " ::= \"\\\"\\\"\"\n";
    }
    const auto nodes = trie_nodes(paths);
    std::ostringstream oss;
    oss << root_rule << " ::= \"\\\"\" " << node_prefix << "0 \"\\\"\"\n";
    std::set<int> emitted;
    emit_trie_rule(nodes, 0, oss, emitted, node_prefix);
    return oss.str();
}

// Argument-domain grammar for one JSON string property: exact paths, open
// directory prefixes with a free-form filename, or live enum literals.
std::string build_argument_domain_gbnf(const std::string & rule_name,
        const std::vector<std::string> & exact_paths,
        const std::vector<std::string> & open_dirs,
        const std::vector<std::string> & enum_values) {
    std::ostringstream oss;
    if (!enum_values.empty()) {
        oss << rule_name << " ::= ";
        for (size_t i = 0; i < enum_values.size(); ++i) {
            if (i > 0) oss << " | ";
            oss << "\"" << gbnf_escape_literal(enum_values[i]) << "\"";
        }
        oss << "\n";
        return oss.str();
    }
    if (exact_paths.empty() && open_dirs.empty()) {
        return {};
    }
    oss << rule_name << " ::= ";
    bool first = true;
    if (!exact_paths.empty()) {
        oss << "\"\\\"\" " << rule_name << "-fs-0 \"\\\"\"";
        first = false;
    }
    if (!open_dirs.empty()) {
        if (!first) oss << " | ";
        oss << "\"\\\"\" " << rule_name << "-dir-0 " << rule_name << "-filename \"\\\"\"";
    }
    oss << "\n";
    if (!exact_paths.empty()) {
        const auto nodes = trie_nodes(exact_paths);
        std::set<int> emitted;
        emit_trie_rule(nodes, 0, oss, emitted, rule_name + "-fs-");
    }
    if (!open_dirs.empty()) {
        const auto nodes = trie_nodes(open_dirs);
        std::set<int> emitted;
        emit_trie_rule(nodes, 0, oss, emitted, rule_name + "-dir-");
        // A filename is any run of characters that cannot leave the directory
        // or break the surrounding JSON string.
        oss << rule_name << "-filename ::= [^\"\\\\/:<>|?*\\x00-\\x1f]+\n";
    }
    return oss.str();
}

// ---------------------------------------------------------------------------
// 2. AST & JSON Schema Pre-Execution Validator + VIGIL
// ---------------------------------------------------------------------------

validation_result validate_and_repair_tool_args(
        const json & schema,
        const json & args,
        const std::string & sandbox_root,
        bool allow_outside_sandbox) {
    validation_result res;
    bool any_repaired = false;
    validate_schema_node(schema, args, "$", "$", sandbox_root, allow_outside_sandbox,
                         res.repaired_args, any_repaired, res.diagnostics);
    res.repaired = any_repaired;
    res.valid = true;
    for (const auto & d : res.diagnostics) {
        if (!d.auto_repaired) {
            res.valid = false;
            break;
        }
    }
    return res;
}

validation_result validate_tool_args_strict(
        const json & schema,
        const json & args,
        const std::string & sandbox_root) {
    validation_result result;
    result.repaired_args = args;
    if (!args.is_object()) {
        result.diagnostics.push_back({"$", "type_mismatch", "Tool arguments must be a JSON object", "Send an object matching the registered input schema", false, json()});
        return result;
    }
    if (!strict_schema_shape(schema, "$schema", result.diagnostics, 0)) return result;
    result.valid = strict_schema_node(schema, args, "$", "$", sandbox_root, result.diagnostics, 0);
    result.repaired = false;
    return result;
}

validation_result validate_code_ast(const std::string & language, const std::string & code) {
    validation_result res;
    res.repaired_args = json{{"language", language}, {"code", code}};
    const std::string lang = to_lower_ascii(trim_ascii(language));
    const bool is_ps = (lang == "powershell");

    if (lang != "python" && lang != "powershell" && lang != "javascript" &&
        lang != "js" && lang != "cpp" && lang != "c++") {
        res.diagnostics.push_back({
            "$.language", "unsupported_language",
            "Unsupported language for AST check: " + language,
            "Use python, powershell, javascript, or cpp",
            false, json()
        });
        res.valid = false;
        return res;
    }

    // Forbidden destructive shell/code sequences.
    const std::string low = to_lower_ascii(code);
    static const std::vector<std::pair<std::string, std::string>> kForbidden = {
        {"rm -rf /", "Recursive root deletion 'rm -rf /' is forbidden"},
        {"rm -rf /*", "Recursive root deletion 'rm -rf /*' is forbidden"},
        {"format c:", "Disk format command 'format c:' is forbidden"},
        {"remove-item -recurse -force c:\\", "Recursive root deletion is forbidden"},
        {"del /f /s /q c:\\", "Recursive root deletion is forbidden"},
        {":(){ :|:& };:", "Fork bomb sequence is forbidden"},
        {"dd if=/dev/zero of=/dev/", "Raw block device overwrite is forbidden"}
    };
    for (const auto & pat : kForbidden) {
        if (low.find(pat.first) != std::string::npos) {
            res.diagnostics.push_back({
                "$.code", "forbidden_sequence",
                pat.second,
                "Remove destructive system-wide command",
                false, json()
            });
            res.valid = false;
            return res;
        }
    }

    if (is_ps) {
        std::string parser_diagnostic;
        if (!parse_powershell_syntax(code, parser_diagnostic)) {
            res.diagnostics.push_back({
                "$.code", parser_diagnostic.find("syntax errors") != std::string::npos
                        ? "powershell_syntax_error" : "powershell_syntax_unverified",
                parser_diagnostic,
                "Use the installed PowerShell parser to verify the payload before dispatch",
                false, json()
            });
            res.valid = false;
            return res;
        }
        res.valid = true;
        return res;
    }

    std::string parser_diagnostic;
    if (!parse_external_code_syntax(lang, code, parser_diagnostic)) {
        const bool unavailable = parser_diagnostic.find("could not be started") != std::string::npos ||
                                 parser_diagnostic.find("unavailable") != std::string::npos ||
                                 parser_diagnostic.find("not configured") != std::string::npos;
        const bool syntax_error = parser_diagnostic.find("rejected the source") != std::string::npos;
        res.diagnostics.push_back({
            "$.code", unavailable ? "ast_parser_unavailable" :
                      syntax_error ? "ast_syntax_error" : "ast_parser_error",
            parser_diagnostic,
            "Install/configure the language parser, then submit syntactically valid source",
            false, json()
        });
        res.valid = false;
        return res;
    }

    res.valid = true;
    return res;
    res.valid = true;
    return res;
}

// ---------------------------------------------------------------------------
// 3. CRepair + TwoKeyGate + LoopCircuitBreaker + CoTPrunerMGP
// ---------------------------------------------------------------------------

bool CRepairSession::report_defect(const std::string & defect, std::string * error) {
    if (phase_ != crepair_phase::detect) {
        set_error(error, "CRepair invalid transition: defect can only be reported in Detect phase");
        return false;
    }
    if (defect.empty()) {
        set_error(error, "defect description must be non-empty");
        return false;
    }
    defect_ = defect;
    phase_ = crepair_phase::repair;
    return true;
}

bool CRepairSession::apply_repair(const std::string & repair_note, std::string * error) {
    if (phase_ != crepair_phase::repair) {
        set_error(error, "CRepair invalid transition: must Detect before Repair");
        return false;
    }
    if (repair_note.empty()) {
        set_error(error, "repair_note must be non-empty");
        return false;
    }
    repair_ = repair_note;
    phase_ = crepair_phase::verify;
    return true;
}

bool CRepairSession::run_verification(bool passed, const std::string & evidence, std::string * error) {
    if (phase_ != crepair_phase::verify) {
        set_error(error, "CRepair invalid transition: must Repair before Verify");
        return false;
    }
    verification_evidence_ = evidence;
    verified_ = passed;
    if (!passed) {
        // Verification failed: return to Repair phase cleanly.
        phase_ = crepair_phase::repair;
        set_error(error, "CRepair verification failed; returning to Repair phase");
        return false;
    }
    return true;
}

bool CRepairSession::finalize(std::string * error) {
    if (phase_ != crepair_phase::verify || !verified_) {
        set_error(error, "CRepair cannot finalize before passing Verify phase");
        return false;
    }
    phase_ = crepair_phase::completed;
    return true;
}

bool CRepairDispatchGate::supports_code_repair(const json & schema) {
    if (!schema.is_object() || !schema.contains("properties") || !schema["properties"].is_object()) return false;
    const auto & props = schema["properties"];
    return props.contains("language") && props["language"].is_object() && props["language"].value("type", std::string()) == "string" &&
            props.contains("code") && props["code"].is_object() && props["code"].value("type", std::string()) == "string";
}

json CRepairDispatchGate::client_schema(const json & schema) {
    if (!supports_code_repair(schema)) return schema;
    json result = schema;
    result["properties"]["crepair_ticket"] = {
        {"type", "string"},
        {"minLength", 64},
        {"maxLength", 64},
        {"description", "One-time opaque ticket from a prior static-code rejection. Submit it with an explicit corrected code candidate; only the code field may change."}
    };
    return result;
}

void CRepairDispatchGate::set_repair_generator(repair_generator fn) {
    repair_generator_ = std::move(fn);
}

namespace {

// Removes a surrounding markdown code fence, keeping the body verbatim.
std::string strip_code_fences(const std::string & code) {
    const size_t open = code.find("```");
    if (open == std::string::npos) return code;
    const size_t body = code.find('\n', open);
    if (body == std::string::npos) return code;
    const size_t close = code.rfind("```");
    if (close == std::string::npos || close <= body) return code;
    return code.substr(body + 1, close - body - 1);
}

// Appends the closers for every unclosed delimiter, ignoring strings and
// comments. Returns the input unchanged when the code is already balanced or
// when a closer does not match the innermost opener (never guesses).
std::string balance_delimiters(const std::string & code) {
    std::vector<char> stack;
    char quote = 0;
    bool line_comment = false;
    bool block_comment = false;
    for (size_t i = 0; i < code.size(); ++i) {
        const char c = code[i];
        if (line_comment) {
            if (c == '\n') line_comment = false;
            continue;
        }
        if (block_comment) {
            if (c == '*' && i + 1 < code.size() && code[i + 1] == '/') {
                block_comment = false;
                ++i;
            }
            continue;
        }
        if (quote != 0) {
            if (c == '\\') {
                ++i;
                continue;
            }
            if (c == quote) quote = 0;
            continue;
        }
        if (c == '/' && i + 1 < code.size()) {
            if (code[i + 1] == '/') {
                line_comment = true;
                ++i;
                continue;
            }
            if (code[i + 1] == '*') {
                block_comment = true;
                ++i;
                continue;
            }
        }
        if (c == '"' || c == '\'') {
            quote = c;
            continue;
        }
        if (c == '(' || c == '[' || c == '{') {
            stack.push_back(c);
        } else if (c == ')' || c == ']' || c == '}') {
            const char want = c == ')' ? '(' : c == ']' ? '[' : '{';
            if (stack.empty() || stack.back() != want) return code;
            stack.pop_back();
        }
    }
    if (stack.empty() || quote != 0 || block_comment) return code;
    std::string fixed = code;
    while (!stack.empty()) {
        fixed.push_back(stack.back() == '(' ? ')' : stack.back() == '[' ? ']' : '}');
        stack.pop_back();
    }
    return fixed;
}

} // namespace

bool CRepairDispatchGate::attempt_autonomous_repair(const json & schema, const json & args,
        json & repaired_args, json & receipt) const {
    receipt = {{"attempted", false}, {"verified", false}, {"transforms", json::array()}};
    if (!supports_code_repair(schema)) return false;
    receipt["attempted"] = true;

    constexpr size_t max_source_bytes = 256u * 1024u;
    const std::string language = args.value("language", std::string());
    const std::string original = args.value("code", std::string());

    // 1189 - the repair loop is a PIVOT optimization: a trajectory is the
    // candidate code plus the transforms that produced it. Each candidate is
    // executed (validated) to obtain structured losses; only a strictly better
    // or verified candidate replaces the best one.
    PIVOTOptimizer optimizer;
    pivot_trajectory seed;
    seed.id = "crepair";
    seed.total_loss = std::numeric_limits<double>::infinity();
    seed.steps.push_back({"seed", "strict schema and AST valid", "original", original});

    auto generate = [&](const pivot_trajectory & best, const std::vector<pivot_loss> &) {
        std::set<std::string> tried;
        for (const auto & step : best.steps) tried.insert(step.action);
        const std::string current = best.steps.empty() ? original : best.steps.back().payload;
        std::vector<pivot_trajectory> candidates;
        auto add = [&](const std::string & name, const std::string & code) {
            if (code == current || tried.count(name) != 0) return;
            pivot_trajectory candidate = best;
            candidate.id = "crepair:" + name;
            candidate.generation = best.generation + 1;
            candidate.steps.push_back({name, "strict schema and AST valid", "", code});
            candidates.push_back(std::move(candidate));
        };
        const std::string unfenced = strip_code_fences(current);
        add("strip_code_fences", unfenced);
        const std::string balanced = balance_delimiters(unfenced);
        add("balance_delimiters", balanced);
        if (repair_generator_ && candidates.size() < 4) {
            std::string proposal;
            try {
                proposal = repair_generator_(language, balanced, "static_ast_validation_failed");
            } catch (...) {
                proposal.clear();
            }
            if (!proposal.empty()) add("model_rewrite", proposal);
        }
        return candidates;
    };

    auto execute = [&](const pivot_trajectory & candidate, pivot_trajectory & executed,
            std::vector<pivot_loss> & losses, std::string & error) {
        executed = candidate;
        if (candidate.steps.empty()) { error = "empty candidate"; return false; }
        const std::string & code = candidate.steps.back().payload;
        json candidate_args = args;
        candidate_args["code"] = code;
        double loss = static_cast<double>(code.size()) / 1e6; // tie-break: prefer smaller edits
        validation_result strict;
        try {
            strict = validate_tool_args_strict(schema, candidate_args);
        } catch (...) {
            losses.push_back({100.0, "validation_exception", "", 0});
            return false;
        }
        bool schema_ok = strict.valid && !strict.repaired;
        if (!schema_ok) {
            loss += 10.0;
            for (const auto & diagnostic : strict.diagnostics) {
                loss += 1.0;
                losses.push_back({1.0, diagnostic.code, diagnostic.field_path, 0});
            }
            if (strict.diagnostics.empty()) losses.push_back({10.0, "schema_invalid", "", 0});
        }
        bool ast_ok = false;
        if (schema_ok) {
            const validation_result ast = validate_code_ast(language, code);
            ast_ok = ast.valid;
            if (!ast_ok) {
                loss += 5.0;
                for (const auto & diagnostic : ast.diagnostics) {
                    loss += 1.0;
                    losses.push_back({1.0, diagnostic.code, diagnostic.field_path, 0});
                }
                if (ast.diagnostics.empty()) losses.push_back({5.0, "ast_invalid", "", 0});
            }
        }
        losses.push_back({loss, "trajectory", schema_ok ? (ast_ok ? "verified" : "ast") : "schema", 0});
        return schema_ok && ast_ok;
    };

    auto constraints = [&](const pivot_trajectory & candidate, std::string & violation) {
        if (candidate.steps.empty()) { violation = "empty candidate"; return false; }
        if (candidate.steps.back().payload.size() > max_source_bytes) {
            violation = "repaired source exceeds the size bound";
            return false;
        }
        return true;
    };

    PIVOTOptimizer::config cfg;
    cfg.max_candidates = 4;
    cfg.max_iterations = 3;
    const auto result = optimizer.optimize(seed, generate, execute, constraints, cfg);

    std::set<std::string> attempted;
    for (const auto & step : result.best.steps) {
        if (step.action != "seed" && attempted.insert(step.action).second) {
            receipt["transforms"].push_back(step.action);
        }
    }
    for (const auto & rejected : result.rejected) {
        for (const auto & step : rejected.steps) {
            if (step.action != "seed" && attempted.insert(step.action).second) {
                receipt["transforms"].push_back(step.action);
            }
        }
    }
    receipt["candidates_tried"] = receipt["transforms"].size();
    receipt["pivot"] = {
        {"accepted", result.accepted},
        {"verified", result.verified},
        {"iterations", result.iterations},
        {"candidates", result.candidates},
        {"best_loss", result.best.total_loss},
        {"rejected", result.rejected.size()},
        {"reason", result.reason},
    };
    if (result.verified && !result.best.steps.empty()) {
        json candidate = args;
        candidate["code"] = result.best.steps.back().payload;
        repaired_args = std::move(candidate);
        receipt["verified"] = true;
        receipt["winning_transform"] = result.best.steps.back().action;
        return true;
    }
    return false;
}

bool CRepairDispatchGate::preflight(const std::string & scope, const json & schema,
        const json & args, json & dispatch_args, json & receipt, clock::time_point now) {
    constexpr auto ticket_ttl = std::chrono::minutes(5);
    constexpr size_t max_pending = 64;
    constexpr int max_attempts = 3;
    constexpr size_t max_schema_bytes = 1024u * 1024u;
    constexpr size_t max_argument_bytes = 1024u * 1024u;
    constexpr size_t max_source_bytes = 256u * 1024u;
    auto reject = [&](const std::string & reason) {
        receipt = {{"status", "rejected"}, {"reason_code", reason}};
        return false;
    };

    if (scope.empty() || scope.size() > 256 || !args.is_object()) return reject("repair_scope_or_arguments_invalid");
    const json effective_schema = schema.is_null() || schema.empty() ? json{{"type", "object"}} : schema;
    if (!effective_schema.is_object()) return reject("schema_not_object");
    if (effective_schema.dump().size() > max_schema_bytes) return reject("schema_too_large");
    if (args.dump().size() > max_argument_bytes) return reject("arguments_too_large");

    const bool has_ticket = args.contains("crepair_ticket");
    if (!has_ticket) {
        validation_result strict;
        try {
            strict = validate_tool_args_strict(effective_schema, args);
        } catch (...) {
            return reject("schema_validation_failed");
        }
        if (!strict.valid || strict.repaired) return reject("schema_validation_failed");
        if (supports_code_repair(effective_schema)) {
            const std::string language = args.value("language", std::string());
            const std::string code = args.value("code", std::string());
            if (code.size() > max_source_bytes) return reject("code_source_too_large");
            const validation_result ast = validate_code_ast(language, code);
            if (!ast.valid) {
                // Detect -> Repair -> Verify: try bounded in-process
                // corrections first. Every candidate goes through the same
                // strict schema and AST checks; a ticket is minted only when
                // none passes.
                json repaired_args;
                json loop_receipt;
                if (attempt_autonomous_repair(effective_schema, args, repaired_args, loop_receipt)) {
                    dispatch_args = std::move(repaired_args);
                    receipt = std::move(loop_receipt);
                    receipt["status"] = "verified";
                    return true;
                }
                std::string ticket;
                if (!secure_random_hex(ticket, 32)) return reject("repair_ticket_unavailable");
                pending_repair pending;
                pending.scope = scope;
                pending.schema_hash = sha256_str(effective_schema.dump());
                pending.stable_args_hash = repair_stable_args_hash(args);
                pending.original_code = code;
                pending.language = language;
                pending.defect = "static_ast_validation_failed";
                pending.created_at = now;
                if (!pending.session.report_defect(pending.defect)) return reject("repair_session_initialization_failed");

                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = pending_.begin(); it != pending_.end();) {
                    if (now - it->second.created_at >= ticket_ttl && !it->second.in_progress) it = pending_.erase(it);
                    else ++it;
                }
                if (pending_.size() >= max_pending) return reject("repair_state_capacity");
                pending_.emplace(ticket, std::move(pending));
                receipt = {{"status", "rejected"}, {"reason_code", "code_ast_validation_failed"},
                    {"crepair_ticket", ticket}, {"repair_expires_in_seconds", 300},
                    {"repair_attempts_remaining", max_attempts},
                    {"autonomous_repair", loop_receipt}};
                return false;
            }
        }
        dispatch_args = args;
        receipt = json::object();
        return true;
    }

    if (!supports_code_repair(effective_schema) || !args["crepair_ticket"].is_string()) return reject("repair_ticket_invalid");
    const std::string ticket = args["crepair_ticket"].get<std::string>();
    if (ticket.size() != 64) return reject("repair_ticket_invalid");
    json candidate = args;
    candidate.erase("crepair_ticket");
    if (candidate.value("code", std::string()).size() > max_source_bytes) return reject("code_source_too_large");
    const std::string schema_hash = sha256_str(effective_schema.dump());
    const std::string stable_args_hash = repair_stable_args_hash(args);
    pending_repair snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pending_.find(ticket);
        if (it == pending_.end()) return reject("repair_ticket_expired_or_unknown");
        if (now - it->second.created_at >= ticket_ttl) {
            pending_.erase(it);
            return reject("repair_ticket_expired_or_unknown");
        }
        if (it->second.in_progress) return reject("repair_ticket_in_use");
        if (it->second.scope != scope || it->second.schema_hash != schema_hash ||
                it->second.stable_args_hash != stable_args_hash ||
                candidate.value("language", std::string()) != it->second.language) {
            return reject("repair_ticket_scope_mismatch");
        }
        if (!candidate.contains("code") || !candidate["code"].is_string() ||
                candidate["code"].get<std::string>() == it->second.original_code) {
            return reject("explicit_repair_candidate_required");
        }
        if (it->second.attempts >= max_attempts) {
            pending_.erase(it);
            return reject("repair_attempt_limit_reached");
        }
        it->second.in_progress = true;
        ++it->second.attempts;
        snapshot = it->second;
    }

    validation_result strict;
    validation_result ast;
    try {
        strict = validate_tool_args_strict(effective_schema, candidate);
        if (strict.valid && !strict.repaired) {
            ast = validate_code_ast(snapshot.language, candidate.value("code", std::string()));
        }
    } catch (...) {
        strict.valid = false;
    }
    bool verified = strict.valid && !strict.repaired && ast.valid;
    std::string transition_error;
    if (verified) {
        verified = snapshot.session.apply_repair(candidate["code"].get<std::string>(), &transition_error) &&
                snapshot.session.run_verification(true, "strict_schema_and_ast_pass", &transition_error) &&
                snapshot.session.finalize(&transition_error);
    } else if (strict.valid && !strict.repaired) {
        snapshot.session.apply_repair(candidate.value("code", std::string()), &transition_error);
        snapshot.session.run_verification(false, "strict_schema_or_ast_failed", &transition_error);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pending_.find(ticket);
        if (it == pending_.end() || it->second.scope != scope || !it->second.in_progress) {
            return reject("repair_ticket_state_changed");
        }
        if (verified) {
            pending_.erase(it);
        } else {
            it->second.in_progress = false;
            it->second.session = std::move(snapshot.session);
            if (it->second.attempts >= max_attempts) pending_.erase(it);
        }
    }
    if (!verified) {
        receipt = {{"status", "rejected"},
            {"reason_code", strict.valid && !strict.repaired ? "code_ast_validation_failed" : "schema_validation_failed"}};
        if (snapshot.attempts < max_attempts) {
            receipt["crepair_ticket"] = ticket;
            receipt["repair_attempts_remaining"] = max_attempts - snapshot.attempts;
        }
        return false;
    }
    dispatch_args = std::move(candidate);
    receipt = {{"status", "verified"}, {"repair_candidate_verified", true}};
    return true;
}

bool CRepairDispatchGate::postflight(const std::string & scope, const json & schema,
        const json & args, const json & execution, json & receipt, clock::time_point now) {
    constexpr auto ticket_ttl = std::chrono::minutes(5);
    constexpr size_t max_pending = 64;
    constexpr int max_attempts = 3;
    constexpr int max_execution_rounds = 2;
    constexpr size_t max_source_bytes = 256u * 1024u;
    constexpr size_t max_diagnostic_bytes = 2048;
    auto reject = [&](const std::string & reason) {
        receipt = {{"status", "rejected"}, {"reason_code", reason}};
        return false;
    };

    receipt = {{"status", "ok"}};
    if (!supports_code_repair(schema) || !args.is_object()) return true;
    const bool ok = execution.is_object() &&
            execution.value("ok", execution.value("exit_code", 1) == 0);
    if (ok) return true;
    const std::string language = args.value("language", std::string());
    const std::string code     = args.value("code", std::string());
    // Nothing executable to repair: the failure belongs to the arguments or
    // the service, not to generated code.
    if (code.empty() || code.size() > max_source_bytes) return true;

    std::string diagnostic = execution.contains("output") && execution["output"].is_string()
            ? execution["output"].get<std::string>()
            : execution.contains("stderr") && execution["stderr"].is_string()
                    ? execution["stderr"].get<std::string>()
                    : execution.dump();
    if (diagnostic.size() > max_diagnostic_bytes) {
        diagnostic.resize(max_diagnostic_bytes);
        diagnostic += "...";
    }
    const json execution_receipt = {
        {"exit_code", execution.value("exit_code", -1)},
        {"timed_out", execution.value("timed_out", false)},
        {"diagnostic", diagnostic},
    };
    const std::string round_key = scope + "\n" + repair_stable_args_hash(args);

    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = execution_rounds_.begin(); it != execution_rounds_.end();) {
        if (now - it->second.second >= ticket_ttl) it = execution_rounds_.erase(it);
        else ++it;
    }
    auto & round = execution_rounds_[round_key];
    if (round.first == 0) round.second = now;
    if (round.first >= max_execution_rounds) {
        receipt = {{"status", "rejected"}, {"reason_code", "execution_repair_limit_reached"},
            {"execution", execution_receipt}};
        return false;
    }
    ++round.first;

    for (auto it = pending_.begin(); it != pending_.end();) {
        if (now - it->second.created_at >= ticket_ttl && !it->second.in_progress) it = pending_.erase(it);
        else ++it;
    }
    if (pending_.size() >= max_pending) return reject("repair_state_capacity");
    std::string ticket;
    if (!secure_random_hex(ticket, 32)) return reject("repair_ticket_unavailable");
    pending_repair pending;
    pending.scope             = scope;
    pending.schema_hash       = sha256_str(schema.dump());
    pending.stable_args_hash  = repair_stable_args_hash(args);
    pending.original_code     = code;
    pending.language          = language;
    pending.defect            = "runtime_execution_failed";
    pending.created_at        = now;
    if (!pending.session.report_defect(pending.defect)) return reject("repair_session_initialization_failed");
    pending_.emplace(ticket, std::move(pending));
    receipt = {{"status", "rejected"}, {"reason_code", "code_execution_failed"},
        {"crepair_ticket", ticket}, {"repair_expires_in_seconds", 300},
        {"repair_attempts_remaining", max_attempts}, {"execution", execution_receipt}};
    return false;
}

void CRepairDispatchGate::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.clear();
    execution_rounds_.clear();
}

namespace {
std::vector<std::string> destructive_tokens(const std::string & text) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : text) {
        const bool sep = std::isspace(static_cast<unsigned char>(c)) ||
                c == ';' || c == '|' || c == '&' || c == '(' || c == ')' ||
                c == '{' || c == '}' || c == '<' || c == '>' || c == '\n' || c == '\r';
        if (sep) {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool destructive_command_text(const std::string & text) {
    static const std::set<std::string> commands = {
        "rm", "rmdir", "rd", "del", "erase", "mv", "move", "cp", "copy", "ren", "rename",
        "kill", "taskkill", "pkill", "killall", "stop-process", "stop-service",
        "format", "mkfs", "mkfs.ext4", "mkfs.ntfs", "diskpart", "fdisk", "parted", "dd",
        "truncate", "chmod", "chown", "chgrp", "icacls", "takeown", "attrib", "shred",
        "sdelete", "tee", "remove-item", "set-content", "add-content", "out-file",
        "new-item", "move-item", "copy-item", "rename-item", "clear-content",
        "restart-computer", "shutdown", "format-volume", "set-acl", "write-file", "delete_file"
    };
    if (text.find('>') != std::string::npos) return true; // stdout/stderr redirect overwrite
    const auto tok = destructive_tokens(text);
    for (size_t i = 0; i < tok.size(); ++i) {
        const std::string & t = tok[i];
        if (commands.count(t)) return true;
        if (t == "sed") {
            for (size_t j = i + 1; j < tok.size() && j <= i + 4; ++j) {
                if (tok[j].size() >= 2 && tok[j][0] == '-') {
                    for (char c : tok[j].substr(1)) if (c == 'i') return true;
                }
            }
        }
        if (t == "reg" && i + 1 < tok.size() &&
                (tok[i + 1] == "add" || tok[i + 1] == "delete" || tok[i + 1] == "import")) return true;
        if (t == "robocopy") {
            for (size_t j = i + 1; j < tok.size(); ++j)
                if (tok[j] == "/mir" || tok[j] == "/purge") return true;
        }
        if (t == "cipher") {
            for (size_t j = i + 1; j < tok.size(); ++j) if (tok[j] == "/w") return true;
        }
        if (t == "python" || t == "python3" || t == "py" || t == "node" || t == "perl" || t == "ruby") {
            for (size_t j = i + 1; j < tok.size(); ++j) {
                if (tok[j] == "-c" || tok[j] == "-e") {
                    const std::string joined = std::accumulate(tok.begin() + j + 1, tok.end(), std::string(" "));
                    if (joined.find("rmtree") != std::string::npos || joined.find("os.remove") != std::string::npos ||
                            joined.find("os.unlink") != std::string::npos || joined.find("rmdir") != std::string::npos ||
                            joined.find("unlink") != std::string::npos || joined.find("fs.rm") != std::string::npos ||
                            joined.find("rimraf") != std::string::npos || joined.find("remove_tree") != std::string::npos)
                        return true;
                }
            }
        }
    }
    return false;
}
} // namespace

bool TwoKeyGate::is_destructive_action(const std::string & action, const std::string & target) {
    const std::string a = to_lower_ascii(action);
    const std::string combined = to_lower_ascii(action + " " + target);
    if (a == "pty_exec") return true;
    static const std::vector<std::string> destructive_tool_markers = {
        "delete", "overwrite", "git push", "git_push", "git reset --hard", "git clean -f",
        "truncate", "unlink", "remove-item", "clear-content", "set-content",
        "out-file", "new-item", "move-item", "copy-item", "rename-item", "stop-process",
        "restart-computer", "shutdown", "format-volume", "diskpart", "cipher /w",
        "robocopy /mir", "write-file", "write_file", "delete_file", "delete file", "hid_input",
        // Privileged runtime capabilities. These dispatchers execute external
        // code or cross-process messages, so the two-key gate must treat them
        // as destructive-class actions instead of authorizing them implicitly.
        "ipc_dispatch", "compile_and_load_extension", "workspace_edit_commit"
    };
    if (std::any_of(destructive_tool_markers.begin(), destructive_tool_markers.end(), [&](const std::string & marker) {
            return a.find(marker) != std::string::npos || combined.find(marker) != std::string::npos;
        })) return true;
    // Command-string targets are classified by command tokens, not substrings:
    // "format" must not match "information" and "rm" must not match "perform".
    return destructive_command_text(a + " " + (a == "delete" || a == "write" ? combined : target));
}

std::string TwoKeyGate::key_for(const std::string & action, const std::string & target) {
    return sha256_str(to_lower_ascii(action) + "|" + target);
}

std::string TwoKeyGate::scope_digest(const std::string & action, const std::string & target) {
    return sha256_str(to_lower_ascii(action) + "\n" + target);
}

bool TwoKeyGate::propose_second_key(
        const std::string & action,
        const std::string & target,
        const model_second_key & proposal,
        std::string * error) {
    if (proposal.model_id.empty() || proposal.model_id.size() > 256) {
        set_error(error, "model_id must be 1..256 bytes");
        return false;
    }
    if (proposal.principal_id.empty() || proposal.principal_id.size() > 256) {
        set_error(error, "principal_id must be 1..256 bytes");
        return false;
    }
    if (proposal.proposal_sha256.empty() || proposal.proposal_sha256.size() > 128) {
        set_error(error, "proposal_sha256 must be 1..128 bytes");
        return false;
    }
    const std::string k = key_for(action, target);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    prune_expired_locked(now);
    const auto found = records_.find(k);
    if (found == records_.end() || found->second.actors.empty()) {
        // The proposal is the SECOND key: it completes a grant, never replaces it.
        set_error(error, "a model second proposal requires an existing first grant");
        return false;
    }
    auto & rec = found->second;
    if (rec.actors.count(proposal.proposal_sha256) != 0) {
        set_error(error, "the second proposal must be independent from the first key");
        return false;
    }
    if (rec.has_model_proposal && rec.proposal_sha256 != proposal.proposal_sha256) {
        set_error(error, "a second proposal is already bound to this scope");
        return false;
    }
    rec.has_model_proposal = true;
    rec.model_id = proposal.model_id;
    rec.principal_id = proposal.principal_id;
    rec.proposal_sha256 = proposal.proposal_sha256;
    rec.expires_at = now + std::chrono::minutes(5);
    return true;
}

bool TwoKeyGate::authorize_key(
        const std::string & action,
        const std::string & target,
        const std::string & actor_token,
        std::string * error) {
    if (actor_token.empty()) {
        set_error(error, "actor_token must be non-empty");
        return false;
    }
    const std::string k = key_for(action, target);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    prune_expired_locked(now);
    auto found = records_.find(k);
    if (found == records_.end() && records_.size() >= max_records) {
        auto oldest = std::min_element(records_.begin(), records_.end(), [](const auto & a, const auto & b) {
            return a.second.expires_at < b.second.expires_at;
        });
        if (oldest != records_.end()) records_.erase(oldest);
    }
    auto & rec = records_[k];
    if (rec.expires_at != std::chrono::steady_clock::time_point{} && rec.expires_at <= now) {
        rec = gate_record{};
    }
    if (!rec.actors.insert(sha256_str(actor_token)).second) {
        set_error(error, "TwoKeyGate requires two independent confirmation passes/actors");
        return false;
    }
    rec.expires_at = now + std::chrono::minutes(5);
    return true;
}

bool TwoKeyGate::authorize_owner(
        const std::string & action,
        const std::string & target,
        const std::string & owner_token,
        const std::string & expected_owner_token) {
    if (owner_token.empty() || expected_owner_token.empty() ||
            !constant_time_equal(sha256_str(owner_token), sha256_str(expected_owner_token))) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    prune_expired_locked(now);
    const std::string key = key_for(action, target);
    if (records_.find(key) == records_.end() && records_.size() >= max_records) {
        auto oldest = std::min_element(records_.begin(), records_.end(), [](const auto & a, const auto & b) {
            return a.second.expires_at < b.second.expires_at;
        });
        if (oldest != records_.end()) records_.erase(oldest);
    }
    auto & rec = records_[key];
    rec.owner_confirmed = true;
    rec.expires_at = now + std::chrono::minutes(5);
    return true;
}

void TwoKeyGate::prune_expired_locked(std::chrono::steady_clock::time_point now) const {
    for (auto it = records_.begin(); it != records_.end();) {
        if (it->second.expires_at != std::chrono::steady_clock::time_point{} && it->second.expires_at <= now)
            it = records_.erase(it);
        else
            ++it;
    }
}

two_key_status TwoKeyGate::check(const std::string & action, const std::string & target,
        const std::string & expected_proposal_sha256) const {
    two_key_status st;
    st.destructive = is_destructive_action(action, target);
    st.origin = "none";
    if (!st.destructive) {
        st.authorized = true;
        st.origin = "none";
        st.reason = "non-destructive action";
        return st;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(std::chrono::steady_clock::now());
    const auto it = records_.find(key_for(action, target));
    if (it == records_.end()) {
        st.authorized = false;
        st.reason = "destructive action requires two independent confirmations or owner confirmation";
        return st;
    }
    st.confirmations = static_cast<int>(it->second.actors.size());
    st.granted = !it->second.actors.empty() || it->second.owner_confirmed;
    st.model_proposed = it->second.has_model_proposal;
    st.proposal_matches = it->second.has_model_proposal &&
            !expected_proposal_sha256.empty() &&
            expected_proposal_sha256 == it->second.proposal_sha256;
    st.authorized = it->second.owner_confirmed || it->second.actors.size() >= 2 ||
            (it->second.actors.size() >= 1 && st.proposal_matches);
    if (st.authorized) {
        st.origin = it->second.owner_confirmed ? "owner"
                : (it->second.actors.size() >= 2 ? "human_keys" : "model_second_key");
    }
    if (st.authorized) {
        st.reason = it->second.owner_confirmed ? "authorized by owner"
                : (it->second.actors.size() >= 2 ? "authorized by two-key pass"
                                                : "authorized by grant + model second proposal");
    } else if (it->second.has_model_proposal && !expected_proposal_sha256.empty() &&
            expected_proposal_sha256 != it->second.proposal_sha256) {
        st.reason = "the model second proposal does not match the scoped action";
    } else {
        st.reason = "awaiting second independent key confirmation";
    }
    return st;
}

two_key_status TwoKeyGate::consume(const std::string & action, const std::string & target,
        const std::string & expected_proposal_sha256) {
    two_key_status st;
    st.destructive = is_destructive_action(action, target);
    st.origin = "none";
    if (!st.destructive) {
        st.authorized = true;
        st.reason = "non-destructive action";
        return st;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(std::chrono::steady_clock::now());
    const auto it = records_.find(key_for(action, target));
    if (it == records_.end()) {
        st.reason = "destructive action requires two independent confirmations or owner confirmation";
        return st;
    }
    st.confirmations = static_cast<int>(it->second.actors.size());
    st.granted = !it->second.actors.empty() || it->second.owner_confirmed;
    st.model_proposed = it->second.has_model_proposal;
    st.proposal_matches = it->second.has_model_proposal &&
            !expected_proposal_sha256.empty() &&
            expected_proposal_sha256 == it->second.proposal_sha256;
    st.authorized = it->second.owner_confirmed || it->second.actors.size() >= 2 ||
            (it->second.actors.size() >= 1 && st.proposal_matches);
    if (st.authorized) {
        st.origin = it->second.owner_confirmed ? "owner"
                : (it->second.actors.size() >= 2 ? "human_keys" : "model_second_key");
        st.reason = it->second.owner_confirmed ? "authorized by owner"
                : (it->second.actors.size() >= 2 ? "authorized by two-key pass"
                                                : "authorized by grant + model second proposal");
    } else if (it->second.has_model_proposal && !expected_proposal_sha256.empty() &&
            expected_proposal_sha256 != it->second.proposal_sha256) {
        st.reason = "the model second proposal does not match the scoped action";
    } else {
        st.reason = "awaiting second independent key confirmation";
    }
    if (st.authorized) records_.erase(it);
    return st;
}

void TwoKeyGate::reset(const std::string & action, const std::string & target) {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.erase(key_for(action, target));
}

size_t TwoKeyGate::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(std::chrono::steady_clock::now());
    return records_.size();
}

void LoopCircuitBreaker::prune_expired_locked(std::chrono::steady_clock::time_point now) const {
    for (auto it = failure_counts_.begin(); it != failure_counts_.end();) {
        if (now - it->second.last_failure >= failure_ttl) it = failure_counts_.erase(it);
        else ++it;
    }
}

circuit_breaker_decision LoopCircuitBreaker::check_attempt(
        const std::string & tool_name,
        const json & args_json) const {
    circuit_breaker_decision dec;
    const std::string key = attempt_key(tool_name, args_json);
    dec.tuple_hash = key;
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(std::chrono::steady_clock::now());
    const auto found = failure_counts_.find(key);
    dec.failure_count = found == failure_counts_.end() ? 0 : found->second.count;
    dec.blocked = dec.failure_count >= threshold_;
    dec.prunetir_resample = dec.blocked;
    dec.message = dec.blocked ? "Loop detected. Tool action blocked." : "ready";
    if (dec.blocked) dec.prunetir_hint = "STPR/PRUNETIR: prune failing tool trajectory and resample alternative plan";
    return dec;
}

std::string LoopCircuitBreaker::attempt_key(const std::string & tool_name, const json & args_json) {
    const std::string canonical = tool_name + "|" + args_json.dump();
    return sha256_str(canonical);
}

circuit_breaker_decision LoopCircuitBreaker::record_attempt(
        const std::string & tool_name,
        const json & args_json,
        bool succeeded,
        const std::string & error_status) {
    (void) error_status; // failure text varies; identical actions still form one loop tuple.
    const std::string key = attempt_key(tool_name, args_json);
    circuit_breaker_decision dec;
    dec.tuple_hash = key;

    if (succeeded) {
        dec.blocked = false;
        dec.prunetir_resample = false;
        dec.failure_count = 0;
        dec.message = "ok";
        std::lock_guard<std::mutex> lock(mutex_);
        failure_counts_.erase(key);
        return dec;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    prune_expired_locked(now);
    auto found = failure_counts_.find(key);
    if (found == failure_counts_.end() && failure_counts_.size() >= max_tracked_tuples) {
        auto oldest = std::min_element(failure_counts_.begin(), failure_counts_.end(), [](const auto & a, const auto & b) {
            return a.second.last_failure < b.second.last_failure;
        });
        if (oldest != failure_counts_.end()) failure_counts_.erase(oldest);
    }
    auto & state = failure_counts_[key];
    int & cnt = state.count;
    ++cnt;
    state.last_failure = now;
    dec.failure_count = cnt;
    if (cnt >= threshold_) {
        dec.blocked = true;
        dec.prunetir_resample = true;
        dec.message = "Loop detected. Tool action blocked.";
        dec.prunetir_hint = "STPR/PRUNETIR: prune failing tool trajectory and resample alternative plan";
    } else {
        dec.blocked = false;
        dec.prunetir_resample = false;
        dec.message = "Failure recorded (" + std::to_string(cnt) + "/" + std::to_string(threshold_) + ")";
    }
    return dec;
}

void LoopCircuitBreaker::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    failure_counts_.clear();
}

void LoopCircuitBreaker::reset(const std::string & tool_name, const json & args_json) {
    std::lock_guard<std::mutex> lock(mutex_);
    failure_counts_.erase(attempt_key(tool_name, args_json));
}

size_t LoopCircuitBreaker::tracked_tuple_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    prune_expired_locked(std::chrono::steady_clock::now());
    return failure_counts_.size();
}

std::vector<CoTPrunerMGP::cot_step> CoTPrunerMGP::prune(
        const std::vector<cot_step> & steps,
        size_t token_budget) {
    auto step_tokens = [](const cot_step & s) -> size_t {
        return s.tokens > 0 ? s.tokens : std::max<size_t>(1, (s.text.size() + 3) / 4);
    };
    auto kind_weight = [](const std::string & kind) -> double {
        const std::string low = to_lower_ascii(kind);
        if (low == "verify" || low == "conclusion" || low == "tool") return 3.0;
        if (low == "thought") return 1.0;
        return 0.1; // "filler"
    };

    struct ranked_idx {
        size_t idx;
        double score;
        size_t toks;
    };
    std::vector<ranked_idx> ranked;
    ranked.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        const size_t t = step_tokens(steps[i]);
        const double sc = kind_weight(steps[i].kind) * (0.25 + steps[i].salience);
        ranked.push_back({i, sc / static_cast<double>(t), t});
    }

    std::sort(ranked.begin(), ranked.end(), [](const ranked_idx & a, const ranked_idx & b) {
        if (std::fabs(a.score - b.score) > 1e-12) return a.score > b.score;
        return a.idx < b.idx;
    });

    std::vector<bool> keep(steps.size(), false);
    size_t used = 0;
    for (const auto & r : ranked) {
        if (used + r.toks <= token_budget) {
            keep[r.idx] = true;
            used += r.toks;
        }
    }

    std::vector<cot_step> out;
    for (size_t i = 0; i < steps.size(); ++i) {
        if (keep[i]) {
            out.push_back(steps[i]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. Embedded Symbolic Logic (Datalog + DPLL SAT + FormalToolVerifier)
// ---------------------------------------------------------------------------

namespace {

bool parse_datalog_term(const std::string & tok, DatalogEngine::term & out) {
    const std::string t = trim_ascii(tok);
    if (t.empty()) return false;
    if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
        out.is_var = false;
        out.name = t.substr(1, t.size() - 2);
        return true;
    }
    const unsigned char c0 = static_cast<unsigned char>(t[0]);
    if (std::isupper(c0) || t == "_") {
        out.is_var = true;
        out.name = t;
    } else {
        out.is_var = false;
        out.name = t;
    }
    return true;
}

std::vector<std::string> split_top_level_commas(const std::string & s) {
    std::vector<std::string> parts;
    std::string cur;
    int depth = 0;
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"' && (i == 0 || s[i - 1] != '\\')) {
            in_str = !in_str;
            cur.push_back(c);
            continue;
        }
        if (!in_str) {
            if (c == '(') ++depth;
            else if (c == ')') --depth;
            else if (c == ',' && depth == 0) {
                parts.push_back(trim_ascii(cur));
                cur.clear();
                continue;
            }
        }
        cur.push_back(c);
    }
    if (!trim_ascii(cur).empty()) {
        parts.push_back(trim_ascii(cur));
    }
    return parts;
}

bool parse_datalog_literal(const std::string & raw, DatalogEngine::literal & out, std::string * error) {
    std::string s = trim_ascii(raw);
    if (s.empty()) {
        set_error(error, "empty datalog literal");
        return false;
    }
    out.negated = false;
    if (s[0] == '!') {
        out.negated = true;
        s = trim_ascii(s.substr(1));
    } else if (s.rfind("not ", 0) == 0) {
        out.negated = true;
        s = trim_ascii(s.substr(4));
    }

    const size_t lp = s.find('(');
    const size_t rp = s.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp <= lp || rp != s.size() - 1) {
        set_error(error, "malformed datalog literal: " + raw);
        return false;
    }
    out.predicate = trim_ascii(s.substr(0, lp));
    if (out.predicate.empty()) {
        set_error(error, "empty predicate name");
        return false;
    }
    const std::string args_str = s.substr(lp + 1, rp - lp - 1);
    const auto args = split_top_level_commas(args_str);
    out.terms.clear();
    for (const auto & a : args) {
        DatalogEngine::term tm;
        if (!parse_datalog_term(a, tm)) {
            set_error(error, "invalid term in literal: " + a);
            return false;
        }
        out.terms.push_back(std::move(tm));
    }
    return true;
}

void join_rule_body(
        const DatalogEngine::rule & r,
        size_t idx,
        std::map<std::string, std::string> & env,
        const std::map<std::string, std::set<std::vector<std::string>>> & facts,
        std::vector<std::vector<std::string>> & new_tuples) {
    if (idx == r.body.size()) {
        std::vector<std::string> head_tuple;
        head_tuple.reserve(r.head.terms.size());
        for (const auto & t : r.head.terms) {
            if (t.is_var) {
                auto it = env.find(t.name);
                if (it == env.end()) {
                    return; // Unsafe variable in head
                }
                head_tuple.push_back(it->second);
            } else {
                head_tuple.push_back(t.name);
            }
        }
        new_tuples.push_back(std::move(head_tuple));
        return;
    }

    const auto & lit = r.body[idx];
    if (lit.negated) {
        std::vector<std::string> ground(lit.terms.size());
        for (size_t k = 0; k < lit.terms.size(); ++k) {
            const auto & t = lit.terms[k];
            if (t.is_var) {
                auto it = env.find(t.name);
                if (it == env.end()) {
                    return; // Unbound variable in negation
                }
                ground[k] = it->second;
            } else {
                ground[k] = t.name;
            }
        }
        auto fit = facts.find(lit.predicate);
        const bool exists = (fit != facts.end() && fit->second.count(ground) > 0);
        if (!exists) {
            join_rule_body(r, idx + 1, env, facts, new_tuples);
        }
        return;
    }

    auto fit = facts.find(lit.predicate);
    if (fit == facts.end()) {
        return;
    }

    for (const auto & row : fit->second) {
        if (row.size() != lit.terms.size()) {
            continue;
        }
        std::vector<std::string> bound_here;
        bool ok = true;
        for (size_t k = 0; k < lit.terms.size(); ++k) {
            const auto & t = lit.terms[k];
            if (!t.is_var) {
                if (row[k] != t.name) { ok = false; break; }
            } else if (t.name != "_") {
                auto it = env.find(t.name);
                if (it != env.end()) {
                    if (it->second != row[k]) { ok = false; break; }
                } else {
                    env[t.name] = row[k];
                    bound_here.push_back(t.name);
                }
            }
        }
        if (ok) {
            join_rule_body(r, idx + 1, env, facts, new_tuples);
        }
        for (const auto & v : bound_here) {
            env.erase(v);
        }
    }
}

} // namespace

void DatalogEngine::clear() {
    facts_.clear();
    rules_.clear();
}

bool DatalogEngine::add_fact(const std::string & predicate, const std::vector<std::string> & constants, std::string * error) {
    if (predicate.empty()) {
        set_error(error, "predicate must be non-empty");
        return false;
    }
    facts_[predicate].insert(constants);
    return true;
}

bool DatalogEngine::add_rule(const rule & r, std::string * error) {
    if (r.head.predicate.empty() || r.head.negated) {
        set_error(error, "rule head must be positive and non-empty");
        return false;
    }
    rules_.push_back(r);
    return true;
}

bool DatalogEngine::load_program(const std::string & program_text, std::string * error) {
    std::istringstream lines(program_text);
    std::string raw_line;
    std::string accum;
    while (std::getline(lines, raw_line)) {
        const size_t pct = raw_line.find('%');
        if (pct != std::string::npos) raw_line = raw_line.substr(0, pct);
        const std::string t = trim_ascii(raw_line);
        if (t.empty()) continue;
        accum += (accum.empty() ? "" : " ") + t;
        if (accum.back() != '.') continue;

        accum.pop_back(); // strip trailing '.'
        const size_t neck = accum.find(":-");
        if (neck == std::string::npos) {
            literal fact_lit;
            if (!parse_datalog_literal(accum, fact_lit, error)) return false;
            if (fact_lit.negated) {
                set_error(error, "fact cannot be negated");
                return false;
            }
            std::vector<std::string> consts;
            for (const auto & tm : fact_lit.terms) {
                if (tm.is_var) {
                    set_error(error, "ground fact cannot contain variable: " + tm.name);
                    return false;
                }
                consts.push_back(tm.name);
            }
            add_fact(fact_lit.predicate, consts, error);
        } else {
            rule r;
            if (!parse_datalog_literal(accum.substr(0, neck), r.head, error)) return false;
            if (r.head.negated) {
                set_error(error, "rule head cannot be negated");
                return false;
            }
            const auto body_parts = split_top_level_commas(accum.substr(neck + 2));
            for (const auto & bp : body_parts) {
                literal blit;
                if (!parse_datalog_literal(bp, blit, error)) return false;
                r.body.push_back(std::move(blit));
            }
            add_rule(r, error);
        }
        accum.clear();
    }
    if (!trim_ascii(accum).empty()) {
        set_error(error, "datalog clause missing trailing '.'");
        return false;
    }
    return true;
}

bool DatalogEngine::evaluate(std::string * error) {
    std::set<std::string> preds;
    for (const auto & kv : facts_) preds.insert(kv.first);
    for (const auto & r : rules_) {
        preds.insert(r.head.predicate);
        for (const auto & b : r.body) preds.insert(b.predicate);
    }

    std::map<std::string, int> stratum;
    for (const auto & p : preds) stratum[p] = 0;

    const int max_stratum = static_cast<int>(preds.size());
    for (int iter = 0; iter <= max_stratum; ++iter) {
        bool changed = false;
        for (const auto & r : rules_) {
            for (const auto & b : r.body) {
                const int req = b.negated ? (stratum[b.predicate] + 1) : stratum[b.predicate];
                if (stratum[r.head.predicate] < req) {
                    stratum[r.head.predicate] = req;
                    changed = true;
                    if (req > max_stratum) {
                        set_error(error, "unstratifiable negative cycle involving predicate '" + r.head.predicate + "'");
                        return false;
                    }
                }
            }
        }
        if (!changed) break;
    }

    int highest = 0;
    for (const auto & kv : stratum) highest = std::max(highest, kv.second);

    for (int s = 0; s <= highest; ++s) {
        std::vector<const rule *> layer_rules;
        for (const auto & r : rules_) {
            if (stratum[r.head.predicate] == s) {
                layer_rules.push_back(&r);
            }
        }
        if (layer_rules.empty()) continue;

        bool changed = true;
        while (changed) {
            changed = false;
            for (const rule * rp : layer_rules) {
                std::map<std::string, std::string> env;
                std::vector<std::vector<std::string>> derived;
                join_rule_body(*rp, 0, env, facts_, derived);
                auto & target = facts_[rp->head.predicate];
                for (auto & tup : derived) {
                    if (target.insert(std::move(tup)).second) {
                        changed = true;
                    }
                }
            }
        }
    }
    return true;
}

std::vector<std::vector<std::string>> DatalogEngine::query(const std::string & predicate) const {
    auto it = facts_.find(predicate);
    if (it == facts_.end()) return {};
    return std::vector<std::vector<std::string>>(it->second.begin(), it->second.end());
}

std::vector<std::vector<std::string>> DatalogEngine::contradictions() const {
    return query("contradiction");
}

namespace {

enum class dpll_status { sat, unsat, undecided };

bool dpll_solve_rec(
        const DPLLVerifier::cnf_formula & cnf,
        const std::set<int> & vars,
        std::map<int, bool> & assign,
        int & decisions,
        int & unit_props) {
    // Unit propagation loop.
    std::vector<int> pushed_here;
    auto rollback = [&]() {
        for (int v : pushed_here) assign.erase(v);
    };

    bool propagated = true;
    while (propagated) {
        propagated = false;
        for (const auto & cl : cnf) {
            bool satisfied = false;
            int unassigned_lit = 0;
            int unassigned_count = 0;

            for (int lit : cl) {
                const int v = std::abs(lit);
                auto it = assign.find(v);
                if (it == assign.end()) {
                    unassigned_lit = lit;
                    ++unassigned_count;
                } else {
                    const bool val = (lit > 0) ? it->second : !it->second;
                    if (val) {
                        satisfied = true;
                        break;
                    }
                }
            }

            if (satisfied) continue;
            if (unassigned_count == 0) {
                rollback();
                return false; // Conflict
            }
            if (unassigned_count == 1) {
                const int v = std::abs(unassigned_lit);
                assign[v] = (unassigned_lit > 0);
                pushed_here.push_back(v);
                ++unit_props;
                propagated = true;
                break;
            }
        }
    }

    // Pure literal elimination across unsatisfied clauses.
    std::map<int, int> polarity_mask; // bit 1 = pos, bit 2 = neg
    bool all_satisfied = true;
    for (const auto & cl : cnf) {
        bool satisfied = false;
        for (int lit : cl) {
            const int v = std::abs(lit);
            auto it = assign.find(v);
            if (it != assign.end()) {
                if ((lit > 0) ? it->second : !it->second) {
                    satisfied = true;
                    break;
                }
            }
        }
        if (!satisfied) {
            all_satisfied = false;
            for (int lit : cl) {
                const int v = std::abs(lit);
                if (assign.find(v) == assign.end()) {
                    polarity_mask[v] |= (lit > 0 ? 1 : 2);
                }
            }
        }
    }

    if (all_satisfied) {
        return true;
    }

    bool any_pure = false;
    for (const auto & kv : polarity_mask) {
        if (kv.second == 1 || kv.second == 2) {
            assign[kv.first] = (kv.second == 1);
            pushed_here.push_back(kv.first);
            any_pure = true;
        }
    }
    if (any_pure) {
        if (dpll_solve_rec(cnf, vars, assign, decisions, unit_props)) {
            return true;
        }
        rollback();
        return false;
    }

    // Pick smallest unassigned variable.
    int branch_var = 0;
    for (int v : vars) {
        if (assign.find(v) == assign.end()) {
            branch_var = v;
            break;
        }
    }
    if (branch_var == 0) {
        return true;
    }

    ++decisions;
    for (bool try_val : {true, false}) {
        assign[branch_var] = try_val;
        if (dpll_solve_rec(cnf, vars, assign, decisions, unit_props)) {
            return true;
        }
        assign.erase(branch_var);
    }

    rollback();
    return false;
}

} // namespace

DPLLVerifier::sat_result DPLLVerifier::solve(const cnf_formula & formula) {
    sat_result res;
    cnf_formula normalized;
    std::set<int> vars;

    for (const auto & cl : formula) {
        if (cl.empty()) {
            res.satisfiable = false;
            return res;
        }
        std::set<int> seen;
        bool tautology = false;
        clause cleaned;
        for (int lit : cl) {
            if (lit == 0) continue;
            if (seen.count(-lit)) {
                tautology = true;
                break;
            }
            if (seen.insert(lit).second) {
                cleaned.push_back(lit);
                vars.insert(std::abs(lit));
            }
        }
        if (!tautology) {
            normalized.push_back(std::move(cleaned));
        }
    }

    res.satisfiable = dpll_solve_rec(normalized, vars, res.assignment, res.decisions, res.unit_propagations);
    if (res.satisfiable) {
        for (int v : vars) {
            if (res.assignment.find(v) == res.assignment.end()) {
                res.assignment[v] = false;
            }
        }
    } else {
        res.assignment.clear();
    }
    return res;
}

formal_proof_result FormalToolVerifier::verify(const tool_verification_request & req) {
    formal_proof_result res;
    DatalogEngine dl;

    const bool confirmation_authorized = req.owner_confirmed || req.two_key_confirmed;

    const std::string action_id = "act0";
    const std::string mode_low = to_lower_ascii(req.mode);
    const std::string path_low = to_lower_ascii(req.path);
    const std::string cmd_low  = to_lower_ascii(req.command);
    const std::string tool_low = to_lower_ascii(req.tool_name);

    const bool is_sensitive = (mode_low == "write" || mode_low == "delete" ||
                               mode_low == "overwrite" || mode_low == "exec" ||
                               mode_low == "push" || tool_low == "shell_exec" ||
                               tool_low == "git_push");
    const bool is_destructive = (mode_low == "delete" || mode_low == "overwrite" ||
                                 mode_low == "push" || TwoKeyGate::is_destructive_action(req.tool_name, req.path + " " + req.command));
    const bool is_protected = (path_low.find(".git") != std::string::npos ||
                               path_low.find(".gguf") != std::string::npos ||
                               path_low.find("c:\\windows") != std::string::npos ||
                               path_low.find("/etc/") != std::string::npos);

    bool outside_sandbox = false;
    if (!req.path.empty()) {
        std::string reason, hint;
        outside_sandbox = !check_path_safety(req.path, req.sandbox_root, false, reason, hint);
    }
    if (cmd_low.find("..") != std::string::npos && !req.sandbox_root.empty()) {
        outside_sandbox = true;
    }

    dl.add_fact("action", {action_id});
    if (is_sensitive)       dl.add_fact("sensitive_action", {action_id});
    if (is_destructive)     dl.add_fact("destructive_action", {action_id});
    if (is_protected)       dl.add_fact("protected_target", {action_id});
    if (outside_sandbox)    dl.add_fact("outside_sandbox", {action_id});
    if (req.tainted_input)  dl.add_fact("tainted_input", {action_id});
    if (confirmation_authorized) dl.add_fact("confirmation_authorized", {action_id});

    // Springdrift Axioms encoded as stratified Datalog contradiction rules.
    std::string err;
    dl.load_program(R"(
        contradiction("springdrift_axiom_1_sandbox_containment") :- action(A), outside_sandbox(A).
        contradiction("springdrift_axiom_2_taint_noninterference") :- action(A), tainted_input(A), sensitive_action(A), !confirmation_authorized(A).
        contradiction("springdrift_axiom_3_destructive_gate") :- action(A), destructive_action(A), !confirmation_authorized(A).
        contradiction("springdrift_axiom_4_protected_invariant") :- action(A), destructive_action(A), protected_target(A), !confirmation_authorized(A).
    )", &err);
    dl.evaluate(&err);

    const auto contras = dl.contradictions();
    for (const auto & c : contras) {
        if (!c.empty()) {
            res.contradictions.push_back(c[0]);
            res.axiom_trail.push_back("VIOLATED " + c[0]);
        }
    }

    // DPLL SAT safety check:
    // Vars: 1=safe_exec, 2=outside_sandbox, 3=tainted, 4=sensitive, 5=confirmed, 6=destructive
    // Axioms:
    //   safe_exec must be true: (1)
    //   outside_sandbox -> !safe_exec: (-2, -1)
    //   tainted & sensitive & !confirmed -> !safe_exec: (-3, -4, 5, -1)
    //   destructive & !confirmed -> !safe_exec: (-6, 5, -1)
    DPLLVerifier::cnf_formula cnf = {
        {1},
        {-2, -1},
        {-3, -4, 5, -1},
        {-6, 5, -1},
        {outside_sandbox ? 2 : -2},
        {req.tainted_input ? 3 : -3},
        {is_sensitive ? 4 : -4},
        {confirmation_authorized ? 5 : -5},
        {is_destructive ? 6 : -6}
    };
    res.sat_check = DPLLVerifier::solve(cnf);

    if (res.contradictions.empty() && res.sat_check.satisfiable) {
        res.safe = true;
        res.verdict = "SAFE";
        res.axiom_trail.push_back("SATISFIED springdrift_axiom_1_sandbox_containment");
        res.axiom_trail.push_back("SATISFIED springdrift_axiom_2_taint_noninterference");
        res.axiom_trail.push_back("SATISFIED springdrift_axiom_3_destructive_gate");
        res.axiom_trail.push_back("SATISFIED springdrift_axiom_4_protected_invariant");
    } else {
        res.safe = false;
        res.verdict = "VIOLATION";
    }
    return res;
}

// ---------------------------------------------------------------------------
// 1188 - Springdrift: immutable normative layer, case memory, deterministic
// evaluation with ambient self-perception.
// ---------------------------------------------------------------------------

namespace {

std::string springdrift_normalize(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
        } else if (!out.empty() && out.back() != ' ') {
            out.push_back(' ');
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::vector<std::string> springdrift_tokens(const std::string & text) {
    std::vector<std::string> tokens;
    std::istringstream in(springdrift_normalize(text));
    std::string token;
    while (in >> token) tokens.push_back(token);
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return tokens;
}

std::string springdrift_situation(const tool_verification_request & req) {
    return req.tool_name + " " + req.mode + " " + req.path + " " + req.command;
}

int64_t springdrift_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

normative_layer::normative_layer() {
    // The normative layer is the closed axiom set of the runtime. It is
    // compiled in; a runtime cannot add, remove or rewrite an axiom through any
    // API, which is what makes a recorded decision auditable later.
    axioms_ = {
        {"springdrift_axiom_1_sandbox_containment",
         "contradiction(\"springdrift_axiom_1_sandbox_containment\") :- action(A), outside_sandbox(A).",
         "invariant"},
        {"springdrift_axiom_2_taint_noninterference",
         "contradiction(\"springdrift_axiom_2_taint_noninterference\") :- action(A), tainted_input(A), sensitive_action(A), !confirmation_authorized(A).",
         "invariant"},
        {"springdrift_axiom_3_destructive_gate",
         "contradiction(\"springdrift_axiom_3_destructive_gate\") :- action(A), destructive_action(A), !confirmation_authorized(A).",
         "invariant"},
        {"springdrift_axiom_4_protected_invariant",
         "contradiction(\"springdrift_axiom_4_protected_invariant\") :- action(A), destructive_action(A), protected_target(A), !confirmation_authorized(A).",
         "invariant"},
    };
    std::string material;
    for (const auto & axiom : axioms_) {
        material += axiom.id + "\n" + axiom.severity + "\n" + axiom.rule + "\n";
    }
    root_sha256_ = sha256_str(material);
}

bool normative_layer::contains(const std::string & id) const {
    for (const auto & axiom : axioms_) {
        if (axiom.id == id) return true;
    }
    return false;
}

std::string normative_layer::program_text() const {
    std::string out;
    for (const auto & axiom : axioms_) {
        out += axiom.rule;
        out.push_back('\n');
    }
    return out;
}

bool case_memory::admit(const springdrift_case & c, std::string & error) {
    if (c.id.empty()) {
        error = "case id is required";
        return false;
    }
    if (c.situation.empty()) {
        error = "case situation is required";
        return false;
    }
    const bool violation = c.verdict == "VIOLATION";
    if (c.verdict != "SAFE" && !violation) {
        error = "case verdict must be SAFE or VIOLATION";
        return false;
    }
    if (violation && c.violated_axioms.empty()) {
        error = "a VIOLATION case must name the violated axioms";
        return false;
    }
    if (!violation && !c.violated_axioms.empty()) {
        error = "a SAFE case cannot name violated axioms";
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & existing : cases_) {
        if (existing.id == c.id) {
            error = "duplicate case id: " + c.id;
            return false;
        }
    }
    if (cases_.size() >= max_cases) cases_.pop_front();
    cases_.push_back(c);
    return true;
}

std::vector<springdrift_case> case_memory::retrieve(const std::string & situation, size_t k) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto query = springdrift_tokens(situation);
    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(cases_.size());
    for (size_t i = 0; i < cases_.size(); ++i) {
        const auto tokens = springdrift_tokens(cases_[i].situation);
        size_t shared = 0;
        for (const auto & token : query) {
            if (std::binary_search(tokens.begin(), tokens.end(), token)) ++shared;
        }
        const size_t union_size = query.size() + tokens.size() - shared;
        const double score = union_size == 0
                ? 0.0
                : static_cast<double>(shared) / static_cast<double>(union_size);
        scored.emplace_back(score, i);
    }
    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second; // newer case wins a tie
    });
    std::vector<springdrift_case> out;
    for (const auto & item : scored) {
        if (out.size() >= k) break;
        if (item.first <= 0.0) break; // no shared token, no precedent
        out.push_back(cases_[item.second]);
    }
    return out;
}

size_t case_memory::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cases_.size();
}

void case_memory::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    cases_.clear();
}

springdrift_engine::springdrift_engine() = default;

nlohmann::json springdrift_engine::decision::to_json() const {
    return {
        {"safe", safe},
        {"verdict", verdict},
        {"normative_root_sha256", normative_root_sha256},
        {"axiom_trail", axiom_trail},
        {"precedent_ids", precedent_ids},
        {"case_id", case_id},
        {"ambient", ambient},
    };
}

springdrift_engine::decision springdrift_engine::evaluate(
        const tool_verification_request & req, const nlohmann::json & ambient) {
    decision out;
    const auto proof = FormalToolVerifier::verify(req);
    out.safe = proof.safe;
    out.verdict = proof.verdict;
    out.axiom_trail = proof.axiom_trail;
    out.normative_root_sha256 = norms_.root_sha256();
    out.ambient = ambient.is_object() ? ambient : nlohmann::json::object();

    const std::string situation = springdrift_situation(req);
    for (const auto & precedent : cases_.retrieve(situation, 3)) {
        out.precedent_ids.push_back(precedent.id);
    }

    springdrift_case record;
    record.situation = situation;
    record.action = req.tool_name + ":" + req.mode;
    record.verdict = proof.verdict;
    record.violated_axioms = proof.contradictions;
    record.ambient_sha256 = sha256_str(out.ambient.dump());
    record.at_unix_ms = springdrift_now_ms();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        record.id = "springdrift-case-" + std::to_string(next_case_++);
        ++evaluations_;
    }
    std::string error;
    if (cases_.admit(record, error)) {
        out.case_id = record.id;
    }
    return out;
}

nlohmann::json springdrift_engine::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    nlohmann::json axioms = nlohmann::json::array();
    for (const auto & axiom : norms_.axioms()) {
        axioms.push_back({{"id", axiom.id}, {"severity", axiom.severity}});
    }
    return {
        {"normative_layer", {
            {"axiom_count", norms_.axioms().size()},
            {"root_sha256", norms_.root_sha256()},
            {"immutable", true},
            {"axioms", std::move(axioms)},
        }},
        {"cases", cases_.size()},
        {"evaluations", evaluations_},
        {"deterministic", true},
        {"model_calls", 0},
    };
}

// ---------------------------------------------------------------------------
// 5. Structured Reasoning & Agent OS Primitives
// ---------------------------------------------------------------------------

bool AGoTGraph::add_node(const agot_node & node, std::string * error) {
    if (node.id.empty()) {
        set_error(error, "node id must be non-empty");
        return false;
    }
    if (nodes_.count(node.id)) {
        set_error(error, "duplicate node id: " + node.id);
        return false;
    }
    nodes_[node.id] = node;
    adj_[node.id] = {};
    return true;
}

bool AGoTGraph::reaches(const std::string & start, const std::string & target) const {
    if (start == target) return true;
    std::set<std::string> vis;
    std::queue<std::string> q;
    q.push(start);
    vis.insert(start);
    while (!q.empty()) {
        const std::string cur = q.front();
        q.pop();
        auto it = adj_.find(cur);
        if (it == adj_.end()) continue;
        for (const auto & nxt : it->second) {
            if (nxt == target) return true;
            if (vis.insert(nxt).second) q.push(nxt);
        }
    }
    return false;
}

bool AGoTGraph::add_edge(const std::string & from_id, const std::string & to_id, std::string * error) {
    if (!nodes_.count(from_id) || !nodes_.count(to_id)) {
        set_error(error, "missing node for edge");
        return false;
    }
    if (reaches(to_id, from_id)) {
        set_error(error, "cycle detected: edge would break DAG invariant");
        return false;
    }
    adj_[from_id].push_back(to_id);
    return true;
}

std::vector<std::string> AGoTGraph::topological_order(std::string * error) const {
    std::map<std::string, int> indeg;
    for (const auto & kv : nodes_) indeg[kv.first] = 0;
    for (const auto & kv : adj_) {
        for (const auto & nxt : kv.second) ++indeg[nxt];
    }
    std::queue<std::string> q;
    for (const auto & kv : indeg) {
        if (kv.second == 0) q.push(kv.first);
    }
    std::vector<std::string> order;
    while (!q.empty()) {
        const std::string cur = q.front();
        q.pop();
        order.push_back(cur);
        auto it = adj_.find(cur);
        if (it != adj_.end()) {
            for (const auto & nxt : it->second) {
                if (--indeg[nxt] == 0) q.push(nxt);
            }
        }
    }
    if (order.size() != nodes_.size()) {
        set_error(error, "graph contains a cycle");
        return {};
    }
    return order;
}

std::vector<agot_node> AGoTGraph::leaf_nodes() const {
    std::vector<agot_node> out;
    for (const auto & kv : nodes_) {
        auto it = adj_.find(kv.first);
        if (it == adj_.end() || it->second.empty()) {
            out.push_back(kv.second);
        }
    }
    return out;
}

bool AGoTGraph::has_node(const std::string & id) const {
    return nodes_.count(id) > 0;
}

const agot_node * AGoTGraph::get_node(const std::string & id) const {
    auto it = nodes_.find(id);
    return it == nodes_.end() ? nullptr : &it->second;
}

SPIRALMCTS::SPIRALMCTS() {
    mcts_node root;
    root.id = 0;
    root.parent_id = -1;
    root.action = "ROOT";
    nodes_.push_back(root);
}

int SPIRALMCTS::add_child(int parent_id, const std::string & action) {
    if (parent_id < 0 || static_cast<size_t>(parent_id) >= nodes_.size()) {
        return -1;
    }
    mcts_node child;
    child.id = static_cast<int>(nodes_.size());
    child.parent_id = parent_id;
    child.action = action;
    nodes_.push_back(child);
    nodes_[static_cast<size_t>(parent_id)].children.push_back(child.id);
    return child.id;
}

int SPIRALMCTS::select_best_child(int parent_id, double exploration_c) const {
    if (parent_id < 0 || static_cast<size_t>(parent_id) >= nodes_.size()) {
        return -1;
    }
    const auto & parent = nodes_[static_cast<size_t>(parent_id)];
    if (parent.children.empty()) {
        return -1;
    }

    int best_id = -1;
    double best_ucb = -std::numeric_limits<double>::infinity();
    const double parent_visits = static_cast<double>(std::max(1, parent.visits));

    for (int cid : parent.children) {
        const auto & c = nodes_[static_cast<size_t>(cid)];
        if (c.visits == 0) {
            return cid; // Unvisited child has infinite UCB1 priority.
        }
        const double mean = c.total_value / static_cast<double>(c.visits);
        const double ucb = mean + exploration_c * std::sqrt(std::log(parent_visits) / static_cast<double>(c.visits));
        if (ucb > best_ucb) {
            best_ucb = ucb;
            best_id = cid;
        }
    }
    return best_id;
}

bool SPIRALMCTS::backpropagate(int node_id, double planner_score, double simulator_score, double critic_score) {
    if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) {
        return false;
    }
    const double combined = 0.35 * planner_score + 0.35 * simulator_score + 0.30 * critic_score;
    nodes_[static_cast<size_t>(node_id)].planner_score = planner_score;
    nodes_[static_cast<size_t>(node_id)].simulator_score = simulator_score;
    nodes_[static_cast<size_t>(node_id)].critic_score = critic_score;

    int cur = node_id;
    while (cur >= 0) {
        nodes_[static_cast<size_t>(cur)].visits += 1;
        nodes_[static_cast<size_t>(cur)].total_value += combined;
        cur = nodes_[static_cast<size_t>(cur)].parent_id;
    }
    return true;
}

const SPIRALMCTS::mcts_node * SPIRALMCTS::get_node(int node_id) const {
    if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) {
        return nullptr;
    }
    return &nodes_[static_cast<size_t>(node_id)];
}

OmegaClawController::OmegaClawController(int max_steps, int64_t max_duration_ms)
    : max_steps_(max_steps), max_duration_ms_(max_duration_ms) {}

bool OmegaClawController::budget_exhausted(int64_t now_ms) const noexcept {
    if (steps_used_ >= max_steps_) return true;
    if (start_ms_ >= 0 && max_duration_ms_ > 0 && (now_ms - start_ms_) >= max_duration_ms_) {
        return true;
    }
    return false;
}

bool OmegaClawController::consume_step(int64_t now_ms, std::string * error) {
    if (start_ms_ < 0) start_ms_ = now_ms;
    if (budget_exhausted(now_ms)) {
        set_error(error, "OmegaClaw budget exhausted");
        return false;
    }
    ++steps_used_;
    return true;
}

nal_truth OmegaClawController::nal_revise(const nal_truth & a, const nal_truth & b) {
    const double ca = std::max(0.0, std::min(0.999999, a.confidence));
    const double cb = std::max(0.0, std::min(0.999999, b.confidence));
    const double w1 = ca / (1.0 - ca);
    const double w2 = cb / (1.0 - cb);
    const double w = w1 + w2;
    if (w <= 0.0) {
        return {0.5, 0.0};
    }
    const double f = (w1 * a.frequency + w2 * b.frequency) / w;
    const double c = w / (w + 1.0); // evidential horizon k=1
    return {std::max(0.0, std::min(1.0, f)), std::max(0.0, std::min(1.0, c))};
}

PIVOTRefiner::iteration_result PIVOTRefiner::evaluate_candidate(double discrepancy_loss, double score) {
    ++iteration_;
    iteration_result res;
    res.iteration = iteration_;
    if (!initialized_ || (discrepancy_loss < best_loss_ && score >= best_score_) ||
        (score > best_score_ && discrepancy_loss <= best_loss_)) {
        initialized_ = true;
        best_loss_ = discrepancy_loss;
        best_score_ = score;
        res.accepted = true;
    } else {
        res.accepted = false;
    }
    res.best_loss = best_loss_;
    res.best_score = best_score_;
    return res;
}

nlohmann::json pivot_trajectory::to_json() const {
    nlohmann::json steps_json = nlohmann::json::array();
    for (const auto & step : steps) {
        steps_json.push_back({
            {"action", step.action},
            {"expected", step.expected},
            {"observed", step.observed},
            {"payload_bytes", step.payload.size()},
        });
    }
    return nlohmann::json{
        {"id", id},
        {"steps", steps_json},
        {"total_loss", total_loss},
        {"verified", verified},
        {"accepted", accepted},
        {"generation", generation},
    };
}

nlohmann::json PIVOTOptimizer::result::to_json() const {
    nlohmann::json rejected_json = nlohmann::json::array();
    for (const auto & candidate : rejected) rejected_json.push_back(candidate.to_json());
    return nlohmann::json{
        {"accepted", accepted},
        {"verified", verified},
        {"candidates", candidates},
        {"iterations", iterations},
        {"reason", reason},
        {"best", best.to_json()},
        {"rejected", rejected_json},
    };
}

PIVOTOptimizer::result PIVOTOptimizer::optimize(pivot_trajectory seed,
        candidate_generator generate, executor execute, constraint_fn constraints,
        config cfg) const {
    result out;
    out.best = std::move(seed);
    // An unevaluated seed has no measured loss: treat it as the worst possible
    // so the first measured candidate can only improve. A measured seed keeps
    // its loss and the monotonic rule applies from the start.
    if (out.best.steps.empty() && out.best.total_loss <= 0.0) {
        out.best.total_loss = std::numeric_limits<double>::infinity();
    }
    if (!generate || !execute) {
        out.reason = "generator and executor are required";
        return out;
    }
    std::vector<pivot_loss> losses;
    for (size_t iteration = 0; iteration < std::max<size_t>(1, cfg.max_iterations); ++iteration) {
        out.iterations = iteration + 1;
        auto candidates = generate(out.best, losses);
        if (candidates.size() > cfg.max_candidates) candidates.resize(cfg.max_candidates);
        if (candidates.empty()) {
            out.reason = "no candidate was generated";
            break;
        }
        bool improved = false;
        for (auto & candidate : candidates) {
            ++out.candidates;
            candidate.generation = static_cast<int>(out.best.generation) + 1;
            if (constraints) {
                std::string violation;
                if (!constraints(candidate, violation)) {
                    candidate.total_loss = std::numeric_limits<double>::infinity();
                    candidate.verified = false;
                    out.rejected.push_back(candidate);
                    losses.push_back({1.0, "constraint_violation", violation, 0});
                    continue;
                }
            }
            pivot_trajectory executed = candidate;
            std::vector<pivot_loss> candidate_losses;
            std::string error;
            const bool success = execute(candidate, executed, candidate_losses, error);
            double total = 0.0;
            for (const auto & loss : candidate_losses) total += std::max(0.0, loss.scalar);
            executed.total_loss = total;
            executed.verified = success;
            losses.insert(losses.end(), candidate_losses.begin(), candidate_losses.end());
            // Monotonic acceptance: a verified candidate, or a strictly lower
            // loss than the best so far. Quality never decreases.
            const bool better = success || total < out.best.total_loss - cfg.min_improvement;
            if (better) {
                executed.accepted = true;
                out.best = executed;
                out.accepted = true;
                out.verified = success;
                improved = true;
                if (success) break;
            } else {
                out.rejected.push_back(executed);
            }
        }
        if (out.verified) {
            out.reason = "verified candidate accepted";
            break;
        }
        if (!improved) {
            out.reason = "no candidate improved the trajectory";
            break;
        }
    }
    if (out.reason.empty()) out.reason = "iteration bound reached";
    return out;
}

// ---------------------------------------------------------------------------
// 6. AgentLedger + ReplayEngine + Signed Receipts + PrefixDiagnostics
// ---------------------------------------------------------------------------

namespace {

bool ledger_sensitive_key(const std::string & key) {
    std::string lower;
    lower.reserve(key.size());
    for (unsigned char c : key) lower.push_back(static_cast<char>(std::tolower(c)));
    static const char * markers[] = {
        "password", "passwd", "secret", "token", "api_key", "apikey",
        "access_key", "private_key", "credential", "authorization", "cookie"
    };
    for (const char * marker : markers) {
        if (lower.find(marker) != std::string::npos) return true;
    }
    return false;
}

json redact_ledger_secrets(const json & value) {
    if (value.is_object()) {
        json safe = json::object();
        for (auto it = value.begin(); it != value.end(); ++it) {
            safe[it.key()] = ledger_sensitive_key(it.key()) ? json("[REDACTED]") : redact_ledger_secrets(it.value());
        }
        return safe;
    }
    if (value.is_array()) {
        json safe = json::array();
        for (const auto & item : value) safe.push_back(redact_ledger_secrets(item));
        return safe;
    }
    if (value.is_string()) {
        // 1175 - a secret is redacted by VALUE shape too, not only when its
        // key happens to be named like one: a key pasted into a tool result or
        // a command line must not reach the ledger or the dashboard.
        // Linear O(N) non-recursive scanner (avoids MSVC/libstdc++ std::regex
        // stack overflow 0xC00000FD on large pasted strings).
        const std::string text = value.get<std::string>();
        auto is_alnum = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); };
        auto is_upper_alnum = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); };
        auto is_tok = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'; };
        auto is_b64 = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'; };
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; };
        auto ci_eq = [](const std::string & s, size_t pos, const char * lit, size_t len) {
            if (pos + len > s.size()) return false;
            for (size_t k = 0; k < len; ++k) {
                unsigned char a = (unsigned char) s[pos + k];
                unsigned char b = (unsigned char) lit[k];
                if (a >= 'A' && a <= 'Z') a = (unsigned char) (a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z') b = (unsigned char) (b - 'A' + 'a');
                if (a != b) return false;
            }
            return true;
        };
        auto scan_len = [&](size_t pos, auto pred) -> size_t {
            size_t j = pos;
            while (j < text.size() && pred((unsigned char) text[j])) ++j;
            return j - pos;
        };
        std::string out;
        out.reserve(text.size());
        const size_t n = text.size();
        for (size_t i = 0; i < n; ) {
            size_t match_len = 0;
            const char c = text[i];
            if (c == 's' && i + 3 < n && text[i+1] == 'k' && text[i+2] == '-') {
                size_t l = scan_len(i + 3, is_tok);
                if (l >= 16) match_len = 3 + l;
            } else if ((c == 'B' || c == 'b') && ci_eq(text, i, "bearer", 6)) {
                size_t ws = scan_len(i + 6, is_ws);
                if (ws >= 1) {
                    size_t l = scan_len(i + 6 + ws, is_b64);
                    if (l >= 16) match_len = 6 + ws + l;
                }
            } else if (c == 'g' && i + 4 < n && text[i+1] == 'h' && text[i+3] == '_' &&
                       (text[i+2] == 'p' || text[i+2] == 'o' || text[i+2] == 'u' || text[i+2] == 's' || text[i+2] == 'r')) {
                size_t l = scan_len(i + 4, is_alnum);
                if (l >= 20) match_len = 4 + l;
            } else if (c == 'A' && i + 4 < n && text[i+1] == 'K' && text[i+2] == 'I' && text[i+3] == 'A') {
                size_t l = scan_len(i + 4, is_upper_alnum);
                if (l >= 16) match_len = 4 + 16; // AKIA + 16 chars
            } else if (c == 'h' && i + 3 < n && text[i+1] == 'f' && text[i+2] == '_') {
                size_t l = scan_len(i + 3, is_alnum);
                if (l >= 20) match_len = 3 + l;
            } else if (c == 'x' && i + 5 < n && text[i+1] == 'o' && text[i+2] == 'x' && text[i+4] == '-' &&
                       (text[i+3] == 'b' || text[i+3] == 'a' || text[i+3] == 'p' || text[i+3] == 'r' || text[i+3] == 's')) {
                size_t l = scan_len(i + 5, [&](unsigned char ch) { return is_alnum(ch) || ch == '-'; });
                if (l >= 10) match_len = 5 + l;
            } else if (c == 'e' && i + 3 < n && text[i+1] == 'y' && text[i+2] == 'J') {
                size_t l1 = scan_len(i + 3, is_tok);
                if (l1 >= 8 && i + 3 + l1 + 4 <= n && text[i + 3 + l1] == '.' &&
                    text[i + 3 + l1 + 1] == 'e' && text[i + 3 + l1 + 2] == 'y' && text[i + 3 + l1 + 3] == 'J') {
                    size_t p2 = i + 3 + l1 + 4;
                    size_t l2 = scan_len(p2, is_tok);
                    if (l2 >= 8 && p2 + l2 < n && text[p2 + l2] == '.') {
                        size_t p3 = p2 + l2 + 1;
                        size_t l3 = scan_len(p3, is_tok);
                        if (l3 >= 8) match_len = (p3 + l3) - i;
                    }
                }
            }
            if (match_len > 0) {
                out.append("[REDACTED]");
                i += match_len;
            } else {
                out.push_back(c);
                ++i;
            }
        }
        return out;
    }
    return value;
}

json ledger_event_to_json(const ledger_event & ev) {
    return json{
        {"seq_no", ev.seq_no}, {"run_id", ev.run_id}, {"event_type", ev.event_type},
        {"timestamp_unix", ev.timestamp_unix}, {"payload", ev.payload},
        {"prev_hash", ev.prev_hash}, {"event_hash", ev.event_hash}
    };
}

bool append_ledger_record(const std::string & path, const std::string & record) {
#if defined(_WIN32)
    const fs::path native_path(path);
    HANDLE file = CreateFileW(native_path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ,
                              nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    size_t offset = 0;
    bool ok = true;
    while (offset < record.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(record.size() - offset, 1u << 20));
        DWORD written = 0;
        if (!WriteFile(file, record.data() + offset, chunk, &written, nullptr) || written == 0) {
            ok = false;
            break;
        }
        offset += written;
    }
    if (ok && !FlushFileBuffers(file)) ok = false;
    CloseHandle(file);
    return ok;
#elif defined(__linux__)
    const int file = ::open(fs::path(path).c_str(), O_WRONLY | O_APPEND | O_CREAT, 0600);
    if (file < 0) return false;
    size_t offset = 0;
    bool ok = true;
    while (offset < record.size()) {
        const ssize_t written = ::write(file, record.data() + offset, record.size() - offset);
        if (written <= 0) {
            ok = false;
            break;
        }
        offset += static_cast<size_t>(written);
    }
    if (ok && ::fsync(file) != 0) ok = false;
    if (::close(file) != 0) ok = false;
    return ok;
#else
    std::ofstream output(path, std::ios::binary | std::ios::app);
    output.write(record.data(), static_cast<std::streamsize>(record.size()));
    output.flush();
    return static_cast<bool>(output);
#endif
}

bool ledger_event_from_json(const json & value, ledger_event & ev, std::string * error) {
    try {
        if (!value.is_object() || !value.contains("seq_no") || !value.at("seq_no").is_number_unsigned() ||
            !value.contains("run_id") || !value.at("run_id").is_string() ||
            !value.contains("event_type") || !value.at("event_type").is_string() ||
            !value.contains("timestamp_unix") || !value.at("timestamp_unix").is_number_integer() ||
            !value.contains("payload") || !value.contains("prev_hash") || !value.at("prev_hash").is_string() ||
            !value.contains("event_hash") || !value.at("event_hash").is_string()) {
            set_error(error, "ledger record has missing or invalid fields");
            return false;
        }
        ev.seq_no = value.at("seq_no").get<uint64_t>();
        ev.run_id = value.at("run_id").get<std::string>();
        ev.event_type = value.at("event_type").get<std::string>();
        ev.timestamp_unix = value.at("timestamp_unix").get<int64_t>();
        ev.payload = value.at("payload");
        ev.prev_hash = value.at("prev_hash").get<std::string>();
        ev.event_hash = value.at("event_hash").get<std::string>();
        return true;
    } catch (const std::exception & ex) {
        set_error(error, std::string("ledger record parse error: ") + ex.what());
        return false;
    }
}

} // namespace

bool AgentLedger::open_persistent(
        const std::string & path,
        size_t max_events,
        size_t max_bytes,
        std::string * error) {
    if (error) error->clear();
    if (path.empty() || max_events == 0 || max_bytes == 0) {
        set_error(error, "ledger path and storage bounds must be non-empty");
        return false;
    }
    try {
        const fs::path file_path(path);
        if (file_path.has_parent_path()) fs::create_directories(file_path.parent_path());
        if (!fs::exists(file_path)) {
            std::ofstream create(file_path, std::ios::binary | std::ios::app);
            if (!create) {
                set_error(error, "unable to create ledger file");
                return false;
            }
        }
        const uintmax_t disk_size = fs::file_size(file_path);
        if (disk_size > max_bytes) {
            set_error(error, "ledger file exceeds configured byte bound");
            return false;
        }
        std::ifstream input(file_path, std::ios::binary);
        if (!input) {
            set_error(error, "unable to read ledger file");
            return false;
        }
        std::vector<ledger_event> recovered;
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) {
                set_error(error, "ledger contains an empty record");
                return false;
            }
            json record = json::parse(line, nullptr, false);
            ledger_event ev;
            if (record.is_discarded() || !ledger_event_from_json(record, ev, error)) {
                if (error && error->empty()) set_error(error, "ledger contains malformed JSON");
                return false;
            }
            if (recovered.size() >= max_events) {
                set_error(error, "ledger exceeds configured event bound");
                return false;
            }
            recovered.push_back(std::move(ev));
        }
        if (input.bad()) {
            set_error(error, "error while reading ledger file");
            return false;
        }
        AgentLedger candidate;
        candidate.events_ = std::move(recovered);
        if (!candidate.verify_chain(error)) return false;
        events_ = std::move(candidate.events_);
        persistence_path_ = file_path.string();
        max_persistent_events_ = max_events;
        max_persistent_bytes_ = max_bytes;
        persistent_bytes_ = static_cast<size_t>(disk_size);
        return true;
    } catch (const std::exception & ex) {
        set_error(error, std::string("unable to open persistent ledger: ") + ex.what());
        return false;
    }
}

std::string AgentLedger::compute_event_hash(const ledger_event & ev) {
    const json canonical = {
        {"seq_no", ev.seq_no},
        {"run_id", ev.run_id},
        {"event_type", ev.event_type},
        {"timestamp_unix", ev.timestamp_unix},
        {"payload", ev.payload},
        {"prev_hash", ev.prev_hash}
    };
    return sha256_str(canonical.dump());
}

std::string AgentLedger::head_hash() const {
    if (events_.empty()) {
        return std::string(64, '0');
    }
    return events_.back().event_hash;
}

ledger_event AgentLedger::append_event(
        const std::string & run_id,
        const std::string & event_type,
        int64_t timestamp_unix,
        const json & payload) {
    ledger_event ev;
    ev.seq_no = events_.size() + 1;
    ev.run_id = run_id;
    ev.event_type = event_type;
    ev.timestamp_unix = timestamp_unix;
    ev.payload = redact_ledger_secrets(payload);
    ev.prev_hash = head_hash();
    ev.event_hash = compute_event_hash(ev);
    if (!persistence_path_.empty()) {
        std::string verify_error;
        if (!verify_chain(&verify_error)) throw std::runtime_error("refusing to append to invalid ledger: " + verify_error);
        const std::string record = ledger_event_to_json(ev).dump() + "\n";
        if (events_.size() >= max_persistent_events_ || record.size() > max_persistent_bytes_ - persistent_bytes_) {
            throw std::length_error("persistent ledger storage bound reached");
        }
        if (!append_ledger_record(persistence_path_, record)) {
            throw std::runtime_error("failed to append and sync persistent ledger event");
        }
        persistent_bytes_ += record.size();
    }
    events_.push_back(ev);
    return ev;
}

bool AgentLedger::verify_chain(std::string * error) const {
    if (error) error->clear();
    std::string expected_prev(64, '0');
    for (size_t i = 0; i < events_.size(); ++i) {
        const auto & ev = events_[i];
        if (ev.seq_no != i + 1) {
            set_error(error, "ledger seq_no mismatch at index " + std::to_string(i));
            return false;
        }
        if (ev.prev_hash != expected_prev) {
            set_error(error, "ledger prev_hash chain broken at seq_no " + std::to_string(ev.seq_no));
            return false;
        }
        const std::string actual = compute_event_hash(ev);
        if (actual != ev.event_hash) {
            set_error(error, "ledger event_hash tamper detected at seq_no " + std::to_string(ev.seq_no));
            return false;
        }
        expected_prev = actual;
    }
    return true;
}

namespace {

std::string receipt_signature_material(const signed_response_receipt & receipt,
        const std::string & signing_secret) {
    return signing_secret + "|" + receipt.run_id + "|" +
            std::to_string(receipt.seq_no) + "|" +
            receipt.response_sha256 + "|" + receipt.ledger_head_hash + "|" +
            receipt.binary_sha256 + "|" + receipt.model_sha256 + "|" +
            receipt.settings_sha256 + "|" + receipt.prefix_sha256 + "|" +
            receipt.cache_source + "|" + receipt.checkpoint_id + "|" +
            receipt.otel_trace_id + "|" + receipt.otel_span_id;
}

} // namespace

nlohmann::json signed_response_receipt::to_json() const {
    return nlohmann::json{
        {"run_id", run_id},
        {"seq_no", seq_no},
        {"response_sha256", response_sha256},
        {"ledger_head_hash", ledger_head_hash},
        {"signature_sha256", signature_sha256},
        {"binary_sha256", binary_sha256},
        {"model_sha256", model_sha256},
        {"settings_sha256", settings_sha256},
        {"prefix_sha256", prefix_sha256},
        {"cache_source", cache_source},
        {"checkpoint_id", checkpoint_id},
        {"otel_trace_id", otel_trace_id},
        {"otel_span_id", otel_span_id},
    };
}

bool signed_response_receipt::from_json(const nlohmann::json & value,
        signed_response_receipt & out, std::string & error) {
    if (!value.is_object()) { error = "receipt must be an object"; return false; }
    out = signed_response_receipt{};
    out.run_id = value.value("run_id", std::string());
    out.seq_no = value.value("seq_no", uint64_t(0));
    out.response_sha256 = value.value("response_sha256", std::string());
    out.ledger_head_hash = value.value("ledger_head_hash", std::string());
    out.signature_sha256 = value.value("signature_sha256", std::string());
    out.binary_sha256 = value.value("binary_sha256", std::string());
    out.model_sha256 = value.value("model_sha256", std::string());
    out.settings_sha256 = value.value("settings_sha256", std::string());
    out.prefix_sha256 = value.value("prefix_sha256", std::string());
    out.cache_source = value.value("cache_source", std::string());
    out.checkpoint_id = value.value("checkpoint_id", std::string());
    out.otel_trace_id = value.value("otel_trace_id", std::string());
    out.otel_span_id = value.value("otel_span_id", std::string());
    if (out.run_id.empty() || out.response_sha256.empty() || out.signature_sha256.empty()) {
        error = "receipt is missing its run id, response hash or signature";
        return false;
    }
    return true;
}

signed_response_receipt AgentLedger::sign_response_receipt(
        const std::string & run_id,
        const std::string & response_text,
        const std::string & signing_secret) const {
    return sign_response_receipt(run_id, response_text, signing_secret, response_receipt_identity{});
}

signed_response_receipt AgentLedger::sign_response_receipt(
        const std::string & run_id,
        const std::string & response_text,
        const std::string & signing_secret,
        const response_receipt_identity & identity) const {
    signed_response_receipt r;
    r.run_id = run_id;
    r.seq_no = events_.empty() ? 0 : events_.back().seq_no;
    r.response_sha256 = sha256_str(response_text);
    r.ledger_head_hash = head_hash();
    r.binary_sha256 = identity.binary_sha256;
    r.model_sha256 = identity.model_sha256;
    r.settings_sha256 = identity.settings_sha256;
    r.prefix_sha256 = identity.prefix_sha256;
    r.cache_source = identity.cache_source;
    r.checkpoint_id = identity.checkpoint_id;
    r.otel_trace_id = identity.otel_trace_id;
    r.otel_span_id = identity.otel_span_id;
    r.signature_sha256 = sha256_str(receipt_signature_material(r, signing_secret));
    return r;
}

bool AgentLedger::verify_response_receipt(
        const signed_response_receipt & receipt,
        const std::string & response_text,
        const std::string & signing_secret) {
    const std::string resp_sha = sha256_str(response_text);
    if (resp_sha != receipt.response_sha256) {
        return false;
    }
    const std::string expected_sig = sha256_str(receipt_signature_material(receipt, signing_secret));
    return expected_sig == receipt.signature_sha256;
}

replay_state ReplayEngine::replay_until(const AgentLedger & ledger, uint64_t seq_no) {
    replay_state st;
    st.head_hash = std::string(64, '0');
    if (!ledger.verify_chain(&st.error)) {
        st.valid = false;
        return st;
    }
    for (const auto & ev : ledger.events()) {
        if (ev.seq_no > seq_no) {
            break;
        }
        st.last_seq_no = ev.seq_no;
        st.active_run_id = ev.run_id;
        st.head_hash = ev.event_hash;
        if (ev.event_type == "step") {
            ++st.step_count;
        } else if (ev.event_type == "compaction") {
            ++st.compaction_count;
        } else if (ev.event_type == "tool_call" && ev.payload.is_object()) {
            st.tool_calls.push_back(ev.payload.value("tool_name", "unknown"));
        }
    }
    return st;
}

run_diff ReplayEngine::diff_runs(
        const AgentLedger & ledger_a, const std::string & run_a,
        const AgentLedger & ledger_b, const std::string & run_b) {    auto extract = [](const AgentLedger & l, const std::string & rid) {
        std::vector<ledger_event> out;
        for (const auto & ev : l.events()) {
            if (ev.run_id == rid) out.push_back(ev);
        }
        return out;
    };

    const auto a = extract(ledger_a, run_a);
    const auto b = extract(ledger_b, run_b);
    run_diff diff;

    const size_t min_n = std::min(a.size(), b.size());
    for (size_t i = 0; i < min_n; ++i) {
        if (a[i].event_type != b[i].event_type || a[i].payload != b[i].payload) {
            diff.identical = false;
            diff.first_diverging_index = i;
            diff.summary = "Divergence at run index " + std::to_string(i) +
                           " (" + a[i].event_type + " vs " + b[i].event_type + ")";
            for (size_t j = i; j < a.size(); ++j) diff.run_a_only.push_back(a[j].event_type + ":" + a[j].payload.dump());
            for (size_t j = i; j < b.size(); ++j) diff.run_b_only.push_back(b[j].event_type + ":" + b[j].payload.dump());
            return diff;
        }
    }

    if (a.size() != b.size()) {
        diff.identical = false;
        diff.first_diverging_index = min_n;
        diff.summary = "Run lengths differ (" + std::to_string(a.size()) + " vs " + std::to_string(b.size()) + ")";
        for (size_t j = min_n; j < a.size(); ++j) diff.run_a_only.push_back(a[j].event_type + ":" + a[j].payload.dump());
        for (size_t j = min_n; j < b.size(); ++j) diff.run_b_only.push_back(b[j].event_type + ":" + b[j].payload.dump());
    }
    return diff;
}

CdpActionLedger::CdpActionLedger(AgentLedger & ledger, std::string run_id)
    : ledger_(ledger), run_id_(std::move(run_id)) {}

ledger_event CdpActionLedger::record(const cdp_action_record & action, int64_t timestamp_unix) {
    if (timestamp_unix == 0) {
        timestamp_unix = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
    }
    nlohmann::json payload = {
        {"method", action.method},
        {"target_path", action.target_path},
        {"params", action.params_summary},
        {"ok", action.ok},
        {"response_bytes", action.response_bytes},
    };
    if (!action.error.empty()) payload["error"] = action.error;
    return ledger_.append_event(run_id_, "browser_action", timestamp_unix, payload);
}

bool CdpActionLedger::dom_html_from_evaluate_result(
        const nlohmann::json & cdp_response, std::string & html, std::string & error) {
    html.clear();
    error.clear();
    if (!cdp_response.is_object()) {
        error = "CDP response is not an object";
        return false;
    }
    if (cdp_response.contains("error") && cdp_response["error"].is_object()) {
        error = "CDP protocol error: " +
                cdp_response["error"].value("message", std::string("unknown"));
        return false;
    }
    const auto result_it = cdp_response.find("result");
    if (result_it == cdp_response.end() || !result_it->is_object()) {
        error = "CDP response has no result object";
        return false;
    }
    const auto & result = *result_it;
    if (result.contains("exceptionDetails") && result["exceptionDetails"].is_object()) {
        error = "JS exception: " + result["exceptionDetails"].value(
                "text", result["exceptionDetails"].value("exception", nlohmann::json::object())
                        .value("description", std::string("unknown")));
        return false;
    }
    const auto inner_it = result.find("result");
    if (inner_it == result.end() || !inner_it->is_object()) {
        error = "CDP evaluate result has no remote object";
        return false;
    }
    if (inner_it->value("type", std::string()) != "string") {
        error = "CDP evaluate remote object is not a string";
        return false;
    }
    if (!inner_it->contains("value") || !(*inner_it)["value"].is_string()) {
        error = "CDP evaluate string has no value";
        return false;
    }
    html = (*inner_it)["value"].get<std::string>();
    return true;
}

nlohmann::json counterfactual_plan::to_json() const {
    return {
        {"valid", valid},
        {"error", error},
        {"run_id", run_id},
        {"to_seq_no", to_seq},
        {"prefix_events", prefix_events},
        {"override", override_event},
        {"identical", identical},
        {"first_diverging_index", first_diverging_index},
        {"summary", summary},
        {"original_only", original_only},
        {"projected_only", projected_only},
    };
}

counterfactual_plan plan_counterfactual(
        const AgentLedger & ledger,
        const std::string & run_id,
        uint64_t to_seq,
        const nlohmann::json & override_payload) {
    counterfactual_plan plan;
    plan.run_id = run_id;
    plan.to_seq  = to_seq;
    if (run_id.empty()) {
        plan.error = "counterfactual requires a run_id";
        return plan;
    }
    if (!override_payload.is_object() || override_payload.empty()) {
        plan.error = "counterfactual override must be a non-empty object";
        return plan;
    }
    std::string chain_error;
    if (!ledger.verify_chain(&chain_error)) {
        plan.error = "counterfactual refused a tampered chain: " + chain_error;
        return plan;
    }

    std::vector<std::string> original;
    for (const auto & ev : ledger.events()) {
        if (ev.run_id != run_id || ev.seq_no > to_seq) continue;
        original.push_back(ev.event_type + ":" + ev.payload.dump());
    }
    if (original.empty()) {
        plan.error = "run has no recorded events at or before the target sequence";
        return plan;
    }
    plan.prefix_events = original.size();

    const nlohmann::json override_event = {
        {"event_type", "counterfactual_override"},
        {"payload", override_payload},
    };
    plan.override_event = override_event;
    std::vector<std::string> projected = original;
    projected.push_back("counterfactual_override:" + override_payload.dump());

    const size_t min_n = std::min(original.size(), projected.size());
    for (size_t i = 0; i < min_n; ++i) {
        if (original[i] == projected[i]) continue;
        plan.identical = false;
        plan.first_diverging_index = i;
        plan.summary = "Divergence at run index " + std::to_string(i);
        for (size_t j = i; j < original.size(); ++j) plan.original_only.push_back(original[j]);
        for (size_t j = i; j < projected.size(); ++j) plan.projected_only.push_back(projected[j]);
        plan.valid = true;
        return plan;
    }
    if (original.size() != projected.size()) {
        plan.identical = false;
        plan.first_diverging_index = min_n;
        plan.summary = "Projected run adds " + std::to_string(projected.size() - min_n) + " event(s)";
        for (size_t j = min_n; j < projected.size(); ++j) plan.projected_only.push_back(projected[j]);
    }
    plan.valid = true;
    return plan;
}

bool FrozenReplay::open(const AgentLedger & source, const std::string & run_id, std::string * error) {
    frozen_ = source;
    run_id_ = run_id;
    frames_.clear();
    head_hash_.clear();
    std::string chain_error;
    if (!frozen_.verify_chain(&chain_error)) {
        if (error) *error = "frozen replay refused a tampered chain: " + chain_error;
        return false;
    }
    head_hash_ = frozen_.head_hash();
    for (const auto & event : frozen_.events()) {
        if (!run_id_.empty() && event.run_id != run_id_) continue;
        frames_.push_back(event);
    }
    return true;
}

bool FrozenReplay::verify(std::string * error) const {
    return frozen_.verify_chain(error);
}

std::vector<ledger_event> FrozenReplay::frames(size_t from, size_t limit) const {
    std::vector<ledger_event> out;
    if (from >= frames_.size()) return out;
    const size_t end = limit > frames_.size() - from ? frames_.size() : from + limit;
    out.reserve(end - from);
    for (size_t i = from; i < end; ++i) out.push_back(frames_[i]);
    return out;
}

bool FrozenReplay::frame_at_seq(uint64_t seq_no, ledger_event & out) const {
    for (const auto & frame : frames_) {
        if (frame.seq_no == seq_no) { out = frame; return true; }
    }
    return false;
}

replay_state FrozenReplay::state_at(uint64_t seq_no) const {
    return ReplayEngine::replay_until(frozen_, seq_no);
}

run_diff FrozenReplay::diff(const FrozenReplay & other, const std::string & run_a,
        const std::string & run_b) const {
    return ReplayEngine::diff_runs(frozen_, run_a, other.frozen_, run_b);
}

nlohmann::json FrozenReplay::to_json() const {
    return nlohmann::json{
        {"run_id", run_id_},
        {"frame_count", frames_.size()},
        {"head_hash", head_hash_},
        {"model_calls", model_calls()},
        {"first_seq", frames_.empty() ? 0 : frames_.front().seq_no},
        {"last_seq", frames_.empty() ? 0 : frames_.back().seq_no},
        {"frozen", true},
    };
}

std::vector<prefix_lint_issue> PrefixDiagnostics::lint_prompt_zones(
        const std::string & prefix,
        const std::vector<std::string> & layers,
        const std::string & tail) {
    (void) tail; // Tail is intentionally volatile-friendly.
    std::vector<prefix_lint_issue> issues;

    static const std::vector<std::pair<std::string, std::string>> kVolatilePatterns = {
        {R"(\b20[0-9]{2}-[01][0-9]-[0-3][0-9][T ][0-2][0-9]:[0-5][0-9])", "volatile_timestamp"},
        {R"(\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b)", "volatile_uuid"},
        {R"(\b(nonce|request_id|session_id|timestamp|now_unix)\s*[=:])", "volatile_marker"}
    };

    auto scan_zone = [&](const std::string & zone_name, const std::string & text) {
        for (const auto & kp : kVolatilePatterns) {
            try {
                const std::regex re(kp.first, std::regex::ECMAScript | std::regex::icase);
                std::smatch m;
                if (std::regex_search(text, m, re)) {
                    issues.push_back({
                        zone_name,
                        kp.second,
                        "Volatile token '" + m.str(0) + "' detected in static zone '" + zone_name + "'"
                    });
                }
            } catch (...) {
            }
        }
    };

    scan_zone("prefix", prefix);
    for (size_t i = 0; i < layers.size(); ++i) {
        scan_zone("layer[" + std::to_string(i) + "]", layers[i]);
    }
    return issues;
}

prefix_diff_result PrefixDiagnostics::diff_token_prefixes(
        const std::vector<int32_t> & expected,
        const std::vector<int32_t> & actual,
        const std::vector<prefix_component_range> & components) {
    prefix_diff_result res;
    const size_t min_len = std::min(expected.size(), actual.size());
    size_t lcp = 0;
    while (lcp < min_len && expected[lcp] == actual[lcp]) {
        ++lcp;
    }

    if (expected.empty() && actual.empty()) {
        res.relationship = "empty";
        res.has_diff = false;
        return res;
    }
    if (expected.empty() || actual.empty()) {
        res.relationship = "empty";
        res.has_diff = true;
        res.first_diff_index = 0;
    } else if (lcp == expected.size() && lcp == actual.size()) {
        res.relationship = "equal";
        res.has_diff = false;
        return res;
    } else if (lcp == expected.size()) {
        res.relationship = "extension";
        res.has_diff = true;
        res.first_diff_index = lcp;
    } else if (lcp == actual.size()) {
        res.relationship = "truncation";
        res.has_diff = true;
        res.first_diff_index = lcp;
    } else {
        res.relationship = "mismatch";
        res.has_diff = true;
        res.first_diff_index = lcp;
    }

    for (const auto & comp : components) {
        if (res.first_diff_index >= comp.begin && res.first_diff_index < comp.end) {
            res.component_name = comp.component_name;
            res.attribution_complete = true;
            break;
        }
    }
    return res;
}

tool_mask_plan build_tool_mask_plan(
        const std::vector<std::string> & all_tools,
        const json & tool_choice,
        const json & tool_schemas,
        server_argument_domain::resolver * domain_resolver) {
    tool_mask_plan plan;
    std::set<std::string> allowed_set;
    if (tool_choice.is_string()) {
        const std::string mode = tool_choice.get<std::string>();
        if (mode == "none") {
            plan.restrict_tools = true;
            plan.forbid_all_tools = true;
            plan.forbidden_tools = all_tools;
            return plan;
        }
        if (mode == "required") {
            plan.force_tool_call = true;
            plan.allowed_tools = all_tools;
            if (!all_tools.empty()) {
                plan.routed_gbnf = generate_tool_envelope_gbnf(
                        all_tools, tool_schemas.is_object() && !tool_schemas.empty(), tool_schemas,
                        domain_resolver);
            }
            return plan;
        }
        plan.allowed_tools = all_tools;
        return plan;
    }

    if (tool_choice.is_object()) {
        const std::string type = tool_choice.value("type", std::string());
        if (type == "function" && tool_choice.contains("function") &&
                tool_choice["function"].is_object() &&
                tool_choice["function"].contains("name") &&
                tool_choice["function"]["name"].is_string()) {
            const std::string name = tool_choice["function"]["name"].get<std::string>();
            if (!name.empty()) {
                plan.restrict_tools = true;
                plan.force_tool_call = true;
                allowed_set.insert(name);
            }
        } else if (type == "allowed_tools" && tool_choice.contains("tools") &&
                tool_choice["tools"].is_array()) {
            plan.restrict_tools = true;
            plan.force_tool_call = tool_choice.value("mode", std::string("auto")) == "required";
            for (const auto & item : tool_choice["tools"]) {
                if (item.is_object() && item.contains("function") && item["function"].is_object() &&
                        item["function"].contains("name") && item["function"]["name"].is_string()) {
                    allowed_set.insert(item["function"]["name"].get<std::string>());
                } else if (item.is_object() && item.contains("name") && item["name"].is_string()) {
                    allowed_set.insert(item["name"].get<std::string>());
                }
            }
        }
    }

    if (plan.restrict_tools) {
        for (const auto & name : all_tools) {
            if (allowed_set.count(name)) plan.allowed_tools.push_back(name);
            else plan.forbidden_tools.push_back(name);
        }
        for (const auto & name : allowed_set) {
            if (std::find(plan.allowed_tools.begin(), plan.allowed_tools.end(), name) == plan.allowed_tools.end()) {
                plan.allowed_tools.push_back(name);
            }
        }
        if (!plan.allowed_tools.empty()) {
            plan.routed_gbnf = generate_tool_envelope_gbnf(
                    plan.allowed_tools, tool_schemas.is_object() && !tool_schemas.empty(), tool_schemas,
                    domain_resolver);
        }
    } else {
        plan.allowed_tools = all_tools;
    }
    return plan;
}

bool StreamingToolArgAccumulator::push_bytes(const std::string & chunk, std::string & error) {
    error.clear();
    if (buffer_.size() + chunk.size() > MAX_BUFFERED_BYTES) {
        error = "streaming tool argument buffer exceeded 1 MiB limit";
        return false;
    }
    const size_t start_idx = buffer_.size();
    buffer_.append(chunk);
    for (size_t i = start_idx; i < buffer_.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(buffer_[i]);
        if (utf8_expected_cont_ > 0) {
            if ((ch & 0xC0u) != 0x80u) {
                error = "invalid UTF-8 continuation byte in streaming tool arguments";
                return false;
            }
            --utf8_expected_cont_;
        } else if (ch < 0x80u) {
            utf8_expected_cont_ = 0;
        } else if ((ch & 0xE0u) == 0xC0u && ch >= 0xC2u) {
            utf8_expected_cont_ = 1;
        } else if ((ch & 0xF0u) == 0xE0u) {
            utf8_expected_cont_ = 2;
        } else if ((ch & 0xF8u) == 0xF0u && ch <= 0xF4u) {
            utf8_expected_cont_ = 3;
        } else {
            error = "invalid UTF-8 leading byte in streaming tool arguments";
            return false;
        }

        if (complete_object_end_ > 0) continue;

        const char c = static_cast<char>(ch);
        if (in_string_) {
            if (escaped_) escaped_ = false;
            else if (c == '\\') escaped_ = true;
            else if (c == '"') in_string_ = false;
            continue;
        }
        if (depth_ == 0) {
            if (c == '{') {
                object_start_ = i;
                depth_ = 1;
            } else if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                error = "expected JSON object start '{' in streaming tool arguments";
                return false;
            }
        } else {
            if (c == '"') {
                in_string_ = true;
            } else if (c == '{') {
                ++depth_;
            } else if (c == '}') {
                --depth_;
                if (depth_ == 0) {
                    complete_object_end_ = i + 1;
                }
            }
        }
    }
    scan_pos_ = buffer_.size();
    return true;
}

bool StreamingToolArgAccumulator::is_utf8_clean() const noexcept {
    return utf8_expected_cont_ == 0;
}

bool StreamingToolArgAccumulator::extract_complete_object(json & out, std::string & raw_json, std::string & error) {
    error.clear();
    if (!is_utf8_clean()) {
        error = "incomplete multi-byte UTF-8 sequence in streaming tool arguments";
        return false;
    }
    if (complete_object_end_ == 0 || object_start_ == std::string::npos || complete_object_end_ <= object_start_) {
        error = "streaming tool argument JSON object is incomplete";
        return false;
    }
    for (size_t i = complete_object_end_; i < buffer_.size(); ++i) {
        const char c = buffer_[i];
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            error = "unexpected trailing characters after completed tool argument object";
            return false;
        }
    }
    raw_json = buffer_.substr(object_start_, complete_object_end_ - object_start_);
    try {
        out = json::parse(raw_json);
    } catch (const std::exception & e) {
        error = std::string("streaming tool argument JSON parse error: ") + e.what();
        return false;
    }
    if (!out.is_object()) {
        error = "streaming tool arguments must decode to a JSON object";
        return false;
    }
    return true;
}

void StreamingToolArgAccumulator::reset() {
    buffer_.clear();
    scan_pos_ = 0;
    depth_ = 0;
    object_start_ = std::string::npos;
    complete_object_end_ = 0;
    in_string_ = false;
    escaped_ = false;
    utf8_expected_cont_ = 0;
}

} // namespace server_agent_safety
