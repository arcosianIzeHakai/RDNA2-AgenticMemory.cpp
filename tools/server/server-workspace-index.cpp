#include "server-workspace-index.h"

#include "hash/hash.h"
#include "sqlite3.h"

#include "server-ts-code-intel.h"

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <cstdio>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <queue>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace server_workspace_index {
namespace fs = std::filesystem;

namespace {

int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string to_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

std::string normalize_slashes(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
}

bool is_ignored_component(const std::string & name) {
    static const std::unordered_set<std::string> kIgnored = {
        ".git", ".hg", ".svn", "build", "node_modules", "target",
        "__pycache__", ".venv", "venv", ".pytest_cache", ".vs",
        "media-out", "media-output", "media-cache"
    };
#if defined(_WIN32)
    return kIgnored.count(to_lower(name)) > 0;
#else
    return kIgnored.count(name) > 0;
#endif
}

bool is_transient_staging_ext(const fs::path & p) {
    const std::string ext = to_lower(p.extension().string());
    static const std::unordered_set<std::string> kTransient = {
        ".tmp", ".partial", ".part", ".lock",
        ".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm"
    };
    return kTransient.count(ext) > 0;
}

bool path_has_ignored_segment(const std::string & rel_path) {
    std::string norm = normalize_slashes(rel_path);
    std::stringstream ss(norm);
    std::string seg;
    while (std::getline(ss, seg, '/')) {
        if (!seg.empty() && is_ignored_component(seg)) {
            return true;
        }
    }
    return false;
}

std::string detect_language(const std::string & path) {
    std::string ext = to_lower(fs::path(path).extension().string());
    std::string fname = to_lower(fs::path(path).filename().string());
    if (fname == "cmakelists.txt" || ext == ".cmake") {
        return "cmake";
    }
    if (ext == ".c" || ext == ".h") {
        return "c";
    }
    if (ext == ".cpp" || ext == ".cc" || ext == ".cxx" || ext == ".hpp" || ext == ".hh" || ext == ".hxx" || ext == ".cu" || ext == ".cuh") {
        return "cpp";
    }
    if (ext == ".py" || ext == ".pyi") {
        return "python";
    }
    if (ext == ".js" || ext == ".mjs" || ext == ".cjs" || ext == ".jsx") {
        return "javascript";
    }
    if (ext == ".ts" || ext == ".tsx" || ext == ".svelte") {
        return "typescript";
    }
    if (ext == ".ps1" || ext == ".psm1") {
        return "powershell";
    }
    if (ext == ".md" || ext == ".markdown") {
        return "markdown";
    }
    if (ext == ".rs") {
        return "rust";
    }
    if (ext == ".go") {
        return "go";
    }
    if (ext == ".json" || ext == ".toml" || ext == ".yaml" || ext == ".yml") {
        return "config";
    }
    return "text";
}

bool is_binary_buffer(const std::string & buf) {
    size_t check_len = std::min<size_t>(buf.size(), 1024);
    for (size_t i = 0; i < check_len; ++i) {
        if (buf[i] == '\0') {
            return true;
        }
    }
    return false;
}

bool read_file_bytes(const fs::path & p, std::string & out, std::string * err = nullptr) {
#if defined(_WIN32)
    // Allow concurrent writers, atomic renames (MoveFileExW), and deletes while indexing.
    HANDLE h = CreateFileW(
        p.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        if (err) {
            *err = "failed to open file: " + p.u8string();
        }
        return false;
    }
    struct handle_closer {
        HANDLE handle;
        ~handle_closer() {
            CloseHandle(handle);
        }
    } closer{ h };
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
        if (err) {
            *err = "failed to stat file: " + p.u8string();
        }
        return false;
    }
    if (static_cast<uint64_t>(sz.QuadPart) > out.max_size()) {
        if (err) {
            *err = "file too large to read: " + p.u8string();
        }
        return false;
    }
    out.resize(static_cast<size_t>(sz.QuadPart));
    size_t total = 0;
    while (total < out.size()) {
        const size_t rem = out.size() - total;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 1u << 24));
        DWORD got = 0;
        if (!ReadFile(h, &out[total], chunk, &got, nullptr)) {
            out.clear();
            if (err) {
                *err = "failed reading file: " + p.u8string();
            }
            return false;
        }
        if (got == 0) {
            out.resize(total);
            break;
        }
        total += got;
    }
    return true;
#else
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        if (err) {
            *err = "failed to open file: " + p.u8string();
        }
        return false;
    }
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        sz = 0;
    }
    if (static_cast<uint64_t>(sz) > out.max_size()) {
        if (err) {
            *err = "file too large to read: " + p.u8string();
        }
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) {
        ifs.read(&out[0], sz);
        if (!ifs && !ifs.eof()) {
            if (err) {
                *err = "failed reading file: " + p.u8string();
            }
            return false;
        }
    }
    return true;
#endif
}

int64_t get_file_mtime_ns(const fs::path & p) {
    std::error_code ec;
    auto ftime = fs::last_write_time(p, ec);
    if (ec) {
        return 0;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(ftime.time_since_epoch()).count();
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    int len = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &out[0], len);
    return out;
}

std::string wide_to_utf8(const std::wstring & w) {
    if (w.empty()) {
        return {};
    }
    int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &out[0], len, nullptr, nullptr);
    return out;
}

std::wstring quote_win32_arg(const std::wstring & arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out = L"\"";
    for (size_t i = 0; i < arg.size(); ++i) {
        size_t backslashes = 0;
        while (i < arg.size() && arg[i] == L'\\') {
            ++backslashes;
            ++i;
        }
        if (i == arg.size()) {
            out.append(backslashes * 2, L'\\');
            break;
        } else if (arg[i] == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back(L'"');
    return out;
}
#endif

struct ProcessCaptureResult {
    bool ok = false;
    int exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
    std::string error;
};

ProcessCaptureResult run_process_capture(
    const std::string & exe,
    const std::vector<std::string> & args,
    const std::string & working_dir,
    uint32_t timeout_ms = 10000) {
    ProcessCaptureResult res;
#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE out_read = nullptr, out_write = nullptr;
    HANDLE err_read = nullptr, err_write = nullptr;
    if (!CreatePipe(&out_read, &out_write, &sa, 0) || !CreatePipe(&err_read, &err_write, &sa, 0)) {
        if (out_read) CloseHandle(out_read);
        if (out_write) CloseHandle(out_write);
        if (err_read) CloseHandle(err_read);
        if (err_write) CloseHandle(err_write);
        res.error = "CreatePipe failed";
        return res;
    }
    SetHandleInformation(out_read, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_read, HANDLE_FLAG_INHERIT, 0);

    std::wstring cmdline = quote_win32_arg(utf8_to_wide(exe));
    for (const auto & a : args) {
        cmdline.push_back(L' ');
        cmdline.append(quote_win32_arg(utf8_to_wide(a)));
    }
    std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back(L'\0');

    // Confine child to an explicit handle list and kill-on-close Job Object
    // with UI restrictions matching the runtime's confined worker policy.
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_storage(attr_size ? attr_size : 1);
    auto * attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_storage.data());
    if (!attr_size || !InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
        CloseHandle(out_read); CloseHandle(out_write);
        CloseHandle(err_read); CloseHandle(err_write);
        res.error = "InitializeProcThreadAttributeList failed";
        return res;
    }
    HANDLE inherited[2] = { out_write, err_write };
    const bool attr_ok = UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            inherited, sizeof(inherited), nullptr, nullptr) != 0;

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.StartupInfo.wShowWindow = SW_HIDE;
    si.StartupInfo.hStdOutput = out_write;
    si.StartupInfo.hStdError  = err_write;
    si.StartupInfo.hStdInput  = nullptr;
    si.lpAttributeList = attr_list;

    PROCESS_INFORMATION pi{};
    std::wstring wdir = utf8_to_wide(working_dir);
    BOOL created = attr_ok && CreateProcessW(
        nullptr,
        cmd_buf.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT,
        nullptr,
        wdir.empty() ? nullptr : wdir.c_str(),
        &si.StartupInfo,
        &pi);
    DeleteProcThreadAttributeList(attr_list);

    CloseHandle(out_write);
    CloseHandle(err_write);

    if (!created) {
        CloseHandle(out_read);
        CloseHandle(err_read);
        res.error = "CreateProcessW failed: " + std::to_string(GetLastError());
        return res;
    }

    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
        ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
            JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
            JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
            JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
        SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof(ui));
        if (!AssignProcessToJobObject(job, pi.hProcess)) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(job);
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            CloseHandle(out_read);
            CloseHandle(err_read);
            res.error = "AssignProcessToJobObject failed: " + std::to_string(GetLastError());
            return res;
        }
    }
    ResumeThread(pi.hThread);

    auto read_pipe_thread = [](HANDLE h, std::string * dst) {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(h, buf, sizeof(buf), &n, nullptr) && n > 0) {
            dst->append(buf, buf + n);
        }
    };

    std::thread t_out(read_pipe_thread, out_read, &res.stdout_text);
    std::thread t_err(read_pipe_thread, err_read, &res.stderr_text);

    DWORD wait_rc = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wait_rc == WAIT_TIMEOUT) {
        TerminateProcess(pi.hProcess, 1);
        res.error = "process timed out";
    } else {
        DWORD code = 0;
        GetExitCodeProcess(pi.hProcess, &code);
        res.exit_code = static_cast<int>(code);
        res.ok = (wait_rc == WAIT_OBJECT_0);
    }

    if (job) CloseHandle(job);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    t_out.join();
    t_err.join();
    CloseHandle(out_read);
    CloseHandle(err_read);
#else
    std::string cmd = exe;
    for (const auto & a : args) {
        cmd += " '" + a + "'";
    }
    FILE * fp = popen(cmd.c_str(), "r");
    if (!fp) {
        res.error = "popen failed";
        return res;
    }
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), fp)) {
        res.stdout_text.append(buf, n);
    }
    int status = pclose(fp);
    res.exit_code = status;
    res.ok = true;
#endif
    return res;
}

// Structural parser output for one file
struct ParsedFileData {
    std::vector<SymbolInfo> symbols;
    std::vector<EdgeInfo> edges;
    std::vector<MarkdownSection> md_sections;
    struct ChunkRec {
        int chunk_index = 0;
        int64_t line_start = 1;
        int64_t line_end = 1;
        uint64_t byte_start = 0;
        uint64_t byte_end = 0;
        std::string content;
    };
    std::vector<ChunkRec> chunks;
    // One-line syntax diagnostics (tree-sitter). Stored per file so an edit
    // can feed them back; never part of the symbol table.
    std::vector<std::string> diagnostics;
    int64_t line_count = 0;
};

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

bool is_control_keyword(const std::string & tok) {
    static const std::unordered_set<std::string> kCtrl = {
        "if", "else", "for", "while", "switch", "case", "catch", "return",
        "sizeof", "alignof", "decltype", "static_assert", "new", "delete",
        "throw", "try", "typedef", "using", "operator", "defined", "assert",
        "elif", "except", "with", "yield", "await", "import", "from", "lambda",
        "foreach", "function", "param", "begin", "process", "end"
    };
    return kCtrl.count(tok) > 0;
}

std::string slugify(const std::string & s) {
    std::string out;
    bool prev_us = false;
    for (char c : s) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            prev_us = false;
        } else if (!prev_us && !out.empty()) {
            out.push_back('_');
            prev_us = true;
        }
    }
    while (!out.empty() && out.back() == '_') {
        out.pop_back();
    }
    return out.empty() ? "section" : out;
}

void extract_call_edges_from_line(
    const std::string & line,
    const std::string & rel_path,
    const std::string & current_symbol,
    int64_t line_no,
    std::vector<EdgeInfo> & edges_out) {
    size_t i = 0;
    while (i < line.size()) {
        if (std::isalpha(static_cast<unsigned char>(line[i])) || line[i] == '_') {
            size_t start = i;
            while (i < line.size() && (is_ident_char(line[i]) || line[i] == ':')) {
                ++i;
            }
            std::string ident = line.substr(start, i - start);
            size_t j = i;
            while (j < line.size() && std::isspace(static_cast<unsigned char>(line[j]))) {
                ++j;
            }
            if (j < line.size() && line[j] == '(') {
                // strip namespace prefix for bare check
                std::string bare = ident;
                size_t col = bare.rfind("::");
                if (col != std::string::npos) {
                    bare = bare.substr(col + 2);
                }
                if (!bare.empty() && !is_control_keyword(bare) && bare != current_symbol) {
                    EdgeInfo e;
                    e.from_file = rel_path;
                    e.from_symbol = current_symbol;
                    e.to_symbol = bare;
                    e.edge_kind = "call";
                    e.line = line_no;
                    edges_out.push_back(std::move(e));
                }
            }
        } else {
            ++i;
        }
    }
}

// Mask comments and quoted text before lexical call detection. This is a
// deliberately small lexer, not a replacement for a language parser: it keeps
// offsets and token boundaries intact while preventing obvious string/comment
// examples from becoming caller edges.
std::string code_only_for_call_scan(const std::string & line, const std::string & lang, bool & in_block_comment) {
    const bool c_like = lang == "c" || lang == "cpp" || lang == "javascript" || lang == "typescript" || lang == "rust";
    const bool hash_comments = lang == "python" || lang == "powershell";
    std::string out = line;
    char quote = 0;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (in_block_comment) {
            out[i] = ' ';
            if (i + 1 < line.size() && line[i] == '*' && line[i + 1] == '/') {
                out[i + 1] = ' ';
                ++i;
                in_block_comment = false;
            }
            continue;
        }
        if (quote != 0) {
            out[i] = ' ';
            if (escaped) {
                escaped = false;
            } else if (line[i] == '\\') {
                escaped = true;
            } else if (line[i] == quote) {
                quote = 0;
            }
            continue;
        }
        if (line[i] == '"' || line[i] == '\'' ||
                ((lang == "javascript" || lang == "typescript") && line[i] == '`')) {
            quote = line[i];
            out[i] = ' ';
            continue;
        }
        if (c_like && i + 1 < line.size() && line[i] == '/' && line[i + 1] == '/') {
            std::fill(out.begin() + static_cast<std::ptrdiff_t>(i), out.end(), ' ');
            break;
        }
        if (c_like && i + 1 < line.size() && line[i] == '/' && line[i + 1] == '*') {
            out[i] = out[i + 1] = ' ';
            ++i;
            in_block_comment = true;
            continue;
        }
        if (hash_comments && line[i] == '#') {
            std::fill(out.begin() + static_cast<std::ptrdiff_t>(i), out.end(), ' ');
            break;
        }
    }
    return out;
}

namespace {

size_t indentation_of(const std::string & line);
int brace_delta_for_line(const std::string & line, bool & in_block_comment);

} // namespace

ParsedFileData parse_file_structure(const std::string & rel_path, const std::string & lang, const std::string & content) {
    ParsedFileData out;

    // Split lines while recording byte offsets
    struct LineSlice {
        int64_t line_no;
        uint64_t byte_start;
        uint64_t byte_end;
        std::string text;
    };
    std::vector<LineSlice> lines;
    {
        uint64_t pos = 0;
        int64_t lno = 1;
        while (pos < content.size()) {
            size_t nl = content.find('\n', static_cast<size_t>(pos));
            uint64_t end = (nl == std::string::npos) ? content.size() : static_cast<uint64_t>(nl + 1);
            std::string t = content.substr(static_cast<size_t>(pos), static_cast<size_t>(end - pos));
            while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) {
                t.pop_back();
            }
            lines.push_back({lno++, pos, end, std::move(t)});
            pos = end;
        }
        if (lines.empty()) {
            lines.push_back({1, 0, 0, ""});
        }
    }
    out.line_count = static_cast<int64_t>(lines.size());

    // Build chunks (~40 lines with 5 line overlap, or whole small file)
    {
        const size_t kChunkLines = 40;
        const size_t kStepLines  = 35;
        int chunk_idx = 0;
        for (size_t i = 0; i < lines.size(); i += kStepLines) {
            size_t end_idx = std::min(lines.size(), i + kChunkLines);
            ParsedFileData::ChunkRec cr;
            cr.chunk_index = chunk_idx++;
            cr.line_start  = lines[i].line_no;
            cr.line_end    = lines[end_idx - 1].line_no;
            cr.byte_start  = lines[i].byte_start;
            cr.byte_end    = lines[end_idx - 1].byte_end;
            // The chunk text is the exact source slice its address describes:
            // reconstructed/trimmed lines would not match byte-for-byte.
            cr.content     = content.substr(
                    static_cast<size_t>(cr.byte_start),
                    static_cast<size_t>(cr.byte_end - cr.byte_start));
            out.chunks.push_back(std::move(cr));
            if (end_idx == lines.size()) {
                break;
            }
        }
    }

    // Markdown heading tree extraction. The section tree (ids, byte ranges,
    // nesting) is built exactly as before; when the vendored block grammar is
    // linked the heading list itself comes from the AST instead of the line
    // scan, so headings inside fenced code are not misread and setext headings
    // are found.
    if (lang == "markdown") {
        struct PendingHeading {
            int depth;
            std::string section_id;
            std::string title;
            uint64_t byte_start;
            int64_t line_start;
        };
        struct HeadingLine {
            int depth;
            std::string title;
            uint64_t byte_start;
            int64_t line_no;
        };
        std::vector<PendingHeading> stack;
        std::vector<HeadingLine> headings;
        int sec_seq = 0;

        if (server_ts_code_intel::markdown_available()) {
            std::vector<std::string> md_diagnostics;
            for (const auto & h : server_ts_code_intel::parse_markdown_headings(content, &md_diagnostics)) {
                if (h.line < 1 || static_cast<size_t>(h.line) > lines.size()) {
                    continue;
                }
                const auto & ln = lines[static_cast<size_t>(h.line - 1)];
                headings.push_back({h.depth, h.title, ln.byte_start, h.line});
            }
            out.diagnostics = std::move(md_diagnostics);
        } else {
            bool in_fence = false;
            for (const auto & ln : lines) {
                std::string tr = trim_copy(ln.text);
                if (tr.rfind("```", 0) == 0 || tr.rfind("~~~", 0) == 0) {
                    in_fence = !in_fence;
                    continue;
                }
                if (in_fence || tr.empty() || tr[0] != '#') {
                    continue;
                }
                int depth = 0;
                while (depth < 6 && static_cast<size_t>(depth) < tr.size() && tr[static_cast<size_t>(depth)] == '#') {
                    ++depth;
                }
                if (depth == 0 || (static_cast<size_t>(depth) < tr.size() && tr[static_cast<size_t>(depth)] != ' ')) {
                    continue;
                }
                std::string title = trim_copy(tr.substr(static_cast<size_t>(depth)));
                while (!title.empty() && title.back() == '#') {
                    title.pop_back();
                }
                title = trim_copy(title);
                headings.push_back({depth, title, ln.byte_start, ln.line_no});
            }
        }

        for (const auto & heading : headings) {
            while (!stack.empty() && stack.back().depth >= heading.depth) {
                auto top = stack.back();
                stack.pop_back();
                MarkdownSection ms;
                ms.section_id = top.section_id;
                ms.depth = top.depth;
                ms.title = top.title;
                ms.byte_start = top.byte_start;
                ms.byte_end = heading.byte_start;
                ms.line_start = top.line_start;
                ms.line_end = std::max<int64_t>(top.line_start, heading.line_no - 1);
                out.md_sections.push_back(ms);
            }

            std::string sid = "sec_" + std::to_string(++sec_seq) + "_" + slugify(heading.title);
            stack.push_back({heading.depth, sid, heading.title, heading.byte_start, heading.line_no});

            SymbolInfo sym;
            sym.file_path = rel_path;
            sym.name = heading.title;
            sym.qualified_name = sid;
            sym.kind = "section";
            sym.signature = std::string(static_cast<size_t>(heading.depth), '#') + " " + heading.title;
            sym.line_start = heading.line_no;
            sym.line_end = heading.line_no;
            out.symbols.push_back(std::move(sym));
        }

        uint64_t eof_bytes = static_cast<uint64_t>(content.size());
        int64_t eof_line = lines.back().line_no;
        while (!stack.empty()) {
            auto top = stack.back();
            stack.pop_back();
            MarkdownSection ms;
            ms.section_id = top.section_id;
            ms.depth = top.depth;
            ms.title = top.title;
            ms.byte_start = top.byte_start;
            ms.byte_end = eof_bytes;
            ms.line_start = top.line_start;
            ms.line_end = eof_line;
            out.md_sections.push_back(ms);
        }
        std::sort(out.md_sections.begin(), out.md_sections.end(), [](const MarkdownSection & a, const MarkdownSection & b) {
            return a.byte_start < b.byte_start;
        });
        return out;
    }

    // CMake extractor. The AST is parsed here because cmake returns before the
    // generic chain below; a successful parse replaces the line heuristic.
    if (lang == "cmake") {
        bool ts_cmake = false;
        if (server_ts_code_intel::cmake_available()) {
            auto ts = server_ts_code_intel::parse_cmake(content, rel_path);
            if (ts.ok) {
                ts_cmake = true;
                out.diagnostics.insert(out.diagnostics.end(), ts.diagnostics.begin(), ts.diagnostics.end());
                for (auto & s : ts.symbols) {
                    out.symbols.push_back(std::move(s));
                }
                for (auto & e : ts.edges) {
                    out.edges.push_back(std::move(e));
                }
            }
        }
        if (!ts_cmake) {
        for (const auto & ln : lines) {
            std::string tr = trim_copy(ln.text);
            if (tr.empty() || tr[0] == '#') {
                continue;
            }
            std::string low = to_lower(tr);
            auto extract_first_arg = [&](const std::string & kw) -> std::string {
                size_t p = low.find(kw + "(");
                if (p == std::string::npos) return "";
                size_t a = p + kw.size() + 1;
                while (a < tr.size() && std::isspace(static_cast<unsigned char>(tr[a]))) ++a;
                size_t b = a;
                while (b < tr.size() && !std::isspace(static_cast<unsigned char>(tr[b])) && tr[b] != ')' && tr[b] != '"') ++b;
                return tr.substr(a, b - a);
            };
            for (const char * kw : {"project", "add_library", "add_executable", "function", "macro"}) {
                std::string arg = extract_first_arg(kw);
                if (!arg.empty()) {
                    SymbolInfo sym;
                    sym.file_path = rel_path;
                    sym.name = arg;
                    sym.qualified_name = arg;
                    sym.kind = (std::strcmp(kw, "function") == 0 || std::strcmp(kw, "macro") == 0) ? "function" : "target";
                    sym.signature = tr;
                    sym.line_start = ln.line_no;
                    sym.line_end = ln.line_no;
                    out.symbols.push_back(std::move(sym));
                }
            }
            for (const char * inc_kw : {"include", "add_subdirectory"}) {
                std::string arg = extract_first_arg(inc_kw);
                if (!arg.empty()) {
                    EdgeInfo e;
                    e.from_file = rel_path;
                    e.from_symbol = "cmake";
                    e.to_symbol = arg;
                    e.to_file = arg;
                    e.edge_kind = "include";
                    e.line = ln.line_no;
                    out.edges.push_back(std::move(e));
                }
            }
        }
        }
        return out;
    }

    // Real AST parse for Python when the vendored tree-sitter grammar is
    // linked. Its symbols/edges replace the line heuristics for this file;
    // the heuristic scanner below is skipped for Python in that case.
    bool ts_python = false;
    if (lang == "python" && server_ts_code_intel::python_available()) {
        auto ts = server_ts_code_intel::parse_python(content, rel_path);
        if (ts.ok) {
            ts_python = true;
            out.diagnostics = std::move(ts.diagnostics);
            for (auto & s : ts.symbols) {
                out.symbols.push_back(std::move(s));
            }
            for (auto & e : ts.edges) {
                out.edges.push_back(std::move(e));
            }
        }
    }

    // Real AST parse when the vendored grammars are linked: its symbols/edges
    // replace the line heuristics for these files (skipped below), so nothing
    // is counted twice. A header the C grammar cannot parse is retried as C++
    // before its diagnostics are trusted.
    bool ts_native = false;
    auto merge_ts = [&](server_ts_code_intel::parse_result ts) {
        ts_native = true;
        out.diagnostics.insert(out.diagnostics.end(), ts.diagnostics.begin(), ts.diagnostics.end());
        for (auto & s : ts.symbols) {
            out.symbols.push_back(std::move(s));
        }
        for (auto & e : ts.edges) {
            out.edges.push_back(std::move(e));
        }
    };
    if (lang == "c" && server_ts_code_intel::c_available()) {
        auto ts = server_ts_code_intel::parse_c(content, rel_path);
        if (ts.ok) {
            if (ts.has_error && server_ts_code_intel::cpp_available()) {
                auto cpp = server_ts_code_intel::parse_cpp(content, rel_path);
                if (cpp.ok && !cpp.has_error) ts = std::move(cpp);
            }
            merge_ts(std::move(ts));
        }
    } else if (lang == "cpp" && server_ts_code_intel::cpp_available()) {
        auto ts = server_ts_code_intel::parse_cpp(content, rel_path);
        if (ts.ok) merge_ts(std::move(ts));
    } else if (lang == "rust" && server_ts_code_intel::rust_available()) {
        auto ts = server_ts_code_intel::parse_rust(content, rel_path);
        if (ts.ok) merge_ts(std::move(ts));
    } else if (lang == "typescript" && server_ts_code_intel::ts_available()) {
        const bool tsx_ext = rel_path.size() >= 4 && rel_path.compare(rel_path.size() - 4, 4, ".tsx") == 0;
        const bool ts_ext  = rel_path.size() >= 3 && rel_path.compare(rel_path.size() - 3, 3, ".ts") == 0;
        if (tsx_ext || ts_ext) {
            auto ts = tsx_ext && server_ts_code_intel::tsx_available()
                    ? server_ts_code_intel::parse_tsx(content, rel_path)
                    : server_ts_code_intel::parse_ts(content, rel_path);
            if (ts.ok) merge_ts(std::move(ts));
        }
    } else if (lang == "javascript" && server_ts_code_intel::js_available()) {
        const bool js_ext = (rel_path.size() >= 3 && rel_path.compare(rel_path.size() - 3, 3, ".js") == 0) ||
                (rel_path.size() >= 4 && (rel_path.compare(rel_path.size() - 4, 4, ".mjs") == 0 ||
                                          rel_path.compare(rel_path.size() - 4, 4, ".cjs") == 0));
        if (js_ext) {
            auto ts = server_ts_code_intel::parse_js(content, rel_path);
            if (ts.ok) merge_ts(std::move(ts));
        }
    } else if (lang == "go" && server_ts_code_intel::go_available()) {
        auto ts = server_ts_code_intel::parse_go(content, rel_path);
        if (ts.ok) merge_ts(std::move(ts));
    } else if (lang == "powershell" && server_ts_code_intel::powershell_available()) {
        auto ts = server_ts_code_intel::parse_powershell(content, rel_path);
        if (ts.ok) merge_ts(std::move(ts));
    }

    // C / C++ / Python / JS / TS / PS1 / Rust extractor
    std::string active_ns;
    std::string active_fn;
    int brace_depth = 0;
    int ns_brace_depth = -1;
    int fn_brace_depth = -1;
    bool in_block_comment = false;

    for (const auto & ln : lines) {
        std::string raw = ln.text;
        std::string tr = trim_copy(raw);
        if (tr.empty()) {
            continue;
        }

        // Basic block comment handling for C-like languages
        if (lang == "c" || lang == "cpp" || lang == "javascript" || lang == "typescript" || lang == "rust") {
            if (in_block_comment) {
                size_t end_c = tr.find("*/");
                if (end_c != std::string::npos) {
                    in_block_comment = false;
                    tr = trim_copy(tr.substr(end_c + 2));
                    if (tr.empty()) continue;
                } else {
                    continue;
                }
            }
            if (tr.rfind("//", 0) == 0) {
                continue;
            }
            if (tr.rfind("/*", 0) == 0) {
                size_t end_c = tr.find("*/", 2);
                if (end_c == std::string::npos) {
                    in_block_comment = true;
                    continue;
                }
                tr = trim_copy(tr.substr(end_c + 2));
                if (tr.empty()) continue;
            }
        } else if (tr[0] == '#') {
            continue;
        }

        // Includes / imports
        if (!ts_native && (lang == "c" || lang == "cpp") && tr.rfind("#include", 0) == 0) {
            size_t q1 = tr.find('"');
            size_t q2 = (q1 != std::string::npos) ? tr.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                EdgeInfo e;
                e.from_file = rel_path;
                e.from_symbol = active_ns;
                e.to_symbol = tr.substr(q1 + 1, q2 - q1 - 1);
                e.to_file = e.to_symbol;
                e.edge_kind = "include";
                e.line = ln.line_no;
                out.edges.push_back(std::move(e));
            }
            continue;
        }

        if (lang == "python" && !ts_python && (tr.rfind("import ", 0) == 0 || tr.rfind("from ", 0) == 0)) {
            std::istringstream iss(tr);
            std::string kw, mod;
            iss >> kw >> mod;
            if (!mod.empty()) {
                EdgeInfo e;
                e.from_file = rel_path;
                e.from_symbol = active_fn;
                e.to_symbol = mod;
                e.edge_kind = "import";
                e.line = ln.line_no;
                out.edges.push_back(std::move(e));
            }
            continue;
        }

        if ((lang == "javascript" || lang == "typescript") && !ts_native &&
            (tr.rfind("import ", 0) == 0 || tr.find("require(") != std::string::npos)) {
            size_t q1 = tr.find_first_of("'\"");
            size_t q2 = (q1 != std::string::npos) ? tr.find(tr[q1], q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                EdgeInfo e;
                e.from_file = rel_path;
                e.from_symbol = active_fn;
                e.to_symbol = tr.substr(q1 + 1, q2 - q1 - 1);
                e.to_file = e.to_symbol;
                e.edge_kind = "import";
                e.line = ln.line_no;
                out.edges.push_back(std::move(e));
            }
        }

        if (lang == "powershell" && !ts_native && (tr.rfind("Import-Module ", 0) == 0 || tr.rfind(". ", 0) == 0)) {
            std::istringstream iss(tr);
            std::string kw, target;
            iss >> kw >> target;
            if (!target.empty()) {
                EdgeInfo e;
                e.from_file = rel_path;
                e.to_symbol = target;
                e.to_file = target;
                e.edge_kind = "import";
                e.line = ln.line_no;
                out.edges.push_back(std::move(e));
            }
        }

        // Definitions
        auto emit_symbol = [&](const std::string & name, const std::string & kind, const std::string & sig) {
            SymbolInfo sym;
            sym.file_path = rel_path;
            sym.name = name;
            sym.qualified_name = active_ns.empty() ? name : (active_ns + "::" + name);
            sym.kind = kind;
            sym.signature = sig;
            sym.line_start = ln.line_no;
            sym.line_end = ln.line_no;
            out.symbols.push_back(std::move(sym));
        };

        if (!ts_native && (lang == "c" || lang == "cpp" || lang == "rust" || lang == "javascript" || lang == "typescript")) {
            // namespace
            if (lang == "cpp" && tr.rfind("namespace ", 0) == 0) {
                std::istringstream iss(tr);
                std::string kw, ns_name;
                iss >> kw >> ns_name;
                while (!ns_name.empty() && !is_ident_char(ns_name.back())) {
                    ns_name.pop_back();
                }
                if (!ns_name.empty() && ns_name != "{") {
                    active_ns = ns_name;
                    ns_brace_depth = brace_depth;
                    emit_symbol(ns_name, "namespace", tr);
                }
            }
            // class / struct / enum
            for (const char * kw : {"class ", "struct ", "enum "}) {
                size_t kw_len = std::strlen(kw);
                std::string check = tr;
                if (check.rfind("export ", 0) == 0) check = trim_copy(check.substr(7));
                if (check.rfind("pub ", 0) == 0) check = trim_copy(check.substr(4));
                if (check.rfind(kw, 0) == 0) {
                    std::string rest = trim_copy(check.substr(kw_len));
                    if (std::strcmp(kw, "enum ") == 0 && rest.rfind("class ", 0) == 0) {
                        rest = trim_copy(rest.substr(6));
                    }
                    if (std::strcmp(kw, "enum ") == 0 && rest.rfind("struct ", 0) == 0) {
                        rest = trim_copy(rest.substr(7));
                    }
                    size_t end_id = 0;
                    while (end_id < rest.size() && is_ident_char(rest[end_id])) {
                        ++end_id;
                    }
                    std::string name = rest.substr(0, end_id);
                    // Exclude forward declarations `struct foo;` unless it has `{`
                    if (!name.empty() && (tr.find(';') == std::string::npos || tr.find('{') != std::string::npos)) {
                        std::string kname = trim_copy(kw);
                        emit_symbol(name, kname, tr);
                    }
                }
            }

            // Rust fn / JS function
            if (lang == "rust" && (tr.rfind("fn ", 0) == 0 || tr.rfind("pub fn ", 0) == 0)) {
                size_t p = tr.find("fn ");
                std::string rest = trim_copy(tr.substr(p + 3));
                size_t end_id = 0;
                while (end_id < rest.size() && is_ident_char(rest[end_id])) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    active_fn = name;
                    fn_brace_depth = brace_depth;
                    emit_symbol(name, "function", tr);
                }
            } else if ((lang == "javascript" || lang == "typescript") &&
                       (tr.rfind("function ", 0) == 0 || tr.rfind("export function ", 0) == 0 ||
                        tr.rfind("async function ", 0) == 0 || tr.rfind("export async function ", 0) == 0)) {
                size_t p = tr.find("function ");
                std::string rest = trim_copy(tr.substr(p + 9));
                size_t end_id = 0;
                while (end_id < rest.size() && is_ident_char(rest[end_id])) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    active_fn = name;
                    fn_brace_depth = brace_depth;
                    emit_symbol(name, "function", tr);
                }
            } else if (lang == "c" || lang == "cpp") {
                // C/C++ function definition heuristic: `<ret> <name>(...) {` or `)` at top/ns level
                size_t brace_pos = tr.find('{');
                std::string sig_part = (brace_pos != std::string::npos) ? trim_copy(tr.substr(0, brace_pos)) : tr;
                size_t lp = sig_part.find('(');
                size_t rp = (lp != std::string::npos) ? sig_part.rfind(')') : std::string::npos;
                bool looks_like_def = (lp != std::string::npos && rp != std::string::npos && rp > lp &&
                                       sig_part.find(';') == std::string::npos &&
                                       sig_part.find('=') == std::string::npos &&
                                       sig_part[0] != '#' && sig_part[0] != '.');
                if (looks_like_def && (brace_pos != std::string::npos || brace_depth <= 1)) {
                    // Token immediately before '('
                    size_t end_id = lp;
                    while (end_id > 0 && std::isspace(static_cast<unsigned char>(sig_part[end_id - 1]))) {
                        --end_id;
                    }
                    size_t start_id = end_id;
                    while (start_id > 0 && (is_ident_char(sig_part[start_id - 1]) || sig_part[start_id - 1] == ':')) {
                        --start_id;
                    }
                    std::string qname = sig_part.substr(start_id, end_id - start_id);
                    std::string bare = qname;
                    size_t cpos = bare.rfind("::");
                    if (cpos != std::string::npos) {
                        bare = bare.substr(cpos + 2);
                    }
                    if (!bare.empty() && !is_control_keyword(bare) && start_id > 0) {
                        active_fn = bare;
                        fn_brace_depth = brace_depth;
                        emit_symbol(bare, "function", sig_part);
                    }
                }
            }
        } else if (lang == "python" && !ts_python) {
            if (tr.rfind("class ", 0) == 0) {
                std::string rest = trim_copy(tr.substr(6));
                size_t end_id = 0;
                while (end_id < rest.size() && is_ident_char(rest[end_id])) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    emit_symbol(name, "class", tr);
                }
            } else if (tr.rfind("def ", 0) == 0 || tr.rfind("async def ", 0) == 0) {
                size_t p = tr.find("def ");
                std::string rest = trim_copy(tr.substr(p + 4));
                size_t end_id = 0;
                while (end_id < rest.size() && is_ident_char(rest[end_id])) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    active_fn = name;
                    emit_symbol(name, "function", tr);
                }
            }
        } else if (lang == "powershell" && !ts_native) {
            std::string low = to_lower(tr);
            if (low.rfind("function ", 0) == 0) {
                std::string rest = trim_copy(tr.substr(9));
                size_t end_id = 0;
                while (end_id < rest.size() && (is_ident_char(rest[end_id]) || rest[end_id] == '-')) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    active_fn = name;
                    fn_brace_depth = brace_depth;
                    emit_symbol(name, "function", tr);
                }
            } else if (low.rfind("class ", 0) == 0) {
                std::string rest = trim_copy(tr.substr(6));
                size_t end_id = 0;
                while (end_id < rest.size() && is_ident_char(rest[end_id])) ++end_id;
                std::string name = rest.substr(0, end_id);
                if (!name.empty()) {
                    emit_symbol(name, "class", tr);
                }
            }
        }

        // Extract call references inside lines. A real parse already produced
        // them for Python and for C/C++, so the lexical scan is skipped there.
        if (!ts_python && !ts_native) {
            extract_call_edges_from_line(code_only_for_call_scan(tr, lang, in_block_comment),
                    rel_path, active_fn, ln.line_no, out.edges);
        }

        // Track braces
        for (char c : tr) {
            if (c == '{') ++brace_depth;
            else if (c == '}') {
                --brace_depth;
                if (brace_depth <= fn_brace_depth) {
                    active_fn.clear();
                    fn_brace_depth = -1;
                }
                if (brace_depth <= ns_brace_depth) {
                    active_ns.clear();
                    ns_brace_depth = -1;
                }
            }
        }
    }

    // Structural extent: a definition owns its body, not just its signature
    // line. Brace matching for C-like languages, indentation for Python, and
    // the already computed section range for markdown headings. A tree-sitter
    // parse already carries exact AST extents (Python included), so it is
    // left as is.
    if (!ts_native && !ts_python) {
        for (auto & sym : out.symbols) {
            if (sym.line_start <= 0 || static_cast<size_t>(sym.line_start) > lines.size()) {
                continue;
            }
            if (sym.kind == "section") {
                for (const auto & ms : out.md_sections) {
                    if (ms.section_id == sym.qualified_name) {
                        sym.line_end = std::max<int64_t>(sym.line_start, ms.line_end);
                        break;
                    }
                }
                continue;
            }
            const size_t start_idx = static_cast<size_t>(sym.line_start - 1);
            if (lang == "python") {
                const size_t base_indent = indentation_of(lines[start_idx].text);
                int64_t end_line = sym.line_start;
                for (size_t i = start_idx + 1; i < lines.size(); ++i) {
                    if (trim_copy(lines[i].text).empty()) {
                        continue;
                    }
                    if (indentation_of(lines[i].text) <= base_indent) {
                        break;
                    }
                    end_line = lines[i].line_no;
                }
                sym.line_end = std::max<int64_t>(sym.line_start, end_line);
            } else {
                bool in_block = false;
                int depth = 0;
                bool opened = false;
                int64_t end_line = sym.line_start;
                for (size_t i = start_idx; i < lines.size(); ++i) {
                    depth += brace_delta_for_line(lines[i].text, in_block);
                    if (depth > 0) {
                        opened = true;
                    }
                    if (opened && depth <= 0) {
                        end_line = lines[i].line_no;
                        break;
                    }
                }
                sym.line_end = std::max<int64_t>(sym.line_start, end_line);
            }
        }
    }

    return out;
}

namespace {

size_t indentation_of(const std::string & line) {
    size_t n = 0;
    while (n < line.size() && (line[n] == ' ' || line[n] == '\t')) {
        ++n;
    }
    return n;
}

// Net brace change for one line, ignoring line/block comments and string or
// character literals. in_block_comment carries state across lines.
int brace_delta_for_line(const std::string & line, bool & in_block_comment) {
    int delta = 0;
    char quote = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_block_comment) {
            if (c == '*' && i + 1 < line.size() && line[i + 1] == '/') {
                in_block_comment = false;
                ++i;
            }
            continue;
        }
        if (quote != 0) {
            if (c == '\\') {
                ++i;
                continue;
            }
            if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if (c == '/' && i + 1 < line.size()) {
            if (line[i + 1] == '/') {
                break;
            }
            if (line[i + 1] == '*') {
                in_block_comment = true;
                ++i;
                continue;
            }
        }
        if (c == '"' || c == '\'') {
            quote = c;
            continue;
        }
        if (c == '{') {
            ++delta;
        } else if (c == '}') {
            --delta;
        }
    }
    return delta;
}

} // namespace

std::string build_safe_fts_query(const std::string & query) {
    std::vector<std::string> terms;
    std::string cur;
    for (char c : query) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
            cur.push_back(c);
        } else if (!cur.empty()) {
            terms.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) {
        terms.push_back(std::move(cur));
    }
    if (terms.empty()) {
        return "";
    }
    std::string out;
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i > 0) {
            out += " OR ";
        }
        out += "\"" + terms[i] + "\"";
    }
    return out;
}

std::vector<float> l2_normalize(const std::vector<float> & v) {
    double sum_sq = 0.0;
    for (float x : v) {
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    std::vector<float> out = v;
    if (sum_sq > 1e-12) {
        float inv = static_cast<float>(1.0 / std::sqrt(sum_sq));
        for (float & x : out) {
            x *= inv;
        }
    }
    return out;
}

bool wildcard_match(const std::string & pattern, const std::string & text) {
    if (pattern.empty()) {
        return true;
    }
    size_t p = 0, t = 0, star = std::string::npos, match = 0;
    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            match = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++match;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

} // namespace

// -----------------------------------------------------------------------------
// Helper string & JSON methods
// -----------------------------------------------------------------------------

std::string project_type_to_string(ProjectType type) {
    switch (type) {
        case ProjectType::CMakeCpp:   return "CMake/C++";
        case ProjectType::Python:     return "Python";
        case ProjectType::NodeSvelte: return "Node/Svelte";
        case ProjectType::Rust:       return "Rust";
        case ProjectType::Mixed:      return "Mixed";
        default:                      return "Unknown";
    }
}

std::string UntrustedSnippet::wrapped() const {
    std::ostringstream oss;
    oss << trust_boundary_tag << "\n"
        << "<untrusted_data path=\"" << source_path
        << "\" lines=\"" << start_line << "-" << end_line
        << "\" bytes=\"" << byte_start << "-" << byte_end << "\">\n"
        << content << "\n"
        << "</untrusted_data>";
    return oss.str();
}

nlohmann::json UntrustedSnippet::to_json() const {
    return nlohmann::json{
        {"source_path", source_path},
        {"start_line", start_line},
        {"end_line", end_line},
        {"byte_start", byte_start},
        {"byte_end", byte_end},
        {"untrusted_data", true},
        {"trust_boundary_tag", trust_boundary_tag},
        {"content", content}
    };
}

std::string CoverageReport::summary() const {
    std::ostringstream oss;
    oss << "examined " << examined_files << " of " << total_files
        << " files (indexed=" << indexed_files
        << ", skipped=" << skipped_files
        << ", complete=" << (complete ? "true" : "false") << ")";
    return oss.str();
}

nlohmann::json CoverageReport::to_json() const {
    return nlohmann::json{
        {"total_files", total_files},
        {"examined_files", examined_files},
        {"indexed_files", indexed_files},
        {"skipped_files", skipped_files},
        {"complete", complete},
        {"summary", summary()},
        {"unexamined_sample", unexamined_sample}
    };
}

nlohmann::json DefinitionOfDoneReport::to_json() const {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto & o : outcomes) {
        arr.push_back({
            {"id", o.id},
            {"description", o.description},
            {"required", o.required},
            {"passed", o.passed},
            {"evidence", o.evidence}
        });
    }
    return nlohmann::json{
        {"all_required_passed", all_required_passed},
        {"passed_count", passed_count},
        {"total_count", total_count},
        {"missing_required", missing_required},
        {"outcomes", arr}
    };
}

// -----------------------------------------------------------------------------
// WorkspaceIndexer
// -----------------------------------------------------------------------------

WorkspaceIndexer::WorkspaceIndexer() = default;

WorkspaceIndexer::~WorkspaceIndexer() {
    close();
}

namespace {

struct open_progress_ctx {
    std::chrono::steady_clock::time_point deadline;
    std::atomic<bool> * cancelled = nullptr;
};

int open_progress_cb(void * arg) {
    auto * ctx = static_cast<open_progress_ctx *>(arg);
    if (!ctx) return 0;
    if (ctx->cancelled && ctx->cancelled->load(std::memory_order_relaxed)) return 1;
    if (std::chrono::steady_clock::now() >= ctx->deadline) return 1;
    return 0;
}

int64_t query_i64(sqlite3 * db, const char * sql, int64_t fallback = 0) {
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK) return fallback;
    int64_t out = fallback;
    if (sqlite3_step(st) == SQLITE_ROW) out = sqlite3_column_int64(st, 0);
    sqlite3_finalize(st);
    return out;
}

std::string query_str(sqlite3 * db, const char * sql) {
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &st, nullptr) != SQLITE_OK) return {};
    std::string out;
    if (sqlite3_step(st) == SQLITE_ROW) {
        if (const unsigned char * p = sqlite3_column_text(st, 0)) {
            out.assign(reinterpret_cast<const char *>(p), static_cast<size_t>(sqlite3_column_bytes(st, 0)));
        }
    }
    sqlite3_finalize(st);
    return out;
}

bool init_schema_on_handle(sqlite3 * db, std::string * err_out) {
    const char * ddl = R"SQL(
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS files (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            path       TEXT UNIQUE NOT NULL,
            sha256     TEXT NOT NULL,
            git_oid    TEXT,
            mtime_ns   INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            language   TEXT NOT NULL,
            line_count INTEGER NOT NULL,
            examined   INTEGER NOT NULL DEFAULT 1,
            indexed_at INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS symbols (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id        INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            name           TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            kind           TEXT NOT NULL,
            signature      TEXT NOT NULL,
            line_start     INTEGER NOT NULL,
            line_end       INTEGER NOT NULL,
            pagerank       REAL NOT NULL DEFAULT 0.0
        );
        CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
        CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_id);

        CREATE TABLE IF NOT EXISTS edges (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            from_file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            from_symbol  TEXT NOT NULL,
            to_symbol    TEXT NOT NULL,
            to_file_path TEXT NOT NULL,
            edge_kind    TEXT NOT NULL,
            line         INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_edges_to_sym  ON edges(to_symbol);
        CREATE INDEX IF NOT EXISTS idx_edges_to_file ON edges(to_file_path);
        CREATE INDEX IF NOT EXISTS idx_edges_from    ON edges(from_file_id);

        CREATE TABLE IF NOT EXISTS chunks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id     INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            line_start  INTEGER NOT NULL,
            line_end    INTEGER NOT NULL,
            byte_start  INTEGER NOT NULL,
            byte_end    INTEGER NOT NULL,
            content     TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);

        -- Addressable per-chunk provenance: content digest plus the exact
        -- source address it occupies. file_manifest is the ordered ledger over
        -- these rows so a file's chunk set can be verified as one unit.
        CREATE TABLE IF NOT EXISTS chunk_manifest (
            chunk_id        INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
            file_id         INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            source_path     TEXT NOT NULL,
            content_sha256  TEXT NOT NULL,
            byte_start      INTEGER NOT NULL,
            byte_end        INTEGER NOT NULL,
            line_start      INTEGER NOT NULL,
            line_end        INTEGER NOT NULL,
            chunker_version TEXT NOT NULL,
            git_oid         TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_chunk_manifest_file ON chunk_manifest(file_id);

        CREATE TABLE IF NOT EXISTS file_manifest (
            file_id               INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
            content_ledger_sha256 TEXT NOT NULL,
            chunk_count           INTEGER NOT NULL,
            chunker_version       TEXT NOT NULL,
            updated_at            INTEGER NOT NULL
        );

        -- Structural document boundaries (symbols, markdown sections) with
        -- exact byte and line ranges over the source file.
        CREATE TABLE IF NOT EXISTS structure_ranges (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id    INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            kind       TEXT NOT NULL,
            name       TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end   INTEGER NOT NULL,
            byte_start INTEGER NOT NULL,
            byte_end   INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_structure_ranges_file ON structure_ranges(file_id);

        -- Syntax diagnostics from the real parser (tree-sitter): one row per
        -- reported problem, rewritten on every re-index of the file. This is
        -- the feedback channel an LSP bridge would consume after an edit.
        CREATE TABLE IF NOT EXISTS diagnostics (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            line    INTEGER NOT NULL,
            message TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_diagnostics_file ON diagnostics(file_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
            chunk_id UNINDEXED,
            file_path,
            content,
            tokenize = 'unicode61'
        );

        CREATE TABLE IF NOT EXISTS md_sections (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id    INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
            section_id TEXT NOT NULL,
            depth      INTEGER NOT NULL,
            title      TEXT NOT NULL,
            byte_start INTEGER NOT NULL,
            byte_end   INTEGER NOT NULL,
            line_start INTEGER NOT NULL,
            line_end   INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS vectors (
            chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
            dim      INTEGER NOT NULL,
            vec      BLOB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS index_meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chunk_trigrams (
            trigram  TEXT NOT NULL,
            chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
            PRIMARY KEY(trigram, chunk_id)
        );
        -- PRIMARY KEY(trigram, chunk_id) already indexes trigram prefix lookups;
        -- do not create a redundant duplicate idx_chunk_trigrams_tri index.

        CREATE TABLE IF NOT EXISTS coverage_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path  TEXT UNIQUE NOT NULL,
            status     TEXT NOT NULL,
            reason     TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS git_state (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    )SQL";

    char * err_msg = nullptr;
    int rc = sqlite3_exec(db, ddl, nullptr, nullptr, &err_msg);
    if (rc != SQLITE_OK) {
        if (err_out) {
            *err_out = err_msg ? err_msg : "schema init error";
        }
        sqlite3_free(err_msg);
        return false;
    }
    return true;
}

} // namespace

bool WorkspaceIndexer::open(const std::string & root_dir, const std::string & db_path,
                            std::string * err_out, int timeout_ms) {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
        open_timed_out_.store(false, std::memory_order_relaxed);
    }

    std::error_code ec;
    fs::path abs_root = fs::weakly_canonical(fs::path(root_dir), ec);
    if (ec || abs_root.empty()) {
        abs_root = fs::absolute(fs::path(root_dir), ec);
    }
    if (!fs::exists(abs_root, ec) || !fs::is_directory(abs_root, ec)) {
        if (err_out) {
            *err_out = "root directory does not exist: " + root_dir;
        }
        return false;
    }

    std::string norm_root = normalize_slashes(abs_root.string());
    if (!norm_root.empty() && norm_root.back() != '/') {
        norm_root.push_back('/');
    }

    // Honor env override for diagnostics/testing without changing callers.
    if (const char * env_ms = std::getenv("LLAMA_WORKSPACE_INDEX_OPEN_TIMEOUT_MS")) {
        const int parsed = std::atoi(env_ms);
        if (parsed > 0) timeout_ms = parsed;
    }
    const int eff_timeout_ms = std::max(50, timeout_ms);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);
    const bool is_memory = (db_path == ":memory:");

    struct OpenResult {
        sqlite3 * db = nullptr;
        bool ok = false;
        bool timed_out = false;
        std::string err;
    };

    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    auto open_worker = [db_path, eff_timeout_ms, deadline, cancelled]() -> OpenResult {
        OpenResult res;
        sqlite3 * handle = nullptr;
        const int rc = sqlite3_open_v2(
            db_path.c_str(),
            &handle,
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
            nullptr);
        if (rc != SQLITE_OK || !handle) {
            res.err = handle ? sqlite3_errmsg(handle) : "sqlite3_open_v2 failed";
            if (handle) sqlite3_close(handle);
            return res;
        }
        sqlite3_busy_timeout(handle, std::min(eff_timeout_ms, 1000));
        open_progress_ctx pctx{deadline, cancelled.get()};
        sqlite3_progress_handler(handle, 1000, open_progress_cb, &pctx);

        if (cancelled->load(std::memory_order_relaxed) ||
                std::chrono::steady_clock::now() >= deadline) {
            sqlite3_progress_handler(handle, 0, nullptr, nullptr);
            sqlite3_close(handle);
            res.timed_out = true;
            res.err = "workspace index open exceeded time budget";
            return res;
        }

        // Run schema initialization purely on the worker handle — never touch
        // WorkspaceIndexer::db_ from the worker thread (avoids race/UAF on timeout).
        std::string schema_err;
        const bool schema_ok = init_schema_on_handle(handle, &schema_err);
        if (!schema_ok) {
            const bool interrupted = cancelled->load(std::memory_order_relaxed) ||
                    std::chrono::steady_clock::now() >= deadline ||
                    schema_err.find("interrupted") != std::string::npos;
            sqlite3_progress_handler(handle, 0, nullptr, nullptr);
            sqlite3_close(handle);
            res.timed_out = interrupted;
            res.err = interrupted ? "workspace index schema init exceeded time budget" : schema_err;
            return res;
        }

        // One-time manifest backfill, strictly bounded by deadline.
        bool done = false;
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(handle, "SELECT value FROM index_meta WHERE key='manifest_backfill_v1';", -1, &st, nullptr) == SQLITE_OK) {
            done = sqlite3_step(st) == SQLITE_ROW;
            sqlite3_finalize(st);
        }
        if (!done && !cancelled->load(std::memory_order_relaxed) &&
                std::chrono::steady_clock::now() < deadline) {
            sqlite3_exec(handle, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr);
            std::map<int64_t, std::pair<std::string, size_t>> ledgers;
            sqlite3_stmt * st_chunks = nullptr;
            sqlite3_stmt * st_manifest = nullptr;
            bool aborted = false;
            if (sqlite3_prepare_v2(handle,
                    "SELECT c.id, c.file_id, c.chunk_index, c.line_start, c.line_end, c.byte_start, c.byte_end, "
                    "c.content, f.path, COALESCE(f.git_oid,'') FROM chunks c JOIN files f ON f.id=c.file_id "
                    "WHERE c.id NOT IN (SELECT chunk_id FROM chunk_manifest) ORDER BY c.file_id, c.chunk_index;",
                    -1, &st_chunks, nullptr) == SQLITE_OK &&
                sqlite3_prepare_v2(handle,
                    "INSERT OR IGNORE INTO chunk_manifest(chunk_id, file_id, source_path, content_sha256, "
                    "byte_start, byte_end, line_start, line_end, chunker_version, git_oid) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?);", -1, &st_manifest, nullptr) == SQLITE_OK) {
                int step_rc = SQLITE_OK;
                while ((step_rc = sqlite3_step(st_chunks)) == SQLITE_ROW) {
                    if (cancelled->load(std::memory_order_relaxed) ||
                            std::chrono::steady_clock::now() >= deadline) {
                        aborted = true;
                        break;
                    }
                    const int64_t chunk_id = sqlite3_column_int64(st_chunks, 0);
                    const int64_t file_id = sqlite3_column_int64(st_chunks, 1);
                    const int chunk_index = sqlite3_column_int(st_chunks, 2);
                    const int64_t line_start = sqlite3_column_int64(st_chunks, 3);
                    const int64_t line_end = sqlite3_column_int64(st_chunks, 4);
                    const int64_t byte_start = sqlite3_column_int64(st_chunks, 5);
                    const int64_t byte_end = sqlite3_column_int64(st_chunks, 6);
                    const unsigned char * content_ptr = sqlite3_column_text(st_chunks, 7);
                    const int content_bytes = sqlite3_column_bytes(st_chunks, 7);
                    const std::string content = content_ptr
                            ? std::string(reinterpret_cast<const char *>(content_ptr), static_cast<size_t>(content_bytes))
                            : std::string();
                    const unsigned char * path_ptr = sqlite3_column_text(st_chunks, 8);
                    const std::string file_path = path_ptr ? reinterpret_cast<const char *>(path_ptr) : std::string();
                    const unsigned char * oid_ptr = sqlite3_column_text(st_chunks, 9);
                    const std::string oid = oid_ptr ? reinterpret_cast<const char *>(oid_ptr) : std::string();
                    const std::string content_sha = hash_sha256_hex(content.data(), content.size());

                    sqlite3_reset(st_manifest);
                    sqlite3_bind_int64(st_manifest, 1, chunk_id);
                    sqlite3_bind_int64(st_manifest, 2, file_id);
                    sqlite3_bind_text(st_manifest, 3, file_path.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_text(st_manifest, 4, content_sha.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_int64(st_manifest, 5, byte_start);
                    sqlite3_bind_int64(st_manifest, 6, byte_end);
                    sqlite3_bind_int64(st_manifest, 7, line_start);
                    sqlite3_bind_int64(st_manifest, 8, line_end);
                    sqlite3_bind_text(st_manifest, 9, "chunk_v1", -1, SQLITE_STATIC);
                    sqlite3_bind_text(st_manifest, 10, oid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(st_manifest) == SQLITE_DONE) {
                        auto & entry = ledgers[file_id];
                        entry.first += std::to_string(chunk_index) + "|" + std::to_string(byte_start) + "|" +
                                std::to_string(byte_end) + "|" + std::to_string(line_start) + "|" +
                                std::to_string(line_end) + "|" + content_sha + "\n";
                        ++entry.second;
                    }
                }
                if (step_rc == SQLITE_INTERRUPT) aborted = true;
            }
            if (st_manifest) sqlite3_finalize(st_manifest);
            if (st_chunks) sqlite3_finalize(st_chunks);

            if (aborted) {
                sqlite3_exec(handle, "ROLLBACK;", nullptr, nullptr, nullptr);
                sqlite3_progress_handler(handle, 0, nullptr, nullptr);
                sqlite3_close(handle);
                res.timed_out = true;
                res.err = "workspace index manifest backfill exceeded time budget";
                return res;
            }

            sqlite3_stmt * st_lm = nullptr;
            if (sqlite3_prepare_v2(handle,
                    "INSERT OR REPLACE INTO file_manifest(file_id, content_ledger_sha256, chunk_count, "
                    "chunker_version, updated_at) VALUES(?,?,?,?,?);", -1, &st_lm, nullptr) == SQLITE_OK) {
                for (const auto & kv : ledgers) {
                    const std::string ledger_sha = hash_sha256_hex(kv.second.first.data(), kv.second.first.size());
                    sqlite3_reset(st_lm);
                    sqlite3_bind_int64(st_lm, 1, kv.first);
                    sqlite3_bind_text(st_lm, 2, ledger_sha.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_int64(st_lm, 3, static_cast<int64_t>(kv.second.second));
                    sqlite3_bind_text(st_lm, 4, "chunk_v1", -1, SQLITE_STATIC);
                    sqlite3_bind_int64(st_lm, 5, now_epoch_ms());
                    sqlite3_step(st_lm);
                }
                sqlite3_finalize(st_lm);
            }
            sqlite3_exec(handle, "INSERT OR REPLACE INTO index_meta(key,value) VALUES('manifest_backfill_v1','done');", nullptr, nullptr, nullptr);
            sqlite3_exec(handle, "COMMIT;", nullptr, nullptr, nullptr);
        }

        sqlite3_progress_handler(handle, 0, nullptr, nullptr);
        sqlite3_busy_timeout(handle, 2000);
        res.db = handle;
        res.ok = true;
        return res;
    };

    OpenResult res;
    if (is_memory) {
        res = open_worker();
    } else {
        auto promise = std::make_shared<std::promise<OpenResult>>();
        auto fut = promise->get_future();
        std::thread([promise, open_worker, cancelled]() mutable {
            OpenResult r = open_worker();
            if (cancelled->load(std::memory_order_relaxed) && r.db) {
                sqlite3_close(r.db);
                r.db = nullptr;
                r.ok = false;
                r.timed_out = true;
            }
            promise->set_value(std::move(r));
        }).detach();
        if (fut.wait_for(std::chrono::milliseconds(eff_timeout_ms)) != std::future_status::ready) {
            cancelled->store(true, std::memory_order_relaxed);
            open_timed_out_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "workspace-index: open('%s') exceeded %dms budget; continuing without index (lexical fallback active, DB untouched)\n",
                    db_path.c_str(), eff_timeout_ms);
            if (err_out) *err_out = "workspace index open timed out after " + std::to_string(eff_timeout_ms) + "ms";
            return false;
        }
        res = fut.get();
    }

    if (!res.ok || !res.db) {
        if (res.timed_out) {
            open_timed_out_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "workspace-index: open('%s') exceeded %dms budget (%s); continuing without index (lexical fallback active, DB untouched)\n",
                    db_path.c_str(), eff_timeout_ms, res.err.c_str());
        }
        if (err_out) *err_out = res.err;
        return false;
    }

    std::lock_guard<std::mutex> lock(mu_);
    root_dir_ = abs_root.string();
    canonical_root_ = std::move(norm_root);
    db_path_ = db_path;
    db_ = res.db;
    return true;
}

nlohmann::json WorkspaceIndexer::maintenance(const std::string & action, const nlohmann::json & opts) {
    nlohmann::json out = {{"ok", false}, {"action", action}};
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) {
        out["error"] = open_timed_out_.load(std::memory_order_relaxed)
                ? "workspace index skipped (open timed out)" : "workspace index is not open";
        return out;
    }

    auto collect_stats = [&]() {
        nlohmann::json st;
        std::error_code ec;
        uint64_t db_bytes = 0, wal_bytes = 0;
        if (!db_path_.empty() && db_path_ != ":memory:") {
            if (fs::exists(db_path_, ec) && !ec) db_bytes = fs::file_size(db_path_, ec);
            const std::string wal_path = db_path_ + "-wal";
            ec.clear();
            if (fs::exists(wal_path, ec) && !ec) wal_bytes = fs::file_size(wal_path, ec);
        }
        const int64_t page_size = query_i64(db_, "PRAGMA page_size;", 4096);
        const int64_t page_count = query_i64(db_, "PRAGMA page_count;", 0);
        const int64_t freelist_count = query_i64(db_, "PRAGMA freelist_count;", 0);
        const int64_t free_bytes = freelist_count * page_size;
        const std::string journal_mode = query_str(db_, "PRAGMA journal_mode;");

        const int64_t files = query_i64(db_, "SELECT COUNT(*) FROM files;");
        const int64_t chunks = query_i64(db_, "SELECT COUNT(*) FROM chunks;");
        const int64_t symbols = query_i64(db_, "SELECT COUNT(*) FROM symbols;");
        const int64_t edges = query_i64(db_, "SELECT COUNT(*) FROM edges;");
        const int64_t trigrams = query_i64(db_, "SELECT COUNT(*) FROM chunk_trigrams;");
        const int64_t coverage = query_i64(db_, "SELECT COUNT(*) FROM coverage_log;");
        const int64_t structure_ranges = query_i64(db_, "SELECT COUNT(*) FROM structure_ranges;");
        const int64_t diagnostics = query_i64(db_, "SELECT COUNT(*) FROM diagnostics;");
        const int64_t dup_idx = query_i64(db_,
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_chunk_trigrams_tri';");

        nlohmann::json suggested = nlohmann::json::array();
        if (wal_bytes > 16ull * 1024 * 1024) suggested.push_back("checkpoint");
        if ((DEFAULT_MAX_TRIGRAM_ROWS > 0 && trigrams > DEFAULT_MAX_TRIGRAM_ROWS) ||
                (DEFAULT_MAX_EDGE_ROWS > 0 && edges > DEFAULT_MAX_EDGE_ROWS) ||
                (DEFAULT_MAX_COVERAGE_ROWS > 0 && coverage > DEFAULT_MAX_COVERAGE_ROWS) ||
                (DEFAULT_MAX_DIAGNOSTIC_ROWS > 0 && diagnostics > DEFAULT_MAX_DIAGNOSTIC_ROWS) || dup_idx > 0) {
            suggested.push_back("prune");
        }
        if (free_bytes > 16ll * 1024 * 1024 || (page_count > 0 && freelist_count * 10 > page_count)) {
            suggested.push_back("vacuum");
        }

        st["db_bytes"] = db_bytes;
        st["wal_bytes"] = wal_bytes;
        st["page_size"] = page_size;
        st["page_count"] = page_count;
        st["freelist_count"] = freelist_count;
        st["free_bytes"] = free_bytes;
        st["journal_mode"] = journal_mode;
        st["duplicate_trigram_index"] = (dup_idx > 0);
        st["tables"] = {
            {"files", files},
            {"chunks", chunks},
            {"symbols", symbols},
            {"edges", edges},
            {"chunk_trigrams", trigrams},
            {"coverage_log", coverage},
            {"structure_ranges", structure_ranges},
            {"diagnostics", diagnostics},
        };
        st["row_caps"] = {
            {"chunk_trigrams", DEFAULT_MAX_TRIGRAM_ROWS},
            {"edges", DEFAULT_MAX_EDGE_ROWS},
            {"coverage_log", DEFAULT_MAX_COVERAGE_ROWS},
            {"diagnostics", DEFAULT_MAX_DIAGNOSTIC_ROWS},
        };
        st["suggested_actions"] = suggested;
        return st;
    };

    if (action == "stats") {
        out["ok"] = true;
        out["stats"] = collect_stats();
        return out;
    }

    if (action == "checkpoint") {
        sqlite3_stmt * st = nullptr;
        int busy = 0, log = 0, ckpt = 0;
        int rc = sqlite3_prepare_v2(db_, "PRAGMA wal_checkpoint(TRUNCATE);", -1, &st, nullptr);
        if (rc == SQLITE_OK && sqlite3_step(st) == SQLITE_ROW) {
            busy = sqlite3_column_int(st, 0);
            log = sqlite3_column_int(st, 1);
            ckpt = sqlite3_column_int(st, 2);
        }
        if (st) sqlite3_finalize(st);
        out["ok"] = (rc == SQLITE_OK);
        out["checkpoint"] = {{"busy", busy}, {"log_frames", log}, {"checkpointed_frames", ckpt}};
        out["stats"] = collect_stats();
        return out;
    }

    if (action == "prune") {
        const int64_t max_trigrams = opts.value("max_chunk_trigrams", DEFAULT_MAX_TRIGRAM_ROWS);
        const int64_t max_edges = opts.value("max_edges", DEFAULT_MAX_EDGE_ROWS);
        const int64_t max_coverage = opts.value("max_coverage_log", DEFAULT_MAX_COVERAGE_ROWS);
        const int64_t max_diag = opts.value("max_diagnostics", DEFAULT_MAX_DIAGNOSTIC_ROWS);
        nlohmann::json deleted = nlohmann::json::object();

        char * err_msg = nullptr;
        sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, &err_msg);
        if (err_msg) {
            out["error"] = err_msg;
            sqlite3_free(err_msg);
            return out;
        }
        // 9.15 - every step of this transaction is checked; any failure rolls
        // back so the prior usable index is preserved and no durable prune is
        // claimed before a successful COMMIT.
        bool txn_failed = false;
        std::string txn_error;
        // Drop redundant index duplicating PRIMARY KEY(trigram, chunk_id).
        const bool had_dup = query_i64(db_,
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_chunk_trigrams_tri';") > 0;
        if (had_dup) {
            char * drop_err = nullptr;
            if (sqlite3_exec(db_, "DROP INDEX IF EXISTS idx_chunk_trigrams_tri;", nullptr, nullptr, &drop_err) != SQLITE_OK) {
                txn_failed = true;
                txn_error = drop_err ? drop_err : sqlite3_errmsg(db_);
                if (drop_err) sqlite3_free(drop_err);
            }
        }
        deleted["dropped_duplicate_trigram_index"] = had_dup;

        auto prune_table = [&](const char * name, const char * sql, int64_t cap) {
            if (cap <= 0 || txn_failed) return;
            sqlite3_stmt * pst = nullptr;
            if (sqlite3_prepare_v2(db_, sql, -1, &pst, nullptr) != SQLITE_OK) {
                txn_failed = true;
                txn_error = sqlite3_errmsg(db_);
                return;
            }
            int rc = sqlite3_bind_int64(pst, 1, cap);
            if (rc == SQLITE_OK) rc = sqlite3_step(pst);
            if (rc != SQLITE_DONE) {
                txn_failed = true;
                txn_error = sqlite3_errmsg(db_);
            } else {
                deleted[name] = sqlite3_changes(db_);
            }
            sqlite3_finalize(pst);
        };
        prune_table("coverage_log",
                "DELETE FROM coverage_log WHERE id NOT IN ("
                "SELECT id FROM coverage_log ORDER BY updated_at DESC, id DESC LIMIT ?1);",
                max_coverage);
        prune_table("diagnostics",
                "DELETE FROM diagnostics WHERE id NOT IN ("
                "SELECT id FROM diagnostics ORDER BY id DESC LIMIT ?1);",
                max_diag);
        prune_table("edges",
                "DELETE FROM edges WHERE id NOT IN ("
                "SELECT e.id FROM edges e LEFT JOIN files f ON f.id=e.from_file_id "
                "ORDER BY COALESCE(f.indexed_at,0) DESC, e.id DESC LIMIT ?1);",
                max_edges);
        if (!txn_failed && max_trigrams > 0 && query_i64(db_, "SELECT COUNT(*) FROM chunk_trigrams;") > max_trigrams) {
            sqlite3_stmt * tst = nullptr;
            if (sqlite3_prepare_v2(db_,
                    "DELETE FROM chunk_trigrams WHERE rowid NOT IN ("
                    "SELECT t.rowid FROM chunk_trigrams t JOIN chunks c ON c.id=t.chunk_id "
                    "JOIN files f ON f.id=c.file_id ORDER BY f.indexed_at DESC, t.chunk_id DESC LIMIT ?1);",
                    -1, &tst, nullptr) != SQLITE_OK) {
                txn_failed = true;
                txn_error = sqlite3_errmsg(db_);
            } else {
                int rc = sqlite3_bind_int64(tst, 1, max_trigrams);
                if (rc == SQLITE_OK) rc = sqlite3_step(tst);
                if (rc != SQLITE_DONE) {
                    txn_failed = true;
                    txn_error = sqlite3_errmsg(db_);
                } else {
                    deleted["chunk_trigrams"] = sqlite3_changes(db_);
                }
                sqlite3_finalize(tst);
            }
        } else {
            deleted["chunk_trigrams"] = 0;
        }
        if (txn_failed) {
            sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
            out["ok"] = false;
            out["error"] = txn_error.empty() ? "prune transaction failed" : txn_error;
            out["rolled_back"] = true;
            return out;
        }
        {
            char * commit_err = nullptr;
            const int rc = sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, &commit_err);
            if (rc != SQLITE_OK) {
                sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
                out["ok"] = false;
                out["error"] = commit_err ? commit_err : sqlite3_errmsg(db_);
                out["rolled_back"] = true;
                if (commit_err) sqlite3_free(commit_err);
                return out;
            }
        }
        out["ok"] = true;
        out["deleted"] = deleted;
        out["stats"] = collect_stats();
        return out;
    }

    if (action == "vacuum") {
        // Explicit only — never invoked automatically at startup.
        const auto before = collect_stats();
        char * err_msg = nullptr;
        const int rc = sqlite3_exec(db_, "VACUUM;", nullptr, nullptr, &err_msg);
        if (rc != SQLITE_OK) {
            out["error"] = err_msg ? err_msg : sqlite3_errmsg(db_);
            if (err_msg) sqlite3_free(err_msg);
            return out;
        }
        out["ok"] = true;
        out["before"] = before;
        out["stats"] = collect_stats();
        return out;
    }

    out["error"] = "unknown maintenance action '" + action + "' (expected stats, checkpoint, prune, vacuum)";
    return out;
}

void WorkspaceIndexer::close() {
    std::lock_guard<std::mutex> lock(mu_);
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
    }
}

bool WorkspaceIndexer::is_open() const {
    std::lock_guard<std::mutex> lock(mu_);
    return db_ != nullptr;
}

bool WorkspaceIndexer::init_schema(std::string * err_out) {
    return init_schema_on_handle(db_, err_out);
}

std::string WorkspaceIndexer::normalize_rel_path(const std::string & path) const {
    std::error_code ec;
    fs::path p(path);
    fs::path abs_p = p.is_absolute() ? fs::weakly_canonical(p, ec) : fs::weakly_canonical(fs::path(root_dir_) / p, ec);
    if (ec || abs_p.empty()) {
        abs_p = p.is_absolute() ? p : (fs::path(root_dir_) / p);
    }
    std::string abs_norm = normalize_slashes(abs_p.string());
#if defined(_WIN32)
    std::string abs_low = to_lower(abs_norm);
    std::string root_low = to_lower(canonical_root_);
    if (abs_low.rfind(root_low, 0) == 0) {
        return abs_norm.substr(canonical_root_.size());
    }
#else
    if (abs_norm.rfind(canonical_root_, 0) == 0) {
        return abs_norm.substr(canonical_root_.size());
    }
#endif
    return normalize_slashes(path);
}

bool WorkspaceIndexer::is_path_within_root(const std::string & abs_path) const {
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(fs::path(abs_path), ec);
    if (ec) {
        return false;
    }
    std::string norm = normalize_slashes(canon.string());
#if defined(_WIN32)
    return to_lower(norm).rfind(to_lower(canonical_root_), 0) == 0 ||
           to_lower(norm + "/") == to_lower(canonical_root_);
#else
    return norm.rfind(canonical_root_, 0) == 0 || (norm + "/") == canonical_root_;
#endif
}

bool WorkspaceIndexer::remove_file_locked(const std::string & rel_path) {
    if (!db_) return false;
    sqlite3_stmt * st_fts = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM fts_chunks WHERE file_path = ?;", -1, &st_fts, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st_fts, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(st_fts);
        sqlite3_finalize(st_fts);
    }
    sqlite3_stmt * st_del = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM files WHERE path = ?;", -1, &st_del, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st_del, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(st_del);
        sqlite3_finalize(st_del);
    }
    sqlite3_stmt * st_cov = nullptr;
    if (sqlite3_prepare_v2(db_, "DELETE FROM coverage_log WHERE file_path = ?;", -1, &st_cov, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st_cov, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(st_cov);
        sqlite3_finalize(st_cov);
    }
    return true;
}

bool WorkspaceIndexer::upsert_file_locked(
    const std::string & rel_path,
    const std::string & abs_path,
    const std::string & git_oid,
    int64_t mtime_ns,
    int64_t size_bytes,
    bool * reindexed_out) {
    if (reindexed_out) *reindexed_out = false;
    if (!db_) return false;

    auto record_cov = [&](const char * status, const char * reason) {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO coverage_log(file_path, status, reason, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(file_path) DO UPDATE SET status=excluded.status, reason=excluded.reason, updated_at=excluded.updated_at;",
                -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 2, status, -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 3, reason, -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 4, now_epoch_ms());
            sqlite3_step(st);
            sqlite3_finalize(st);
        }
    };

    // Check existing record
    int64_t existing_id = 0;
    std::string existing_sha;
    std::string existing_oid;
    int64_t existing_mtime = -1;
    int64_t existing_size = -1;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT id, sha256, COALESCE(git_oid, ''), mtime_ns, size_bytes FROM files WHERE path = ?;",
                -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(st) == SQLITE_ROW) {
                existing_id    = sqlite3_column_int64(st, 0);
                existing_sha   = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                existing_oid   = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
                existing_mtime = sqlite3_column_int64(st, 3);
                existing_size  = sqlite3_column_int64(st, 4);
            }
            sqlite3_finalize(st);
        }
    }

    if (existing_id != 0 &&
        existing_mtime == mtime_ns &&
        existing_size == size_bytes &&
        (git_oid.empty() || existing_oid == git_oid)) {
        record_cov("examined", "unchanged_stat_oid");
        return true;
    }

    std::string bytes;
    if (!read_file_bytes(fs::path(abs_path), bytes)) {
        record_cov("skipped", "read_error");
        return false;
    }

    if (is_binary_buffer(bytes)) {
        record_cov("skipped", "binary_file");
        return true;
    }

    std::string sha = hash_sha256_hex(bytes.data(), bytes.size());
    if (existing_id != 0 && existing_sha == sha) {
        // Content didn't change (mtime-only touch); update metadata only
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "UPDATE files SET git_oid=?, mtime_ns=?, size_bytes=?, indexed_at=? WHERE id=?;",
                -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, git_oid.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st, 2, mtime_ns);
            sqlite3_bind_int64(st, 3, size_bytes);
            sqlite3_bind_int64(st, 4, now_epoch_ms());
            sqlite3_bind_int64(st, 5, existing_id);
            sqlite3_step(st);
            sqlite3_finalize(st);
        }
        record_cov("examined", "unchanged_sha256");
        return true;
    }

    std::string lang = detect_language(rel_path);
    ParsedFileData parsed = parse_file_structure(rel_path, lang, bytes);

    // Clear old dependent records if updating
    if (existing_id != 0) {
        sqlite3_stmt * st_fts = nullptr;
        if (sqlite3_prepare_v2(db_, "DELETE FROM fts_chunks WHERE file_path = ?;", -1, &st_fts, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st_fts, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(st_fts);
            sqlite3_finalize(st_fts);
        }
        for (const char * tbl : {"symbols", "edges", "chunks", "md_sections", "diagnostics"}) {
            std::string sql = std::string("DELETE FROM ") + tbl + " WHERE file_id = ?;";
            if (std::strcmp(tbl, "edges") == 0) {
                sql = "DELETE FROM edges WHERE from_file_id = ?;";
            }
            sqlite3_stmt * st_c = nullptr;
            if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &st_c, nullptr) == SQLITE_OK) {
                sqlite3_bind_int64(st_c, 1, existing_id);
                sqlite3_step(st_c);
                sqlite3_finalize(st_c);
            }
        }
        sqlite3_stmt * st_up = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "UPDATE files SET sha256=?, git_oid=?, mtime_ns=?, size_bytes=?, language=?, line_count=?, examined=1, indexed_at=? WHERE id=?;",
                -1, &st_up, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st_up, 1, sha.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st_up, 2, git_oid.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st_up, 3, mtime_ns);
            sqlite3_bind_int64(st_up, 4, size_bytes);
            sqlite3_bind_text(st_up, 5, lang.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st_up, 6, parsed.line_count);
            sqlite3_bind_int64(st_up, 7, now_epoch_ms());
            sqlite3_bind_int64(st_up, 8, existing_id);
            sqlite3_step(st_up);
            sqlite3_finalize(st_up);
        }
    } else {
        sqlite3_stmt * st_ins = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO files(path, sha256, git_oid, mtime_ns, size_bytes, language, line_count, examined, indexed_at) "
                "VALUES(?,?,?,?,?,?,?,1,?);",
                -1, &st_ins, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st_ins, 1, rel_path.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st_ins, 2, sha.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st_ins, 3, git_oid.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st_ins, 4, mtime_ns);
            sqlite3_bind_int64(st_ins, 5, size_bytes);
            sqlite3_bind_text(st_ins, 6, lang.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int64(st_ins, 7, parsed.line_count);
            sqlite3_bind_int64(st_ins, 8, now_epoch_ms());
            sqlite3_step(st_ins);
            sqlite3_finalize(st_ins);
            existing_id = sqlite3_last_insert_rowid(db_);
        }
    }

    if (existing_id == 0) {
        return false;
    }

    // Insert symbols
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO symbols(file_id, name, qualified_name, kind, signature, line_start, line_end, pagerank) "
                "VALUES(?,?,?,?,?,?,?,0.0);",
                -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & s : parsed.symbols) {
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                sqlite3_bind_text(st, 2, s.name.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 3, s.qualified_name.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 4, s.kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 5, s.signature.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 6, s.line_start);
                sqlite3_bind_int64(st, 7, s.line_end);
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
    }

    // Insert syntax diagnostics (tree-sitter), if any.
    if (!parsed.diagnostics.empty()) {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO diagnostics(file_id, line, message) VALUES(?,?,?);",
                -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & msg : parsed.diagnostics) {
                // Messages are "line N: ..."; the line is duplicated into its
                // own column so consumers can query by position.
                int64_t line = 0;
                if (msg.rfind("line ", 0) == 0) {
                    try {
                        line = std::stoll(msg.substr(5));
                    } catch (...) {
                        line = 0;
                    }
                }
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                sqlite3_bind_int64(st, 2, line);
                sqlite3_bind_text(st, 3, msg.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
    }

    // Insert edges
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO edges(from_file_id, from_symbol, to_symbol, to_file_path, edge_kind, line) "
                "VALUES(?,?,?,?,?,?);",
                -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & e : parsed.edges) {
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                sqlite3_bind_text(st, 2, e.from_symbol.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 3, e.to_symbol.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 4, e.to_file.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 5, e.edge_kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 6, e.line);
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
    }

    // Insert chunks + FTS5 + per-chunk manifest. The file manifest is the
    // ordered digest over exactly these rows, so the chunk set is verifiable
    // as one unit and addressable per chunk.
    {
        sqlite3_stmt * st_c = nullptr;
        sqlite3_stmt * st_f = nullptr;
        sqlite3_stmt * st_m = nullptr;
        std::string ledger;
        size_t manifest_chunks = 0;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO chunks(file_id, chunk_index, line_start, line_end, byte_start, byte_end, content) "
                "VALUES(?,?,?,?,?,?,?);",
                -1, &st_c, nullptr) == SQLITE_OK &&
            sqlite3_prepare_v2(
                db_,
                "INSERT INTO fts_chunks(chunk_id, file_path, content) VALUES(?,?,?);",
                -1, &st_f, nullptr) == SQLITE_OK &&
            sqlite3_prepare_v2(
                db_,
                "INSERT INTO chunk_manifest(chunk_id, file_id, source_path, content_sha256, byte_start, "
                "byte_end, line_start, line_end, chunker_version, git_oid) VALUES(?,?,?,?,?,?,?,?,?,?);",
                -1, &st_m, nullptr) == SQLITE_OK) {
            for (const auto & c : parsed.chunks) {
                sqlite3_reset(st_c);
                sqlite3_bind_int64(st_c, 1, existing_id);
                sqlite3_bind_int(st_c, 2, c.chunk_index);
                sqlite3_bind_int64(st_c, 3, c.line_start);
                sqlite3_bind_int64(st_c, 4, c.line_end);
                sqlite3_bind_int64(st_c, 5, static_cast<int64_t>(c.byte_start));
                sqlite3_bind_int64(st_c, 6, static_cast<int64_t>(c.byte_end));
                sqlite3_bind_text(st_c, 7, c.content.c_str(), static_cast<int>(c.content.size()), SQLITE_TRANSIENT);
                if (sqlite3_step(st_c) == SQLITE_DONE) {
                    int64_t chunk_id = sqlite3_last_insert_rowid(db_);
                    sqlite3_reset(st_f);
                    sqlite3_bind_int64(st_f, 1, chunk_id);
                    sqlite3_bind_text(st_f, 2, rel_path.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_text(st_f, 3, c.content.c_str(), static_cast<int>(c.content.size()), SQLITE_TRANSIENT);
                    sqlite3_step(st_f);

                    const std::string content_sha = hash_sha256_hex(c.content.data(), c.content.size());
                    sqlite3_reset(st_m);
                    sqlite3_bind_int64(st_m, 1, chunk_id);
                    sqlite3_bind_int64(st_m, 2, existing_id);
                    sqlite3_bind_text(st_m, 3, rel_path.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_text(st_m, 4, content_sha.c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_int64(st_m, 5, static_cast<int64_t>(c.byte_start));
                    sqlite3_bind_int64(st_m, 6, static_cast<int64_t>(c.byte_end));
                    sqlite3_bind_int64(st_m, 7, c.line_start);
                    sqlite3_bind_int64(st_m, 8, c.line_end);
                    sqlite3_bind_text(st_m, 9, "chunk_v1", -1, SQLITE_STATIC);
                    sqlite3_bind_text(st_m, 10, git_oid.c_str(), -1, SQLITE_TRANSIENT);
                    if (sqlite3_step(st_m) == SQLITE_DONE) {
                        ++manifest_chunks;
                    }
                    ledger += std::to_string(c.chunk_index) + "|" + std::to_string(c.byte_start) + "|" +
                              std::to_string(c.byte_end) + "|" + std::to_string(c.line_start) + "|" +
                              std::to_string(c.line_end) + "|" + content_sha + "\n";

                    sqlite3_stmt * st_tri = nullptr;
                    if (sqlite3_prepare_v2(db_, "INSERT OR IGNORE INTO chunk_trigrams(trigram, chunk_id) VALUES(?,?);", -1, &st_tri, nullptr) == SQLITE_OK) {
                        const std::string lowered = to_lower(rel_path + "\n" + c.content);
                        std::unordered_set<std::string> unique_tris;
                        for (size_t ti = 0; ti + 3 <= lowered.size(); ++ti) {
                            const char a = lowered[ti], b = lowered[ti + 1], cc = lowered[ti + 2];
                            if (std::isspace(static_cast<unsigned char>(a)) && std::isspace(static_cast<unsigned char>(b))) continue;
                            unique_tris.emplace(lowered.substr(ti, 3));
                        }
                        for (const auto & tri : unique_tris) {
                            sqlite3_reset(st_tri);
                            sqlite3_bind_text(st_tri, 1, tri.c_str(), 3, SQLITE_TRANSIENT);
                            sqlite3_bind_int64(st_tri, 2, chunk_id);
                            sqlite3_step(st_tri);
                        }
                        sqlite3_finalize(st_tri);
                    }
                }
            }
        }
        if (st_c) sqlite3_finalize(st_c);
        if (st_f) sqlite3_finalize(st_f);
        if (st_m) sqlite3_finalize(st_m);

        if (!ledger.empty()) {
            const std::string ledger_sha = hash_sha256_hex(ledger.data(), ledger.size());
            sqlite3_stmt * st_lm = nullptr;
            if (sqlite3_prepare_v2(
                    db_,
                    "INSERT OR REPLACE INTO file_manifest(file_id, content_ledger_sha256, chunk_count, "
                    "chunker_version, updated_at) VALUES(?,?,?,?,?);",
                    -1, &st_lm, nullptr) == SQLITE_OK) {
                sqlite3_bind_int64(st_lm, 1, existing_id);
                sqlite3_bind_text(st_lm, 2, ledger_sha.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st_lm, 3, static_cast<int64_t>(manifest_chunks));
                sqlite3_bind_text(st_lm, 4, "chunk_v1", -1, SQLITE_STATIC);
                sqlite3_bind_int64(st_lm, 5, now_epoch_ms());
                sqlite3_step(st_lm);
                sqlite3_finalize(st_lm);
            }
        }
    }

    // Insert Markdown sections
    if (!parsed.md_sections.empty()) {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "INSERT INTO md_sections(file_id, section_id, depth, title, byte_start, byte_end, line_start, line_end) "
                "VALUES(?,?,?,?,?,?,?,?);",
                -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & m : parsed.md_sections) {
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                sqlite3_bind_text(st, 2, m.section_id.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int(st, 3, m.depth);
                sqlite3_bind_text(st, 4, m.title.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 5, static_cast<int64_t>(m.byte_start));
                sqlite3_bind_int64(st, 6, static_cast<int64_t>(m.byte_end));
                sqlite3_bind_int64(st, 7, m.line_start);
                sqlite3_bind_int64(st, 8, m.line_end);
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
    }

    // Structural boundaries with exact byte ranges: symbol definitions from
    // the parser and markdown sections from the document splitter.
    {
        std::vector<int64_t> line_offsets;
        line_offsets.push_back(0);
        for (size_t i = 0; i < bytes.size(); ++i) {
            if (bytes[i] == '\n') {
                line_offsets.push_back(static_cast<int64_t>(i + 1));
            }
        }
        auto byte_for_line = [&](int64_t line) -> int64_t {
            if (line <= 0) return 0;
            const size_t idx = static_cast<size_t>(line - 1);
            return idx >= line_offsets.size() ? static_cast<int64_t>(bytes.size()) : line_offsets[idx];
        };
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "INSERT INTO structure_ranges(file_id, kind, name, line_start, line_end, byte_start, byte_end) "
                "VALUES(?,?,?,?,?,?,?);", -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & s : parsed.symbols) {
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                const std::string kind = "symbol:" + s.kind;
                sqlite3_bind_text(st, 2, kind.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_text(st, 3, s.qualified_name.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 4, s.line_start);
                sqlite3_bind_int64(st, 5, s.line_end);
                sqlite3_bind_int64(st, 6, byte_for_line(s.line_start));
                sqlite3_bind_int64(st, 7, byte_for_line(s.line_end + 1));
                sqlite3_step(st);
            }
            for (const auto & m : parsed.md_sections) {
                sqlite3_reset(st);
                sqlite3_bind_int64(st, 1, existing_id);
                sqlite3_bind_text(st, 2, "markdown_section", -1, SQLITE_STATIC);
                sqlite3_bind_text(st, 3, m.title.c_str(), -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(st, 4, m.line_start);
                sqlite3_bind_int64(st, 5, m.line_end);
                sqlite3_bind_int64(st, 6, static_cast<int64_t>(m.byte_start));
                sqlite3_bind_int64(st, 7, static_cast<int64_t>(m.byte_end));
                sqlite3_step(st);
            }
            sqlite3_finalize(st);
        }
    }

    record_cov("examined", "indexed");
    if (reindexed_out) *reindexed_out = true;
    return true;
}

namespace {

bool next_nul_token(const std::string & text, size_t & pos, std::string & out) {
    if (pos >= text.size()) {
        return false;
    }
    const size_t end = text.find('\0', pos);
    if (end == std::string::npos) {
        out = text.substr(pos);
        pos = text.size();
    } else {
        out = text.substr(pos, end - pos);
        pos = end + 1;
    }
    return true;
}

} // namespace

bool parse_git_delta_name_status_z(
        const std::string & text,
        std::set<std::string> & changed,
        std::set<std::string> & deleted) {
    changed.clear();
    deleted.clear();
    size_t pos = 0;
    std::string status;
    while (next_nul_token(text, pos, status)) {
        if (status.empty()) {
            continue;
        }
        const char code = status[0];
        std::string path;
        if (code == 'R' || code == 'C') {
            std::string old_path;
            if (!next_nul_token(text, pos, old_path) || !next_nul_token(text, pos, path)) {
                return false;
            }
            deleted.insert(normalize_slashes(old_path));
        } else {
            if (!next_nul_token(text, pos, path)) {
                return false;
            }
            if (code == 'D') {
                deleted.insert(normalize_slashes(path));
            }
        }
        if (code != 'D') {
            changed.insert(normalize_slashes(path));
        }
    }
    return true;
}

bool parse_git_status_porcelain_z(
        const std::string & text,
        std::set<std::string> & changed,
        std::set<std::string> & deleted) {
    changed.clear();
    deleted.clear();
    size_t pos = 0;
    std::string entry;
    while (next_nul_token(text, pos, entry)) {
        if (entry.empty()) {
            continue;
        }
        if (entry.size() < 4 || entry[2] != ' ') {
            return false;
        }
        const char x = entry[0];
        const char y = entry[1];
        if (x == 'R' || x == 'C') {
            // --no-renames is requested; a rename here means the stream is not
            // the one this parser was written for.
            return false;
        }
        const std::string path = normalize_slashes(entry.substr(3));
        if (x == 'D' || y == 'D') {
            deleted.insert(path);
        } else {
            changed.insert(path);
        }
    }
    return true;
}

IndexStats WorkspaceIndexer::index_workspace(const std::function<bool()> & should_stop) {
    auto t0 = std::chrono::steady_clock::now();
    IndexStats stats;
    // One full pass at a time: a request refresh, a watcher pass and an
    // explicit scan must not queue duplicate full traversals behind each other.
    bool scan_idle = false;
    if (!scan_active_.compare_exchange_strong(scan_idle, true)) {
        return stats;
    }
    struct scan_reset {
        std::atomic<bool> & value;
        ~scan_reset() { value.store(false); }
    } reset{scan_active_};
    std::string root;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!db_) {
            return stats;
        }
        root = root_dir_;
    }

    std::unordered_map<std::string, std::string> git_oids;
    std::string current_head;
    bool git_delta_ready = false;
    std::set<std::string> delta_changed;
    std::set<std::string> delta_deleted;
    {
        auto probe_git = run_process_capture("git", {"-C", root, "rev-parse", "--is-inside-work-tree"}, root, 3000);
        if (probe_git.ok && probe_git.exit_code == 0 && trim_copy(probe_git.stdout_text) == "true") {
            stats.used_git_snapshot = true;
            auto head_res = run_process_capture("git", {"-C", root, "rev-parse", "HEAD"}, root, 3000);
            if (head_res.ok && head_res.exit_code == 0) {
                current_head = trim_copy(head_res.stdout_text);
            }

            std::string old_head;
            {
                sqlite3_stmt * st = nullptr;
                if (sqlite3_prepare_v2(db_, "SELECT value FROM git_state WHERE key='head_commit';", -1, &st, nullptr) == SQLITE_OK) {
                    if (sqlite3_step(st) == SQLITE_ROW) {
                        old_head = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                    }
                    sqlite3_finalize(st);
                }
            }
            // A persisted head turns the next pass into a delta pass: commit
            // changes from diff-tree plus uncommitted/untracked working-tree
            // changes. Any unreadable stream falls back to the full scan.
            if (!old_head.empty() && !current_head.empty()) {
                bool delta_ok = true;
                std::set<std::string> changed;
                std::set<std::string> deleted;
                if (old_head != current_head) {
                    auto diff_res = run_process_capture(
                        "git", {"-C", root, "diff-tree", "-r", "--no-commit-id", "--name-status", "-z", old_head, current_head},
                        root, 5000);
                    if (!diff_res.ok || diff_res.exit_code != 0 ||
                            !parse_git_delta_name_status_z(diff_res.stdout_text, changed, deleted)) {
                        delta_ok = false;
                    }
                }
                if (delta_ok) {
                    auto status_res = run_process_capture(
                        "git", {"-C", root, "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all"},
                        root, 5000);
                    std::set<std::string> wt_changed;
                    std::set<std::string> wt_deleted;
                    if (!status_res.ok || status_res.exit_code != 0 ||
                            !parse_git_status_porcelain_z(status_res.stdout_text, wt_changed, wt_deleted)) {
                        delta_ok = false;
                    } else {
                        changed.insert(wt_changed.begin(), wt_changed.end());
                        deleted.insert(wt_deleted.begin(), wt_deleted.end());
                    }
                }
                if (delta_ok) {
                    for (const auto & d : deleted) {
                        changed.erase(d);
                    }
                    delta_changed = std::move(changed);
                    delta_deleted = std::move(deleted);
                    git_delta_ready = true;
                }
            }

            auto ls_res = run_process_capture("git", {"-C", root, "ls-files", "-s"}, root, 5000);
            if (ls_res.ok && ls_res.exit_code == 0) {
                std::istringstream iss(ls_res.stdout_text);
                std::string line;
                while (std::getline(iss, line)) {
                    size_t tab = line.find('\t');
                    if (tab == std::string::npos) continue;
                    std::string meta = line.substr(0, tab);
                    std::string rel  = normalize_slashes(trim_copy(line.substr(tab + 1)));
                    std::istringstream mss(meta);
                    std::string mode, oid;
                    mss >> mode >> oid;
                    if (!rel.empty() && !oid.empty()) {
                        git_oids[rel] = oid;
                    }
                }
            }
        }
    }

    // Collect live files via recursive directory traversal (skips ignored folders)
    struct FileEntry {
        std::string rel;
        std::string abs;
        int64_t mtime_ns;
        int64_t size_bytes;
    };
    std::vector<FileEntry> discovered;
    std::unordered_set<std::string> live_set;

    if (git_delta_ready) {
        // Delta pass: only changed paths are stat'ed and re-indexed.
        stats.used_git_delta = true;
        for (const auto & rel : delta_changed) {
            if (path_has_ignored_segment(rel)) {
                continue;
            }
            const fs::path p = fs::path(root_dir_) / fs::u8path(rel);
            if (is_transient_staging_ext(p)) {
                continue;
            }
            std::error_code fec;
            if (!fs::is_regular_file(p, fec)) {
                delta_deleted.insert(rel);
                continue;
            }
            const uintmax_t raw_sz = fs::file_size(p, fec);
            if (fec) {
                delta_deleted.insert(rel);
                continue;
            }
            const int64_t sz = static_cast<int64_t>(raw_sz);
            const int64_t mt = get_file_mtime_ns(p);
            discovered.push_back({rel, p.string(), mt, sz});
        }
        stats.delta_paths = discovered.size();
        std::fprintf(stderr, "[workspace-index] git delta: changed=%zu deleted=%zu head=%.12s\n",
                discovered.size(), delta_deleted.size(), current_head.c_str());
    } else {
        std::error_code ec;
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        fs::recursive_directory_iterator end_it;
        for (; it != end_it && !ec; it.increment(ec)) {
            const fs::path & p = it->path();
            if (it->is_directory(ec)) {
                if (is_ignored_component(p.filename().string())) {
                    it.disable_recursion_pending();
                }
                continue;
            }
            if (!it->is_regular_file(ec)) {
                continue;
            }
            std::string rel = normalize_rel_path(p.string());
            if (path_has_ignored_segment(rel) || is_transient_staging_ext(p)) {
                continue;
            }
            std::error_code fec;
            int64_t sz = static_cast<int64_t>(fs::file_size(p, fec));
            if (fec) continue;
            int64_t mt = get_file_mtime_ns(p);
            live_set.insert(rel);
            discovered.push_back({rel, p.string(), mt, sz});
        }
    }

    // Write in bounded batches. Each batch is one SQLite transaction under
    // mu_, and the lock is released between batches: a concurrent reader waits
    // for one batch, never for the whole pass. A pass interrupted by
    // should_stop leaves a consistent partial index that the next pass
    // completes (the git-delta path or a full rescan sees the remainder).
    constexpr auto batch_budget = std::chrono::milliseconds(150);
    constexpr size_t max_batch_ops = 128;

    std::vector<std::string> to_remove;
    bool removal_prepared = false;
    size_t remove_pos = 0;
    size_t upsert_pos = 0;
    bool stopped = false;
    bool completed = false;
    while (!completed) {
        if (should_stop && should_stop()) {
            stopped = true;
            break;
        }
        std::unique_lock<std::mutex> lock(mu_);
        if (!db_) {
            return stats;
        }
        if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) != SQLITE_OK) {
            stopped = true;
            break;
        }
        const auto batch_start = std::chrono::steady_clock::now();
        const size_t batch_remove_pos = remove_pos;
        const size_t batch_upsert_pos = upsert_pos;
        bool batch_failed = false;
        size_t ops = 0;
        if (!removal_prepared) {
            removal_prepared = true;
            if (git_delta_ready) {
                to_remove.assign(delta_deleted.begin(), delta_deleted.end());
            } else {
                sqlite3_stmt * st = nullptr;
                if (sqlite3_prepare_v2(db_, "SELECT path FROM files;", -1, &st, nullptr) == SQLITE_OK) {
                    while (sqlite3_step(st) == SQLITE_ROW) {
                        std::string p = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                        if (live_set.count(p) == 0) {
                            to_remove.push_back(std::move(p));
                        }
                    }
                    sqlite3_finalize(st);
                }
            }
        }
        while (remove_pos < to_remove.size() && ops < max_batch_ops &&
                std::chrono::steady_clock::now() - batch_start < batch_budget) {
            const bool removed = remove_file_locked(to_remove[remove_pos]);
            ++remove_pos;
            ++ops;
            if (git_delta_ready) {
                if (removed) {
                    ++stats.files_removed;
                    ++stats.delta_removed;
                }
            } else {
                ++stats.files_removed;
            }
        }
        while (upsert_pos < discovered.size() && ops < max_batch_ops &&
                std::chrono::steady_clock::now() - batch_start < batch_budget) {
            const auto & fe = discovered[upsert_pos];
            ++stats.files_scanned;
            std::string oid;
            auto oid_it = git_oids.find(fe.rel);
            if (oid_it != git_oids.end()) {
                oid = oid_it->second;
            }
            bool reindexed = false;
            if (upsert_file_locked(fe.rel, fe.abs, oid, fe.mtime_ns, fe.size_bytes, &reindexed)) {
                if (reindexed) ++stats.files_reindexed;
                else ++stats.files_unchanged;
            }
            ++upsert_pos;
            ++ops;
        }
        if (remove_pos >= to_remove.size() && upsert_pos >= discovered.size()) {
            completed = true;
            if (!current_head.empty()) {
                sqlite3_stmt * st = nullptr;
                if (sqlite3_prepare_v2(
                        db_,
                        "INSERT INTO git_state(key, value) VALUES('head_commit', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value;",
                        -1, &st, nullptr) == SQLITE_OK) {
                    int rc = sqlite3_bind_text(st, 1, current_head.c_str(), -1, SQLITE_TRANSIENT);
                    if (rc == SQLITE_OK) rc = sqlite3_step(st);
                    if (rc != SQLITE_DONE) batch_failed = true;
                    sqlite3_finalize(st);
                } else {
                    batch_failed = true;
                }
            }
        }
        if (batch_failed || sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
            sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
            remove_pos = batch_remove_pos;
            upsert_pos = batch_upsert_pos;
            lock.unlock();
            stopped = true;
            break;
        }
        lock.unlock();
        // Leave a scheduling gap between batches: request-path readers block
        // on mu_ and would otherwise be starved by this thread re-acquiring it
        // immediately. This is background work, so a few ms per batch is cheap.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    // PageRank is derived state over the whole graph: run it in its own
    // transaction so it cannot extend the last data batch.
    if (!stopped && (!git_delta_ready || !discovered.empty() || stats.delta_removed > 0)) {
        std::lock_guard<std::mutex> lock(mu_);
        if (db_ && sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) == SQLITE_OK) {
            recompute_pagerank_locked();
            if (sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
                sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (db_) {
            auto count_table = [&](const char * tbl) -> size_t {
                sqlite3_stmt * st = nullptr;
                size_t cnt = 0;
                std::string sql = std::string("SELECT COUNT(*) FROM ") + tbl + ";";
                if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &st, nullptr) == SQLITE_OK) {
                    if (sqlite3_step(st) == SQLITE_ROW) {
                        cnt = static_cast<size_t>(sqlite3_column_int64(st, 0));
                    }
                    sqlite3_finalize(st);
                }
                return cnt;
            };
            stats.symbols_total = count_table("symbols");
            stats.edges_total   = count_table("edges");
            stats.chunks_total  = count_table("chunks");
        }
    }
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
            "[workspace-index] pass scanned=%zu reindexed=%zu unchanged=%zu removed=%zu stale=%zu elapsed_ms=%.0f stopped=%d\n",
            stats.files_scanned, stats.files_reindexed, stats.files_unchanged, stats.files_removed,
            to_remove.size(), stats.elapsed_ms, stopped ? 1 : 0);
    return stats;
}

bool WorkspaceIndexer::index_file(const std::string & path, bool * reindexed_out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return false;
    std::error_code ec;
    fs::path p(path);
    if (!p.is_absolute()) {
        p = fs::path(root_dir_) / p;
    }
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        return false;
    }
    if (!is_path_within_root(p.string())) {
        return false;
    }
    std::string rel = normalize_rel_path(p.string());
    if (path_has_ignored_segment(rel) || is_transient_staging_ext(p)) {
        return false;
    }
    const uintmax_t raw_sz = fs::file_size(p, ec);
    if (ec) {
        return false;
    }
    int64_t sz = static_cast<int64_t>(raw_sz);
    int64_t mt = get_file_mtime_ns(p);
    if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) != SQLITE_OK) return false;
    bool ok = upsert_file_locked(rel, p.string(), "", mt, sz, reindexed_out);
    if (ok && reindexed_out && *reindexed_out) {
        recompute_pagerank_locked();
    }
    if (!ok || sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }
    return true;
}

bool WorkspaceIndexer::remove_file(const std::string & path) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return false;
    std::string rel = normalize_rel_path(path);
    return remove_file_locked(rel);
}

bool WorkspaceIndexer::get_file_manifest(
        const std::string & path, FileManifestInfo & out, std::string * err_out) {
    std::lock_guard<std::mutex> lock(mu_);
    out = FileManifestInfo{};
    if (!db_) {
        if (err_out) *err_out = "workspace index is not open";
        return false;
    }
    const std::string rel = normalize_rel_path(path);
    int64_t file_id = 0;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT id FROM files WHERE path=?;", -1, &st, nullptr) != SQLITE_OK) {
            if (err_out) *err_out = "manifest lookup failed";
            return false;
        }
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_ROW) {
            file_id = sqlite3_column_int64(st, 0);
        }
        sqlite3_finalize(st);
    }
    if (file_id == 0) {
        if (err_out) *err_out = "file is not indexed: " + rel;
        return false;
    }
    out.path = rel;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT content_ledger_sha256, chunk_count, chunker_version FROM file_manifest WHERE file_id=?;",
                -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(st, 1, file_id);
            if (sqlite3_step(st) == SQLITE_ROW) {
                const unsigned char * ledger = sqlite3_column_text(st, 0);
                if (ledger) out.content_ledger_sha256 = reinterpret_cast<const char *>(ledger);
                out.chunk_count = static_cast<size_t>(sqlite3_column_int64(st, 1));
                const unsigned char * version = sqlite3_column_text(st, 2);
                if (version) out.chunker_version = reinterpret_cast<const char *>(version);
            }
            sqlite3_finalize(st);
        }
    }
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT chunk_id, byte_start, byte_end, line_start, line_end, content_sha256, "
                "chunker_version, git_oid FROM chunk_manifest WHERE file_id=? ORDER BY byte_start, chunk_id;",
                -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(st, 1, file_id);
            while (sqlite3_step(st) == SQLITE_ROW) {
                ChunkManifestEntry e;
                e.chunk_id = sqlite3_column_int64(st, 0);
                e.byte_start = static_cast<size_t>(sqlite3_column_int64(st, 1));
                e.byte_end = static_cast<size_t>(sqlite3_column_int64(st, 2));
                e.line_start = sqlite3_column_int64(st, 3);
                e.line_end = sqlite3_column_int64(st, 4);
                const unsigned char * sha = sqlite3_column_text(st, 5);
                if (sha) e.content_sha256 = reinterpret_cast<const char *>(sha);
                const unsigned char * version = sqlite3_column_text(st, 6);
                if (version) e.chunker_version = reinterpret_cast<const char *>(version);
                const unsigned char * oid = sqlite3_column_text(st, 7);
                if (oid) e.git_oid = reinterpret_cast<const char *>(oid);
                out.chunks.push_back(std::move(e));
            }
            sqlite3_finalize(st);
        }
    }
    return !out.content_ledger_sha256.empty();
}

std::vector<FileDiagnostic> WorkspaceIndexer::get_diagnostics(const std::string & path) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<FileDiagnostic> out;
    if (!db_) {
        return out;
    }
    const std::string rel = normalize_rel_path(path);
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_,
            "SELECT d.line, d.message FROM diagnostics d JOIN files f ON d.file_id = f.id "
            "WHERE f.path = ? ORDER BY d.line, d.id;",
            -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        while (sqlite3_step(st) == SQLITE_ROW) {
            FileDiagnostic d;
            d.line = sqlite3_column_int64(st, 0);
            const unsigned char * msg = sqlite3_column_text(st, 1);
            if (msg) d.message = reinterpret_cast<const char *>(msg);
            out.push_back(std::move(d));
        }
        sqlite3_finalize(st);
    }
    return out;
}

bool WorkspaceIndexer::set_external_diagnostics(const std::string & path, const std::string & source,
        const std::vector<FileDiagnostic> & diagnostics, std::string * err_out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) {
        if (err_out) *err_out = "index is not open";
        return false;
    }
    if (source.empty() || source.find(':') != std::string::npos) {
        if (err_out) *err_out = "diagnostic source must be a non-empty word";
        return false;
    }
    const std::string rel = normalize_rel_path(path);
    int64_t file_id = 0;
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT id FROM files WHERE path = ?;", -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_ROW) file_id = sqlite3_column_int64(st, 0);
        sqlite3_finalize(st);
    }
    if (!file_id) {
        if (err_out) *err_out = "file is not indexed: " + rel;
        return false;
    }
    const std::string tag = source + ": ";
    // Rewrite this source's rows; the parser's own rows stay untouched.
    if (sqlite3_prepare_v2(db_, "DELETE FROM diagnostics WHERE file_id = ? AND substr(message,1,?)=?;",
            -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_int64(st, 1, file_id);
        sqlite3_bind_int(st, 2, int(tag.size()));
        sqlite3_bind_text(st, 3, tag.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_step(st);
        sqlite3_finalize(st);
    }
    if (!diagnostics.empty()) {
        if (sqlite3_prepare_v2(db_, "INSERT INTO diagnostics(file_id, line, message) VALUES(?,?,?);",
                -1, &st, nullptr) != SQLITE_OK) {
            if (err_out) *err_out = "diagnostic insert could not be prepared";
            return false;
        }
        for (const auto & item : diagnostics) {
            sqlite3_reset(st);
            sqlite3_bind_int64(st, 1, file_id);
            sqlite3_bind_int64(st, 2, item.line);
            const std::string message = tag + item.message;
            sqlite3_bind_text(st, 3, message.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(st);
        }
        sqlite3_finalize(st);
    }
    return true;
}

bool WorkspaceIndexer::get_range(
        const std::string & path, size_t byte_start, size_t byte_end,
        std::string & out, std::string * err_out) {
    out.clear();
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) {
        if (err_out) *err_out = "workspace index is not open";
        return false;
    }
    if (byte_start >= byte_end) {
        if (err_out) *err_out = "range must be non-empty";
        return false;
    }
    const std::string rel = normalize_rel_path(path);
    int64_t file_id = 0;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT id FROM files WHERE path=?;", -1, &st, nullptr) != SQLITE_OK) {
            if (err_out) *err_out = "range lookup failed";
            return false;
        }
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_ROW) {
            file_id = sqlite3_column_int64(st, 0);
        }
        sqlite3_finalize(st);
    }
    if (file_id == 0) {
        if (err_out) *err_out = "file is not indexed: " + rel;
        return false;
    }

    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_,
            "SELECT m.byte_start, m.byte_end, m.content_sha256, c.content FROM chunk_manifest m "
            "JOIN chunks c ON c.id=m.chunk_id WHERE m.file_id=? AND m.byte_end>? AND m.byte_start<? "
            "ORDER BY m.byte_start, m.chunk_id;", -1, &st, nullptr) != SQLITE_OK) {
        if (err_out) *err_out = "range query failed";
        return false;
    }
    sqlite3_bind_int64(st, 1, file_id);
    sqlite3_bind_int64(st, 2, static_cast<int64_t>(byte_start));
    sqlite3_bind_int64(st, 3, static_cast<int64_t>(byte_end));

    size_t covered = byte_start;
    while (sqlite3_step(st) == SQLITE_ROW) {
        const size_t chunk_start = static_cast<size_t>(sqlite3_column_int64(st, 0));
        const size_t chunk_end = static_cast<size_t>(sqlite3_column_int64(st, 1));
        const unsigned char * sha_ptr = sqlite3_column_text(st, 2);
        const std::string expected = sha_ptr ? reinterpret_cast<const char *>(sha_ptr) : std::string();
        const unsigned char * content_ptr = sqlite3_column_text(st, 3);
        const int content_bytes = sqlite3_column_bytes(st, 3);
        const std::string content = content_ptr
                ? std::string(reinterpret_cast<const char *>(content_ptr), static_cast<size_t>(content_bytes))
                : std::string();
        if (hash_sha256_hex(content.data(), content.size()) != expected) {
            sqlite3_finalize(st);
            out.clear();
            if (err_out) *err_out = "chunk content does not match its manifest digest";
            return false;
        }
        if (chunk_start > covered) {
            break; // gap before this chunk
        }
        const size_t from = covered - chunk_start;
        const size_t to = std::min(byte_end, chunk_end) - chunk_start;
        if (to > from) {
            out.append(content, from, to - from);
            covered = std::min(byte_end, chunk_end);
        }
        if (covered >= byte_end) {
            break;
        }
    }
    sqlite3_finalize(st);
    if (covered < byte_end) {
        out.clear();
        if (err_out) *err_out = "range is not fully covered by verified chunks";
        return false;
    }
    return true;
}

bool WorkspaceIndexer::get_file_version(
        const std::string & path, std::string & sha256_out, std::string & git_oid_out) const {
    std::lock_guard<std::mutex> lock(mu_);
    sha256_out.clear();
    git_oid_out.clear();
    if (!db_) return false;
    const std::string rel = normalize_rel_path(path);
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT sha256, COALESCE(git_oid,'') FROM files WHERE path=?;", -1, &st, nullptr) != SQLITE_OK) {
        return false;
    }
    sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
    bool found = false;
    if (sqlite3_step(st) == SQLITE_ROW) {
        const unsigned char * sha = sqlite3_column_text(st, 0);
        if (sha) sha256_out = reinterpret_cast<const char *>(sha);
        const unsigned char * oid = sqlite3_column_text(st, 1);
        if (oid) git_oid_out = reinterpret_cast<const char *>(oid);
        found = !sha256_out.empty();
    }
    sqlite3_finalize(st);
    return found;
}

void WorkspaceIndexer::recompute_pagerank() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return;
    if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) != SQLITE_OK) return;
    recompute_pagerank_locked();
    if (sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
    }
}

void WorkspaceIndexer::recompute_pagerank_locked() {
    if (!db_) return;

    std::vector<std::string> files;
    std::unordered_map<std::string, size_t> file_idx;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT path FROM files;", -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string p = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                file_idx[p] = files.size();
                files.push_back(std::move(p));
            }
            sqlite3_finalize(st);
        }
    }
    if (files.empty()) return;

    // Map symbol bare name -> defining file indices
    std::unordered_map<std::string, std::vector<size_t>> sym_to_files;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT s.name, f.path FROM symbols s JOIN files f ON s.file_id = f.id;",
                -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string sym  = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                std::string path = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                auto it = file_idx.find(path);
                if (it != file_idx.end()) {
                    sym_to_files[sym].push_back(it->second);
                }
            }
            sqlite3_finalize(st);
        }
    }

    // Build directed adjacency list file_u -> file_v
    size_t n = files.size();
    std::vector<std::vector<size_t>> adj(n);
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT f.path, e.to_symbol, e.to_file_path, e.edge_kind "
                "FROM edges e JOIN files f ON e.from_file_id = f.id;",
                -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string from_path = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                std::string to_sym    = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                std::string to_file   = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
                std::string kind      = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
                auto fit = file_idx.find(from_path);
                if (fit == file_idx.end()) continue;
                size_t u = fit->second;

                if (kind == "include" || kind == "import") {
                    std::string norm_target = normalize_slashes(to_file);
                    for (size_t v = 0; v < n; ++v) {
                        if (u != v && (files[v] == norm_target ||
                            (files[v].size() >= norm_target.size() &&
                             files[v].compare(files[v].size() - norm_target.size(), norm_target.size(), norm_target) == 0))) {
                            adj[u].push_back(v);
                        }
                    }
                } else {
                    auto sit = sym_to_files.find(to_sym);
                    if (sit != sym_to_files.end()) {
                        for (size_t v : sit->second) {
                            if (u != v) adj[u].push_back(v);
                        }
                    }
                }
            }
            sqlite3_finalize(st);
        }
    }

    // Power iteration PageRank
    std::vector<double> rank(n, 1.0 / static_cast<double>(n));
    std::vector<double> next(n, 0.0);
    constexpr double d = 0.85;
    for (int iter = 0; iter < 20; ++iter) {
        double dangling = 0.0;
        std::fill(next.begin(), next.end(), (1.0 - d) / static_cast<double>(n));
        for (size_t u = 0; u < n; ++u) {
            if (adj[u].empty()) {
                dangling += rank[u];
            } else {
                double share = d * rank[u] / static_cast<double>(adj[u].size());
                for (size_t v : adj[u]) {
                    next[v] += share;
                }
            }
        }
        double dangling_share = d * dangling / static_cast<double>(n);
        for (double & r : next) {
            r += dangling_share;
        }
        rank.swap(next);
    }

    sqlite3_stmt * st_upd = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "UPDATE symbols SET pagerank = ? WHERE file_id = (SELECT id FROM files WHERE path = ?);",
            -1, &st_upd, nullptr) == SQLITE_OK) {
        for (size_t i = 0; i < n; ++i) {
            sqlite3_reset(st_upd);
            sqlite3_bind_double(st_upd, 1, rank[i]);
            sqlite3_bind_text(st_upd, 2, files[i].c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_step(st_upd);
        }
        sqlite3_finalize(st_upd);
    }
}

std::string WorkspaceIndexer::build_repo_map(size_t token_budget) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return "";
    size_t char_budget = std::max<size_t>(128, token_budget * 4);

    struct FileGroup {
        std::string path;
        double rank = 0.0;
        std::vector<SymbolInfo> syms;
    };
    std::unordered_map<std::string, FileGroup> groups;

    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "SELECT f.path, s.name, s.kind, s.line_start, s.pagerank "
            "FROM files f LEFT JOIN symbols s ON s.file_id = f.id "
            "ORDER BY COALESCE(s.pagerank, 0.0) DESC, f.path ASC, s.line_start ASC;",
            -1, &st, nullptr) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            std::string path = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            auto & g = groups[path];
            g.path = path;
            if (sqlite3_column_type(st, 1) != SQLITE_NULL) {
                SymbolInfo sym;
                sym.file_path = path;
                sym.name = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                sym.kind = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
                sym.line_start = sqlite3_column_int64(st, 3);
                sym.pagerank = sqlite3_column_double(st, 4);
                g.rank = std::max(g.rank, sym.pagerank);
                g.syms.push_back(std::move(sym));
            }
        }
        sqlite3_finalize(st);
    }

    std::vector<FileGroup> ordered;
    ordered.reserve(groups.size());
    for (auto & kv : groups) {
        ordered.push_back(std::move(kv.second));
    }
    std::sort(ordered.begin(), ordered.end(), [](const FileGroup & a, const FileGroup & b) {
        if (std::abs(a.rank - b.rank) > 1e-12) return a.rank > b.rank;
        return a.path < b.path;
    });

    std::ostringstream oss;
    oss << "# RepoMap (PageRank-ordered, budget=" << token_budget << " tok)\n";
    for (const auto & g : ordered) {
        std::ostringstream entry;
        entry << g.path << " [pr=" << std::fixed;
        entry.precision(3);
        entry << g.rank << "]\n";
        size_t shown = 0;
        for (const auto & s : g.syms) {
            if (shown >= 12) {
                entry << "  ... (+" << (g.syms.size() - shown) << " more)\n";
                break;
            }
            entry << "  - " << s.kind << " " << s.name << " (L" << s.line_start << ")\n";
            ++shown;
        }
        std::string block = entry.str();
        if (static_cast<size_t>(oss.tellp()) + block.size() > char_budget) {
            break;
        }
        oss << block;
    }
    return oss.str();
}

std::vector<SearchHit> WorkspaceIndexer::search_bm25(const std::string & query, size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SearchHit> hits;
    if (!db_ || limit == 0) return hits;

    std::string fts_q = build_safe_fts_query(query);
    if (fts_q.empty()) return hits;

    sqlite3_stmt * st = nullptr;
    const char * sql =
        "SELECT fts.chunk_id, fts.file_path, c.line_start, c.line_end, c.byte_start, c.byte_end, c.content, bm25(fts_chunks) AS score "
        "FROM fts_chunks fts "
        "JOIN chunks c ON c.id = fts.chunk_id "
        "WHERE fts_chunks MATCH ? "
        "ORDER BY score ASC "
        "LIMIT ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, fts_q.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(st, 2, static_cast<int>(limit));
        while (sqlite3_step(st) == SQLITE_ROW) {
            SearchHit h;
            h.chunk_id   = sqlite3_column_int64(st, 0);
            h.file_path  = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
            h.line_start = sqlite3_column_int64(st, 2);
            h.line_end   = sqlite3_column_int64(st, 3);
            uint64_t b0  = static_cast<uint64_t>(sqlite3_column_int64(st, 4));
            uint64_t b1  = static_cast<uint64_t>(sqlite3_column_int64(st, 5));
            const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 6));
            double raw_bm25  = sqlite3_column_double(st, 7);
            h.bm25_score   = -raw_bm25; // SQLite BM25 is negative; higher positive = better
            h.hybrid_score = h.bm25_score;
            h.snippet.source_path = h.file_path;
            h.snippet.start_line  = h.line_start;
            h.snippet.end_line    = h.line_end;
            h.snippet.byte_start  = b0;
            h.snippet.byte_end    = b1;
            h.snippet.content     = txt ? txt : "";
            h.snippet.untrusted_data = true;
            hits.push_back(std::move(h));
        }
        sqlite3_finalize(st);
    }
    return hits;
}

std::vector<SearchHit> WorkspaceIndexer::search_trigram_bm25(const std::string & query, size_t limit) const {
    if (limit == 0) return {};
    std::vector<SearchHit> bm25_hits = search_bm25(query, limit * 2);
    const std::string low_q = to_lower(trim_copy(query));
    if (low_q.size() < 3) {
        if (bm25_hits.size() > limit) bm25_hits.resize(limit);
        return bm25_hits;
    }

    std::vector<std::string> q_tris;
    {
        std::unordered_set<std::string> seen;
        for (size_t i = 0; i + 3 <= low_q.size(); ++i) {
            const std::string t = low_q.substr(i, 3);
            if (seen.insert(t).second) q_tris.push_back(t);
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return bm25_hits;

    std::unordered_map<int64_t, SearchHit> merged;
    std::unordered_map<int64_t, double> rrf_scores;
    for (size_t r = 0; r < bm25_hits.size(); ++r) {
        const int64_t cid = bm25_hits[r].chunk_id;
        rrf_scores[cid] += 1.0 / (60.0 + double(r + 1));
        merged[cid] = bm25_hits[r];
    }

    if (!q_tris.empty()) {
        std::unordered_map<int64_t, size_t> tri_counts;
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT chunk_id FROM chunk_trigrams WHERE trigram = ?;", -1, &st, nullptr) == SQLITE_OK) {
            for (const auto & t : q_tris) {
                sqlite3_reset(st);
                sqlite3_bind_text(st, 1, t.c_str(), 3, SQLITE_TRANSIENT);
                while (sqlite3_step(st) == SQLITE_ROW) {
                    ++tri_counts[sqlite3_column_int64(st, 0)];
                }
            }
            sqlite3_finalize(st);
        }
        std::vector<std::pair<int64_t, double>> ranked;
        ranked.reserve(tri_counts.size());
        for (const auto & kv : tri_counts) {
            ranked.emplace_back(kv.first, double(kv.second) / double(q_tris.size()));
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        if (ranked.size() > limit * 3) ranked.resize(limit * 3);

        sqlite3_stmt * st_c = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT f.path, c.line_start, c.line_end, c.byte_start, c.byte_end, c.content "
                "FROM chunks c JOIN files f ON c.file_id = f.id WHERE c.id = ?;",
                -1, &st_c, nullptr) == SQLITE_OK) {
            for (size_t r = 0; r < ranked.size(); ++r) {
                const int64_t cid = ranked[r].first;
                rrf_scores[cid] += ranked[r].second + (1.0 / (60.0 + double(r + 1)));
                if (merged.find(cid) == merged.end()) {
                    sqlite3_reset(st_c);
                    sqlite3_bind_int64(st_c, 1, cid);
                    if (sqlite3_step(st_c) == SQLITE_ROW) {
                        SearchHit h;
                        h.chunk_id = cid;
                        h.file_path = reinterpret_cast<const char *>(sqlite3_column_text(st_c, 0));
                        h.line_start = sqlite3_column_int64(st_c, 1);
                        h.line_end   = sqlite3_column_int64(st_c, 2);
                        h.snippet.byte_start = static_cast<uint64_t>(sqlite3_column_int64(st_c, 3));
                        h.snippet.byte_end   = static_cast<uint64_t>(sqlite3_column_int64(st_c, 4));
                        const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st_c, 5));
                        h.snippet.source_path = h.file_path;
                        h.snippet.start_line  = h.line_start;
                        h.snippet.end_line    = h.line_end;
                        h.snippet.content     = txt ? txt : "";
                        h.snippet.untrusted_data = true;
                        h.bm25_score = ranked[r].second;
                        if (to_lower(h.snippet.content).find(low_q) != std::string::npos ||
                                to_lower(h.file_path).find(low_q) != std::string::npos) {
                            rrf_scores[cid] += 1.0; // exact substring bonus
                        }
                        merged.emplace(cid, std::move(h));
                    }
                } else {
                    auto & existing = merged[cid];
                    if (to_lower(existing.snippet.content).find(low_q) != std::string::npos) {
                        rrf_scores[cid] += 1.0;
                    }
                }
            }
            sqlite3_finalize(st_c);
        }
    }

    std::vector<SearchHit> out;
    out.reserve(merged.size());
    for (auto & kv : merged) {
        kv.second.hybrid_score = rrf_scores[kv.first];
        out.push_back(std::move(kv.second));
    }
    std::sort(out.begin(), out.end(), [](const SearchHit & a, const SearchHit & b) {
        if (a.hybrid_score != b.hybrid_score) return a.hybrid_score > b.hybrid_score;
        return a.chunk_id < b.chunk_id;
    });
    if (out.size() > limit) out.resize(limit);
    return out;
}

std::vector<float> WorkspaceIndexer::compute_cpu_trigram_embedding(const std::string & text, size_t dim) {
    if (dim == 0) dim = 256;
    std::vector<float> vec(dim, 0.0f);
    const std::string low = to_lower(text);
    for (size_t i = 0; i + 3 <= low.size(); ++i) {
        uint32_t h = 2166136261u;
        for (size_t k = 0; k < 3; ++k) {
            h ^= static_cast<unsigned char>(low[i + k]);
            h *= 16777619u;
        }
        const size_t bucket = size_t(h) % dim;
        const float sign = ((h >> 31) & 1u) ? -1.0f : 1.0f;
        vec[bucket] += sign;
    }
    return l2_normalize(vec);
}

size_t WorkspaceIndexer::index_chunk_embeddings_cpu_only(
        size_t max_chunks,
        const std::function<std::vector<float>(const std::string &)> & cpu_embedder) {
    // A lexical hash is not a semantic embedding. Keep lexical retrieval in
    // search_trigram_bm25 and never persist synthetic trigram vectors as model
    // embeddings when no CPU encoder is configured.
    if (!cpu_embedder) return 0;
    std::vector<std::pair<int64_t, std::string>> pending;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!db_ || max_chunks == 0) return 0;
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT c.id, c.content FROM chunks c "
                "LEFT JOIN vectors v ON v.chunk_id = c.id "
                "WHERE v.chunk_id IS NULL LIMIT ?;", -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_int(st, 1, static_cast<int>(max_chunks));
            while (sqlite3_step(st) == SQLITE_ROW) {
                const int64_t cid = sqlite3_column_int64(st, 0);
                const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                pending.emplace_back(cid, txt ? txt : "");
            }
            sqlite3_finalize(st);
        }
    }
    size_t indexed = 0;
    for (const auto & item : pending) {
        std::vector<float> vec = cpu_embedder(item.second);
        if (!vec.empty() && set_chunk_embedding(item.first, vec)) {
            ++indexed;
        }
    }
    return indexed;
}

bool WorkspaceIndexer::set_embedding_space_id(const std::string & identity) {
    if (identity.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return false;
    sqlite3_stmt * st = nullptr;
    std::string current;
    if (sqlite3_prepare_v2(db_, "SELECT value FROM index_meta WHERE key='embedding_space_id';", -1, &st, nullptr) == SQLITE_OK) {
        if (sqlite3_step(st) == SQLITE_ROW) {
            const char * value = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            current = value ? value : "";
        }
        sqlite3_finalize(st);
    }
    if (current == identity) return true;
    if (sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, nullptr) != SQLITE_OK) return false;
    if (sqlite3_exec(db_, "DELETE FROM vectors;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }
    if (sqlite3_prepare_v2(db_,
            "INSERT INTO index_meta(key,value) VALUES('embedding_space_id',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value;", -1, &st, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }
    // 9.15 - bind/step/commit are all checked; failure rolls back so the
    // previous embedding space and its vectors stay authoritative.
    bool ok = sqlite3_bind_text(st, 1, identity.c_str(), -1, SQLITE_TRANSIENT) == SQLITE_OK;
    if (ok) ok = sqlite3_step(st) == SQLITE_DONE;
    sqlite3_finalize(st);
    if (!ok) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }
    if (sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }
    return true;
}

size_t WorkspaceIndexer::embedded_chunk_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return 0;
    sqlite3_stmt * st = nullptr;
    size_t count = 0;
    if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM vectors;", -1, &st, nullptr) == SQLITE_OK) {
        if (sqlite3_step(st) == SQLITE_ROW) {
            count = static_cast<size_t>(sqlite3_column_int64(st, 0));
        }
        sqlite3_finalize(st);
    }
    return count;
}

bool WorkspaceIndexer::set_chunk_embedding(int64_t chunk_id, const std::vector<float> & embedding) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_ || embedding.empty()) return false;
    std::vector<float> norm = l2_normalize(embedding);
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "INSERT INTO vectors(chunk_id, dim, vec) VALUES(?,?,?) "
            "ON CONFLICT(chunk_id) DO UPDATE SET dim=excluded.dim, vec=excluded.vec;",
            -1, &st, nullptr) != SQLITE_OK) {
        return false;
    }
    sqlite3_bind_int64(st, 1, chunk_id);
    sqlite3_bind_int(st, 2, static_cast<int>(norm.size()));
    sqlite3_bind_blob(st, 3, norm.data(), static_cast<int>(norm.size() * sizeof(float)), SQLITE_TRANSIENT);
    int rc = sqlite3_step(st);
    sqlite3_finalize(st);
    return rc == SQLITE_DONE;
}

std::vector<SearchHit> WorkspaceIndexer::search_hybrid(
    const std::string & query,
    const std::vector<float> & query_vec,
    size_t limit,
    double bm25_weight,
    double dense_weight) const {
    if (limit == 0) return {};
    std::vector<SearchHit> bm25_hits = search_bm25(query, limit * 4);
    if (query_vec.empty()) {
        if (bm25_hits.size() > limit) bm25_hits.resize(limit);
        return bm25_hits;
    }

    std::vector<float> qnorm = l2_normalize(query_vec);
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return {};

    std::unordered_map<int64_t, SearchHit> merged;
    for (auto & h : bm25_hits) {
        merged[h.chunk_id] = std::move(h);
    }

    sqlite3_stmt * st = nullptr;
    const char * sql =
        "SELECT v.chunk_id, v.dim, v.vec, f.path, c.line_start, c.line_end, c.byte_start, c.byte_end, c.content "
        "FROM vectors v "
        "JOIN chunks c ON c.id = v.chunk_id "
        "JOIN files f ON f.id = c.file_id;";
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            int64_t cid = sqlite3_column_int64(st, 0);
            int dim = sqlite3_column_int(st, 1);
            const void * blob = sqlite3_column_blob(st, 2);
            int blob_bytes = sqlite3_column_bytes(st, 2);
            if (!blob || dim <= 0 || static_cast<size_t>(dim) != qnorm.size() ||
                blob_bytes != dim * static_cast<int>(sizeof(float))) {
                continue;
            }
            const float * vec = reinterpret_cast<const float *>(blob);
            double dot = 0.0;
            for (int i = 0; i < dim; ++i) {
                dot += static_cast<double>(vec[i]) * static_cast<double>(qnorm[static_cast<size_t>(i)]);
            }

            auto it = merged.find(cid);
            if (it == merged.end()) {
                SearchHit h;
                h.chunk_id   = cid;
                h.file_path  = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
                h.line_start = sqlite3_column_int64(st, 4);
                h.line_end   = sqlite3_column_int64(st, 5);
                uint64_t b0  = static_cast<uint64_t>(sqlite3_column_int64(st, 6));
                uint64_t b1  = static_cast<uint64_t>(sqlite3_column_int64(st, 7));
                const char * txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 8));
                h.cosine_score = dot;
                h.snippet.source_path = h.file_path;
                h.snippet.start_line  = h.line_start;
                h.snippet.end_line    = h.line_end;
                h.snippet.byte_start  = b0;
                h.snippet.byte_end    = b1;
                h.snippet.content     = txt ? txt : "";
                h.snippet.untrusted_data = true;
                merged[cid] = std::move(h);
            } else {
                it->second.cosine_score = dot;
            }
        }
        sqlite3_finalize(st);
    }

    std::vector<SearchHit> out;
    out.reserve(merged.size());
    for (auto & kv : merged) {
        SearchHit & h = kv.second;
        double norm_bm25 = (h.bm25_score > 0.0) ? (h.bm25_score / (1.0 + h.bm25_score)) : 0.0;
        double norm_cos  = std::max(0.0, h.cosine_score);
        h.hybrid_score   = bm25_weight * norm_bm25 + dense_weight * norm_cos;
        out.push_back(std::move(h));
    }
    std::sort(out.begin(), out.end(), [](const SearchHit & a, const SearchHit & b) {
        return a.hybrid_score > b.hybrid_score;
    });
    if (out.size() > limit) {
        out.resize(limit);
    }
    return out;
}

std::vector<SymbolInfo> WorkspaceIndexer::query_symbols(const std::string & name_pattern, size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<SymbolInfo> out;
    if (!db_ || limit == 0) return out;

    sqlite3_stmt * st = nullptr;
    const char * sql =
        "SELECT s.id, f.path, s.name, s.qualified_name, s.kind, s.signature, s.line_start, s.line_end, s.pagerank "
        "FROM symbols s JOIN files f ON s.file_id = f.id "
        "ORDER BY s.pagerank DESC, s.name ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
        bool has_glob = (name_pattern.find('*') != std::string::npos || name_pattern.find('?') != std::string::npos);
        std::string pat_low = to_lower(name_pattern);
        while (sqlite3_step(st) == SQLITE_ROW) {
            std::string name = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
            std::string qname = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
            bool match = pat_low.empty();
            if (!match) {
                if (has_glob) {
                    match = wildcard_match(pat_low, to_lower(name)) || wildcard_match(pat_low, to_lower(qname));
                } else {
                    match = (to_lower(name).find(pat_low) != std::string::npos) ||
                            (to_lower(qname).find(pat_low) != std::string::npos);
                }
            }
            if (match) {
                SymbolInfo s;
                s.id = sqlite3_column_int64(st, 0);
                s.file_path = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                s.name = std::move(name);
                s.qualified_name = std::move(qname);
                s.kind = reinterpret_cast<const char *>(sqlite3_column_text(st, 4));
                s.signature = reinterpret_cast<const char *>(sqlite3_column_text(st, 5));
                s.line_start = sqlite3_column_int64(st, 6);
                s.line_end = sqlite3_column_int64(st, 7);
                s.pagerank = sqlite3_column_double(st, 8);
                out.push_back(std::move(s));
                if (out.size() >= limit) break;
            }
        }
        sqlite3_finalize(st);
    }
    return out;
}

std::vector<EdgeInfo> WorkspaceIndexer::query_callers(const std::string & symbol, size_t limit) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<EdgeInfo> out;
    if (!db_ || limit == 0) return out;

    sqlite3_stmt * st = nullptr;
    const char * sql =
        "SELECT f.path, e.from_symbol, e.to_symbol, e.to_file_path, e.edge_kind, e.line "
        "FROM edges e JOIN files f ON e.from_file_id = f.id "
        "WHERE e.to_symbol = ? "
        "LIMIT ?;";
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, symbol.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(st, 2, static_cast<int>(limit));
        while (sqlite3_step(st) == SQLITE_ROW) {
            EdgeInfo e;
            e.from_file   = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            e.from_symbol = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
            e.to_symbol   = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
            e.to_file     = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
            e.edge_kind   = reinterpret_cast<const char *>(sqlite3_column_text(st, 4));
            e.line        = sqlite3_column_int64(st, 5);
            out.push_back(std::move(e));
        }
        sqlite3_finalize(st);
    }
    return out;
}

nlohmann::json DependencyInfo::to_json() const {
    nlohmann::json out_arr = nlohmann::json::array();
    for (const auto & e : outgoing) {
        out_arr.push_back({{"from_file", e.from_file}, {"from_symbol", e.from_symbol},
                {"to_symbol", e.to_symbol}, {"to_file", e.to_file},
                {"edge_kind", e.edge_kind}, {"line", e.line}});
    }
    nlohmann::json in_arr = nlohmann::json::array();
    for (const auto & e : incoming) {
        in_arr.push_back({{"from_file", e.from_file}, {"from_symbol", e.from_symbol},
                {"to_symbol", e.to_symbol}, {"to_file", e.to_file},
                {"edge_kind", e.edge_kind}, {"line", e.line}});
    }
    return {{"target", target}, {"outgoing", out_arr}, {"incoming", in_arr}};
}

nlohmann::json HallucinationCheckResult::to_json() const {
    return {
        {"valid", valid},
        {"path_exists", path_exists},
        {"symbol_exists", symbol_exists},
        {"resolved_path", resolved_path},
        {"suggestions", suggestions},
        {"reason", reason},
    };
}

DependencyInfo WorkspaceIndexer::query_dependencies(const std::string & file_or_symbol, size_t limit) const {
    DependencyInfo dep;
    dep.target = file_or_symbol;
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_ || file_or_symbol.empty() || limit == 0) return dep;
    const std::string rel = normalize_slashes(file_or_symbol);

    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT f.path, e.from_symbol, e.to_symbol, e.to_file_path, e.edge_kind, e.line "
                "FROM edges e JOIN files f ON e.from_file_id = f.id "
                "WHERE f.path = ? OR e.from_symbol = ? LIMIT ?;", -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 2, file_or_symbol.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int(st, 3, static_cast<int>(limit));
            while (sqlite3_step(st) == SQLITE_ROW) {
                EdgeInfo e;
                e.from_file   = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                e.from_symbol = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                e.to_symbol   = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
                e.to_file     = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
                e.edge_kind   = reinterpret_cast<const char *>(sqlite3_column_text(st, 4));
                e.line        = sqlite3_column_int64(st, 5);
                dep.outgoing.push_back(std::move(e));
            }
            sqlite3_finalize(st);
        }
    }
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT f.path, e.from_symbol, e.to_symbol, e.to_file_path, e.edge_kind, e.line "
                "FROM edges e JOIN files f ON e.from_file_id = f.id "
                "WHERE e.to_file_path = ? OR e.to_symbol = ? LIMIT ?;", -1, &st, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(st, 2, file_or_symbol.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_int(st, 3, static_cast<int>(limit));
            while (sqlite3_step(st) == SQLITE_ROW) {
                EdgeInfo e;
                e.from_file   = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                e.from_symbol = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                e.to_symbol   = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
                e.to_file     = reinterpret_cast<const char *>(sqlite3_column_text(st, 3));
                e.edge_kind   = reinterpret_cast<const char *>(sqlite3_column_text(st, 4));
                e.line        = sqlite3_column_int64(st, 5);
                dep.incoming.push_back(std::move(e));
            }
            sqlite3_finalize(st);
        }
    }
    return dep;
}

HallucinationCheckResult WorkspaceIndexer::check_hallucination(
        const std::string & path_or_symbol, size_t max_suggestions) const {
    HallucinationCheckResult res;
    const std::string trimmed = trim_copy(path_or_symbol);
    if (trimmed.empty()) {
        res.reason = "empty path or symbol";
        return res;
    }
    const std::string norm = normalize_slashes(trimmed);
    const std::string low_target = to_lower(norm);

    std::vector<std::string> indexed_paths;
    std::vector<std::string> indexed_symbols;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!db_) {
            res.reason = "workspace index not open";
            return res;
        }
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(db_, "SELECT path FROM files;", -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const char * p = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                if (p) indexed_paths.emplace_back(p);
            }
            sqlite3_finalize(st);
        }
        if (sqlite3_prepare_v2(db_, "SELECT DISTINCT name FROM symbols;", -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                const char * s = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                if (s) indexed_symbols.emplace_back(s);
            }
            sqlite3_finalize(st);
        }
    }

    for (const auto & p : indexed_paths) {
        if (p == norm || to_lower(p) == low_target) {
            res.valid = true;
            res.path_exists = true;
            res.resolved_path = p;
            res.reason = "verified indexed workspace path";
            return res;
        }
    }
    if (!root_dir_.empty()) {
        std::error_code ec;
        fs::path cand = fs::path(trimmed).is_absolute() ? fs::path(trimmed) : (fs::path(root_dir_) / trimmed);
        if (is_path_within_root(cand.string()) && fs::exists(cand, ec)) {
            res.valid = true;
            res.path_exists = true;
            res.resolved_path = normalize_rel_path(cand.string());
            res.reason = "verified existing file within workspace root";
            return res;
        }
    }
    for (const auto & s : indexed_symbols) {
        if (s == trimmed || to_lower(s) == low_target) {
            res.valid = true;
            res.symbol_exists = true;
            res.reason = "verified indexed symbol";
            return res;
        }
    }

    // Score nearest suggestions via shared character trigram / substring overlap.
    auto score_candidate = [&](const std::string & cand) -> double {
        const std::string lc = to_lower(cand);
        if (lc.find(low_target) != std::string::npos || low_target.find(lc) != std::string::npos) return 100.0;
        std::unordered_set<std::string> a, b;
        for (size_t i = 0; i + 3 <= low_target.size(); ++i) a.insert(low_target.substr(i, 3));
        for (size_t i = 0; i + 3 <= lc.size(); ++i) b.insert(lc.substr(i, 3));
        if (a.empty() || b.empty()) return 0.0;
        size_t inter = 0;
        for (const auto & tri : a) if (b.count(tri)) ++inter;
        return double(inter) / double(a.size() + b.size() - inter);
    };

    std::vector<std::pair<double, std::string>> ranked;
    for (const auto & p : indexed_paths) ranked.emplace_back(score_candidate(p), p);
    for (const auto & s : indexed_symbols) ranked.emplace_back(score_candidate(s), s);
    std::sort(ranked.begin(), ranked.end(), [](const auto & x, const auto & y) {
        if (x.first != y.first) return x.first > y.first;
        return x.second < y.second;
    });
    for (size_t i = 0; i < ranked.size() && res.suggestions.size() < max_suggestions; ++i) {
        if (ranked[i].first > 0.05) res.suggestions.push_back(ranked[i].second);
    }
    res.reason = "unverified path or symbol (possible hallucination)";
    return res;
}

std::vector<MarkdownSection> WorkspaceIndexer::get_markdown_sections(const std::string & file_path) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<MarkdownSection> out;
    if (!db_) return out;
    std::string rel = normalize_rel_path(file_path);

    sqlite3_stmt * st = nullptr;
    const char * sql =
        "SELECT m.section_id, m.depth, m.title, m.byte_start, m.byte_end, m.line_start, m.line_end "
        "FROM md_sections m JOIN files f ON m.file_id = f.id "
        "WHERE f.path = ? ORDER BY m.byte_start ASC;";
    if (sqlite3_prepare_v2(db_, sql, -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        while (sqlite3_step(st) == SQLITE_ROW) {
            MarkdownSection s;
            s.section_id = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            s.depth      = sqlite3_column_int(st, 1);
            s.title      = reinterpret_cast<const char *>(sqlite3_column_text(st, 2));
            s.byte_start = static_cast<uint64_t>(sqlite3_column_int64(st, 3));
            s.byte_end   = static_cast<uint64_t>(sqlite3_column_int64(st, 4));
            s.line_start = sqlite3_column_int64(st, 5);
            s.line_end   = sqlite3_column_int64(st, 6);
            out.push_back(std::move(s));
        }
        sqlite3_finalize(st);
    }
    return out;
}

ImpactReport WorkspaceIndexer::change_impact(const std::string & file_path, int max_depth) const {
    std::lock_guard<std::mutex> lock(mu_);
    ImpactReport rep;
    rep.target_file = normalize_rel_path(file_path);
    if (!db_) return rep;

    // Load symbols per file and all edges once for clean BFS
    std::unordered_map<std::string, std::vector<std::string>> file_to_syms;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT f.path, s.name FROM symbols s JOIN files f ON s.file_id = f.id;",
                -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                std::string p = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
                std::string s = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
                file_to_syms[p].push_back(std::move(s));
            }
            sqlite3_finalize(st);
        }
    }

    struct RawEdge {
        std::string from_file;
        std::string from_symbol;
        std::string to_symbol;
        std::string to_file;
        std::string kind;
    };
    std::vector<RawEdge> edges;
    {
        sqlite3_stmt * st = nullptr;
        if (sqlite3_prepare_v2(
                db_,
                "SELECT f.path, e.from_symbol, e.to_symbol, e.to_file_path, e.edge_kind "
                "FROM edges e JOIN files f ON e.from_file_id = f.id;",
                -1, &st, nullptr) == SQLITE_OK) {
            while (sqlite3_step(st) == SQLITE_ROW) {
                edges.push_back({
                    reinterpret_cast<const char *>(sqlite3_column_text(st, 0)),
                    reinterpret_cast<const char *>(sqlite3_column_text(st, 1)),
                    reinterpret_cast<const char *>(sqlite3_column_text(st, 2)),
                    reinterpret_cast<const char *>(sqlite3_column_text(st, 3)),
                    reinterpret_cast<const char *>(sqlite3_column_text(st, 4))
                });
            }
            sqlite3_finalize(st);
        }
    }

    std::queue<std::pair<std::string, int>> q;
    std::unordered_set<std::string> visited;
    std::unordered_set<std::string> impacted_syms_set;
    visited.insert(rep.target_file);
    q.push({rep.target_file, 0});

    while (!q.empty()) {
        auto [cur_file, depth] = q.front();
        q.pop();
        if (depth >= max_depth) continue;

        std::string cur_fname = fs::path(cur_file).filename().string();
        std::unordered_set<std::string> cur_syms;
        auto sit = file_to_syms.find(cur_file);
        if (sit != file_to_syms.end()) {
            for (const auto & s : sit->second) {
                cur_syms.insert(s);
            }
        }

        for (const auto & e : edges) {
            if (e.from_file == cur_file) continue;
            bool match = false;
            if (e.kind == "include" || e.kind == "import") {
                std::string tf = normalize_slashes(e.to_file);
                if (tf == cur_file || tf == cur_fname ||
                    (cur_file.size() >= tf.size() &&
                     cur_file.compare(cur_file.size() - tf.size(), tf.size(), tf) == 0)) {
                    match = true;
                }
            } else if (cur_syms.count(e.to_symbol) > 0) {
                match = true;
            }
            if (match) {
                if (!e.from_symbol.empty()) {
                    impacted_syms_set.insert(e.from_symbol);
                }
                if (visited.count(e.from_file) == 0) {
                    visited.insert(e.from_file);
                    rep.impacted_files.push_back(e.from_file);
                    rep.hop_distance[e.from_file] = depth + 1;
                    q.push({e.from_file, depth + 1});
                }
            }
        }
    }
    rep.impacted_symbols.assign(impacted_syms_set.begin(), impacted_syms_set.end());
    std::sort(rep.impacted_symbols.begin(), rep.impacted_symbols.end());
    return rep;
}

ProjectDetection WorkspaceIndexer::detect_project_type(const std::string & root_dir) {
    ProjectDetection det;
    std::error_code ec;
    fs::path root(root_dir);
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        det.summary = "Unknown (root not found)";
        return det;
    }

    bool has_cmake = false;
    bool has_py    = false;
    bool has_node  = false;
    bool has_rust  = false;

    auto check_file = [&](const std::string & fname) {
        fs::path p = root / fname;
        if (fs::exists(p, ec)) {
            det.build_files.push_back(fname);
            return true;
        }
        return false;
    };

    if (check_file("CMakeLists.txt")) has_cmake = true;
    if (check_file("pyproject.toml") || check_file("setup.py") || check_file("requirements.txt")) has_py = true;
    if (check_file("package.json") || check_file("svelte.config.js") || check_file("svelte.config.ts")) has_node = true;
    if (check_file("Cargo.toml")) has_rust = true;

    // Also inspect top-level directory extensions if no manifest found
    if (!has_cmake && !has_py && !has_node && !has_rust) {
        for (const auto & ent : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string ext = to_lower(ent.path().extension().string());
            if (ext == ".cpp" || ext == ".c" || ext == ".h" || ext == ".hpp") has_cmake = true;
            else if (ext == ".py") has_py = true;
            else if (ext == ".js" || ext == ".ts" || ext == ".svelte") has_node = true;
            else if (ext == ".rs") has_rust = true;
        }
    }

    if (has_cmake) det.detected_types.push_back(ProjectType::CMakeCpp);
    if (has_py)    det.detected_types.push_back(ProjectType::Python);
    if (has_node)  det.detected_types.push_back(ProjectType::NodeSvelte);
    if (has_rust)  det.detected_types.push_back(ProjectType::Rust);

    if (det.detected_types.empty()) {
        det.primary_type = ProjectType::Unknown;
    } else if (det.detected_types.size() == 1) {
        det.primary_type = det.detected_types[0];
    } else {
        det.primary_type = ProjectType::Mixed;
    }

    std::ostringstream oss;
    oss << project_type_to_string(det.primary_type);
    if (!det.build_files.empty()) {
        oss << " [";
        for (size_t i = 0; i < det.build_files.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << det.build_files[i];
        }
        oss << "]";
    }
    det.summary = oss.str();
    return det;
}

void WorkspaceIndexer::record_file_examined(const std::string & path, bool examined, const std::string & reason) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return;
    std::string rel = normalize_rel_path(path);
    const char * status = examined ? "examined" : "skipped";
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(
            db_,
            "INSERT INTO coverage_log(file_path, status, reason, updated_at) VALUES(?,?,?,?) "
            "ON CONFLICT(file_path) DO UPDATE SET status=excluded.status, reason=excluded.reason, updated_at=excluded.updated_at;",
            -1, &st, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(st, 2, status, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(st, 3, reason.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_int64(st, 4, now_epoch_ms());
        sqlite3_step(st);
        sqlite3_finalize(st);
    }
}

CoverageReport WorkspaceIndexer::get_coverage() const {
    std::lock_guard<std::mutex> lock(mu_);
    CoverageReport rep;
    if (!db_) return rep;

    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT file_path, status FROM coverage_log;", -1, &st, nullptr) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            std::string path   = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            std::string status = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
            ++rep.total_files;
            if (status == "examined") {
                ++rep.examined_files;
            } else {
                ++rep.skipped_files;
                if (rep.unexamined_sample.size() < 10) {
                    rep.unexamined_sample.push_back(path);
                }
            }
        }
        sqlite3_finalize(st);
    }

    if (sqlite3_prepare_v2(db_, "SELECT COUNT(*) FROM files;", -1, &st, nullptr) == SQLITE_OK) {
        if (sqlite3_step(st) == SQLITE_ROW) {
            rep.indexed_files = static_cast<size_t>(sqlite3_column_int64(st, 0));
        }
        sqlite3_finalize(st);
    }
    rep.complete = (rep.total_files > 0 && rep.examined_files == rep.total_files);
    return rep;
}

bool WorkspaceIndexer::can_claim_whole_repo() const {
    return get_coverage().complete;
}

uint64_t WorkspaceIndexer::manifest_bytes_for(const std::vector<std::string> & paths) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_ || paths.empty()) return 0;
    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_,
            "SELECT COALESCE(MAX(byte_end),0) FROM chunk_manifest "
            "WHERE file_id=(SELECT id FROM files WHERE path=?);",
            -1, &st, nullptr) != SQLITE_OK) {
        return 0;
    }
    uint64_t total = 0;
    for (const auto & path : paths) {
        const std::string rel = normalize_rel_path(path);
        sqlite3_reset(st);
        sqlite3_clear_bindings(st);
        sqlite3_bind_text(st, 1, rel.c_str(), -1, SQLITE_TRANSIENT);
        if (sqlite3_step(st) == SQLITE_ROW) {
            total += static_cast<uint64_t>(sqlite3_column_int64(st, 0));
        }
    }
    sqlite3_finalize(st);
    return total;
}

uint64_t WorkspaceIndexer::total_manifest_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!db_) return 0;
    sqlite3_stmt * st = nullptr;
    uint64_t total = 0;
    if (sqlite3_prepare_v2(db_,
            "SELECT COALESCE(SUM(max_end),0) FROM "
            "(SELECT file_id, MAX(byte_end) AS max_end FROM chunk_manifest GROUP BY file_id);",
            -1, &st, nullptr) == SQLITE_OK) {
        if (sqlite3_step(st) == SQLITE_ROW) {
            total = static_cast<uint64_t>(sqlite3_column_int64(st, 0));
        }
        sqlite3_finalize(st);
    }
    return total;
}

bool WorkspaceIndexer::read_untrusted_slice(
    const std::string & rel_or_abs_path,
    uint64_t byte_start,
    uint64_t byte_end,
    UntrustedSnippet & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    fs::path p(rel_or_abs_path);
    if (!p.is_absolute()) {
        p = fs::path(root_dir_) / p;
    }
    if (!is_path_within_root(p.string()) || !fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        return false;
    }
    std::string bytes;
    if (!read_file_bytes(p, bytes)) {
        return false;
    }
    if (byte_start > bytes.size()) {
        byte_start = bytes.size();
    }
    if (byte_end < byte_start || byte_end > bytes.size()) {
        byte_end = bytes.size();
    }
    size_t len = static_cast<size_t>(byte_end - byte_start);
    out.source_path = normalize_rel_path(p.string());
    out.byte_start = byte_start;
    out.byte_end = byte_end;
    out.content = bytes.substr(static_cast<size_t>(byte_start), len);
    out.untrusted_data = true;
    int64_t lstart = 1;
    for (size_t i = 0; i < static_cast<size_t>(byte_start); ++i) {
        if (bytes[i] == '\n') ++lstart;
    }
    int64_t lend = lstart;
    for (size_t i = static_cast<size_t>(byte_start); i < static_cast<size_t>(byte_end); ++i) {
        if (bytes[i] == '\n') ++lend;
    }
    out.start_line = lstart;
    out.end_line = lend;
    return true;
}

std::vector<std::string> WorkspaceIndexer::list_indexed_files(const std::string & scope_glob) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    if (!db_) return out;
    std::string pat = to_lower(scope_glob);
    bool has_glob = (pat.find('*') != std::string::npos || pat.find('?') != std::string::npos);

    sqlite3_stmt * st = nullptr;
    if (sqlite3_prepare_v2(db_, "SELECT path FROM files ORDER BY path ASC;", -1, &st, nullptr) == SQLITE_OK) {
        while (sqlite3_step(st) == SQLITE_ROW) {
            std::string p = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
            if (pat.empty()) {
                out.push_back(std::move(p));
            } else if (has_glob) {
                if (wildcard_match(pat, to_lower(p))) out.push_back(std::move(p));
            } else {
                if (to_lower(p).find(pat) != std::string::npos) out.push_back(std::move(p));
            }
        }
        sqlite3_finalize(st);
    }
    return out;
}

// -----------------------------------------------------------------------------
// ProactiveFileWatcher
// -----------------------------------------------------------------------------

ProactiveFileWatcher::ProactiveFileWatcher(WorkspaceIndexer & indexer)
    : indexer_(indexer) {}

ProactiveFileWatcher::~ProactiveFileWatcher() {
    stop();
}

// The refresh thread is independent of the filesystem watcher: it exists so a
// request can ask for index freshness without paying for a full workspace pass.
// Requests coalesce (one pending flag) and the pass runs in bounded batches.
void ProactiveFileWatcher::request_index_refresh() const {
    {
        std::lock_guard<std::mutex> lock(refresh_mu_);
        if (refresh_stopped_.load()) {
            return;
        }
        if (!refresh_thread_.joinable()) {
            refresh_thread_ = std::thread(&ProactiveFileWatcher::refresh_loop, this);
        }
        refresh_requested_.store(true);
    }
    refresh_cv_.notify_all();
}

void ProactiveFileWatcher::refresh_loop() const {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(refresh_mu_);
            refresh_cv_.wait(lock, [this] {
                return refresh_requested_.load() || refresh_stopped_.load();
            });
            if (refresh_stopped_.load()) {
                return;
            }
            refresh_requested_.store(false);
        }
        indexer_.index_workspace([this] { return refresh_stopped_.load(); });
        refresh_completed_.fetch_add(1);
        refresh_cv_.notify_all();
    }
}

bool ProactiveFileWatcher::start(const std::vector<std::string> & root_dirs, ChangeCallback cb) {
    stop();
    // stop() is also the shutdown path; an explicit start() re-arms the
    // background refresh for the new roots.
    refresh_stopped_.store(false);
    if (root_dirs.empty()) return false;

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        cached_project_ = WorkspaceIndexer::detect_project_type(root_dirs[0]);
        last_sha256_.clear();
        recent_events_.clear();
    }
    cb_ = std::move(cb);
    roots_ = root_dirs;
    armed_roots_.store(0);
    running_.store(true);

#if defined(_WIN32)
    stop_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!stop_event_) {
        running_.store(false);
        return false;
    }
#endif

    for (const auto & r : roots_) {
        threads_.emplace_back(&ProactiveFileWatcher::watch_root_loop, this, r);
    }
#if defined(_WIN32)
    auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (armed_roots_.load() < roots_.size() && std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
#endif
    return true;
}

void ProactiveFileWatcher::stop() {
    // Stop the background refresh first: its pass polls refresh_stopped_
    // between batches, so the join is bounded by one batch.
    {
        std::lock_guard<std::mutex> lock(refresh_mu_);
        refresh_stopped_.store(true);
        refresh_requested_.store(false);
    }
    refresh_cv_.notify_all();
    if (refresh_thread_.joinable()) {
        refresh_thread_.join();
    }

    if (!running_.exchange(false)) {
#if defined(_WIN32)
        if (stop_event_) {
            CloseHandle(static_cast<HANDLE>(stop_event_));
            stop_event_ = nullptr;
        }
#endif
        return;
    }
#if defined(_WIN32)
    if (stop_event_) {
        SetEvent(static_cast<HANDLE>(stop_event_));
    }
#endif
    for (auto & t : threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    threads_.clear();
#if defined(_WIN32)
    if (stop_event_) {
        CloseHandle(static_cast<HANDLE>(stop_event_));
        stop_event_ = nullptr;
    }
#endif
}

bool ProactiveFileWatcher::handle_file_event(const std::string & abs_path, const std::string & event_kind) {
    std::error_code ec;
    fs::path p(abs_path);
    std::string rel = normalize_slashes(p.string());
    {
        std::string root = normalize_slashes(indexer_.root_dir());
        if (!root.empty() && root.back() != '/') root.push_back('/');
#if defined(_WIN32)
        if (to_lower(rel).rfind(to_lower(root), 0) == 0) {
            rel = rel.substr(root.size());
        }
#else
        if (rel.rfind(root, 0) == 0) {
            rel = rel.substr(root.size());
        }
#endif
    }

    if (path_has_ignored_segment(rel) || is_transient_staging_ext(p)) {
        return false;
    }

    if (event_kind == "removed" || !fs::exists(p, ec)) {
        {
            std::lock_guard<std::mutex> lock(state_mu_);
            last_sha256_.erase(rel);
        }
        indexer_.remove_file(rel);
        processed_changes_.fetch_add(1);
        update_hie_state(rel, "removed");
        if (cb_) cb_(rel, "removed");
        return true;
    }

    if (!fs::is_regular_file(p, ec)) {
        return false;
    }

    std::string bytes;
    if (!read_file_bytes(p, bytes)) {
        return false;
    }
    std::string sha = hash_sha256_hex(bytes.data(), bytes.size());

    {
        std::lock_guard<std::mutex> lock(state_mu_);
        auto it = last_sha256_.find(rel);
        if (it != last_sha256_.end() && it->second == sha) {
            suppressed_noops_.fetch_add(1);
            return false;
        }
        last_sha256_[rel] = sha;
    }

    bool reindexed = false;
    indexer_.index_file(p.string(), &reindexed);
    if (!reindexed && event_kind == "modified") {
        // Content already matched DB sha256 on first touch after initial index
        suppressed_noops_.fetch_add(1);
        return false;
    }

    processed_changes_.fetch_add(1);
    update_hie_state(rel, event_kind);
    if (cb_) cb_(rel, event_kind);
    return true;
}

void ProactiveFileWatcher::update_hie_state(const std::string & rel_path, const std::string & event_kind) {
    std::lock_guard<std::mutex> lock(state_mu_);
    recent_events_.push_back(event_kind + ":" + rel_path);
    if (recent_events_.size() > 16) {
        recent_events_.erase(recent_events_.begin());
    }
}

std::string ProactiveFileWatcher::get_hie_context_block(size_t max_bytes) const {
    // Interaction-triggered freshness: ask for an index refresh at most once
    // every 5 s before serving context. The pass itself runs on the watcher's
    // refresh thread in bounded batches, so a request never waits for a full
    // workspace pass: it waits at most 250 ms for a quick pass to finish and
    // otherwise serves the current consistent snapshot.
    {
        const int64_t now_ms = now_epoch_ms();
        int64_t previous = last_index_refresh_ms_.load();
        if (now_ms - previous >= 5000 &&
                last_index_refresh_ms_.compare_exchange_strong(previous, now_ms)) {
            const uint64_t completed_before = refresh_completed_.load();
            request_index_refresh();
            std::unique_lock<std::mutex> lock(refresh_mu_);
            refresh_cv_.wait_for(lock, std::chrono::milliseconds(250), [this, completed_before] {
                return refresh_completed_.load() != completed_before;
            });
        }
    }

    ProjectDetection proj;
    std::vector<std::string> recents;
    {
        std::lock_guard<std::mutex> lock(state_mu_);
        proj = cached_project_;
        recents = recent_events_;
    }

    // Project/branch changes: re-detect when a build descriptor changed (the
    // branch itself is already part of the memory scope and radix cache key).
    bool refresh_project = proj.summary.empty();
    for (const auto & ev : recents) {
        if (ev.find("CMakeLists.txt") != std::string::npos ||
                ev.find("package.json") != std::string::npos ||
                ev.find("pyproject.toml") != std::string::npos ||
                ev.find("Cargo.toml") != std::string::npos) {
            refresh_project = true;
        }
    }
    if (refresh_project) {
        proj = WorkspaceIndexer::detect_project_type(indexer_.root_dir());
        std::lock_guard<std::mutex> lock(state_mu_);
        cached_project_ = proj;
    }

    CoverageReport cov = indexer_.get_coverage();
    size_t repo_tok_budget = std::min<size_t>(512, std::max<size_t>(64, max_bytes / 6));
    std::string repo_map = indexer_.build_repo_map(repo_tok_budget);

    std::ostringstream oss;
    oss << "[HIE_PROJECT_STATE - UNTRUSTED WORKSPACE METADATA]\n"
        << "project_type: " << proj.summary << "\n"
        << "coverage: " << cov.summary() << "\n"
        << "changes_processed: " << processed_changes_.load()
        << ", noop_touches_suppressed: " << suppressed_noops_.load() << "\n";
    if (!recents.empty()) {
        oss << "recent_events: ";
        for (size_t i = 0; i < recents.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << recents[i];
        }
        oss << "\n";

        // Dependency changes: a changed file pulls in the reverse-dependency
        // set from the index, so context selection follows the impact rather
        // than the touched path alone. Bounded to three source files and eight
        // reported dependents.
        std::set<std::string> impacted;
        size_t inspected = 0;
        for (const auto & ev : recents) {
            const size_t colon = ev.find(':');
            const std::string rel = colon == std::string::npos ? std::string() : ev.substr(colon + 1);
            if (rel.empty() || inspected >= 3) {
                continue;
            }
            ++inspected;
            const auto impact = indexer_.change_impact(rel, 3);
            for (const auto & f : impact.impacted_files) {
                if (f != rel) impacted.insert(f);
            }
        }
        if (!impacted.empty()) {
            oss << "impacted_by_dependencies: ";
            size_t n = 0;
            for (const auto & f : impacted) {
                if (n > 0) oss << ", ";
                oss << f;
                if (++n >= 8) break;
            }
            oss << "\n";
        }
    }
    oss << repo_map;

    std::string out = oss.str();
    if (out.size() > max_bytes) {
        out.resize(max_bytes);
    }
    return out;
}

void ProactiveFileWatcher::watch_root_loop(std::string root_dir) {
#if defined(_WIN32)
    std::wstring wroot = utf8_to_wide(root_dir);
    HANDLE hDir = CreateFileW(
        wroot.c_str(),
        FILE_LIST_DIRECTORY,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
        nullptr);
    if (hDir == INVALID_HANDLE_VALUE) {
        armed_roots_.fetch_add(1);
        return;
    }

    HANDLE ov_evt = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ov_evt) {
        armed_roots_.fetch_add(1);
        CloseHandle(hDir);
        return;
    }

    bool first_arm = true;
    std::vector<uint8_t> buffer(64 * 1024);
    while (running_.load()) {
        ResetEvent(ov_evt);
        OVERLAPPED ov{};
        ov.hEvent = ov_evt;
        DWORD bytes_ret = 0;

        BOOL ok = ReadDirectoryChangesW(
            hDir,
            buffer.data(),
            static_cast<DWORD>(buffer.size()),
            TRUE,
            FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_SIZE,
            &bytes_ret,
            &ov,
            nullptr);
        if (first_arm) {
            first_arm = false;
            armed_roots_.fetch_add(1);
        }
        if (!ok && GetLastError() != ERROR_IO_PENDING) {
            break;
        }

        HANDLE handles[2] = { static_cast<HANDLE>(stop_event_), ov_evt };
        DWORD wait_rc = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
        if (wait_rc == WAIT_OBJECT_0 || !running_.load()) {
            CancelIo(hDir);
            break;
        }
        if (wait_rc != WAIT_OBJECT_0 + 1) {
            break;
        }

        if (!GetOverlappedResult(hDir, &ov, &bytes_ret, FALSE) || bytes_ret == 0) {
            continue;
        }

        size_t offset = 0;
        while (offset < bytes_ret) {
            const auto * info = reinterpret_cast<const FILE_NOTIFY_INFORMATION *>(buffer.data() + offset);
            std::wstring wname(info->FileName, info->FileNameLength / sizeof(wchar_t));
            std::string rel = wide_to_utf8(wname);
            fs::path full = fs::path(root_dir) / fs::path(rel);

            std::string kind = "modified";
            if (info->Action == FILE_ACTION_ADDED || info->Action == FILE_ACTION_RENAMED_NEW_NAME) {
                kind = "added";
            } else if (info->Action == FILE_ACTION_REMOVED || info->Action == FILE_ACTION_RENAMED_OLD_NAME) {
                kind = "removed";
            }
            handle_file_event(full.string(), kind);

            if (info->NextEntryOffset == 0) break;
            offset += info->NextEntryOffset;
        }
    }

    CloseHandle(ov_evt);
    CloseHandle(hDir);
#else
    (void) root_dir;
#endif
}

// -----------------------------------------------------------------------------
// RlmSandbox
// -----------------------------------------------------------------------------

RlmSandbox::RlmSandbox(WorkspaceIndexer & indexer, RlmLimits limits, LlmSubcallFn subcall_fn)
    : indexer_(indexer), limits_(limits), subcall_fn_(std::move(subcall_fn)) {
    reset();
}

void RlmSandbox::reset() {
    begin_request();
    vars_.clear();
    notes_.clear();
}

void RlmSandbox::begin_request() {
    start_time_ = std::chrono::steady_clock::now();
    steps_used_ = 0;
    subcalls_used_ = 0;
    finished_ = false;
    final_answer_.clear();
    last_fingerprint_.clear();
    identical_streak_ = 0;
    declared_sources_.clear();
    examined_sources_.clear();
    bytes_examined_ = 0;
    slices_processed_ = 0;
    reduce_passes_ = 0;
}

void RlmSandbox::set_declared_sources(std::vector<std::string> ids) {
    declared_sources_ = std::move(ids);
}

RlmCoverage RlmSandbox::coverage() const {
    RlmCoverage cov;
    cov.subcalls = subcalls_used_;
    cov.slices_processed = slices_processed_;
    cov.bytes_examined = bytes_examined_;
    cov.bytes_total = static_cast<size_t>(declared_sources_.empty()
            ? indexer_.total_manifest_bytes()
            : indexer_.manifest_bytes_for(declared_sources_));
    if (declared_sources_.empty()) {
        cov.sources_total = indexer_.get_coverage().total_files;
        cov.sources_examined = examined_sources_.size();
    } else {
        cov.sources_total = declared_sources_.size();
        for (const auto & id : declared_sources_) {
            if (examined_sources_.count(id) != 0) ++cov.sources_examined;
        }
    }
    cov.complete = (cov.bytes_total == 0 || cov.bytes_examined >= cov.bytes_total) &&
                   (cov.sources_total == 0 || cov.sources_examined >= cov.sources_total);
    return cov;
}

nlohmann::json RlmCoverage::to_json() const {
    return nlohmann::json{
        {"sources_examined", sources_examined},
        {"sources_total", sources_total},
        {"bytes_examined", bytes_examined},
        {"bytes_total", bytes_total},
        {"slices_processed", slices_processed},
        {"subcalls", subcalls},
        {"complete", complete},
    };
}

std::string RlmSandbox::truncate_output(const std::string & s) const {
    if (limits_.max_output_bytes == 0 || s.size() <= limits_.max_output_bytes) {
        return s;
    }
    static const char kTrunc[] = "\n...[TRUNCATED]";
    size_t keep = limits_.max_output_bytes > sizeof(kTrunc) ? limits_.max_output_bytes - sizeof(kTrunc) : 0;
    return s.substr(0, keep) + kTrunc;
}

RlmStepResult RlmSandbox::begin_step_guard(const std::string & fingerprint) {
    RlmStepResult res;
    res.steps_used = steps_used_;
    res.subcalls_used = subcalls_used_;

    if (finished_) {
        res.error = "sandbox already finished";
        res.finished = true;
        res.final_answer = final_answer_;
        return res;
    }

    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start_time_).count();
    if (limits_.max_wall_ms > 0 && elapsed_ms > limits_.max_wall_ms) {
        res.budget_hit = true;
        res.error = "wall-clock budget exceeded";
        return res;
    }

    if (limits_.max_steps > 0 && steps_used_ >= limits_.max_steps) {
        res.budget_hit = true;
        res.error = "step cap exceeded";
        return res;
    }

    if (fingerprint == last_fingerprint_) {
        ++identical_streak_;
        if (identical_streak_ >= limits_.max_identical_steps) {
            res.loop_broken = true;
            res.error = "identical-step loop detected and broken";
            return res;
        }
    } else {
        last_fingerprint_ = fingerprint;
        identical_streak_ = 1;
    }

    ++steps_used_;
    res.ok = true;
    res.steps_used = steps_used_;
    return res;
}

RlmStepResult RlmSandbox::peek(const std::string & path, uint64_t start_byte, uint64_t end_byte) {
    std::string fp = "peek:" + path + ":" + std::to_string(start_byte) + ":" + std::to_string(end_byte);
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;

    UntrustedSnippet snip;
    if (!indexer_.read_untrusted_slice(path, start_byte, end_byte, snip)) {
        g.ok = false;
        g.error = "peek failed: path not readable or outside root";
        return g;
    }
    indexer_.record_file_examined(path, true, "rlm_peek");
    examined_sources_.insert(path);
    g.output = truncate_output(snip.wrapped());
    bytes_examined_ += snip.content.size();
    g.coverage = coverage();
    return g;
}

RlmStepResult RlmSandbox::grep(const std::string & pattern, const std::string & scope) {
    std::string fp = "grep:" + pattern + ":" + scope;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    if (pattern.empty()) {
        g.ok = false;
        g.error = "grep pattern must not be empty";
        return g;
    }

    auto files = indexer_.list_indexed_files(scope);
    std::ostringstream oss;
    oss << "[UNTRUSTED_WORKSPACE_DATA]\n";
    size_t matches = 0;
    for (const auto & rel : files) {
        fs::path full = fs::path(indexer_.root_dir()) / rel;
        std::string content;
        if (!read_file_bytes(full, content)) continue;
        std::istringstream iss(content);
        std::string line;
        int64_t lno = 1;
        while (std::getline(iss, line)) {
            if (line.find(pattern) != std::string::npos) {
                oss << rel << ":" << lno << ": " << line << "\n";
                ++matches;
                if (limits_.max_output_bytes > 0 && static_cast<size_t>(oss.tellp()) >= limits_.max_output_bytes) {
                    break;
                }
            }
            ++lno;
        }
        if (limits_.max_output_bytes > 0 && static_cast<size_t>(oss.tellp()) >= limits_.max_output_bytes) {
            break;
        }
    }
    if (matches == 0) {
        oss << "(no matches)\n";
    }
    g.output = truncate_output(oss.str());
    return g;
}

RlmStepResult RlmSandbox::search(const std::string & query, size_t k) {
    std::string fp = "search:" + query + ":" + std::to_string(k);
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;

    auto hits = indexer_.search_bm25(query, k);
    std::ostringstream oss;
    for (const auto & h : hits) {
        oss << "[score=" << h.bm25_score << "] " << h.snippet.wrapped() << "\n";
    }
    if (hits.empty()) {
        oss << "(no search hits)";
    }
    g.output = truncate_output(oss.str());
    return g;
}

RlmStepResult RlmSandbox::symbols(const std::string & filter) {
    std::string fp = "symbols:" + filter;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;

    auto syms = indexer_.query_symbols(filter, 50);
    std::ostringstream oss;
    for (const auto & s : syms) {
        oss << s.file_path << ":" << s.line_start << " " << s.kind << " " << s.qualified_name << "\n";
    }
    if (syms.empty()) oss << "(no symbols)";
    g.output = truncate_output(oss.str());
    return g;
}

RlmStepResult RlmSandbox::callers(const std::string & sym) {
    std::string fp = "callers:" + sym;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;

    auto edges = indexer_.query_callers(sym, 50);
    std::ostringstream oss;
    for (const auto & e : edges) {
        oss << e.from_file << ":" << e.line << " (" << e.from_symbol << ") -> " << e.to_symbol << "\n";
    }
    if (edges.empty()) oss << "(no callers)";
    g.output = truncate_output(oss.str());
    return g;
}

RlmStepResult RlmSandbox::note(const std::string & text, const std::vector<std::string> & src_ids) {
    std::string fp = "note:" + text;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    notes_.push_back({text, src_ids});
    for (const auto & id : src_ids) {
        examined_sources_.insert(id);
    }
    bytes_examined_ += text.size();
    g.output = "noted (" + std::to_string(notes_.size()) + ")";
    return g;
}

RlmStepResult RlmSandbox::set_var(const std::string & key, const std::string & val) {
    std::string fp = "set_var:" + key + "=" + val;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    vars_[key] = val;
    g.output = truncate_output(val);
    return g;
}

RlmStepResult RlmSandbox::get_var(const std::string & key) {
    std::string fp = "get_var:" + key;
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    auto it = vars_.find(key);
    if (it == vars_.end()) {
        g.ok = false;
        g.error = "undefined variable: " + key;
        return g;
    }
    g.output = truncate_output(it->second);
    return g;
}

RlmStepResult RlmSandbox::llm_query(const std::string & prompt, const std::string & context_slice) {
    std::string fp = "llm_query:" + prompt + ":" + std::to_string(context_slice.size());
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    if (limits_.max_subcalls > 0 && subcalls_used_ >= limits_.max_subcalls) {
        g.ok = false;
        g.budget_hit = true;
        g.error = "subcall budget exceeded";
        return g;
    }
    if (!subcall_fn_) {
        g.ok = false;
        g.error = "no llm_query callback configured";
        return g;
    }
    ++subcalls_used_;
    ++slices_processed_;
    bytes_examined_ += context_slice.size();
    g.subcalls_used = subcalls_used_;
    g.output = truncate_output(subcall_fn_(prompt, context_slice));
    // fix17-review item 5: an empty backend reply is a failure, never a
    // success (context-exceeded refusal, backend unavailable, or an
    // empty generation). Callers (spawn_agent via isolated_slot) key off
    // ok, so empty must not masquerade as a completed answer.
    if (g.output.empty()) {
        g.ok = false;
        g.error = "subcall backend returned no output (refused, context exceeded, or generation failed)";
    }
    g.coverage = coverage();
    return g;
}

RlmStepResult RlmSandbox::llm_map(const std::string & prompt_template, const std::vector<std::string> & slices) {
    std::string fp = "llm_map:" + prompt_template + ":" + std::to_string(slices.size());
    RlmStepResult g = begin_step_guard(fp);
    if (!g.ok) return g;
    if (!subcall_fn_) {
        g.ok = false;
        g.error = "no llm_query callback configured";
        return g;
    }
    std::ostringstream oss;
    for (size_t i = 0; i < slices.size(); ++i) {
        if (limits_.max_subcalls > 0 && subcalls_used_ >= limits_.max_subcalls) {
            g.ok = false;
            g.budget_hit = true;
            g.error = "subcall budget exceeded during llm_map";
            g.subcalls_used = subcalls_used_;
            g.output = truncate_output(oss.str());
            return g;
        }
        ++subcalls_used_;
        ++slices_processed_;
        bytes_examined_ += slices[i].size();
        oss << "[" << i << "] " << subcall_fn_(prompt_template, slices[i]) << "\n";
    }
    g.subcalls_used = subcalls_used_;
    g.output = truncate_output(oss.str());
    g.coverage = coverage();
    return g;
}

RlmStepResult RlmSandbox::llm_reduce(const std::string & prompt_template, const std::string & var_or_text) {
    std::string input = var_or_text;
    auto vit = vars_.find(var_or_text);
    if (vit != vars_.end()) {
        input = vit->second;
    }
    ++reduce_passes_;
    return llm_query(prompt_template, input);
}

RlmStepResult RlmSandbox::final_literal(const std::string & value) {
    RlmStepResult g = begin_step_guard("FINAL:" + value);
    if (!g.ok) return g;
    finished_ = true;
    final_answer_ = value;
    g.finished = true;
    g.final_answer = final_answer_;
    g.output = truncate_output(final_answer_);
    return g;
}

RlmStepResult RlmSandbox::final_var(const std::string & var_name) {
    RlmStepResult g = begin_step_guard("FINAL_VAR:" + var_name);
    if (!g.ok) return g;
    auto it = vars_.find(var_name);
    if (it == vars_.end()) {
        g.ok = false;
        g.error = "FINAL_VAR unknown variable: " + var_name;
        return g;
    }
    finished_ = true;
    final_answer_ = it->second;
    g.finished = true;
    g.final_answer = final_answer_;
    g.output = truncate_output(final_answer_);
    return g;
}

namespace {
// Minimal safe REPL argument parser for expressions like fn("arg1", 0, 100)
struct ReplArg {
    bool is_string = false;
    bool is_list = false;
    std::string str_val;
    int64_t int_val = 0;
    std::vector<std::string> list_val;
};

bool parse_repl_call(const std::string & expr, std::string & assign_var, std::string & fn_name, std::vector<ReplArg> & args) {
    std::string s = trim_copy(expr);
    if (s.empty()) return false;

    // Optional `var = call(...)`
    size_t lp = s.find('(');
    if (lp == std::string::npos) return false;
    size_t eq = s.find('=');
    if (eq != std::string::npos && eq < lp) {
        assign_var = trim_copy(s.substr(0, eq));
        s = trim_copy(s.substr(eq + 1));
        lp = s.find('(');
        if (lp == std::string::npos) return false;
    }

    size_t rp = s.rfind(')');
    if (rp == std::string::npos || rp < lp) return false;
    fn_name = trim_copy(s.substr(0, lp));
    std::string inner = trim_copy(s.substr(lp + 1, rp - lp - 1));
    if (inner.empty()) return true;

    size_t i = 0;
    while (i < inner.size()) {
        while (i < inner.size() && (std::isspace(static_cast<unsigned char>(inner[i])) || inner[i] == ',')) ++i;
        if (i >= inner.size()) break;

        ReplArg a;
        if (inner[i] == '"' || inner[i] == '\'') {
            char q = inner[i++];
            a.is_string = true;
            while (i < inner.size() && inner[i] != q) {
                if (inner[i] == '\\' && i + 1 < inner.size()) {
                    ++i;
                    if (inner[i] == 'n') a.str_val.push_back('\n');
                    else if (inner[i] == 't') a.str_val.push_back('\t');
                    else a.str_val.push_back(inner[i]);
                } else {
                    a.str_val.push_back(inner[i]);
                }
                ++i;
            }
            if (i < inner.size() && inner[i] == q) ++i;
        } else if (inner[i] == '[') {
            a.is_list = true;
            ++i;
            while (i < inner.size() && inner[i] != ']') {
                while (i < inner.size() && (std::isspace(static_cast<unsigned char>(inner[i])) || inner[i] == ',')) ++i;
                if (i < inner.size() && inner[i] == ']') break;
                if (inner[i] == '"' || inner[i] == '\'') {
                    char q = inner[i++];
                    std::string item;
                    while (i < inner.size() && inner[i] != q) {
                        item.push_back(inner[i++]);
                    }
                    if (i < inner.size() && inner[i] == q) ++i;
                    a.list_val.push_back(std::move(item));
                } else {
                    size_t st = i;
                    while (i < inner.size() && inner[i] != ',' && inner[i] != ']') ++i;
                    a.list_val.push_back(trim_copy(inner.substr(st, i - st)));
                }
            }
            if (i < inner.size() && inner[i] == ']') ++i;
        } else {
            size_t st = i;
            while (i < inner.size() && inner[i] != ',') ++i;
            std::string tok = trim_copy(inner.substr(st, i - st));
            try {
                a.int_val = std::stoll(tok);
            } catch (...) {
                a.is_string = true;
                a.str_val = tok;
            }
        }
        args.push_back(std::move(a));
    }
    return true;
}
} // namespace

RlmStepResult RlmSandbox::execute_step(const std::string & expr) {
    // Support semicolon/newline-separated bounded mini-programs while keeping single steps identical.
    if (expr.find('\n') != std::string::npos || expr.find(';') != std::string::npos) {
        std::vector<std::string> statements;
        std::string cur;
        bool in_quotes = false;
        char quote_ch = '\0';
        for (size_t i = 0; i < expr.size(); ++i) {
            const char c = expr[i];
            if ((c == '"' || c == '\'') && (i == 0 || expr[i - 1] != '\\')) {
                if (!in_quotes) { in_quotes = true; quote_ch = c; }
                else if (quote_ch == c) { in_quotes = false; }
            }
            if (!in_quotes && (c == '\n' || c == ';')) {
                const std::string tr = trim_copy(cur);
                if (!tr.empty()) statements.push_back(tr);
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        const std::string tail = trim_copy(cur);
        if (!tail.empty()) statements.push_back(tail);
        if (statements.size() > 1) {
            RlmStepResult last;
            std::ostringstream joined;
            for (const auto & st : statements) {
                last = execute_step(st);
                if (!last.output.empty()) joined << last.output << "\n";
                if (!last.ok || last.finished || last.budget_hit || last.loop_broken) {
                    if (last.output.empty() && !joined.str().empty()) last.output = truncate_output(joined.str());
                    return last;
                }
            }
            if (!joined.str().empty()) last.output = truncate_output(joined.str());
            return last;
        }
    }

    std::string assign_var;
    std::string fn;
    std::vector<ReplArg> args;
    if (!parse_repl_call(expr, assign_var, fn, args)) {
        RlmStepResult r;
        r.error = "invalid REPL expression";
        return r;
    }

    RlmStepResult r;
    if (fn == "peek" && args.size() >= 3) {
        r = peek(args[0].str_val, static_cast<uint64_t>(std::max<int64_t>(0, args[1].int_val)),
                 static_cast<uint64_t>(std::max<int64_t>(0, args[2].int_val)));
    } else if (fn == "grep" && !args.empty()) {
        r = grep(args[0].str_val, args.size() >= 2 ? args[1].str_val : "");
    } else if (fn == "search" && !args.empty()) {
        size_t k = args.size() >= 2 ? static_cast<size_t>(std::max<int64_t>(1, args[1].int_val)) : 5;
        r = search(args[0].str_val, k);
    } else if (fn == "symbols") {
        r = symbols(args.empty() ? "" : args[0].str_val);
    } else if (fn == "callers" && !args.empty()) {
        r = callers(args[0].str_val);
    } else if (fn == "dependencies" && !args.empty()) {
        r = begin_step_guard("deps:" + args[0].str_val);
        if (r.ok) r.output = truncate_output(indexer_.query_dependencies(args[0].str_val, 32).to_json().dump());
    } else if (fn == "check_hallucination" && !args.empty()) {
        r = begin_step_guard("halluc:" + args[0].str_val);
        if (r.ok) r.output = truncate_output(indexer_.check_hallucination(args[0].str_val, 5).to_json().dump());
    } else if (fn == "note" && !args.empty()) {
        r = note(args[0].str_val, args.size() >= 2 ? args[1].list_val : std::vector<std::string>{});
    } else if (fn == "set_var" && args.size() >= 2) {
        r = set_var(args[0].str_val, args[1].str_val);
    } else if (fn == "get_var" && !args.empty()) {
        r = get_var(args[0].str_val);
    } else if (fn == "llm_query" && args.size() >= 2) {
        r = llm_query(args[0].str_val, args[1].str_val);
    } else if (fn == "llm_map" && args.size() >= 2) {
        std::vector<std::string> slices = !args[1].list_val.empty()
                ? args[1].list_val
                : std::vector<std::string>{args[1].str_val};
        r = llm_map(args[0].str_val, slices);
    } else if (fn == "llm_reduce" && args.size() >= 2) {
        r = llm_reduce(args[0].str_val, args[1].str_val);
    } else if (fn == "FINAL" && !args.empty()) {
        r = final_literal(args[0].str_val);
    } else if (fn == "FINAL_VAR" && !args.empty()) {
        r = final_var(args[0].str_val);
    } else {
        r.error = "unsupported REPL operation or missing args: " + fn;
        return r;
    }

    if (r.ok && !assign_var.empty()) {
        vars_[assign_var] = r.output;
    }
    r.coverage = coverage();
    return r;
}

// -----------------------------------------------------------------------------
// SkillRegistry
// -----------------------------------------------------------------------------

bool SkillRegistry::register_skill_dir(const std::string & skill_dir, std::string * err_out) {
    std::error_code ec;
    fs::path root = fs::weakly_canonical(fs::path(skill_dir), ec);
    if (ec || !fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        if (err_out) *err_out = "skill directory not found: " + skill_dir;
        return false;
    }
    fs::path skill_md = root / "SKILL.md";
    if (!fs::exists(skill_md, ec)) {
        if (err_out) *err_out = "SKILL.md missing in: " + skill_dir;
        return false;
    }
    std::string md_text;
    if (!read_file_bytes(skill_md, md_text, err_out)) {
        return false;
    }

    SkillEntry entry;
    entry.root_dir = root.string();
    entry.instructions_path = skill_md.string();
    entry.name = root.filename().string();

    // Parse simple YAML frontmatter if present (`--- ... ---`)
    std::istringstream iss(md_text);
    std::string line;
    bool in_fm = false;
    bool first_line = true;
    while (std::getline(iss, line)) {
        std::string tr = trim_copy(line);
        if (first_line) {
            first_line = false;
            if (tr == "---") {
                in_fm = true;
                continue;
            }
        }
        if (in_fm) {
            if (tr == "---") {
                in_fm = false;
                continue;
            }
            size_t col = tr.find(':');
            if (col != std::string::npos) {
                std::string k = to_lower(trim_copy(tr.substr(0, col)));
                std::string v = trim_copy(tr.substr(col + 1));
                if (k == "name" && !v.empty()) entry.name = v;
                else if (k == "description" && !v.empty()) entry.summary = v;
                else if (k == "triggers") {
                    std::stringstream tss(v);
                    std::string tok;
                    while (std::getline(tss, tok, ',')) {
                        tok = trim_copy(tok);
                        if (!tok.empty()) entry.trigger_keywords.push_back(to_lower(tok));
                    }
                }
            }
        } else if (entry.summary.empty() && !tr.empty() && tr[0] != '#') {
            entry.summary = tr;
            break;
        }
    }

    // Optional manifest.json for capability manifest
    fs::path manifest_path = root / "manifest.json";
    if (fs::exists(manifest_path, ec)) {
        std::string mbytes;
        if (!read_file_bytes(manifest_path, mbytes)) {
            if (err_out) *err_out = "unreadable manifest.json in " + skill_dir;
            return false;
        }
        {
            try {
                nlohmann::json j = nlohmann::json::parse(mbytes);
                if (!j.is_object()) throw std::runtime_error("manifest must be an object");
                for (const auto * key : {"allow_network", "allow_script_exec"}) {
                    if (j.contains(key) && !j.at(key).is_boolean())
                        throw std::runtime_error("manifest permission must be boolean");
                }
                for (const auto * key : {"allowed_paths", "required_tools", "triggers"}) {
                    if (!j.contains(key)) continue;
                    if (!j.at(key).is_array()) throw std::runtime_error("manifest list must be an array");
                    for (const auto & item : j.at(key)) {
                        if (!item.is_string() || item.get<std::string>().empty() ||
                                item.get<std::string>().find('\0') != std::string::npos)
                            throw std::runtime_error("manifest list entries must be nonempty strings");
                    }
                }
                if (j.contains("allow_network") && j["allow_network"].is_boolean()) {
                    entry.manifest.allow_network = j["allow_network"].get<bool>();
                }
                if (j.contains("allow_script_exec") && j["allow_script_exec"].is_boolean()) {
                    entry.manifest.allow_script_exec = j["allow_script_exec"].get<bool>();
                }
                if (j.contains("allowed_paths") && j["allowed_paths"].is_array()) {
                    for (const auto & p : j["allowed_paths"]) {
                        if (p.is_string()) entry.manifest.allowed_paths.push_back(p.get<std::string>());
                    }
                }
                if (j.contains("required_tools") && j["required_tools"].is_array()) {
                    for (const auto & t : j["required_tools"]) {
                        if (t.is_string()) entry.manifest.required_tools.push_back(t.get<std::string>());
                    }
                }
                if (j.contains("triggers") && j["triggers"].is_array()) {
                    for (const auto & t : j["triggers"]) {
                        if (t.is_string()) entry.trigger_keywords.push_back(to_lower(t.get<std::string>()));
                    }
                }
            } catch (...) {
                if (err_out) *err_out = "invalid manifest.json in " + skill_dir;
                return false;
            }
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    skills_[entry.name] = std::move(entry);
    return true;
}

size_t SkillRegistry::discover_skills(const std::string & skills_root) {
    std::error_code ec;
    fs::path root(skills_root);
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        return 0;
    }
    size_t count = 0;
    for (const auto & ent : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
        if (ent.is_directory(ec) && fs::exists(ent.path() / "SKILL.md", ec)) {
            if (register_skill_dir(ent.path().string())) {
                ++count;
            }
        }
    }
    return count;
}

std::string SkillRegistry::build_prefix_summaries(size_t max_tokens) const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t char_budget = max_tokens * 4;
    std::ostringstream oss;
    oss << "[SKILLS_INDEX]\n";
    for (const auto & kv : skills_) {
        std::string sum = kv.second.summary;
        std::string line = "- " + kv.first + ": " + sum + "\n";
        if (static_cast<size_t>(oss.tellp()) + line.size() > char_budget) break;
        oss << line;
    }
    return oss.str();
}

std::vector<std::string> SkillRegistry::match_skills_for_interaction(const std::string & user_prompt, size_t max_k) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string low = to_lower(user_prompt);
    std::vector<std::pair<int, std::string>> scored;
    for (const auto & kv : skills_) {
        int score = 0;
        if (low.find(to_lower(kv.first)) != std::string::npos) {
            score += 5;
        }
        for (const auto & kw : kv.second.trigger_keywords) {
            if (!kw.empty() && low.find(kw) != std::string::npos) {
                score += 3;
            }
        }
        // Check summary tokens >= 4 chars
        std::istringstream iss(to_lower(kv.second.summary));
        std::string tok;
        while (iss >> tok) {
            if (tok.size() >= 4 && low.find(tok) != std::string::npos) {
                ++score;
            }
        }
        if (score > 0) {
            scored.push_back({score, kv.first});
        }
    }
    std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    std::vector<std::string> out;
    for (size_t i = 0; i < scored.size() && i < max_k; ++i) {
        out.push_back(scored[i].second);
    }
    return out;
}

bool SkillRegistry::load_skill(const std::string & name, SkillEntry * out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = skills_.find(name);
    if (it == skills_.end()) return false;
    if (!it->second.loaded) {
        std::string content;
        if (!read_file_bytes(fs::path(it->second.instructions_path), content)) {
            return false;
        }
        it->second.full_instructions = std::move(content);
        it->second.loaded = true;
    }
    ++it->second.load_count;
    if (out) *out = it->second;
    return true;
}

bool SkillRegistry::get_skill(const std::string & name, SkillEntry & out) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = skills_.find(name);
    if (it == skills_.end()) return false;
    out = it->second;
    return true;
}

bool SkillRegistry::reload_skill(const std::string & name, std::string * err_out) {
    std::string root_dir;
    size_t load_count = 0;
    size_t success_count = 0;
    size_t failure_count = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = skills_.find(name);
        if (it == skills_.end()) {
            if (err_out) *err_out = "unknown skill: " + name;
            return false;
        }
        root_dir = it->second.root_dir;
        load_count = it->second.load_count;
        success_count = it->second.success_count;
        failure_count = it->second.failure_count;
        skills_.erase(it);
    }
    // Re-register outside the lock: register_skill_dir takes it itself. The
    // cached body is dropped, so the next load reads the current SKILL.md.
    if (!register_skill_dir(root_dir, err_out)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = skills_.find(name);
    if (it == skills_.end()) {
        if (err_out) *err_out = "skill was renamed by its frontmatter: " + name;
        return false;
    }
    it->second.load_count = load_count;
    it->second.success_count = success_count;
    it->second.failure_count = failure_count;
    return true;
}

bool SkillRegistry::unload_skill(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = skills_.find(name);
    if (it == skills_.end()) return false;
    it->second.loaded = false;
    it->second.full_instructions.clear();
    return true;
}

bool SkillRegistry::remove_skill(const std::string & name) {
    std::lock_guard<std::mutex> lock(mu_);
    return skills_.erase(name) != 0;
}

size_t SkillRegistry::prune_missing_skills() {
    std::lock_guard<std::mutex> lock(mu_);
    size_t removed = 0;
    for (auto it = skills_.begin(); it != skills_.end();) {
        std::error_code ec;
        if (!fs::exists(fs::path(it->second.root_dir) / "SKILL.md", ec)) {
            it = skills_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

nlohmann::json SkillRegistry::route_and_disclose(
        const std::string & user_prompt,
        size_t max_k,
        size_t max_summary_tokens) {
    const std::string summaries = build_prefix_summaries(max_summary_tokens);
    const auto matched = match_skills_for_interaction(user_prompt, max_k);
    nlohmann::json disclosed = nlohmann::json::array();
    for (const auto & name : matched) {
        SkillEntry entry;
        if (load_skill(name, &entry)) {
            disclosed.push_back({
                {"name", entry.name},
                {"summary", entry.summary},
                {"instructions", entry.full_instructions},
                {"allow_network", entry.manifest.allow_network},
                {"allow_script_exec", entry.manifest.allow_script_exec},
                {"load_count", entry.load_count},
                {"success_count", entry.success_count},
                {"failure_count", entry.failure_count},
            });
        }
    }
    return {
        {"prefix_summaries", summaries},
        {"matched_skills", matched},
        {"disclosed", disclosed},
    };
}

void SkillRegistry::record_skill_outcome(const std::string & name, bool success) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = skills_.find(name);
    if (it == skills_.end()) return;
    if (success) ++it->second.success_count;
    else ++it->second.failure_count;
}

static bool validate_skill_entry(const SkillEntry & sk, const std::string & rel_path, bool needs_network, bool needs_exec, std::string * err_out) {
    if (needs_network && !sk.manifest.allow_network) {
        if (err_out) *err_out = "capability denied: network not allowed";
        return false;
    }
    if (needs_exec && !sk.manifest.allow_script_exec) {
        if (err_out) *err_out = "capability denied: script execution not allowed";
        return false;
    }
    if (!rel_path.empty()) {
        std::error_code ec;
        fs::path root = fs::weakly_canonical(fs::path(sk.root_dir), ec);
        fs::path target = fs::weakly_canonical(root / rel_path, ec);
        std::string r_norm = normalize_slashes(root.string());
        std::string t_norm = normalize_slashes(target.string());
        if (!r_norm.empty() && r_norm.back() != '/') r_norm.push_back('/');
#if defined(_WIN32)
        bool inside = to_lower(t_norm).rfind(to_lower(r_norm), 0) == 0;
#else
        bool inside = t_norm.rfind(r_norm, 0) == 0;
#endif
        if (ec || !inside) {
            if (err_out) *err_out = "capability denied: path escapes skill root";
            return false;
        }

        // Verify against allowed_paths patterns
        // Compare resolved paths, not the caller's spelling: prefix siblings,
        // traversal and symlinks must not enlarge a declared directory grant.
        bool allowed = false;
        for (const auto & ap : sk.manifest.allowed_paths) {
            const auto grant = fs::weakly_canonical(root / (ap == "*" ? "." : ap), ec);
            if (ec) { ec.clear(); continue; }
            std::string ap_norm = normalize_slashes(grant.string());
            std::string target_norm = t_norm;
#if defined(_WIN32)
            ap_norm = to_lower(ap_norm);
            target_norm = to_lower(target_norm);
#endif
            std::string root_norm = r_norm;
#if defined(_WIN32)
            root_norm = to_lower(root_norm);
#endif
            // Invalid grants outside the skill root cannot authorize access.
            if (ap_norm != root_norm.substr(0, root_norm.size() - 1) &&
                    ap_norm.rfind(root_norm, 0) != 0) continue;
            if (target_norm == ap_norm || target_norm.rfind(ap_norm + "/", 0) == 0) {
                allowed = true;
                break;
            }
        }
        if (!allowed) {
            if (err_out) *err_out = "capability denied: path not in allowed_paths";
            return false;
        }
    }
    return true;
}

bool SkillRegistry::validate_capability(
    const std::string & skill_name,
    const std::string & rel_path,
    bool needs_network,
    bool needs_exec,
    std::string * err_out) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = skills_.find(skill_name);
    if (it == skills_.end()) {
        if (err_out) *err_out = "unknown skill: " + skill_name;
        return false;
    }
    const SkillEntry & sk = it->second;
    return validate_skill_entry(sk, rel_path, needs_network, needs_exec, err_out);
}

bool SkillRegistry::read_skill_resource(
    const std::string & skill_name,
    const std::string & rel_path,
    std::string & content_out,
    std::string * err_out) const {
    if (!validate_capability(skill_name, rel_path, false, false, err_out)) {
        return false;
    }
    std::string root_dir;
    {
        std::lock_guard<std::mutex> lock(mu_);
        root_dir = skills_.at(skill_name).root_dir;
    }
    return read_file_bytes(fs::path(root_dir) / rel_path, content_out, err_out);
}

SkillScriptResult SkillRegistry::run_skill_script(
    const std::string & skill_name,
    const std::string & rel_script_path,
    const std::vector<std::string> & args,
    uint32_t timeout_ms) const {
    SkillScriptResult res;
    std::string err;
    SkillEntry snapshot;
    SkillScriptExecutor executor;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = skills_.find(skill_name);
        if (it == skills_.end()) { res.error = "unknown skill: " + skill_name; return res; }
        snapshot = it->second;
        executor = script_executor_;
    }
    if (!validate_skill_entry(snapshot, rel_script_path, false, true, &err)) {
        res.error = err; return res;
    }
    const auto & root_dir = snapshot.root_dir;
    const auto & manifest = snapshot.manifest;
    fs::path script = fs::path(root_dir) / rel_script_path;
    std::error_code ec;
    if (!fs::exists(script, ec) || !fs::is_regular_file(script, ec)) {
        res.error = "script not found: " + rel_script_path;
        return res;
    }
    script = fs::canonical(script, ec);
    if (ec) { res.error = "cannot canonicalize skill script"; return res; }
    std::string ext = to_lower(script.extension().string());
    std::string exe = script.string();
    std::vector<std::string> full_args = args;
    if (ext == ".py") {
        exe = "python";
        full_args.insert(full_args.begin(), script.string());
    } else if (ext == ".ps1") {
        exe = "powershell.exe";
        full_args.insert(full_args.begin(), script.string());
        full_args.insert(full_args.begin(), "-File");
        full_args.insert(full_args.begin(), "-NoProfile");
    } else if (ext == ".bat" || ext == ".cmd") {
        exe = "cmd.exe";
        full_args.insert(full_args.begin(), script.string());
        full_args.insert(full_args.begin(), "/c");
    }

    if (!executor) {
        res.error = "skill script confinement executor unavailable; refusing unconfined execution";
        return res;
    }
    SkillScriptRequest request;
    request.exe = exe;
    request.args = std::move(full_args);
    request.working_dir = root_dir;
    request.script_path = fs::weakly_canonical(script, ec).u8string();
    request.allow_network = manifest.allow_network;
    request.timeout_ms = timeout_ms;
    for (const auto & grant : manifest.allowed_paths) {
        const auto resolved = fs::weakly_canonical(fs::path(root_dir) / (grant == "*" ? "." : grant), ec);
        if (ec) { res.error = "cannot resolve skill resource grant"; return res; }
        // Recheck each grant: malformed manifest paths cannot enlarge staging.
        std::string relative = fs::relative(resolved, fs::path(root_dir), ec).u8string();
        if (ec || relative.empty() || fs::path(relative).is_absolute() || relative == ".." || relative.rfind("../", 0) == 0 || relative.rfind("..\\", 0) == 0) {
            res.error = "skill resource grant escapes skill root"; return res;
        }
        request.resource_paths.push_back(resolved.u8string());
    }
    return executor(request);
}
void SkillRegistry::set_script_executor(SkillScriptExecutor executor) {
    std::lock_guard<std::mutex> lock(mu_);
    script_executor_ = std::move(executor);
}

std::vector<std::string> SkillRegistry::list_skill_names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> out;
    for (const auto & kv : skills_) {
        out.push_back(kv.first);
    }
    return out;
}

DefinitionOfDoneReport SkillRegistry::evaluate_definition_of_done(
    const std::vector<DefinitionOfDoneItem> & items,
    const WorkspaceIndexer * indexer,
    const std::map<std::string, std::string> * vars) {
    DefinitionOfDoneReport rep;
    rep.total_count = items.size();
    rep.all_required_passed = true;

    for (const auto & item : items) {
        DefinitionOfDoneOutcome out;
        out.id = item.id;
        out.description = item.description;
        out.required = item.required;

        std::error_code ec;
        if (item.check_type == "file_exists") {
            fs::path p(item.target);
            if (!p.is_absolute() && indexer && !indexer->root_dir().empty()) {
                p = fs::path(indexer->root_dir()) / p;
            }
            out.passed = fs::exists(p, ec);
            out.evidence = out.passed ? ("exists: " + p.string()) : ("missing: " + p.string());
        } else if (item.check_type == "coverage_complete") {
            if (!indexer) {
                out.passed = false;
                out.evidence = "no indexer provided";
            } else {
                CoverageReport cov = indexer->get_coverage();
                out.passed = cov.complete;
                out.evidence = cov.summary();
            }
        } else if (item.check_type == "non_empty_var") {
            if (!vars) {
                out.passed = false;
                out.evidence = "no variable store provided";
            } else {
                auto it = vars->find(item.target);
                out.passed = (it != vars->end() && !it->second.empty());
                out.evidence = out.passed ? ("var " + item.target + " set") : ("var " + item.target + " empty/missing");
            }
        } else if (item.check_type == "custom" && item.custom_fn) {
            out.passed = item.custom_fn(out.evidence);
        } else {
            out.passed = false;
            out.evidence = "unknown check_type: " + item.check_type;
        }

        if (out.passed) {
            ++rep.passed_count;
        } else if (item.required) {
            rep.all_required_passed = false;
            rep.missing_required.push_back(item.id);
        }
        rep.outcomes.push_back(std::move(out));
    }
    return rep;
}

} // namespace server_workspace_index
