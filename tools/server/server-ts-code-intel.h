#pragma once
// Real AST parsing for the code-intelligence index.
//
// The workspace index historically built its symbol table from per-line
// heuristics. This wrapper runs the vendored tree-sitter runtime with the
// Python grammar and returns the same SymbolInfo/EdgeInfo records the index
// already stores, so the repo map, symbol queries and range metadata are
// derived from a real parse tree instead of text patterns.
//
// Bounded by design: the Python, C, C++, Rust, TypeScript (typescript and tsx),
// JavaScript, Go, PowerShell, Markdown (block and inline) and CMake grammars.
// Other languages keep the heuristic path until a grammar is vendored for them.

#include "server-workspace-index.h"

#include <string>
#include <vector>

namespace server_ts_code_intel {

// True when the vendored runtime and Python grammar are linked into this
// build. Callers keep their heuristic path when this is false.
bool python_available();

// True when the vendored C grammar (tree-sitter-c) is linked into this build.
bool c_available();

// True when the vendored C++ grammar (tree-sitter-cpp) is linked into this build.
bool cpp_available();

// True when the vendored Rust grammar (tree-sitter-rust) is linked into this build.
bool rust_available();

// True when the vendored TypeScript grammar (tree-sitter-typescript) is linked.
bool ts_available();

// True when the vendored TSX grammar (tree-sitter-typescript tsx) is linked.
bool tsx_available();

// True when the vendored JavaScript grammar (tree-sitter-javascript) is linked.
bool js_available();

// True when the vendored Go grammar (tree-sitter-go) is linked.
bool go_available();

// True when the vendored PowerShell grammar (tree-sitter-powershell) is linked.
bool powershell_available();

// True when the vendored Markdown block grammar is linked.
bool markdown_available();

// True when the vendored Markdown inline grammar is linked.
bool markdown_inline_available();

// True when the vendored CMake grammar is linked.
bool cmake_available();

struct parse_result {
    bool ok = false;
    // The parse tree contains at least one ERROR/MISSING node.
    bool has_error = false;
    std::vector<server_workspace_index::SymbolInfo> symbols;
    std::vector<server_workspace_index::EdgeInfo> edges;
    // Bounded one-line descriptions of syntax errors, e.g.
    // "line 3: missing ':'". These are what an LSP bridge would feed back
    // after an edit; the index stores them per file.
    std::vector<std::string> diagnostics;
};

// Parses one Python source file. `rel_path` is only used to label the
// returned records. Symbols carry exact line extents from the parse tree
// (the definition owns its whole body).
parse_result parse_python(const std::string & source, const std::string & rel_path);

// Parses one C source file with the vendored tree-sitter-c grammar. Symbols
// are functions and struct/union/enum tags, edges are #include targets and
// calls, diagnostics are syntax errors - all with exact AST extents.
parse_result parse_c(const std::string & source, const std::string & rel_path);

// Parses one C++ source file with the vendored tree-sitter-cpp grammar.
// Symbols are functions/methods, classes, structs/unions/enums and namespaces
// with namespace-qualified names; edges are #include targets and calls
// attributed to the enclosing function; diagnostics are syntax errors.
parse_result parse_cpp(const std::string & source, const std::string & rel_path);

// Parses one Rust source file with the vendored tree-sitter-rust grammar.
// Symbols are functions, structs, enums, traits and impl-block methods
// (Type.method); edges are use/mod imports and calls attributed to the
// enclosing function; diagnostics are syntax errors.
parse_result parse_rust(const std::string & source, const std::string & rel_path);

// Parses one TypeScript (.ts) source file with the vendored tree-sitter-
// typescript grammar. Symbols are functions, classes, interface/type members
// (Class.method for methods), interfaces and type aliases; edges are import
// specifiers and calls attributed to the enclosing function; diagnostics are
// syntax errors.
parse_result parse_ts(const std::string & source, const std::string & rel_path);

// Parses one TSX (.tsx) source file with the vendored tsx grammar. Same
// records as parse_ts(); JSX elements are just extra named nodes.
parse_result parse_tsx(const std::string & source, const std::string & rel_path);

// Parses one JavaScript (.js/.mjs/.cjs) source file with the vendored
// tree-sitter-javascript grammar. Same records as parse_ts().
parse_result parse_js(const std::string & source, const std::string & rel_path);

// Parses one Go source file with the vendored tree-sitter-go grammar.
// Symbols are functions, methods (Type.method from the receiver), structs,
// interfaces and type declarations; edges are imports and calls attributed to
// the enclosing function; diagnostics are syntax errors.
parse_result parse_go(const std::string & source, const std::string & rel_path);

// Parses one PowerShell source file with the vendored tree-sitter-powershell
// grammar. Symbols are functions, classes and class methods (Class.method);
// edges are Import-Module module imports and command invocations attributed to
// the enclosing function; diagnostics are syntax errors.
parse_result parse_powershell(const std::string & source, const std::string & rel_path);

// One heading found in a Markdown document.
struct markdown_heading {
    int         depth = 1; // 1..6
    std::string title;
    int64_t     line  = 0; // 1-based line of the heading's first line
};

// Parses Markdown headings with the block grammar: headings inside fenced
// code or HTML blocks are not reported and setext headings are. Titles are the
// heading's inline source text, trimmed. Block parse diagnostics are appended
// to `diagnostics` when it is not null.
std::vector<markdown_heading> parse_markdown_headings(const std::string & source,
        std::vector<std::string> * diagnostics = nullptr);

// Parses one Markdown inline fragment with the inline grammar. Markdown inline
// is permissive, so most inputs have no errors; ERROR/MISSING nodes become
// bounded diagnostics.
parse_result parse_markdown_inline(const std::string & source);

// Parses one CMake file with the vendored tree-sitter-cmake grammar. Symbols
// are functions and macros; edges are include()/add_subdirectory() imports and
// command calls attributed to the enclosing function or macro; diagnostics are
// syntax errors.
parse_result parse_cmake(const std::string & source, const std::string & rel_path);

} // namespace server_ts_code_intel
