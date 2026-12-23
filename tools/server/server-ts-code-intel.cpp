#include "server-ts-code-intel.h"

#include <tree_sitter/api.h>

#include <algorithm>
#include <cctype>
#include <set>
#include <utility>

extern "C" const TSLanguage * tree_sitter_python(void);
extern "C" const TSLanguage * tree_sitter_c(void);
extern "C" const TSLanguage * tree_sitter_cpp(void);
extern "C" const TSLanguage * tree_sitter_rust(void);
extern "C" const TSLanguage * tree_sitter_typescript(void);
extern "C" const TSLanguage * tree_sitter_tsx(void);
extern "C" const TSLanguage * tree_sitter_javascript(void);
extern "C" const TSLanguage * tree_sitter_go(void);
extern "C" const TSLanguage * tree_sitter_powershell(void);
extern "C" const TSLanguage * tree_sitter_markdown(void);
extern "C" const TSLanguage * tree_sitter_markdown_inline(void);
extern "C" const TSLanguage * tree_sitter_cmake(void);

namespace server_ts_code_intel {

bool python_available() {
    static const bool available = tree_sitter_python() != nullptr;
    return available;
}

bool c_available() {
    static const bool available = tree_sitter_c() != nullptr;
    return available;
}

bool cpp_available() {
    static const bool available = tree_sitter_cpp() != nullptr;
    return available;
}

bool rust_available() {
    static const bool available = tree_sitter_rust() != nullptr;
    return available;
}

bool ts_available() {
    static const bool available = tree_sitter_typescript() != nullptr;
    return available;
}

bool tsx_available() {
    static const bool available = tree_sitter_tsx() != nullptr;
    return available;
}

bool js_available() {
    static const bool available = tree_sitter_javascript() != nullptr;
    return available;
}

bool go_available() {
    static const bool available = tree_sitter_go() != nullptr;
    return available;
}

bool powershell_available() {
    static const bool available = tree_sitter_powershell() != nullptr;
    return available;
}

bool markdown_available() {
    static const bool available = tree_sitter_markdown() != nullptr;
    return available;
}

bool markdown_inline_available() {
    static const bool available = tree_sitter_markdown_inline() != nullptr;
    return available;
}

bool cmake_available() {
    static const bool available = tree_sitter_cmake() != nullptr;
    return available;
}

namespace {

constexpr size_t kMaxSymbols   = 4096;
constexpr size_t kMaxEdges     = 4096;
constexpr size_t kMaxDiagnostics = 20;
constexpr int    kMaxDepth    = 256;

std::string node_text(TSNode node, const std::string & src) {
    if (ts_node_is_null(node)) {
        return {};
    }
    const uint32_t start = ts_node_start_byte(node);
    const uint32_t end   = ts_node_end_byte(node);
    if (start >= end || end > src.size()) {
        return {};
    }
    return src.substr(start, end - start);
}

std::string trim_copy(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// Last component of `a.b.c` / `ns::name`, so a call edge targets the callee.
std::string last_component(const std::string & dotted) {
    std::string out = dotted;
    const size_t dot = out.rfind('.');
    if (dot != std::string::npos) out = out.substr(dot + 1);
    const size_t colons = out.rfind("::");
    if (colons != std::string::npos) out = out.substr(colons + 2);
    return out;
}

// First component of a dotted module, e.g. "os" for "os.path".
std::string first_component(const std::string & dotted) {
    const size_t dot = dotted.find('.');
    return dot == std::string::npos ? dotted : dotted.substr(0, dot);
}

// Signature text: the source up to the ':' that closes the parameter list /
// header, ignoring ':' inside parentheses, brackets or string literals.
std::string signature_of(TSNode node, const std::string & src) {
    const std::string text = node_text(node, src);
    int depth = 0;
    char quote = 0;
    bool escaped = false;
    size_t cut = std::string::npos;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quote) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            depth = std::max(0, depth - 1);
        } else if (c == ':' && depth == 0) {
            cut = i + 1;
            break;
        } else if (c == '\n' && depth == 0) {
            cut = i;
            break;
        }
    }
    std::string sig = trim_copy(cut == std::string::npos ? text : text.substr(0, cut));
    if (sig.size() > 200) {
        sig = sig.substr(0, 197) + "...";
    }
    return sig;
}

struct scope_entry {
    std::string name;
    bool is_class = false;
    bool is_namespace = false;
};

std::string qualified_name(const std::vector<scope_entry> & scopes, const std::string & name) {
    std::string out;
    for (const auto & s : scopes) {
        out += s.name;
        out += ".";
    }
    return out + name;
}

// Innermost enclosing function, for call-edge attribution.
std::string enclosing_function(const std::vector<scope_entry> & scopes) {
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        if (!it->is_class && !it->is_namespace) return it->name;
    }
    return "<module>";
}

void walk(
        TSNode node,
        const std::string & src,
        const std::string & rel_path,
        std::vector<scope_entry> & scopes,
        parse_result & out,
        std::set<std::string> & edge_seen,
        int depth) {
    if (depth > kMaxDepth) {
        return;
    }
    const char * type_c = ts_node_type(node);
    const std::string type = type_c ? type_c : "";

    // Diagnostics: report the outermost ERROR/MISSING node only. Checked
    // before the named filter because MISSING tokens can be unnamed.
    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        bool nested = false;
        TSNode parent = ts_node_parent(node);
        while (!ts_node_is_null(parent)) {
            if (ts_node_is_error(parent) || ts_node_is_missing(parent)) {
                nested = true;
                break;
            }
            parent = ts_node_parent(parent);
        }
        if (!nested && out.diagnostics.size() < kMaxDiagnostics) {
            std::string hint = trim_copy(node_text(node, src));
            std::replace(hint.begin(), hint.end(), '\n', ' ');
            if (hint.size() > 60) hint = hint.substr(0, 57) + "...";
            const uint32_t line = ts_node_start_point(node).row + 1;
            out.diagnostics.push_back(
                    "line " + std::to_string(line) +
                    (ts_node_is_missing(node) ? ": missing '" + type + "'" : ": syntax error") +
                    (hint.empty() ? "" : " near '" + hint + "'"));
        }
        // Do not descend into error subtrees: their shape is unreliable.
        return;
    }

    if (!ts_node_is_named(node)) {
        return;
    }

    if (type == "function_definition" || type == "class_definition") {
        const bool is_class = (type == "class_definition");
        TSNode name_node = ts_node_child_by_field_name(node, "name", 4);
        const std::string name = node_text(name_node, src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = is_class ? "class" : (scopes.empty() || !scopes.back().is_class ? "function" : "method");
            sym.signature      = signature_of(node, src);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, is_class});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }

    if (type == "import_statement" || type == "import_from_statement") {
        const uint32_t line = ts_node_start_point(node).row + 1;
        auto add_import = [&](const std::string & raw) {
            const std::string module = first_component(trim_copy(raw));
            if (module.empty() || out.edges.size() >= kMaxEdges) return;
            if (!edge_seen.insert("import|" + module).second) return;
            server_workspace_index::EdgeInfo e;
            e.from_file = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol = module;
            e.edge_kind = "import";
            e.line = line;
            out.edges.push_back(std::move(e));
        };
        if (type == "import_from_statement") {
            add_import(node_text(ts_node_child_by_field_name(node, "module_name", 11), src));
        }
        // Both statement kinds expose each imported name through `name`.
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            TSNode child = ts_node_child(node, i);
            const std::string ctype = ts_node_type(child);
            if (ctype == "dotted_name" || ctype == "aliased_import") {
                add_import(node_text(child, src));
            }
        }
        return;
    }

    if (type == "call" && out.edges.size() < kMaxEdges) {
        const std::string callee = last_component(
                node_text(ts_node_child_by_field_name(node, "function", 8), src));
        const std::string from = enclosing_function(scopes);
        if (!callee.empty()) {
            const uint32_t line = ts_node_start_point(node).row + 1;
            if (edge_seen.insert("call|" + from + "|" + callee + "|" + std::to_string(line)).second) {
                server_workspace_index::EdgeInfo e;
                e.from_file = rel_path;
                e.from_symbol = from;
                e.to_symbol = callee;
                e.edge_kind = "call";
                e.line = line;
                out.edges.push_back(std::move(e));
            }
        }
        // Still descend: arguments may contain further calls.
    }

    const uint32_t count = ts_node_child_count(node);
    for (uint32_t i = 0; i < count; ++i) {
        walk(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
    }
}

// First identifier under a C/C++ declarator chain: `int foo(...)` -> foo,
// `char *foo(...)` -> foo, `struct s foo(...)` -> foo, `~Foo()` -> ~Foo.
std::string declarator_name(TSNode node, const std::string & src) {
    int guard = 0;
    while (!ts_node_is_null(node) && guard++ < 32) {
        const char * type_c = ts_node_type(node);
        const std::string type = type_c ? type_c : "";
        if (type == "identifier" || type == "field_identifier" || type == "type_identifier") {
            return node_text(node, src);
        }
        if (type == "destructor_name" || type == "operator_name") {
            return trim_copy(node_text(node, src));
        }
        TSNode next = ts_node_child_by_field_name(node, "declarator", 10);
        if (ts_node_is_null(next)) {
            const uint32_t count = ts_node_child_count(node);
            for (uint32_t i = 0; i < count && ts_node_is_null(next); ++i) {
                const TSNode child = ts_node_child(node, i);
                if (ts_node_is_named(child)) next = child;
            }
        }
        node = next;
    }
    return {};
}

void add_diagnostic(TSNode node, const std::string & src, parse_result & out) {
    TSNode parent = ts_node_parent(node);
    while (!ts_node_is_null(parent)) {
        if (ts_node_is_error(parent) || ts_node_is_missing(parent)) return; // report the outermost only
        parent = ts_node_parent(parent);
    }
    if (out.diagnostics.size() >= kMaxDiagnostics) return;
    std::string hint = trim_copy(node_text(node, src));
    std::replace(hint.begin(), hint.end(), '\n', ' ');
    if (hint.size() > 60) hint = hint.substr(0, 57) + "...";
    const uint32_t line = ts_node_start_point(node).row + 1;
    out.diagnostics.push_back(
            "line " + std::to_string(line) +
            (ts_node_is_missing(node) ? ": missing '" + std::string(ts_node_type(node)) + "'" : ": syntax error") +
            (hint.empty() ? "" : " near '" + hint + "'"));
}

void walk_c(
        TSNode node,
        const std::string & src,
        const std::string & rel_path,
        std::vector<scope_entry> & scopes,
        parse_result & out,
        std::set<std::string> & edge_seen,
        int depth) {
    if (depth > kMaxDepth) {
        return;
    }
    const char * type_c = ts_node_type(node);
    const std::string type = type_c ? type_c : "";

    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        add_diagnostic(node, src, out);
        return; // error subtrees have no reliable shape
    }
    if (!ts_node_is_named(node)) {
        return;
    }

    // Signature = the declaration header, up to the body when there is one.
    auto header_of = [&](TSNode target) {
        const TSNode body = ts_node_child_by_field_name(target, "body", 4);
        std::string sig;
        if (!ts_node_is_null(body) && ts_node_start_byte(body) > ts_node_start_byte(target)) {
            sig = trim_copy(src.substr(ts_node_start_byte(target),
                    ts_node_start_byte(body) - ts_node_start_byte(target)));
        } else {
            sig = signature_of(target, src);
        }
        if (sig.size() > 200) sig = sig.substr(0, 197) + "...";
        return sig;
    };

    if (type == "function_definition") {
        const std::string name = declarator_name(ts_node_child_by_field_name(node, "declarator", 10), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = (!scopes.empty() && scopes.back().is_class) ? "method" : "function";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, false});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }

    if (type == "namespace_definition") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = "namespace";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        // A namespace scopes qualified names but is not a function for calls.
        scopes.push_back({name, false, true});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }

    if (type == "class_specifier") {
        const TSNode body = ts_node_child_by_field_name(node, "body", 4);
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!ts_node_is_null(body) && !name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = "class";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, true});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }

    // --- Rust items (tree-sitter-rust; the C/C++ grammars never emit them) ---
    if (type == "function_item" || type == "function_signature_item") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = (!scopes.empty() && scopes.back().is_class) ? "method" : "function";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, false});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "struct_item" || type == "enum_item" || type == "union_item" || type == "trait_item") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = type.substr(0, type.find("_item"));
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        if (type == "trait_item") {
            scopes.push_back({name, true});
            const uint32_t count = ts_node_child_count(node);
            for (uint32_t i = 0; i < count; ++i) {
                walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
            }
            scopes.pop_back();
            return;
        }
    }
    if (type == "impl_item") {
        // impl blocks qualify their methods by the implemented type: Type.method.
        std::string name = trim_copy(node_text(ts_node_child_by_field_name(node, "type", 4), src));
        const size_t cut = name.find_first_of("< \t");
        if (cut != std::string::npos) name = name.substr(0, cut);
        scopes.push_back({name, true});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "mod_item") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.edges.size() < kMaxEdges && edge_seen.insert("module|" + name).second) {
            server_workspace_index::EdgeInfo e;
            e.from_file   = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol   = name;
            e.edge_kind   = "module";
            e.line        = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            out.edges.push_back(std::move(e));
        }
        scopes.push_back({name, false, true});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "use_declaration") {
        std::string path = trim_copy(node_text(ts_node_child_by_field_name(node, "argument", 8), src));
        while (!path.empty() && path[0] == ':') path = path.substr(1);
        const size_t end = path.find_first_of(":{ \t\n;");
        const std::string root_name = trim_copy(path.substr(0, end));
        if (!root_name.empty() && out.edges.size() < kMaxEdges && edge_seen.insert("import|" + root_name).second) {
            server_workspace_index::EdgeInfo e;
            e.from_file   = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol   = root_name;
            e.edge_kind   = "import";
            e.line        = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            out.edges.push_back(std::move(e));
        }
        return;
    }

    // --- TypeScript items (tree-sitter-typescript; other grammars never emit them) ---
    if (type == "function_declaration" || type == "function_signature" || type == "method_definition" ||
            type == "generator_function_declaration") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = (type == "method_definition" || (!scopes.empty() && scopes.back().is_class))
                    ? "method" : "function";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, false});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "class_declaration" || type == "abstract_class_declaration" || type == "interface_declaration") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = type == "interface_declaration" ? "interface" : "class";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, true});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "enum_declaration") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = "enum";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        return;
    }
    if (type == "type_alias_declaration") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = "type";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        return;
    }
    if (type == "variable_declarator") {
        const TSNode value = ts_node_child_by_field_name(node, "value", 5);
        const std::string value_type = ts_node_is_null(value) ? std::string() : ts_node_type(value);
        if (value_type == "arrow_function" || value_type == "function_expression") {
            const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
            if (!name.empty() && out.symbols.size() < kMaxSymbols) {
                server_workspace_index::SymbolInfo sym;
                sym.file_path      = rel_path;
                sym.name           = name;
                sym.qualified_name = qualified_name(scopes, name);
                sym.kind           = (!scopes.empty() && scopes.back().is_class) ? "method" : "function";
                sym.signature      = header_of(node);
                sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
                sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
                out.symbols.push_back(std::move(sym));
            }
            scopes.push_back({name, false});
            const uint32_t count = ts_node_child_count(node);
            for (uint32_t i = 0; i < count; ++i) {
                walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
            }
            scopes.pop_back();
            return;
        }
    }
    if (type == "import_statement") {
        std::string target = trim_copy(node_text(ts_node_child_by_field_name(node, "source", 6), src));
        if (target.size() >= 2 && (target.front() == '"' || target.front() == '\'') &&
                target.back() == target.front()) {
            target = target.substr(1, target.size() - 2);
        }
        if (!target.empty() && out.edges.size() < kMaxEdges && edge_seen.insert("import|" + target).second) {
            server_workspace_index::EdgeInfo e;
            e.from_file   = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol   = target;
            e.to_file     = target;
            e.edge_kind   = "import";
            e.line        = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            out.edges.push_back(std::move(e));
        }
        return;
    }

    // --- Go items (tree-sitter-go; other grammars never emit them) ---
    if (type == "function_declaration" || type == "method_declaration") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        std::string receiver;
        if (type == "method_declaration") {
            // (%s *Server) / (Server) -> the receiver type identifier.
            const std::string raw = node_text(ts_node_child_by_field_name(node, "receiver", 8), src);
            for (size_t i = 0; i < raw.size();) {
                if (std::isalnum(static_cast<unsigned char>(raw[i])) || raw[i] == '_') {
                    size_t j = i;
                    while (j < raw.size() && (std::isalnum(static_cast<unsigned char>(raw[j])) || raw[j] == '_')) ++j;
                    receiver = raw.substr(i, j - i);
                    i = j;
                } else {
                    ++i;
                }
            }
        }
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, receiver.empty() ? name : receiver + "." + name);
            sym.kind           = receiver.empty() ? "function" : "method";
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, false});
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
        scopes.pop_back();
        return;
    }
    if (type == "type_spec") {
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        const TSNode underlying = ts_node_child_by_field_name(node, "type", 4);
        const std::string underlying_type = ts_node_is_null(underlying) ? std::string() : ts_node_type(underlying);
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = underlying_type == "struct_type" ? "struct" :
                    (underlying_type == "interface_type" ? "interface" : "type");
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        return;
    }
    if (type == "import_spec") {
        std::string target = trim_copy(node_text(ts_node_child_by_field_name(node, "path", 4), src));
        if (target.size() >= 2 && (target.front() == '"' || target.front() == '`') &&
                target.back() == target.front()) {
            target = target.substr(1, target.size() - 2);
        }
        if (!target.empty() && out.edges.size() < kMaxEdges && edge_seen.insert("import|" + target).second) {
            server_workspace_index::EdgeInfo e;
            e.from_file   = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol   = target;
            e.to_file     = target;
            e.edge_kind   = "import";
            e.line        = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            out.edges.push_back(std::move(e));
        }
        return;
    }

    if (type == "struct_specifier" || type == "union_specifier" || type == "enum_specifier") {
        const TSNode body = ts_node_child_by_field_name(node, "body", 4);
        const std::string name = node_text(ts_node_child_by_field_name(node, "name", 4), src);
        // Only a definition with a body, not every `struct thing value;` use.
        if (!ts_node_is_null(body) && !name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = type.substr(0, type.find("_specifier"));
            sym.signature      = header_of(node);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        // no scope push: members keep the tag's qualified name via the symbol above
    }

    if (type == "preproc_include") {
        std::string target = trim_copy(node_text(ts_node_child_by_field_name(node, "path", 4), src));
        if (target.size() >= 2 &&
                ((target.front() == '"' && target.back() == '"') ||
                 (target.front() == '<' && target.back() == '>'))) {
            target = target.substr(1, target.size() - 2);
        }
        if (!target.empty() && out.edges.size() < kMaxEdges && edge_seen.insert("include|" + target).second) {
            server_workspace_index::EdgeInfo e;
            e.from_file   = rel_path;
            e.from_symbol = "<module>";
            e.to_symbol   = target;
            e.to_file     = target;
            e.edge_kind   = "include";
            e.line        = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            out.edges.push_back(std::move(e));
        }
        return;
    }

    if (type == "call_expression" && out.edges.size() < kMaxEdges) {
        const std::string callee = last_component(
                node_text(ts_node_child_by_field_name(node, "function", 8), src));
        const std::string from = enclosing_function(scopes);
        if (!callee.empty()) {
            const uint32_t line = ts_node_start_point(node).row + 1;
            if (edge_seen.insert("call|" + from + "|" + callee + "|" + std::to_string(line)).second) {
                server_workspace_index::EdgeInfo e;
                e.from_file   = rel_path;
                e.from_symbol = from;
                e.to_symbol   = callee;
                e.edge_kind   = "call";
                e.line        = line;
                out.edges.push_back(std::move(e));
            }
        }
        // still descend: arguments may contain further calls
    }

    const uint32_t count = ts_node_child_count(node);
    for (uint32_t i = 0; i < count; ++i) {
        walk_c(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
    }
}

// Shared driver for a grammar whose records the generic walk already produces.
parse_result parse_with(const TSLanguage * language, const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (language == nullptr) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, language);
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_c(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

// PowerShell (tree-sitter-powershell): functions, classes, class methods and
// commands. A command is a call edge; Import-Module (and dot-sourcing) is an
// import edge. The grammar names definitions through child nodes rather than
// fields, so a definition's name is its first function_name / simple_name.
void walk_ps(
        TSNode node,
        const std::string & src,
        const std::string & rel_path,
        std::vector<scope_entry> & scopes,
        parse_result & out,
        std::set<std::string> & edge_seen,
        int depth) {
    if (depth > kMaxDepth) {
        return;
    }
    const char * type_c = ts_node_type(node);
    const std::string type = type_c ? type_c : "";

    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        add_diagnostic(node, src, out);
        return;
    }
    if (!ts_node_is_named(node)) {
        return;
    }

    auto first_child = [&](std::initializer_list<const char *> wanted) {
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            const TSNode child = ts_node_child(node, i);
            const char * child_type = ts_node_type(child);
            if (child_type == nullptr) continue;
            for (const char * name : wanted) {
                if (std::string(child_type) == name) return child;
            }
        }
        return TSNode{};
    };
    auto push_symbol = [&](const std::string & name, const char * kind, TSNode extent) {
        if (name.empty() || out.symbols.size() >= kMaxSymbols) return;
        server_workspace_index::SymbolInfo sym;
        sym.file_path      = rel_path;
        sym.name           = name;
        sym.qualified_name = qualified_name(scopes, name);
        sym.kind           = kind;
        sym.signature      = signature_of(extent, src);
        sym.line_start     = static_cast<int64_t>(ts_node_start_point(extent).row) + 1;
        sym.line_end       = static_cast<int64_t>(ts_node_end_point(extent).row) + 1;
        out.symbols.push_back(std::move(sym));
    };
    auto descend = [&]() {
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_ps(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
    };

    if (type == "function_statement") {
        const std::string name = node_text(first_child({"function_name"}), src);
        push_symbol(name, (!scopes.empty() && scopes.back().is_class) ? "method" : "function", node);
        scopes.push_back({name, false});
        descend();
        scopes.pop_back();
        return;
    }

    if (type == "class_statement") {
        const std::string name = node_text(first_child({"simple_name"}), src);
        push_symbol(name, "class", node);
        scopes.push_back({name, true});
        descend();
        scopes.pop_back();
        return;
    }

    if (type == "class_method_definition") {
        const std::string name = node_text(first_child({"simple_name"}), src);
        push_symbol(name, "method", node);
        scopes.push_back({name, false});
        descend();
        scopes.pop_back();
        return;
    }

    if (type == "command") {
        const std::string cmd = trim_copy(
                node_text(ts_node_child_by_field_name(node, "command_name", 13), src));
        // only static command names are edges; `& $x` stays out of the graph
        const bool plain_name = !cmd.empty() && std::all_of(cmd.begin(), cmd.end(), [](unsigned char c) {
            return std::isalnum(c) != 0 || c == '-' || c == '_' || c == ':' || c == '\\' ||
                    c == '/' || c == '.';
        });
        if (plain_name && out.edges.size() < kMaxEdges) {
            const uint32_t line = ts_node_start_point(node).row + 1;
            const std::string from = enclosing_function(scopes);
            if (cmd == "Import-Module" || cmd == ".") {
                std::string rest = trim_copy(
                        node_text(ts_node_child_by_field_name(node, "command_elements", 16), src));
                const size_t ws = rest.find_first_of(" \t\r\n");
                if (ws != std::string::npos) rest = rest.substr(0, ws);
                if (!rest.empty() && (rest.front() == '\'' || rest.front() == '"')) rest.erase(rest.begin());
                if (!rest.empty() && (rest.back() == '\'' || rest.back() == '"')) rest.pop_back();
                if (!rest.empty() && edge_seen.insert("import|" + rest).second) {
                    server_workspace_index::EdgeInfo e;
                    e.from_file   = rel_path;
                    e.from_symbol = "<module>";
                    e.to_symbol   = rest;
                    e.edge_kind   = "import";
                    e.line        = line;
                    out.edges.push_back(std::move(e));
                }
            } else if (edge_seen.insert("call|" + from + "|" + cmd + "|" + std::to_string(line)).second) {
                server_workspace_index::EdgeInfo e;
                e.from_file   = rel_path;
                e.from_symbol = from;
                e.to_symbol   = cmd;
                e.edge_kind   = "call";
                e.line        = line;
                out.edges.push_back(std::move(e));
            }
        }
        // still descend: arguments can contain further commands
    }

    descend();
}

// First named child of `node` with one of the given types.
TSNode first_named_child_of(TSNode node, std::initializer_list<const char *> wanted) {
    const uint32_t count = ts_node_child_count(node);
    for (uint32_t i = 0; i < count; ++i) {
        const TSNode child = ts_node_child(node, i);
        if (!ts_node_is_named(child)) continue;
        const char * child_type = ts_node_type(child);
        if (child_type == nullptr) continue;
        for (const char * name : wanted) {
            if (std::string(child_type) == name) return child;
        }
    }
    return TSNode{};
}

// Appends bounded diagnostics for ERROR/MISSING nodes without extracting
// symbols (used where a grammar is parsed only for its diagnostics).
void collect_diagnostics(TSNode node, const std::string & src, parse_result & out, int depth = 0) {
    if (depth > kMaxDepth || out.diagnostics.size() >= kMaxDiagnostics) {
        return;
    }
    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        add_diagnostic(node, src, out);
        return;
    }
    const uint32_t count = ts_node_child_count(node);
    for (uint32_t i = 0; i < count; ++i) {
        collect_diagnostics(ts_node_child(node, i), src, out, depth + 1);
    }
}

// Markdown (tree-sitter-markdown block grammar): headings in document order.
// Sections nest in the tree, so only heading nodes are taken; a heading inside
// a fenced code block is never a heading node.
void walk_md_headings(
        TSNode node,
        const std::string & src,
        std::vector<markdown_heading> & out,
        parse_result & errors,
        int depth) {
    if (depth > kMaxDepth) {
        return;
    }
    const char * type_c = ts_node_type(node);
    const std::string type = type_c ? type_c : "";
    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        add_diagnostic(node, src, errors);
        return;
    }
    if (type == "atx_heading" || type == "setext_heading") {
        markdown_heading h;
        h.line = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
        if (type == "atx_heading") {
            const std::string first_line = node_text(node, src);
            int d = 0;
            while (d < static_cast<int>(first_line.size()) && first_line[static_cast<size_t>(d)] == '#') ++d;
            h.depth = std::max(1, std::min(6, d));
        } else {
            h.depth = 1;
            const uint32_t count = ts_node_child_count(node);
            for (uint32_t i = 0; i < count; ++i) {
                const char * ct = ts_node_type(ts_node_child(node, i));
                if (ct && std::string(ct) == "setext_h2_underline") h.depth = 2;
            }
        }
        h.title = trim_copy(node_text(ts_node_child_by_field_name(node, "heading_content", 15), src));
        if (type == "atx_heading") {
            // The inline node keeps the closing '#' run as text; the line
            // heuristic drops it too.
            while (!h.title.empty() && h.title.back() == '#') h.title.pop_back();
            h.title = trim_copy(h.title);
        } else {
            std::replace(h.title.begin(), h.title.end(), '\n', ' ');
        }
        if (!h.title.empty()) out.push_back(std::move(h));
        return;
    }
    const uint32_t count = ts_node_child_count(node);
    for (uint32_t i = 0; i < count; ++i) {
        walk_md_headings(ts_node_child(node, i), src, out, errors, depth + 1);
    }
}

// CMake (tree-sitter-cmake): function/macro definitions and command calls.
// include()/add_subdirectory() are import edges, every other command is a call
// edge attributed to the enclosing function or macro.
void walk_cmake(
        TSNode node,
        const std::string & src,
        const std::string & rel_path,
        std::vector<scope_entry> & scopes,
        parse_result & out,
        std::set<std::string> & edge_seen,
        int depth) {
    if (depth > kMaxDepth) {
        return;
    }
    const char * type_c = ts_node_type(node);
    const std::string type = type_c ? type_c : "";

    if (ts_node_is_error(node) || ts_node_is_missing(node)) {
        add_diagnostic(node, src, out);
        return;
    }
    if (!ts_node_is_named(node)) {
        return;
    }

    auto descend = [&]() {
        const uint32_t count = ts_node_child_count(node);
        for (uint32_t i = 0; i < count; ++i) {
            walk_cmake(ts_node_child(node, i), src, rel_path, scopes, out, edge_seen, depth + 1);
        }
    };
    auto first_argument = [&](TSNode arg_list) {
        std::string text;
        if (ts_node_is_null(arg_list)) return text;
        const uint32_t count = ts_node_child_count(arg_list);
        for (uint32_t i = 0; i < count; ++i) {
            const TSNode arg = ts_node_child(arg_list, i);
            if (!ts_node_is_named(arg)) continue;
            text = trim_copy(node_text(arg, src));
            break;
        }
        if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
            text = text.substr(1, text.size() - 2);
        }
        return text;
    };

    if (type == "function_def" || type == "macro_def") {
        const bool is_macro = type == "macro_def";
        const TSNode command = first_named_child_of(node, {"function_command", "macro_command"});
        const std::string name = ts_node_is_null(command)
                ? std::string() : first_argument(first_named_child_of(command, {"argument_list"}));
        if (!name.empty() && out.symbols.size() < kMaxSymbols) {
            server_workspace_index::SymbolInfo sym;
            sym.file_path      = rel_path;
            sym.name           = name;
            sym.qualified_name = qualified_name(scopes, name);
            sym.kind           = is_macro ? "macro" : "function";
            sym.signature      = signature_of(node, src);
            sym.line_start     = static_cast<int64_t>(ts_node_start_point(node).row) + 1;
            sym.line_end       = static_cast<int64_t>(ts_node_end_point(node).row) + 1;
            out.symbols.push_back(std::move(sym));
        }
        scopes.push_back({name, false});
        descend();
        scopes.pop_back();
        return;
    }

    if (type == "normal_command") {
        const std::string cmd = trim_copy(node_text(first_named_child_of(node, {"identifier"}), src));
        const std::string first_arg = first_argument(first_named_child_of(node, {"argument_list"}));
        if (!cmd.empty() && out.edges.size() < kMaxEdges) {
            const uint32_t line = ts_node_start_point(node).row + 1;
            if ((cmd == "include" || cmd == "add_subdirectory") && !first_arg.empty()) {
                if (edge_seen.insert("import|" + first_arg).second) {
                    server_workspace_index::EdgeInfo e;
                    e.from_file   = rel_path;
                    e.from_symbol = "<module>";
                    e.to_symbol   = first_arg;
                    e.to_file     = first_arg;
                    e.edge_kind   = "import";
                    e.line        = line;
                    out.edges.push_back(std::move(e));
                }
            } else {
                const std::string from = enclosing_function(scopes);
                if (edge_seen.insert("call|" + from + "|" + cmd + "|" + std::to_string(line)).second) {
                    server_workspace_index::EdgeInfo e;
                    e.from_file   = rel_path;
                    e.from_symbol = from;
                    e.to_symbol   = cmd;
                    e.edge_kind   = "call";
                    e.line        = line;
                    out.edges.push_back(std::move(e));
                }
            }
        }
    }

    descend();
}

} // namespace

parse_result parse_python(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!python_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_python());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    // Stable order: definitions in source order, edges by line then target.
    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

parse_result parse_c(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!c_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_c());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_c(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

parse_result parse_cpp(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!cpp_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_cpp());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_c(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

parse_result parse_rust(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!rust_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_rust());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_c(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

parse_result parse_ts(const std::string & source, const std::string & rel_path) {
    return parse_with(ts_available() ? tree_sitter_typescript() : nullptr, source, rel_path);
}

parse_result parse_tsx(const std::string & source, const std::string & rel_path) {
    return parse_with(tsx_available() ? tree_sitter_tsx() : nullptr, source, rel_path);
}

parse_result parse_js(const std::string & source, const std::string & rel_path) {
    return parse_with(js_available() ? tree_sitter_javascript() : nullptr, source, rel_path);
}

parse_result parse_go(const std::string & source, const std::string & rel_path) {
    return parse_with(go_available() ? tree_sitter_go() : nullptr, source, rel_path);
}

parse_result parse_powershell(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!powershell_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_powershell());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_ps(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    // Stable order: definitions in source order, edges by line then target.
    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

parse_result parse_cmake(const std::string & source, const std::string & rel_path) {
    parse_result out;
    if (!cmake_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_cmake());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);

    std::vector<scope_entry> scopes;
    std::set<std::string> edge_seen;
    walk_cmake(root, source, rel_path, scopes, out, edge_seen, 0);

    ts_tree_delete(tree);

    std::stable_sort(out.symbols.begin(), out.symbols.end(),
            [](const auto & a, const auto & b) { return a.line_start < b.line_start; });
    std::stable_sort(out.edges.begin(), out.edges.end(),
            [](const auto & a, const auto & b) {
                if (a.line != b.line) return a.line < b.line;
                if (a.edge_kind != b.edge_kind) return a.edge_kind < b.edge_kind;
                return a.to_symbol < b.to_symbol;
            });
    return out;
}

std::vector<markdown_heading> parse_markdown_headings(const std::string & source,
        std::vector<std::string> * diagnostics) {
    std::vector<markdown_heading> headings;
    if (!markdown_available()) {
        return headings;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return headings;
    }
    ts_parser_set_language(parser, tree_sitter_markdown());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return headings;
    }
    const TSNode root = ts_tree_root_node(tree);
    parse_result errors;
    walk_md_headings(root, source, headings, errors, 0);
    ts_tree_delete(tree);
    if (diagnostics) {
        *diagnostics = std::move(errors.diagnostics);
    }
    return headings;
}

parse_result parse_markdown_inline(const std::string & source) {
    parse_result out;
    if (!markdown_inline_available()) {
        return out;
    }
    TSParser * parser = ts_parser_new();
    if (!parser) {
        return out;
    }
    ts_parser_set_language(parser, tree_sitter_markdown_inline());
    TSTree * tree = ts_parser_parse_string(parser, nullptr, source.data(), static_cast<uint32_t>(source.size()));
    ts_parser_delete(parser);
    if (!tree) {
        return out;
    }
    const TSNode root = ts_tree_root_node(tree);
    out.ok = true;
    out.has_error = ts_node_has_error(root);
    collect_diagnostics(root, source, out);
    ts_tree_delete(tree);
    return out;
}

} // namespace server_ts_code_intel
