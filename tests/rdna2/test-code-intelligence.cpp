// 1182 - code intelligence: real tree-sitter parsing for the workspace index.
//
// The fixture is a small Python package indexed by the real WorkspaceIndexer
// with the vendored tree-sitter runtime + Python grammar. The test proves:
//   - symbols come from the AST (nested classes, methods, decorated/async defs)
//     with exact body extents and qualified names, not line heuristics;
//   - call/import edges come from the AST too;
//   - the PageRank repo map is built from those symbols;
//   - syntax diagnostics are stored per file, returned by the index and
//     cleared after a fixed edit (the LSP feedback channel);
//   - a git working tree is consumed as a delta on the second pass.
#include "../../tools/server/server-ts-code-intel.h"
#include "../../tools/server/server-workspace-index.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#endif

namespace fs = std::filesystem;
using namespace server_workspace_index;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string & prefix) {
        auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / (prefix + "_" + std::to_string(ts));
        fs::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

static void write_text(const fs::path & p, const std::string & content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("write_text open failed: " + p.string());
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs) throw std::runtime_error("write_text flush failed: " + p.string());
}

// Runs git with a hidden window and no inherited console output.
static int run_git(const fs::path & dir, const std::string & args) {
#if defined(_WIN32)
    std::wstring cmd = L"git -C \"" + dir.wstring() + L"\" " + std::wstring(args.begin(), args.end());
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE nul_out = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    if (nul_out != INVALID_HANDLE_VALUE) {
        si.dwFlags |= STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = nul_out;
        si.hStdError = nul_out;
    }
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(0);
    const BOOL ok = CreateProcessW(nullptr, buf.data(), nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (nul_out != INVALID_HANDLE_VALUE) CloseHandle(nul_out);
    if (!ok) return -1;
    WaitForSingleObject(pi.hProcess, 60000);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return static_cast<int>(code);
#else
    const std::string cmd = "git -C '" + dir.string() + "' " + args + " >/dev/null 2>&1";
    return std::system(cmd.c_str());
#endif
}

// Finds one symbol by bare name, failing when absent or ambiguous.
static SymbolInfo one_symbol(const WorkspaceIndexer & idx, const std::string & name) {
    auto syms = idx.query_symbols(name);
    std::vector<SymbolInfo> exact;
    for (auto & s : syms) {
        if (s.name == name) exact.push_back(s);
    }
    if (exact.empty()) throw std::runtime_error("missing symbol: " + name);
    return exact.front();
}

int main() {
    try {
        // The grammar is really linked in; the parser is not a stub.
        CHECK(server_ts_code_intel::python_available());
        // The vendored C grammar is linked too, and parses real C.
        CHECK(server_ts_code_intel::c_available());
        {
            const std::string c_source =
                "#include <stdio.h>\n"
                "#include \"local.h\"\n"
                "\n"
                "struct point { int x; int y; };\n"
                "enum mode { MODE_A, MODE_B };\n"
                "\n"
                "static int add(int a, int b) {\n"
                "    return a + b;\n"
                "}\n"
                "\n"
                "int main(void) {\n"
                "    struct point p = {1, 2};\n"
                "    printf(\"%d\\n\", add(p.x, p.y));\n"
                "    return 0;\n"
                "}\n";
            const auto parsed = server_ts_code_intel::parse_c(c_source, "sample.c");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto symbol_named = [&](const std::string & name) {
                for (const auto & s : parsed.symbols) {
                    if (s.name == name) return s;
                }
                throw std::runtime_error("missing C symbol: " + name);
            };
            const auto add = symbol_named("add");
            CHECK(add.kind == "function");
            CHECK(add.line_start == 7);
            CHECK(add.line_end == 9);
            CHECK(symbol_named("main").kind == "function");
            CHECK(symbol_named("point").kind == "struct");
            CHECK(symbol_named("mode").kind == "enum");
            bool include_stdio = false, include_local = false, call_add = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "include" && e.to_symbol == "stdio.h") include_stdio = true;
                if (e.edge_kind == "include" && e.to_symbol == "local.h") include_local = true;
                if (e.edge_kind == "call" && e.to_symbol == "add" && e.from_symbol == "main") call_add = true;
            }
            CHECK(include_stdio && include_local && call_add);
        }
        // A C syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_c("int main( { return 0; }\n", "broken.c");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The C++ grammar is vendored and linked too: a real C++ file parses
        // with namespace-qualified symbols, include edges and call edges.
        CHECK(server_ts_code_intel::cpp_available());
        {
            const std::string cpp_source =
                "#include <vector>\n"
                "#include \"engine.hpp\"\n"
                "\n"
                "namespace demo {\n"
                "\n"
                "struct Point { int x; int y; };\n"
                "\n"
                "class Engine {\n"
                "public:\n"
                "    int run(int v) {\n"
                "        return helper(v) + 1;\n"
                "    }\n"
                "};\n"
                "\n"
                "int helper(int v) {\n"
                "    return v * 2;\n"
                "}\n"
                "\n"
                "} // namespace demo\n"
                "\n"
                "int boot() {\n"
                "    demo::Engine e;\n"
                "    return e.run(3);\n"
                "}\n";
            const auto parsed = server_ts_code_intel::parse_cpp(cpp_source, "sample.cpp");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find = [&](const std::string & name) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) {
                    if (s.name == name) return &s;
                }
                return nullptr;
            };
            const auto * ns = find("demo");
            CHECK(ns && ns->kind == "namespace");
            const auto * point = find("Point");
            CHECK(point && point->kind == "struct" && point->qualified_name == "demo.Point");
            const auto * engine = find("Engine");
            CHECK(engine && engine->kind == "class" && engine->qualified_name == "demo.Engine");
            const auto * run = find("run");
            CHECK(run && run->kind == "method" && run->qualified_name == "demo.Engine.run");
            const auto * helper = find("helper");
            CHECK(helper && helper->kind == "function" && helper->qualified_name == "demo.helper");
            const auto * boot = find("boot");
            CHECK(boot && boot->kind == "function" && boot->qualified_name == "boot");
            bool include_vector = false, include_engine = false, call_helper = false, call_run = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "include" && e.to_symbol == "vector") include_vector = true;
                if (e.edge_kind == "include" && e.to_symbol == "engine.hpp") include_engine = true;
                if (e.edge_kind == "call" && e.to_symbol == "helper" && e.from_symbol == "run") call_helper = true;
                if (e.edge_kind == "call" && e.to_symbol == "run" && e.from_symbol == "boot") call_run = true;
            }
            CHECK(include_vector && include_engine && call_helper && call_run);
        }
        // A C++ syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_cpp("int main( { return 0; }\n", "broken.cpp");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The Rust grammar is vendored and linked too: a real Rust file parses
        // with qualified symbols (impl blocks -> Type.method), use/mod edges
        // and call edges.
        CHECK(server_ts_code_intel::rust_available());
        {
            const std::string rust_source =
                "use std::collections::HashMap;\n"
                "mod engine;\n"
                "\n"
                "struct Point { x: i32, y: i32 }\n"
                "\n"
                "enum Mode { Fast, Slow }\n"
                "\n"
                "trait Runner {\n"
                "    fn run(&self, v: i32) -> i32;\n"
                "}\n"
                "\n"
                "impl Runner for Point {\n"
                "    fn run(&self, v: i32) -> i32 {\n"
                "        helper(v) + self.x\n"
                "    }\n"
                "}\n"
                "\n"
                "fn helper(v: i32) -> i32 {\n"
                "    v * 2\n"
                "}\n"
                "\n"
                "fn boot() -> i32 {\n"
                "    let p = Point { x: 1, y: 2 };\n"
                "    p.run(3)\n"
                "}\n";
            const auto parsed = server_ts_code_intel::parse_rust(rust_source, "sample.rs");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find_q = [&](const std::string & qualified) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) {
                    if (s.qualified_name == qualified) return &s;
                }
                return nullptr;
            };
            CHECK(find_q("Point") && find_q("Point")->kind == "struct");
            CHECK(find_q("Mode") && find_q("Mode")->kind == "enum");
            CHECK(find_q("Runner") && find_q("Runner")->kind == "trait");
            CHECK(find_q("Runner.run") && find_q("Runner.run")->kind == "method");
            CHECK(find_q("Point.run") && find_q("Point.run")->kind == "method");
            CHECK(find_q("helper") && find_q("helper")->kind == "function");
            CHECK(find_q("boot") && find_q("boot")->kind == "function");
            bool import_std = false, module_engine = false, call_helper = false, call_run = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "std") import_std = true;
                if (e.edge_kind == "module" && e.to_symbol == "engine") module_engine = true;
                if (e.edge_kind == "call" && e.to_symbol == "helper" && e.from_symbol == "run") call_helper = true;
                if (e.edge_kind == "call" && e.to_symbol == "run" && e.from_symbol == "boot") call_run = true;
            }
            CHECK(import_std && module_engine && call_helper && call_run);
        }
        // A Rust syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_rust("fn main( { let x = ; }\n", "broken.rs");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The TypeScript and TSX grammars are vendored and linked too: a real
        // .ts file parses with functions, classes, interfaces, type aliases,
        // imports and call edges.
        CHECK(server_ts_code_intel::ts_available());
        CHECK(server_ts_code_intel::tsx_available());
        {
            const std::string ts_source =
                "import { Engine } from \"./engine\";\n"
                "import type { Config } from \"../config\";\n"
                "\n"
                "export interface Runner {\n"
                "    run(v: number): number;\n"
                "}\n"
                "\n"
                "export type Mode = \"fast\" | \"slow\";\n"
                "\n"
                "export class Engine {\n"
                "    start(v: number): number {\n"
                "        return helper(v);\n"
                "    }\n"
                "}\n"
                "\n"
                "export function helper(v: number): number {\n"
                "    return v * 2;\n"
                "}\n"
                "\n"
                "export const boot = (seed: number): number => {\n"
                "    const e = new Engine();\n"
                "    return e.start(seed);\n"
                "};\n";
            const auto parsed = server_ts_code_intel::parse_ts(ts_source, "sample.ts");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find_q = [&](const std::string & qualified) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) {
                    if (s.qualified_name == qualified) return &s;
                }
                return nullptr;
            };
            CHECK(find_q("Runner") && find_q("Runner")->kind == "interface");
            CHECK(find_q("Mode") && find_q("Mode")->kind == "type");
            CHECK(find_q("Engine") && find_q("Engine")->kind == "class");
            CHECK(find_q("Engine.start") && find_q("Engine.start")->kind == "method");
            CHECK(find_q("helper") && find_q("helper")->kind == "function");
            CHECK(find_q("boot") && find_q("boot")->kind == "function");
            bool import_engine = false, import_config = false, call_helper = false, call_start = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "./engine") import_engine = true;
                if (e.edge_kind == "import" && e.to_symbol == "../config") import_config = true;
                if (e.edge_kind == "call" && e.to_symbol == "helper" && e.from_symbol == "start") call_helper = true;
                if (e.edge_kind == "call" && e.to_symbol == "start" && e.from_symbol == "boot") call_start = true;
            }
            CHECK(import_engine && import_config && call_helper && call_start);
            // The TSX grammar parses a JSX component.
            const auto tsx = server_ts_code_intel::parse_tsx(
                    "export function App(): JSX.Element {\n    return <div>hi</div>;\n}\n", "app.tsx");
            CHECK(tsx.ok && !tsx.has_error);
        }
        // A TypeScript syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_ts("function main( { return ; }\n", "broken.ts");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The JavaScript grammar is vendored and linked too: a real .js file
        // parses with functions, classes, arrow functions named by their
        // variable, imports and call edges.
        CHECK(server_ts_code_intel::js_available());
        {
            const std::string js_source =
                "import { util } from \"./util.js\";\n"
                "\n"
                "export class Store {\n"
                "    put(v) {\n"
                "        return save(v);\n"
                "    }\n"
                "}\n"
                "\n"
                "export function save(v) {\n"
                "    return v;\n"
                "}\n"
                "\n"
                "export const load = (key) => {\n"
                "    const s = new Store();\n"
                "    return s.put(util(key));\n"
                "};\n";
            const auto parsed = server_ts_code_intel::parse_js(js_source, "sample.js");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find_q = [&](const std::string & qualified) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) if (s.qualified_name == qualified) return &s;
                return nullptr;
            };
            CHECK(find_q("Store") && find_q("Store")->kind == "class");
            CHECK(find_q("Store.put") && find_q("Store.put")->kind == "method");
            CHECK(find_q("save") && find_q("save")->kind == "function");
            CHECK(find_q("load") && find_q("load")->kind == "function");
            bool import_util = false, call_save = false, call_put = false, call_util = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "./util.js") import_util = true;
                if (e.edge_kind == "call" && e.to_symbol == "save" && e.from_symbol == "put") call_save = true;
                if (e.edge_kind == "call" && e.to_symbol == "put" && e.from_symbol == "load") call_put = true;
                if (e.edge_kind == "call" && e.to_symbol == "util" && e.from_symbol == "load") call_util = true;
            }
            CHECK(import_util && call_save && call_put && call_util);
        }
        // A JavaScript syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_js("function main( { return ; }\n", "broken.js");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The Go grammar is vendored and linked too: a real Go file parses with
        // functions, receiver methods (Type.method), structs, interfaces, type
        // aliases, imports and call edges.
        CHECK(server_ts_code_intel::go_available());
        {
            const std::string go_source =
                "package demo\n"
                "\n"
                "import \"fmt\"\n"
                "import alias \"example.com/engine\"\n"
                "\n"
                "type Mode int\n"
                "\n"
                "type Point struct {\n"
                "    X int\n"
                "    Y int\n"
                "}\n"
                "\n"
                "type Runner interface {\n"
                "    Run(v int) int\n"
                "}\n"
                "\n"
                "func (p *Point) Run(v int) int {\n"
                "    return helper(v) + p.X\n"
                "}\n"
                "\n"
                "func helper(v int) int {\n"
                "    return v * 2\n"
                "}\n"
                "\n"
                "func boot() int {\n"
                "    p := Point{X: 1, Y: 2}\n"
                "    fmt.Println(p.Run(3))\n"
                "    return engine.Start()\n"
                "}\n";
            const auto parsed = server_ts_code_intel::parse_go(go_source, "sample.go");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find_q = [&](const std::string & qualified) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) if (s.qualified_name == qualified) return &s;
                return nullptr;
            };
            CHECK(find_q("Point") && find_q("Point")->kind == "struct");
            CHECK(find_q("Runner") && find_q("Runner")->kind == "interface");
            CHECK(find_q("Mode") && find_q("Mode")->kind == "type");
            CHECK(find_q("Point.Run") && find_q("Point.Run")->kind == "method");
            CHECK(find_q("helper") && find_q("helper")->kind == "function");
            CHECK(find_q("boot") && find_q("boot")->kind == "function");
            bool import_fmt = false, import_engine = false, call_helper = false, call_run = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "fmt") import_fmt = true;
                if (e.edge_kind == "import" && e.to_symbol == "example.com/engine") import_engine = true;
                if (e.edge_kind == "call" && e.to_symbol == "helper" && e.from_symbol == "Run") call_helper = true;
                if (e.edge_kind == "call" && e.to_symbol == "Run" && e.from_symbol == "boot") call_run = true;
            }
            CHECK(import_fmt && import_engine && call_helper && call_run);
        }
        // A Go syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_go("package demo\nfunc main( {\n", "broken.go");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The PowerShell grammar is vendored and linked too: a real .ps1 file
        // parses with functions, classes, class methods (Class.method),
        // Import-Module imports and command call edges.
        CHECK(server_ts_code_intel::powershell_available());
        const std::string ps_source =
            "Import-Module ./Modules/Logging.psm1\n"
            "\n"
            "function Get-Banner {\n"
            "    param([string]$Name)\n"
            "    Write-Host $Name\n"
            "    return Format-Label $Name\n"
            "}\n"
            "\n"
            "class Reporter {\n"
            "    [string]$Name\n"
            "\n"
            "    [void] Emit([string]$Text) {\n"
            "        Write-Output $Text\n"
            "        Get-Banner\n"
            "    }\n"
            "}\n";
        {
            const auto parsed = server_ts_code_intel::parse_powershell(ps_source, "scripts/deploy.ps1");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            auto find_q = [&](const std::string & qualified) -> const SymbolInfo * {
                for (const auto & s : parsed.symbols) if (s.qualified_name == qualified) return &s;
                return nullptr;
            };
            CHECK(find_q("Get-Banner") && find_q("Get-Banner")->kind == "function");
            CHECK(find_q("Reporter") && find_q("Reporter")->kind == "class");
            CHECK(find_q("Reporter.Emit") && find_q("Reporter.Emit")->kind == "method");
            bool import_logging = false, call_label = false, call_host = false;
            bool call_output = false, call_banner = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "./Modules/Logging.psm1") import_logging = true;
                if (e.edge_kind == "call" && e.to_symbol == "Format-Label" && e.from_symbol == "Get-Banner") call_label = true;
                if (e.edge_kind == "call" && e.to_symbol == "Write-Host" && e.from_symbol == "Get-Banner") call_host = true;
                if (e.edge_kind == "call" && e.to_symbol == "Write-Output" && e.from_symbol == "Emit") call_output = true;
                if (e.edge_kind == "call" && e.to_symbol == "Get-Banner" && e.from_symbol == "Emit") call_banner = true;
            }
            CHECK(import_logging && call_label && call_host && call_output && call_banner);
        }
        // A PowerShell syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_powershell("function Broken {\n    Write-Host 'x'\n", "broken.ps1");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The workspace index routes .ps1 through the AST: the symbols and
        // import edges come from the parse, not the line heuristics.
        {
            TempDirGuard pstmp("code-intel-ps");
            write_text(pstmp.dir / "scripts" / "deploy.ps1", ps_source);
            write_text(pstmp.dir / "scripts" / "broken.ps1", "function Broken {\n    Write-Host 'x'\n");
            WorkspaceIndexer pidx;
            std::string perr;
            CHECK(pidx.open(pstmp.dir.string(), ":memory:", &perr));
            pidx.index_workspace();
            CHECK(one_symbol(pidx, "Get-Banner").kind == "function");
            const SymbolInfo ps_method = one_symbol(pidx, "Emit");
            CHECK(ps_method.kind == "method");
            CHECK(ps_method.qualified_name == "Reporter.Emit");
            bool ws_import = false;
            for (const auto & e : pidx.query_dependencies("scripts/deploy.ps1").outgoing) {
                if (e.edge_kind == "import" && e.to_symbol == "./Modules/Logging.psm1") ws_import = true;
            }
            CHECK(ws_import);
            const auto ps_diag = pidx.get_diagnostics("scripts/broken.ps1");
            CHECK(!ps_diag.empty());
            CHECK(pidx.get_diagnostics("scripts/deploy.ps1").empty());
        }
        // The Markdown block grammar drives the heading list while the existing
        // section-tree builder keeps the repo-map structure.
        CHECK(server_ts_code_intel::markdown_available());
        CHECK(server_ts_code_intel::markdown_inline_available());
        const std::string md_source =
            "# Guide\n"
            "\n"
            "Text.\n"
            "\n"
            "## Setup\n"
            "\n"
            "```sh\n"
            "# not a heading\n"
            "```\n"
            "\n"
            "Reference\n"
            "=========\n"
            "\n"
            "### Details\n";
        {
            std::vector<std::string> md_diag;
            const auto headings = server_ts_code_intel::parse_markdown_headings(md_source, &md_diag);
            CHECK(md_diag.empty());
            // Guide, Setup, Reference (setext), Details - the fenced '#' is not a heading.
            CHECK(headings.size() == 4);
            CHECK(headings[0].depth == 1 && headings[0].title == "Guide");
            CHECK(headings[1].depth == 2 && headings[1].title == "Setup");
            CHECK(headings[2].depth == 1 && headings[2].title == "Reference");
            CHECK(headings[2].line == 11);
            CHECK(headings[3].depth == 3 && headings[3].title == "Details");

            const auto inline_parsed = server_ts_code_intel::parse_markdown_inline("**bold** and `code` [link](https://example.com)");
            CHECK(inline_parsed.ok);
            CHECK(!inline_parsed.has_error);

            TempDirGuard mdtmp("code-intel-md");
            write_text(mdtmp.dir / "docs" / "guide.md", md_source);
            WorkspaceIndexer midx;
            std::string merr;
            CHECK(midx.open(mdtmp.dir.string(), ":memory:", &merr));
            midx.index_workspace();
            const auto sections = midx.get_markdown_sections("docs/guide.md");
            CHECK(sections.size() == 4);
            CHECK(sections[0].title == "Guide");
            CHECK(sections[0].depth == 1);
            CHECK(one_symbol(midx, "Setup").kind == "section");
            const std::string mmap = midx.build_repo_map(2048);
            CHECK(mmap.find("docs/guide.md") != std::string::npos);
            CHECK(mmap.find("Details") != std::string::npos);
        }
        // The CMake grammar is vendored from upstream (no npm package): real
        // functions/macros, include imports and command call edges.
        CHECK(server_ts_code_intel::cmake_available());
        const std::string cmake_source =
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(Demo)\n"
            "include(helpers.cmake)\n"
            "\n"
            "function(add_demo target)\n"
            "    add_library(${target} STATIC demo.cpp)\n"
            "endfunction()\n"
            "\n"
            "macro(log_message msg)\n"
            "    message(STATUS \"${msg}\")\n"
            "endmacro()\n"
            "\n"
            "add_demo(core)\n";
        {
            const auto parsed = server_ts_code_intel::parse_cmake(cmake_source, "CMakeLists.txt");
            CHECK(parsed.ok);
            CHECK(!parsed.has_error);
            CHECK(parsed.diagnostics.empty());
            bool saw_function = false, saw_macro = false;
            for (const auto & s : parsed.symbols) {
                if (s.name == "add_demo" && s.kind == "function") saw_function = true;
                if (s.name == "log_message" && s.kind == "macro") saw_macro = true;
            }
            CHECK(saw_function && saw_macro);
            bool import_helpers = false, call_library = false, call_demo = false;
            for (const auto & e : parsed.edges) {
                if (e.edge_kind == "import" && e.to_symbol == "helpers.cmake") import_helpers = true;
                if (e.edge_kind == "call" && e.to_symbol == "add_library" && e.from_symbol == "add_demo") call_library = true;
                if (e.edge_kind == "call" && e.to_symbol == "add_demo" && e.from_symbol == "<module>") call_demo = true;
            }
            CHECK(import_helpers && call_library && call_demo);
        }
        // A CMake syntax error is a diagnostic, not a crash.
        {
            const auto broken = server_ts_code_intel::parse_cmake("function broken(\n", "broken.cmake");
            CHECK(broken.ok);
            CHECK(broken.has_error);
            CHECK(!broken.diagnostics.empty());
        }
        // The workspace index routes CMakeLists.txt through the AST.
        {
            TempDirGuard cmtmp("code-intel-cmake");
            write_text(cmtmp.dir / "CMakeLists.txt", cmake_source);
            WorkspaceIndexer cmidx;
            std::string cmerr;
            CHECK(cmidx.open(cmtmp.dir.string(), ":memory:", &cmerr));
            cmidx.index_workspace();
            CHECK(one_symbol(cmidx, "add_demo").kind == "function");
            bool ws_include = false;
            for (const auto & e : cmidx.query_dependencies("CMakeLists.txt").outgoing) {
                if (e.edge_kind == "import" && e.to_symbol == "helpers.cmake") ws_include = true;
            }
            CHECK(ws_include);
        }
        // The workspace index routes .ts through the AST like C/C++/Rust: the
        // symbols and import edges come from the parse, not the heuristics.
        {
            TempDirGuard tstmp("code-intel-ts");
            write_text(tstmp.dir / "web" / "app.ts",
                "import { helper } from \"./util\";\n"
                "\n"
                "export interface Widget {\n"
                "    render(): void;\n"
                "}\n"
                "\n"
                "export class Panel {\n"
                "    draw(): void {\n"
                "        helper();\n"
                "    }\n"
                "}\n"
                "\n"
                "export function launch(): void {\n"
                "    const p = new Panel();\n"
                "    p.draw();\n"
                "}\n");
            write_text(tstmp.dir / "web" / "util.js",
                "export function helper(x) {\n"
                "    return x + 1;\n"
                "}\n");
            WorkspaceIndexer tsidx;
            std::string tserr;
            CHECK(tsidx.open(tstmp.dir.string(), ":memory:", &tserr));
            const IndexStats tsst = tsidx.index_workspace();
            CHECK(tsst.files_scanned == 2);
            CHECK(one_symbol(tsidx, "Panel").kind == "class");
            const SymbolInfo draw = one_symbol(tsidx, "draw");
            CHECK(draw.kind == "method" && draw.qualified_name == "Panel.draw");
            CHECK(one_symbol(tsidx, "launch").kind == "function");
            CHECK(one_symbol(tsidx, "helper").kind == "function"); // .js routed through the AST too
            bool routed_import = false;
            for (const auto & e : tsidx.query_dependencies("web/app.ts").outgoing) {
                if (e.edge_kind == "import" && e.to_symbol == "./util") routed_import = true;
            }
            CHECK(routed_import);
            CHECK(!tsidx.query_callers("helper").empty());
        }

        TempDirGuard tmp("code-intel-fixture");

        const std::string core =
            "import os\n"
            "from collections import OrderedDict as OD\n"
            "\n"
            "def helper(v):\n"
            "    return v + 1\n"
            "\n"
            "class Base:\n"
            "    def method_a(self):\n"
            "        return helper(1)\n"
            "\n"
            "    @staticmethod\n"
            "    def decorated(x):\n"
            "        return x\n"
            "\n"
            "class Derived(Base):\n"
            "    class Inner:\n"
            "        def deep(self):\n"
            "            path = os.path.join('a', 'b')\n"
            "            return OD()\n"
            "\n"
            "@decorator\n"
            "async def top_level(a, b: int = 2) -> int:\n"
            "    def nested(y):\n"
            "        return y + helper(y)\n"
            "    return nested(a) + b\n"
            "\n"
            "def multiline_literal():\n"
            "    text = \"\"\"\n"
            "column zero content\n"
            "\"\"\"\n"
            "    return text\n";
        write_text(tmp.dir / "pkg" / "core.py", core);
        // Invalid Python: an unclosed parameter list.
        write_text(tmp.dir / "pkg" / "broken.py", "def broken(:\n    pass\n");

        // Direct parser contract: deterministic, AST-derived, exact extents.
        {
            auto a = server_ts_code_intel::parse_python(core, "pkg/core.py");
            auto b = server_ts_code_intel::parse_python(core, "pkg/core.py");
            CHECK(a.ok && !a.has_error);
            CHECK(a.symbols.size() == b.symbols.size() && a.symbols.size() >= 6);
            for (size_t i = 0; i < a.symbols.size(); ++i) {
                CHECK(a.symbols[i].name == b.symbols[i].name);
                CHECK(a.symbols[i].line_start == b.symbols[i].line_start);
                CHECK(a.symbols[i].line_end == b.symbols[i].line_end);
            }
            bool saw_async = false;
            for (const auto & s : a.symbols) {
                if (s.name == "top_level") {
                    saw_async = true;
                    CHECK(s.kind == "function");
                    CHECK(s.line_end > s.line_start); // owns the nested body
                }
            }
            CHECK(saw_async);

            auto bad = server_ts_code_intel::parse_python("def broken(:\n    pass\n", "broken.py");
            CHECK(bad.ok && bad.has_error);
            CHECK(!bad.diagnostics.empty());
        }

        WorkspaceIndexer idx;
        std::string err;
        CHECK(idx.open(tmp.dir.string(), ":memory:", &err));
        const IndexStats st1 = idx.index_workspace();
        CHECK(st1.files_scanned == 2);
        CHECK(st1.used_git_snapshot == false); // not a git repo yet

        // AST symbols: nested and decorated definitions all present.
        const SymbolInfo base = one_symbol(idx, "Base");
        CHECK(base.kind == "class");
        CHECK(base.line_end > base.line_start);
        const SymbolInfo inner = one_symbol(idx, "Inner");
        CHECK(inner.kind == "class");
        CHECK(inner.qualified_name == "Derived.Inner");
        const SymbolInfo deep = one_symbol(idx, "deep");
        CHECK(deep.kind == "method");
        CHECK(deep.qualified_name == "Derived.Inner.deep");
        const SymbolInfo nested = one_symbol(idx, "nested");
        CHECK(nested.kind == "function");
        CHECK(nested.qualified_name == "top_level.nested");
        const SymbolInfo top = one_symbol(idx, "top_level");
        CHECK(top.qualified_name == "top_level");
        // The AST extent owns the whole body even when a literal's content is
        // not indented; the indentation heuristic would stop at that line.
        const SymbolInfo literal = one_symbol(idx, "multiline_literal");
        CHECK(literal.kind == "function");
        CHECK(literal.line_end == literal.line_start + 4);

        // AST edges: calls inside a method are attributed to it, and the
        // dotted call os.path.join targets its last component.
        auto helper_callers = idx.query_callers("helper");
        std::vector<std::string> helper_from;
        for (const auto & e : helper_callers) helper_from.push_back(e.from_symbol);
        CHECK(std::find(helper_from.begin(), helper_from.end(), "method_a") != helper_from.end());
        CHECK(std::find(helper_from.begin(), helper_from.end(), "nested") != helper_from.end());
        CHECK(!idx.query_callers("join").empty());
        CHECK(idx.query_callers("join")[0].from_symbol == "deep");
        // No caller edges from comments/strings: the AST cannot invent them.
        CHECK(idx.query_callers("phantom_call").empty());

        auto deps = idx.query_dependencies("pkg/core.py");
        bool saw_os = false, saw_collections = false;
        for (const auto & e : deps.outgoing) {
            if (e.edge_kind == "import" && e.to_symbol == "os") saw_os = true;
            if (e.edge_kind == "import" && e.to_symbol == "collections") saw_collections = true;
        }
        CHECK(saw_os);
        CHECK(saw_collections);

        // Repo map is built from the real symbol table.
        const std::string rmap = idx.build_repo_map(2048);
        CHECK(rmap.find("pkg/core.py") != std::string::npos);
        CHECK(rmap.find("top_level") != std::string::npos);
        CHECK(rmap.find("Inner") != std::string::npos);
        CHECK(rmap.find("# RepoMap") != std::string::npos);

        // Diagnostics: stored on index, exposed, cleared after the edit is
        // applied and the file re-indexed (the feedback loop after an edit).
        auto broken_diag = idx.get_diagnostics("pkg/broken.py");
        CHECK(!broken_diag.empty());
        CHECK(broken_diag[0].line >= 1);
        CHECK(broken_diag[0].message.find("line") == 0);
        CHECK(idx.get_diagnostics("pkg/core.py").empty());

        write_text(tmp.dir / "pkg" / "broken.py", "def fixed():\n    return 1\n");
        bool reindexed = false;
        CHECK(idx.index_file("pkg/broken.py", &reindexed));
        CHECK(reindexed);
        CHECK(idx.get_diagnostics("pkg/broken.py").empty());
        CHECK(one_symbol(idx, "fixed").kind == "function");

        // Git delta consumption: after the first pass persists HEAD, a second
        // pass only visits changed paths instead of rescanning the tree.
        CHECK(run_git(tmp.dir, "init -q") == 0);
        CHECK(run_git(tmp.dir, "add -A") == 0);
        CHECK(run_git(tmp.dir,
                "-c user.name=test -c user.email=test@example.invalid commit -q -m initial") == 0);

        WorkspaceIndexer gidx;
        CHECK(gidx.open(tmp.dir.string(), ":memory:", &err));
        const IndexStats g1 = gidx.index_workspace();
        CHECK(g1.used_git_snapshot == true);
        CHECK(g1.used_git_delta == false);
        CHECK(g1.files_scanned == 2);

        write_text(tmp.dir / "pkg" / "core.py", core + "\ndef added_in_delta():\n    return 2\n");
        write_text(tmp.dir / "pkg" / "new_file.py", "def brand_new():\n    return 3\n");
        const IndexStats g2 = gidx.index_workspace();
        CHECK(g2.used_git_snapshot == true);
        CHECK(g2.used_git_delta == true);
        CHECK(g2.delta_paths == 2);        // only the two touched paths
        CHECK(g2.files_reindexed == 2);
        CHECK(g2.files_scanned == 2);      // the untouched file was not stat'ed in
        CHECK(!one_symbol(gidx, "added_in_delta").name.empty());
        CHECK(!one_symbol(gidx, "brand_new").name.empty());

        // A commit plus a working-tree edit still resolves to the delta: the
        // two paths changed since the last indexed head are visited, but only
        // the edited one is actually re-indexed.
        CHECK(run_git(tmp.dir, "add -A") == 0);
        CHECK(run_git(tmp.dir,
                "-c user.name=test -c user.email=test@example.invalid commit -q -m second") == 0);
        write_text(tmp.dir / "pkg" / "new_file.py", "def brand_new():\n    return 4\n");
        const IndexStats g3 = gidx.index_workspace();
        CHECK(g3.used_git_delta == true);
        CHECK(g3.delta_paths == 2);
        CHECK(g3.files_reindexed == 1);
        CHECK(g3.files_unchanged == 1);

        // The workspace index takes C symbols and edges from the AST now: the
        // same records as the parser, with no duplicate from the heuristics.
        {
            TempDirGuard ctmp("code-intel-c");
            write_text(ctmp.dir / "native" / "sample.c",
                "#include <stdio.h>\n"
                "\n"
                "struct point { int x; int y; };\n"
                "\n"
                "static int add(int a, int b) {\n"
                "    return a + b;\n"
                "}\n"
                "\n"
                "int main(void) {\n"
                "    printf(\"%d\\n\", add(1, 2));\n"
                "    return 0;\n"
                "}\n");
            WorkspaceIndexer cidx;
            std::string cerr;
            CHECK(cidx.open(ctmp.dir.string(), ":memory:", &cerr));
            const IndexStats cst = cidx.index_workspace();
            CHECK(cst.files_scanned == 1);
            const SymbolInfo add = one_symbol(cidx, "add");
            CHECK(add.kind == "function");
            CHECK(add.line_start == 5);
            CHECK(add.line_end == 7);
            CHECK(one_symbol(cidx, "point").kind == "struct");
            size_t add_count = 0;
            for (const auto & s : cidx.query_symbols("add")) {
                if (s.name == "add") ++add_count;
            }
            CHECK(add_count == 1); // AST or heuristics, never both
            const auto add_callers = cidx.query_callers("add");
            CHECK(!add_callers.empty());
            CHECK(add_callers[0].from_symbol == "main");
            const auto cdeps = cidx.query_dependencies("native/sample.c");
            bool saw_stdio = false;
            for (const auto & e : cdeps.outgoing) {
                if (e.edge_kind == "include" && e.to_symbol == "stdio.h") saw_stdio = true;
            }
            CHECK(saw_stdio);
        }

        // Batched workspace passes: a long pass releases the index lock
        // between batches, so a request-path reader is never blocked for the
        // whole pass, and should_stop ends the pass at a batch boundary.
        {
            TempDirGuard btmp("bee_batched_index");
            const size_t file_count = 400;
            for (size_t i = 0; i < file_count; ++i) {
                std::string content;
                for (int line = 0; line < 120; ++line) {
                    content += "def fn_" + std::to_string(i) + "_" + std::to_string(line) +
                            "(x):\n    return x + " + std::to_string(line) + "\n";
                }
                write_text(btmp.dir / ("pkg/mod_" + std::to_string(i) + ".py"), content);
            }
            WorkspaceIndexer bidx;
            std::string berr;
            CHECK(bidx.open(btmp.dir.string(), ":memory:", &berr));

            std::atomic<bool> reader_done{false};
            std::atomic<bool> pass_was_running{false};
            std::atomic<int> batch_checks{0};
            std::thread pass([&] {
                bidx.index_workspace([&] {
                    batch_checks.fetch_add(1);
                    if (reader_done.load()) {
                        pass_was_running.store(true);
                        return true;
                    }
                    return false;
                });
            });
            std::atomic<bool> reader_ok{false};
            std::thread reader([&] {
                // Let at least one batch finish so the pass is provably mid-flight;
                // 400 files span at least four batches (128 ops per batch).
                for (int i = 0; i < 300 && batch_checks.load() < 2; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                const CoverageReport cov = bidx.get_coverage();
                (void) cov;
                reader_ok.store(true);
                reader_done.store(true);
            });
            // The reader must get the lock at a batch boundary (one batch is
            // ~150 ms); waiting for the whole pass would never finish here.
            for (int i = 0; i < 600 && !reader_ok.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            CHECK(reader_ok.load());
            pass.join();
            reader.join();
            CHECK(pass_was_running.load()); // the reader got in while the pass was still working

            // The next pass completes what the stopped one left behind.
            const IndexStats full = bidx.index_workspace();
            CHECK(full.files_scanned == file_count);
            const CoverageReport done = bidx.get_coverage();
            CHECK(done.total_files == file_count);
        }

        std::cout << "PASS code-intelligence checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL code-intelligence checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
