#include "../../tools/server/server-os-ipc.h"
#include "../../tools/server/server-workspace-index.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
using namespace server_os_ipc;

namespace {

void require(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "ASSERTION FAILED: " << msg << "\n";
        std::abort();
    }
}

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

void write_text(const fs::path & p, const std::string & content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(ofs), "write_text open failed");
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    require(static_cast<bool>(ofs), "write_text flush failed");
}

// WASM binary builder helpers for authentic compiled WASM test modules
void push_uleb(std::vector<uint8_t> & out, uint32_t v) {
    do {
        uint8_t b = static_cast<uint8_t>(v & 0x7fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        out.push_back(b);
    } while (v != 0);
}

void push_sleb(std::vector<uint8_t> & out, int32_t v) {
    bool more = true;
    while (more) {
        uint8_t b = static_cast<uint8_t>(v & 0x7fu);
        v >>= 7;
        bool sign = (b & 0x40u) != 0;
        if ((v == 0 && !sign) || (v == -1 && sign)) {
            more = false;
        } else {
            b |= 0x80u;
        }
        out.push_back(b);
    }
}

void push_str(std::vector<uint8_t> & out, const std::string & s) {
    push_uleb(out, static_cast<uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

void push_section(std::vector<uint8_t> & wasm, uint8_t id, const std::vector<uint8_t> & body) {
    wasm.push_back(id);
    push_uleb(wasm, static_cast<uint32_t>(body.size()));
    wasm.insert(wasm.end(), body.begin(), body.end());
}

// Builds a real WASM module calling wasi_snapshot_preview1::fd_write(1, iov=8, iovcnt=1, nwritten=16)
// with data segment at 0: "ok\n" + padding + iov(ptr=0, len=3) at offset 8.
std::vector<uint8_t> build_wasi_ok_wasm(int32_t fd_value = 1) {
    std::vector<uint8_t> wasm = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};

    // Sec 1: Type: [0] (i32,i32,i32,i32)->(i32), [1] ()->(i32)
    {
        std::vector<uint8_t> b;
        push_uleb(b, 2);
        b.insert(b.end(), {0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f});
        b.insert(b.end(), {0x60, 0, 1, 0x7f});
        push_section(wasm, 1, b);
    }
    // Sec 2: Import wasi_snapshot_preview1::fd_write -> func 0 (type 0)
    {
        std::vector<uint8_t> b;
        push_uleb(b, 1);
        push_str(b, "wasi_snapshot_preview1");
        push_str(b, "fd_write");
        b.push_back(0x00); // func
        push_uleb(b, 0);   // type 0
        push_section(wasm, 2, b);
    }
    // Sec 3: Function: func 1 -> type 1
    {
        std::vector<uint8_t> b;
        push_uleb(b, 1);
        push_uleb(b, 1);
        push_section(wasm, 3, b);
    }
    // Sec 5: Memory: 1 page min, 1 page max
    {
        std::vector<uint8_t> b = {1, 0x01, 1, 1};
        push_section(wasm, 5, b);
    }
    // Sec 7: Export "_start" -> func 1
    {
        std::vector<uint8_t> b;
        push_uleb(b, 1);
        push_str(b, "_start");
        b.push_back(0x00);
        push_uleb(b, 1);
        push_section(wasm, 7, b);
    }
    // Sec 10: Code for func 1
    {
        std::vector<uint8_t> fn;
        push_uleb(fn, 0); // 0 locals
        fn.push_back(0x41); push_sleb(fn, fd_value); // i32.const fd
        fn.push_back(0x41); push_sleb(fn, 8);        // i32.const iovs_ptr=8
        fn.push_back(0x41); push_sleb(fn, 1);        // i32.const iovs_len=1
        fn.push_back(0x41); push_sleb(fn, 16);       // i32.const nwritten_ptr=16
        fn.push_back(0x10); push_uleb(fn, 0);        // call fd_write
        fn.push_back(0x0b);                          // end (returns errno i32)

        std::vector<uint8_t> b;
        push_uleb(b, 1);
        push_uleb(b, static_cast<uint32_t>(fn.size()));
        b.insert(b.end(), fn.begin(), fn.end());
        push_section(wasm, 10, b);
    }
    // Sec 11: Data: offset 0 -> "ok\n\0\0\0\0\0" + u32(0) + u32(3)
    {
        std::vector<uint8_t> payload = {'o', 'k', '\n', 0, 0, 0, 0, 0,
                                        0, 0, 0, 0,     // buf_ptr = 0
                                        3, 0, 0, 0};    // buf_len = 3
        std::vector<uint8_t> b;
        push_uleb(b, 1); // 1 segment
        push_uleb(b, 0); // mem 0
        b.push_back(0x41); push_sleb(b, 0); b.push_back(0x0b); // i32.const 0; end
        push_uleb(b, static_cast<uint32_t>(payload.size()));
        b.insert(b.end(), payload.begin(), payload.end());
        push_section(wasm, 11, b);
    }
    return wasm;
}

// Infinite loop WASM module to trigger fuel exhaustion trap
std::vector<uint8_t> build_infinite_loop_wasm() {
    std::vector<uint8_t> wasm = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    push_section(wasm, 1, {1, 0x60, 0, 0}); // type 0: ()->()
    push_section(wasm, 3, {1, 0});          // func 0: type 0
    {
        std::vector<uint8_t> b = {1};
        push_str(b, "spin");
        b.push_back(0x00);
        b.push_back(0x00);
        push_section(wasm, 7, b);
    }
    // loop (void) -> br 0 -> end -> end
    std::vector<uint8_t> fn = {0, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x0b};
    std::vector<uint8_t> cb = {1};
    push_uleb(cb, static_cast<uint32_t>(fn.size()));
    cb.insert(cb.end(), fn.begin(), fn.end());
    push_section(wasm, 10, cb);
    return wasm;
}

// Out-of-bounds memory access WASM module
std::vector<uint8_t> build_oob_memory_wasm() {
    std::vector<uint8_t> wasm = {0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00};
    push_section(wasm, 1, {1, 0x60, 0, 1, 0x7f}); // ()->i32
    push_section(wasm, 3, {1, 0});
    push_section(wasm, 5, {1, 0x01, 1, 1});       // 1 page (65536 bytes)
    {
        std::vector<uint8_t> b = {1};
        push_str(b, "oob");
        b.push_back(0x00);
        b.push_back(0x00);
        push_section(wasm, 7, b);
    }
    std::vector<uint8_t> fn;
    fn.push_back(0);
    fn.push_back(0x41); push_sleb(fn, 0x20000); // way beyond 65536
    fn.push_back(0x28); fn.push_back(0x02); fn.push_back(0x00); // i32.load align=2 offset=0
    fn.push_back(0x0b);
    std::vector<uint8_t> cb = {1};
    push_uleb(cb, static_cast<uint32_t>(fn.size()));
    cb.insert(cb.end(), fn.begin(), fn.end());
    push_section(wasm, 10, cb);
    return wasm;
}

void test_workspace_indexer_and_watcher() {
    std::cout << "[TEST] WorkspaceIndexer + ProactiveFileWatcher...\n";
    TempDirGuard tmp("rdna2_ws_test");

    write_text(tmp.dir / "CMakeLists.txt",
        "cmake_minimum_required(VERSION 3.16)\nproject(rdna2_sample)\nadd_library(core math_ops.cpp)\n");
    write_text(tmp.dir / "math_ops.h",
        "#pragma once\nnamespace calc {\nstruct VectorStats { int count; };\nint compute_dot_sum(int a, int b);\n}\n");
    write_text(tmp.dir / "math_ops.cpp",
        "#include \"math_ops.h\"\nnamespace calc {\nint compute_dot_sum(int a, int b) {\n    return a + b;\n}\nint caller_fn() {\n    return compute_dot_sum(3, 4);\n    const char * note = \"phantom_string_call()\"; // phantom_comment_call()\n    /* phantom_block_call() */\n}\n}\n");
    write_text(tmp.dir / "README.md",
        "# Architecture\nOverview text here.\n## Storage Engine\nUses SQLite FTS5 and mmap.\n");

    auto proj = WorkspaceIndexer::detect_project_type(tmp.dir.string());
    require(proj.primary_type == ProjectType::CMakeCpp, "detect CMake/C++ project");

    WorkspaceIndexer idx;
    std::string err;
    require(idx.open(tmp.dir.string(), ":memory:", &err), err.c_str());

    IndexStats st1 = idx.index_workspace();
    require(st1.files_scanned == 4, "scanned 4 files");
    require(st1.files_reindexed == 4, "reindexed 4 files on first pass");
    require(st1.symbols_total >= 4, "extracted symbols");

    // Second pass with no changes -> 0 reindexed
    IndexStats st2 = idx.index_workspace();
    require(st2.files_reindexed == 0 && st2.files_unchanged == 4, "incremental pass skipped unchanged files");

    // Symbols & callers & impact
    auto syms = idx.query_symbols("VectorStats");
    require(!syms.empty() && syms[0].kind == "struct", "found VectorStats struct");

    auto fns = idx.query_symbols("compute_dot_sum");
    require(!fns.empty(), "found compute_dot_sum symbol");
    require(fns[0].line_end > fns[0].line_start, "function symbol owns its body range, not just its signature line");

    auto callers = idx.query_callers("compute_dot_sum");
    require(!callers.empty() && callers[0].from_symbol == "caller_fn", "found caller_fn calling compute_dot_sum");
    require(idx.query_callers("phantom_string_call").empty(), "string literal produced a caller edge");
    require(idx.query_callers("phantom_comment_call").empty(), "line comment produced a caller edge");
    require(idx.query_callers("phantom_block_call").empty(), "block comment produced a caller edge");

    auto impact = idx.change_impact("math_ops.h");
    require(std::find(impact.impacted_files.begin(), impact.impacted_files.end(), "math_ops.cpp") != impact.impacted_files.end(),
            "change_impact(math_ops.h) includes math_ops.cpp");

    // Markdown sections
    auto secs = idx.get_markdown_sections("README.md");
    require(secs.size() == 2 && secs[0].title == "Architecture" && secs[1].depth == 2, "markdown heading tree extracted");
    require(secs[1].byte_end > secs[1].byte_start, "markdown byte range valid");

    // Per-chunk manifest, ordered ledger and verified range reads
    {
        FileManifestInfo man;
        std::string merr;
        require(idx.get_file_manifest("math_ops.cpp", man, &merr), ("manifest for math_ops.cpp: " + merr).c_str());
        require(man.chunk_count >= 1 && man.chunks.size() == man.chunk_count, "manifest chunk count mismatch");
        require(man.content_ledger_sha256.size() == 64, "manifest ledger is not a sha256");
        for (const auto & ch : man.chunks) {
            require(ch.byte_end > ch.byte_start || ch.byte_end == ch.byte_start,
                    "manifest chunk address invalid");
            require(ch.content_sha256.size() == 64 && ch.chunker_version == "chunk_v1",
                    "manifest chunk entry incomplete");
        }

        std::ifstream src(tmp.dir / "math_ops.cpp", std::ios::binary);
        src.seekg(0, std::ios::end);
        const size_t n = static_cast<size_t>(src.tellg());
        src.seekg(0);
        std::string full(n, '\0');
        if (n > 0) src.read(&full[0], std::streamsize(n));

        const auto & first = man.chunks.front();
        std::string one;
        require(idx.get_range("math_ops.cpp", first.byte_start, first.byte_end, one, &merr),
                ("first chunk range read: " + merr).c_str());
        require(one == full.substr(first.byte_start, first.byte_end - first.byte_start),
                "range read does not match the source bytes");

        std::string mid;
        require(idx.get_range("math_ops.cpp", 5, 40, mid, &merr), ("middle range read: " + merr).c_str());
        require(mid == full.substr(5, 35), "middle range read does not match the source bytes");

        require(!idx.get_range("math_ops.cpp", n + 10, n + 20, mid, &merr),
                "range beyond the manifest coverage was accepted");
    }

    // BM25 & Hybrid search + Untrusted boundary
    auto hits = idx.search_bm25("SQLite FTS5");
    require(!hits.empty() && hits[0].file_path == "README.md", "BM25 search finds README.md");
    require(hits[0].snippet.untrusted_data, "search hit flagged untrusted");
    require(hits[0].snippet.wrapped().find("UNTRUSTED_WORKSPACE_DATA") != std::string::npos, "untrusted wrapper present");

    require(idx.set_chunk_embedding(hits[0].chunk_id, {1.0f, 0.0f, 0.0f}), "set chunk embedding");
    auto hyb = idx.search_hybrid("SQLite", {1.0f, 0.0f, 0.0f}, 3);
    require(!hyb.empty() && hyb[0].cosine_score > 0.99, "hybrid search computes cosine similarity");

    auto tri_hits = idx.search_trigram_bm25("compute_dot_sum", 5);
    require(!tri_hits.empty() && tri_hits[0].file_path == "math_ops.cpp", "trigram+BM25 found exact identifier");
    auto deps = idx.query_dependencies("compute_dot_sum");
    require(!deps.incoming.empty() && deps.incoming[0].from_symbol == "caller_fn", "dependency query found caller edge");
    auto chk_ok = idx.check_hallucination("math_ops.h");
    require(chk_ok.valid && chk_ok.path_exists, "check_hallucination verified math_ops.h");
    auto chk_bad = idx.check_hallucination("math_ops_missing.h");
    require(!chk_bad.valid && !chk_bad.path_exists && !chk_bad.suggestions.empty(), "check_hallucination flagged missing path with suggestions");
    const size_t cpu_emb_added = idx.index_chunk_embeddings_cpu_only(64);
    require(cpu_emb_added == 0 && idx.embedded_chunk_count() == 1,
            "CPU-only indexing without a real encoder does not fabricate semantic vectors");

    // Repo map & Coverage ledger
    std::string rmap = idx.build_repo_map(1024);
    require(rmap.find("math_ops.cpp") != std::string::npos, "repo map contains math_ops.cpp");
    auto cov = idx.get_coverage();
    require(cov.examined_files == 4 && cov.total_files == 4 && cov.complete, "coverage ledger complete");
    require(idx.can_claim_whole_repo(), "can_claim_whole_repo true");

    // ProactiveFileWatcher + ReadDirectoryChangesW + SHA-256 no-op suppression
    ProactiveFileWatcher watcher(idx);
    std::atomic<int> cb_count{0};
    require(watcher.start({tmp.dir.string()}, [&](const std::string &, const std::string &) {
        cb_count.fetch_add(1);
    }), "start ProactiveFileWatcher");

    // No-op rewrite with identical content -> must suppress
    write_text(tmp.dir / "math_ops.h",
        "#pragma once\nnamespace calc {\nstruct VectorStats { int count; };\nint compute_dot_sum(int a, int b);\n}\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(250));

    // Real modification -> must trigger re-index and HIE block update
    write_text(tmp.dir / "math_ops.cpp",
        "#include \"math_ops.h\"\nnamespace calc {\nint compute_dot_sum(int a, int b) {\n    return a * 2 + b;\n}\nint watcher_added_fn() { return compute_dot_sum(1, 2); }\n}\n");

    for (int i = 0; i < 40 && watcher.processed_change_count() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    require(watcher.processed_change_count() >= 1, "ReadDirectoryChangesW detected real modification");
    auto updated_syms = idx.query_symbols("watcher_added_fn");
    require(!updated_syms.empty(), "watcher triggered incremental re-index");

    // Dependency-aware HIE: a changed header pulls its dependents into the
    // context block, not just the touched path.
    write_text(tmp.dir / "math_ops.h",
        "#pragma once\nnamespace calc {\nstruct VectorStats { int count; };\nint compute_dot_sum(int a, int b);\n// hie dependency probe\n}\n");
    const size_t before_probe = watcher.processed_change_count();
    for (int i = 0; i < 40 && watcher.processed_change_count() == before_probe; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::string hie = watcher.get_hie_context_block(4096);
    require(hie.find("HIE_PROJECT_STATE") != std::string::npos, "HIE context block generated");
    require(hie.find("impacted_by_dependencies:") != std::string::npos &&
            hie.find("math_ops.cpp") != std::string::npos,
            "HIE context followed dependency impact of a changed header");
    watcher.stop();

    // RlmSandbox
    RlmSandbox rlm(idx, {16, 2, 10000, 256, 2}, [](const std::string & p, const std::string & slice) {
        return "sub:" + p + ":" + std::to_string(slice.size());
    });
    auto r1 = rlm.execute_step("peek(\"math_ops.h\", 0, 128)");
    require(r1.ok && r1.output.find("VectorStats") != std::string::npos, "RLM peek");
    auto r2 = rlm.execute_step("res = grep(\"compute_dot_sum\", \"*.cpp\")");
    require(r2.ok && r2.output.find("math_ops.cpp") != std::string::npos, "RLM grep");
    auto r3 = rlm.execute_step("search(\"SQLite\", 2)");
    require(r3.ok && r3.output.find("README.md") != std::string::npos, "RLM search");
    auto r4 = rlm.execute_step("set_var(\"answer\", \"42\")");
    require(r4.ok, "RLM set_var");

    // Wall-clock and step budgets belong to one host request, not the server's
    // lifetime. A new request must get a fresh budget while retaining REPL state.
    RlmSandbox rlm_request(idx, {16, 2, 10, 256, 2}, [](const std::string & p, const std::string & slice) {
        return "request:" + p + ":" + std::to_string(slice.size());
    });
    require(rlm_request.set_var("durable", "kept").ok, "RLM request state seed");
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const auto expired_request = rlm_request.llm_query("summarize", "old call");
    require(!expired_request.ok && expired_request.budget_hit, "expired RLM request budget blocks work");
    rlm_request.begin_request();
    const auto retained_request_state = rlm_request.get_var("durable");
    require(retained_request_state.ok && retained_request_state.output == "kept",
            "new RLM request preserves conversation variables");
    const auto fresh_request = rlm_request.llm_query("summarize", "fresh call");
    require(fresh_request.ok && fresh_request.output.find("request:summarize") != std::string::npos,
            "new RLM request receives a fresh wall-clock budget");

    // Loop breaker test: identical step repeated
    auto lb1 = rlm.execute_step("symbols(\"VectorStats\")");
    require(lb1.ok, "first symbols call ok");
    auto lb2 = rlm.execute_step("symbols(\"VectorStats\")");
    require(!lb2.ok && lb2.loop_broken, "identical-step loop breaker tripped");

    // Reset and test multi-step RLM map/reduce subcall budget enforcement + completion
    rlm.reset();
    auto map_budget = rlm.execute_step("mapped = llm_map(\"summarize\", [\"chunk one\", \"chunk two\"])\nreduced = llm_reduce(\"combine\", \"mapped\")\nFINAL_VAR(\"reduced\")");
    require(!map_budget.ok && map_budget.budget_hit, "RLM subcall budget=2 should block 3rd subcall in llm_reduce");

    RlmSandbox rlm_map(idx, {16, 4, 10000, 512, 2}, [](const std::string & p, const std::string & slice) {
        return "sub:" + p + ":" + std::to_string(slice.size());
    });
    auto map_res = rlm_map.execute_step("mapped = llm_map(\"summarize\", [\"chunk one\", \"chunk two\"])\nreduced = llm_reduce(\"combine\", \"mapped\")\nFINAL_VAR(\"reduced\")");
    require(map_res.ok && map_res.finished && map_res.final_answer.find("sub:combine") != std::string::npos,
            "RLM multi-step llm_map + llm_reduce + FINAL_VAR failed");
    rlm.reset();
    require(rlm.execute_step("set_var(\"final_out\", \"done_ok\")").ok, "RLM set_var after reset");
    auto fin = rlm.execute_step("FINAL_VAR(\"final_out\")");
    require(fin.ok && fin.finished && fin.final_answer == "done_ok", "RLM FINAL_VAR");

    // Coverage accounting: a bounded read must never report whole-corpus
    // coverage, and a fully read declared set must.
    {
        RlmSandbox cov_rlm(idx, {16, 4, 10000, 512, 2}, [](const std::string & p, const std::string & slice) {
            return "sub:" + p + ":" + std::to_string(slice.size());
        });
        cov_rlm.begin_request();
        cov_rlm.set_declared_sources({"math_ops.h", "math_ops.cpp"});
        const auto partial = cov_rlm.execute_step("peek(\"math_ops.h\", 0, 32)");
        require(partial.ok, "coverage peek failed");
        const RlmCoverage cov_partial = cov_rlm.coverage();
        require(cov_partial.sources_examined == 1 && cov_partial.sources_total == 2 &&
                cov_partial.bytes_examined == 32 && cov_partial.bytes_total > cov_partial.bytes_examined &&
                !cov_partial.complete,
                "partial read reported complete coverage");
        const auto cov_json = cov_partial.to_json();
        require(cov_json.contains("complete") && cov_json.at("complete") == false,
                "coverage JSON did not carry the completeness flag");

        cov_rlm.begin_request();
        cov_rlm.set_declared_sources({"math_ops.h"});
        const size_t header_bytes = static_cast<size_t>(fs::file_size(tmp.dir / "math_ops.h"));
        const auto whole = cov_rlm.execute_step(
                "peek(\"math_ops.h\", 0, " + std::to_string(header_bytes) + ")");
        require(whole.ok, "coverage whole-file peek failed");
        const RlmCoverage cov_whole = cov_rlm.coverage();
        require(cov_whole.sources_examined == 1 && cov_whole.sources_total == 1 &&
                cov_whole.bytes_examined == header_bytes && cov_whole.bytes_total == header_bytes &&
                cov_whole.complete,
                "fully read declared source did not report complete coverage");
    }

    // SkillRegistry + Definition-of-Done
    fs::path sk_dir = tmp.dir / "skills" / "cpp_check";
    write_text(sk_dir / "SKILL.md",
        "---\nname: cpp_check\ndescription: Inspect C++ headers and symbols.\ntriggers: header, symbols, c++\n---\n# C++ Check\nDetails.\n");
    write_text(sk_dir / "manifest.json",
        R"({"allow_network": false, "allow_script_exec": false, "allowed_paths": ["notes/"]})");
    write_text(sk_dir / "notes" / "guide.txt", "skill_guide_ok");

    SkillRegistry reg;
    require(reg.discover_skills((tmp.dir / "skills").string()) == 1, "SkillRegistry discovered 1 skill");
    require(reg.build_prefix_summaries(256).find("cpp_check") != std::string::npos, "prefix summary contains skill");
    auto matched = reg.match_skills_for_interaction("Please inspect C++ symbols");
    require(!matched.empty() && matched[0] == "cpp_check", "SkillForge matched cpp_check");
    auto disclosed = reg.route_and_disclose("Please inspect C++ symbols", 2, 256);
    require(disclosed.at("disclosed").size() == 1 && disclosed.at("disclosed")[0].at("name") == "cpp_check",
            "SkillRegistry route_and_disclose did not disclose matched skill");
    reg.record_skill_outcome("cpp_check", true);

    std::string res_txt;
    require(reg.read_skill_resource("cpp_check", "notes/guide.txt", res_txt) && res_txt == "skill_guide_ok", "read allowed skill resource");
    std::string cap_err;
    require(!reg.validate_capability("cpp_check", "../math_ops.h", false, false, &cap_err), "reject traversal in skill resource");
    require(!reg.validate_capability("cpp_check", "notes/guide.txt", true, false, &cap_err), "reject disallowed network");

    std::map<std::string, std::string> dod_vars = {{"final_out", "done_ok"}};
    auto dod = SkillRegistry::evaluate_definition_of_done({
        {"d1", "math_ops.h exists", true, "file_exists", "math_ops.h", nullptr},
        {"d2", "coverage complete", true, "coverage_complete", "", nullptr},
        {"d3", "final_out set", true, "non_empty_var", "final_out", nullptr},
    }, &idx, &dod_vars);
    require(dod.all_required_passed && dod.passed_count == 3, "Definition-of-Done passed");
}

void test_shared_memory_ipc() {
    std::cout << "[TEST] SharedMemoryIpc + Fletcher-16 + sub-500us latency...\n";
    std::string tag = "TEST_" + std::to_string(GetCurrentProcessId());

    SharedMemoryIpc ipc;
    std::string err;
    require(ipc.create_or_open(tag, 65536, &err), err.c_str());

    require(ipc.start_worker([](uint16_t opcode, const std::vector<uint8_t> & req, std::vector<uint8_t> & resp) {
        if (opcode == 42) {
            resp = req;
            for (uint8_t & b : resp) b ^= 0x5Au;
            return true;
        }
        return false;
    }), "start IPC worker");

    std::vector<double> latencies;
    std::vector<uint8_t> payload = {'h', 'e', 'l', 'l', 'o', '_', 'i', 'p', 'c'};

    // Warmup + 100 measured roundtrips
    for (int i = 0; i < 105; ++i) {
        auto r = ipc.dispatch(42, payload, 1000);
        if (!(r.ok && r.crc_ok)) {
            std::cerr << "  IPC fail iter=" << i << " ok=" << r.ok << " crc_ok=" << r.crc_ok
                      << " timed_out=" << r.timed_out << " err=" << r.error << "\n";
        }
        require(r.ok && r.crc_ok, "IPC dispatch ok & crc_ok");
        require(r.payload.size() == payload.size(), "IPC payload size match");
        for (size_t k = 0; k < payload.size(); ++k) {
            require(r.payload[k] == (payload[k] ^ 0x5Au), "IPC payload echo match");
        }
        if (i >= 5) {
            latencies.push_back(r.latency_us);
        }
    }

    std::sort(latencies.begin(), latencies.end());
    double median_us = latencies[latencies.size() / 2];
    double p95_us    = latencies[(latencies.size() * 95) / 100];
    std::cout << "  SharedMemoryIpc latency: median=" << median_us << " us, p95=" << p95_us << " us\n";
    require(median_us < 500.0, "IPC median roundtrip latency < 500 us");

    // Verify Fletcher-16 tamper detection
    std::vector<uint8_t> frame = {0x32, 0x4E, 0x44, 0x52, 0x2A, 0x00, 0x01, 0x00, 0x04, 0x00, 0x00, 0x00, 't', 'e', 's', 't'};
    uint16_t c1 = SharedMemoryIpc::fletcher16(frame.data(), frame.size());
    frame[13] ^= 0x01; // flip 1 bit
    uint16_t c2 = SharedMemoryIpc::fletcher16(frame.data(), frame.size());
    require(c1 != c2, "Fletcher-16 detects single-bit tamper");

    ipc.stop_worker();
    ipc.close();
}

void test_wasm_sandbox() {
    std::cout << "[TEST] WasmSandbox (WASI fd_write, fuel trap, OOB trap)...\n";
    // 1. Valid WASI fd_write("ok\n")
    {
        WasmSandbox sb({10000, 4, 32, 4096});
        std::string err;
        require(sb.load_module(build_wasi_ok_wasm(1), &err), err.c_str());
        auto res = sb.call_export("_start");
        require(res.ok && !res.trapped, "WASM _start succeeded");
        require(res.stdout_text == "ok\n", "WASM WASI fd_write captured ok\\n");
        require(!res.results.empty() && res.results[0].v == 0, "fd_write returned ESUCCESS=0");
        std::vector<uint8_t> nw;
        require(sb.read_memory(16, 4, nw) && nw[0] == 3, "nwritten=3 written in linear memory");
    }
    // 2. Unauthorized fd=3 -> EBADF=8 (zero host filesystem access)
    {
        WasmSandbox sb({10000, 4, 32, 4096});
        require(sb.load_module(build_wasi_ok_wasm(3)), "load fd=3 module");
        auto res = sb.call_export("_start");
        require(res.ok && !res.results.empty() && res.results[0].v == 8, "fd=3 rejected with EBADF=8");
        require(res.stdout_text.empty(), "no stdout leaked on bad fd");
    }
    // 3. Infinite loop -> fuel exhaustion trap
    {
        WasmSandbox sb({200, 1, 16, 1024});
        require(sb.load_module(build_infinite_loop_wasm()), "load infinite loop module");
        auto res = sb.call_export("spin");
        require(!res.ok && res.trapped && res.trap_reason.find("fuel") != std::string::npos,
                "infinite loop trapped by fuel metering");
    }
    // 4. Out-of-bounds memory read -> trap
    {
        WasmSandbox sb({1000, 1, 16, 1024});
        require(sb.load_module(build_oob_memory_wasm()), "load OOB module");
        auto res = sb.call_export("oob");
        require(!res.ok && res.trapped && res.trap_reason.find("out of bounds") != std::string::npos,
                "out-of-bounds memory load trapped");
    }
}

void test_conpty_and_mmap_and_flywheel() {
    std::cout << "[TEST] ConPtySessionManager + MmapFilePager + TrainingFlywheel + PhysicalController...\n";
    TempDirGuard tmp("rdna2_os_test");
    fs::create_directories(tmp.dir / "sub_work");

    // 1. ConPTY persistent working directory across commands
    {
        ConPtySessionManager conpty;
        std::string err;
        std::string sid = conpty.create_session("cmd.exe", tmp.dir.string(), 120, 32, &err);
        require(!sid.empty(), err.c_str());

        auto r1 = conpty.exec_command(sid, "echo conpty_ok", "", 10000);
        if (!r1.ok || r1.output.find("conpty_ok") == std::string::npos) {
            std::cerr << "  ConPTY r1 ok=" << r1.ok << " timed_out=" << r1.timed_out
                      << " err=" << r1.error << " out=[" << r1.output << "]\n";
        }
        require(r1.ok && r1.output.find("conpty_ok") != std::string::npos, "ConPTY echo conpty_ok");

        auto r2 = conpty.exec_command(sid, "cd sub_work", "", 10000);
        require(r2.ok, "ConPTY cd sub_work");

        auto r3 = conpty.exec_command(sid, "cd", "", 10000);
        require(r3.ok && r3.output.find("sub_work") != std::string::npos, "ConPTY preserved working directory across calls");
        require(conpty.close_session(sid), "ConPTY close_session");
    }

    // 2. MmapFilePager
    {
        fs::path big_f = tmp.dir / "paged.bin";
        std::string content(131072, 'A');
        for (size_t i = 0; i < 64; ++i) {
            content[70000 + i] = static_cast<char>('0' + (i % 10));
        }
        write_text(big_f, content);

        MmapFilePager pager;
        std::string err;
        require(pager.open(big_f.string(), &err), err.c_str());
        require(pager.file_size() == content.size(), "MmapFilePager exact file size");
        auto s = pager.read_slice(70000, 64);
        require(s.ok && s.data.size() == 64 && s.sha256_hex.size() == 64, "MmapFilePager slice + sha256");
        require(std::memcmp(s.data.data(), content.data() + 70000, 64) == 0, "MmapFilePager exact bytes");
        pager.close();
    }

    // 3. TrainingFlywheel & AdaptiveCascadeRouter
    {
        fs::path sg_path = tmp.dir / "sharegpt.jsonl";
        fs::path dpo_path = tmp.dir / "dpo.jsonl";

        TrajectoryRecord bad_rec;
        bad_rec.task_id = "t0";
        bad_rec.prompt = "p";
        bad_rec.chosen_output = "c";
        bad_rec.rejected_output = "r";
        bad_rec.verified = false;
        require(!TrainingFlywheel::log_dpo(dpo_path.string(), bad_rec), "unverified DPO rejected");

        TrajectoryRecord rec;
        rec.task_id = "t1";
        rec.prompt = "Fix bug";
        rec.tool_calls = nlohmann::json::array({{{"name", "search"}, {"args", {{"q", "bug"}}}}});
        rec.tool_results = nlohmann::json::array({{{"hits", 1}}});
        rec.chosen_output = "Fixed in line 10.";
        rec.rejected_output = "Guessing.";
        rec.verified = true;

        require(TrainingFlywheel::log_sharegpt(sg_path.string(), rec), "log_sharegpt ok");
        require(TrainingFlywheel::log_dpo(dpo_path.string(), rec), "log_dpo ok");

        std::ifstream sg_in(sg_path);
        std::string sg_line;
        std::getline(sg_in, sg_line);
        auto j_sg = nlohmann::json::parse(sg_line);
        require(j_sg.contains("conversations") && j_sg["conversations"].size() == 4, "valid ShareGPT JSONL");

        std::ifstream dpo_in(dpo_path);
        std::string dpo_line;
        std::getline(dpo_in, dpo_line);
        auto j_dpo = nlohmann::json::parse(dpo_line);
        require(j_dpo["chosen"] == "Fixed in line 10." && j_dpo["rejected"] == "Guessing.", "valid DPO JSONL");

        AdaptiveCascadeRouter router;
        router.record_observation("code_edit", "fast_4b", 120.0, 0.85);
        router.record_observation("code_edit", "heavy_27b", 900.0, 0.95);
        require(router.select_tier("code_edit", 0.80, 500.0) == "fast_4b", "Cascadia selects fastest tier meeting accuracy");

        auto adv_decode = AdaptiveCascadeRouter::advise_green_llm({InferencePhase::Decode, 62.0, 8000, 16384, 90.0});
        require(adv_decode.clock_profile == "memory_bw_efficient", "GreenLLM decode phase advice");
        auto adv_hot = AdaptiveCascadeRouter::advise_green_llm({InferencePhase::Prefill, 91.0, 8000, 16384, 210.0});
        require(adv_hot.throttle_recommended, "GreenLLM thermal throttle advice");
    }

    // 4. CapabilityBroker + PhysicalController (PNG encoder, dry_run HID, graceful DXGI/UIA/Audio/CDP)
    {
        BrokerPolicy pol;
        pol.workspace_roots = {tmp.dir.string()};
        CapabilityBroker broker(pol);

        require(!broker.authorize(ActionClass::WorkspaceWrite, (tmp.dir / ".." / "escape.txt").string()).allowed,
                "broker blocks path traversal");
        require(!broker.authorize(ActionClass::NetworkLocal, "http://example.com/api").allowed,
                "broker blocks non-loopback network");
        require(!broker.authorize(ActionClass::Destructive, tmp.dir.string()).allowed,
                "broker blocks destructive action by default");
        require(broker.authorize(ActionClass::WorkspaceWrite, (tmp.dir / "ok.txt").string()).allowed,
                "broker allows workspace file");
        pol.allowed_command_prefixes = {"echo"};
        broker.set_policy(pol);
        require(broker.authorize_command(tmp.dir.string(), "echo safe").allowed,
                "authorize_command allowed allowlisted echo inside workspace");
        require(!broker.authorize_command(tmp.dir.string(), "del secret.txt").allowed,
                "authorize_command failed to reject non-allowlisted command");
        require(!broker.authorize_command(tmp.dir.string(), "echo ok && del secret.txt").allowed,
                "authorize_command failed to reject shell chaining");
        require(!broker.authorize_command((tmp.dir / ".." / "escape").string(), "echo ok").allowed,
                "authorize_command failed to reject working_dir outside workspace");

        PhysicalController phys(broker);

        // PNG encoder via miniz
        std::vector<uint8_t> rgb(16 * 16 * 3, 0x7Fu);
        std::vector<uint8_t> png;
        require(PhysicalController::encode_rgb_to_png(16, 16, rgb.data(), png), "encode_rgb_to_png ok");
        require(png.size() > 32 && png[0] == 0x89 && png[1] == 'P' && png[2] == 'N' && png[3] == 'G', "PNG signature valid");

        // HID dry_run tests
        auto hid_click = phys.inject_mouse_click(10, 10, MouseButton::Left, true);
        require(hid_click.ok && hid_click.dry_run && hid_click.events_planned_or_sent == 3, "HID dry_run click ok");
        auto hid_oob = phys.inject_mouse_move(-99999, -99999, true);
        require(!hid_oob.ok, "HID rejects out-of-bounds coordinates");
        auto hid_keys = phys.inject_key_text("abc", true);
        require(hid_keys.ok && hid_keys.events_planned_or_sent == 6, "HID dry_run key_text plans 6 events");

        // Graceful probes (must not crash whether desktop/audio/Edge present or headless)
        auto scr = phys.capture_screen_rgb();
        if (scr.ok) {
            require(!scr.rgb.empty() && scr.width > 0 && scr.height > 0, "screen capture valid RGB");
            std::cout << "  Screen capture ok via " << scr.backend << " (" << scr.width << "x" << scr.height << ")\n";
        } else {
            std::cout << "  Screen capture headless skip: " << scr.error << "\n";
        }

        auto uia = phys.capture_uia_tree(2, 16);
        std::cout << "  UIA probe: ok=" << uia.ok << ", nodes=" << uia.node_count << "\n";

        // 1180 - element lookup and pattern actions. Read-only against the
        // desktop root; skipped cleanly when no desktop session is available.
        {
            UiaElementQuery any;
            any.max_depth = 2;
            any.max_nodes = 64;
            const auto found = phys.find_uia_element(any);
            if (!found.ok) {
                std::cout << "  UIA element lookup headless skip: " << found.error << "\n";
            } else {
                require(found.found, "UIA lookup of the desktop root found nothing");
                require(found.element.is_object() && found.element.contains("control_type") &&
                        found.element.contains("control_type_name"),
                        "UIA element description carries the control type");
                std::cout << "  UIA element lookup ok: root '" << found.element.value("name", std::string())
                          << "' role=" << found.element.value("control_type_name", std::string()) << "\n";

                UiaElementQuery by_type;
                by_type.control_type = found.element.value("control_type", 0);
                by_type.max_depth = 2;
                by_type.max_nodes = 64;
                const auto typed = phys.find_uia_element(by_type);
                require(typed.ok && typed.found, "UIA lookup by control type misses the root");

                UiaElementQuery missing;
                missing.name = "rdna2-no-such-element-2c1f";
                const auto none = phys.find_uia_element(missing);
                require(none.ok && !none.found && none.error.find("no element matched") != std::string::npos,
                        "UIA lookup of an impossible name reports not found");

                // fail closed: no element means no pattern action
                const auto inv = phys.invoke_uia_element(missing);
                require(!inv.ok && inv.error.find("no element matched") != std::string::npos,
                        "UIA invoke fails closed without a target");
                const auto setv = phys.set_uia_element_value(missing, "x");
                require(!setv.ok && setv.error.find("no element matched") != std::string::npos,
                        "UIA set_value fails closed without a target");
            }

            // broker denial fails closed before UIA is touched
            BrokerPolicy deny;
            deny.allowed_actions = { ActionClass::ReadOnly };
            CapabilityBroker strict(deny);
            PhysicalController denied(strict);
            const auto refused = denied.find_uia_element(any);
            require(!refused.ok && !refused.error.empty(), "UIA lookup without the broker capability is refused");
            const auto refused_invoke = denied.invoke_uia_element(any);
            require(!refused_invoke.ok && !refused_invoke.error.empty(),
                    "UIA invoke without the broker capability is refused");
        }

        std::string aerr;
        auto devs = phys.audio_probe().enumerate_capture_devices(&aerr);
        std::cout << "  Audio capture devices found: " << devs.size() << "\n";

        std::string cdp_err;
        auto targets = phys.edge_cdp().list_targets(59999, 200, &cdp_err);
        require(targets.is_null(), "closed CDP port fails gracefully");

        std::string ws_err;
        auto cdp_trav = phys.edge_cdp().send_cdp_command("../evil", "Runtime.evaluate", {}, 9222, 200, &ws_err);
        require(cdp_trav.is_null() && ws_err.find("invalid CDP") != std::string::npos,
                "EdgeCdpClient failed to reject path traversal ws_path");
        ws_err.clear();
        auto cdp_bad = phys.edge_cdp().send_cdp_command("/devtools/page/1 user@evil", "Runtime.evaluate", {}, 9222, 200, &ws_err);
        require(cdp_bad.is_null() && ws_err.find("invalid CDP") != std::string::npos,
                "EdgeCdpClient failed to reject invalid chars in ws_path");
    }
}

void test_git_delta_parsers() {
    std::set<std::string> changed;
    std::set<std::string> deleted;

    std::string stream;
    auto tok = [&](const std::string & s) {
        stream += s;
        stream.push_back('\0');
    };

    // git diff-tree --name-status -z: modified, added, deleted, renamed.
    tok("M"); tok("src/a.cpp");
    tok("A"); tok("src/b.cpp");
    tok("D"); tok("src/old.cpp");
    tok("R100"); tok("src/from.cpp"); tok("src/to.cpp");
    require(parse_git_delta_name_status_z(stream, changed, deleted), "diff-tree parser rejected a valid stream");
    require(changed.count("src/a.cpp") && changed.count("src/b.cpp") && changed.count("src/to.cpp"),
            "diff-tree parser missed changed paths");
    require(deleted.count("src/old.cpp") && deleted.count("src/from.cpp") && !changed.count("src/old.cpp"),
            "diff-tree parser mishandled deleted/renamed paths");

    // git status --porcelain -z: one "XY path" token per entry.
    stream.clear();
    tok(" M src/mod.cpp");
    tok("?? src/new.cpp");
    tok("D  src/gone.cpp");
    tok(" D src/gone2.cpp");
    tok(" M src\\win.cpp");
    require(parse_git_status_porcelain_z(stream, changed, deleted), "porcelain parser rejected a valid stream");
    require(changed.count("src/mod.cpp") && changed.count("src/new.cpp") && changed.count("src/win.cpp"),
            "porcelain parser missed changed/untracked paths or failed to normalize separators");
    require(deleted.count("src/gone.cpp") && deleted.count("src/gone2.cpp"),
            "porcelain parser missed deleted paths");

    // Malformed streams are rejected rather than half-consumed.
    require(!parse_git_status_porcelain_z(std::string("bogus\0", 6), changed, deleted),
            "porcelain parser accepted a malformed entry");

    std::cout << "  Git delta parsers OK\n";
}

void test_uia_compact_text() {
    using nlohmann::json;
    // 1180 - the model-facing projection of the control-view tree.
    json tree = {
        {"name", "Notepad"}, {"automation_id", "MainWindow"}, {"control_type", 50032},
        {"bounding_rect", {{"left", 0}, {"top", 0}, {"right", 800}, {"bottom", 600}}},
        {"children", json::array({
            {{"name", ""}, {"automation_id", ""}, {"control_type", 50033},
             {"bounding_rect", {{"left", 0}, {"top", 0}, {"right", 800}, {"bottom", 600}}},
             {"children", json::array({
                 {{"name", "Text editor"}, {"automation_id", "15"}, {"control_type", 50004},
                  {"bounding_rect", {{"left", 10}, {"top", 40}, {"right", 410}, {"bottom", 340}}}},
                 {{"name", ""}, {"automation_id", ""}, {"control_type", 50020},
                  {"bounding_rect", {{"left", 0}, {"top", 0}, {"right", 0}, {"bottom", 0}}}},
             })}},
        })},
    };
    const std::string text = uia_tree_to_compact_text(tree);
    require(text.find("Window \"Notepad\" #MainWindow") != std::string::npos,
            "UIA compact keeps the root role, name and automation id");
    require(text.find("\n  Pane") != std::string::npos,
            "UIA compact keeps a structural container that has children");
    require(text.find("\n    Edit \"Text editor\" #15 @10,40 400x300") != std::string::npos,
            "UIA compact emits interactive bounds one level deeper");
    require(text.find("\n    Text\n") == std::string::npos,
            "UIA compact drops anonymous non-interactive leaves");
    require(text.find("Window \"Notepad\" #MainWindow @") == std::string::npos,
            "UIA compact omits bounds for non-interactive roles");

    json quoted = {{"name", "a \"quoted\"\nname"}, {"control_type", 50000},
                   {"bounding_rect", {{"left", 1}, {"top", 2}, {"right", 4}, {"bottom", 6}}}};
    require(uia_tree_to_compact_text(quoted).find("Button \"a \\\"quoted\\\" name\" @1,2 3x4") != std::string::npos,
            "UIA compact escapes quotes and flattens newlines");
    require(uia_tree_to_compact_text(json()).empty(), "UIA compact of a null tree is empty");
    require(uia_control_type_name(50004) == "Edit" && uia_control_type_name(0) == "Unknown",
            "UIA control type names map known ids and fail closed");

    json wide = {{"control_type", 50026}, {"children", json::array()}};
    for (int i = 0; i < 400; ++i) {
        wide["children"].push_back({{"name", "button number " + std::to_string(i)}, {"control_type", 50000}});
    }
    const std::string cut = uia_tree_to_compact_text(wide, 512);
    require(cut.size() <= 512, "UIA compact respects max_chars");
    require(cut.find("[uia text truncated]") != std::string::npos, "UIA compact marks truncation");
    std::cout << "  UIA compact text OK (" << text.size() << " chars, 512-byte truncation bounded)\n";
}

void test_uia_element_matcher() {
    // 1180 - the matcher shared by the live element lookup.
    UiaElementInfo info;
    info.name = "Save document";
    info.automation_id = "btnSave";
    info.control_type = 50000; // Button

    require(uia_element_matches(UiaElementQuery{}, info), "an empty query matches any element");

    UiaElementQuery sub;
    sub.name = "Save";
    require(uia_element_matches(sub, info), "substring name matches");
    sub.name = "Cancel";
    require(!uia_element_matches(sub, info), "wrong name does not match");

    UiaElementQuery exact;
    exact.name = "Save";
    exact.name_exact = true;
    require(!uia_element_matches(exact, info), "exact name requires the full name");
    exact.name = "Save document";
    require(uia_element_matches(exact, info), "exact name matches the full name");

    UiaElementQuery aid;
    aid.automation_id = "btnSave";
    require(uia_element_matches(aid, info), "automation id matches");
    aid.automation_id = "btnCancel";
    require(!uia_element_matches(aid, info), "wrong automation id does not match");

    UiaElementQuery type;
    type.control_type = 50000;
    require(uia_element_matches(type, info), "control type matches");
    type.control_type = 50004; // Edit
    require(!uia_element_matches(type, info), "wrong control type does not match");

    UiaElementQuery combined;
    combined.name = "Save";
    combined.control_type = 50000;
    combined.automation_id = "btnSave";
    require(uia_element_matches(combined, info), "all fields combine");
    combined.automation_id = "other";
    require(!uia_element_matches(combined, info), "one mismatching field rejects");

    std::cout << "  UIA element matcher OK\n";
}

void test_html_to_markdown() {
    // 1181 - DOM HTML projected to token-efficient markdown.
    const std::string page =
            "<html><head><title>t</title><style>body{color:red}</style>"
            "<script>steal()</script></head><body>"
            "<h1>Docs &amp; Notes</h1>"
            "<p>Hello <b>world</b> <a href=\"https://example.test/a?b=1\">link</a>.</p>"
            "<ul><li>one</li><li>two<ul><li>nested</li></ul></li></ul>"
            "<pre>  keep\n    spacing</pre>"
            "<table><tr><td>a</td><td>b</td></tr></table>"
            "<img alt=\"pic\" src=\"p.png\">"
            "<div>&lt;tag&gt; &nbsp; end</div>"
            "</body></html>";
    const std::string md = html_to_markdown(page);
    require(md.find("# Docs & Notes") != std::string::npos, "markdown heading with decoded entities");
    require(md.find("steal()") == std::string::npos && md.find("color:red") == std::string::npos,
            "markdown dropped script/style bodies");
    require(md.find("Hello **world** [link](https://example.test/a?b=1).") != std::string::npos,
            "markdown bold and link projection");
    require(md.find("- one") != std::string::npos && md.find("- two") != std::string::npos &&
            md.find("  - nested") != std::string::npos, "markdown list nesting");
    require(md.find("```\n  keep\n    spacing\n```") != std::string::npos, "markdown pre keeps whitespace");
    require(md.find("| a") != std::string::npos && md.find("| b") != std::string::npos, "markdown table cells");
    require(md.find("![pic](p.png)") != std::string::npos, "markdown image alt/src");
    require(md.find("<tag> end") != std::string::npos, "markdown decoded text entities");
    require(html_to_markdown(page, 64).size() <= 64, "markdown respects max_chars");
    require(html_to_markdown(page, 64).find("[dom truncated]") != std::string::npos,
            "markdown marks truncation");
    require(html_to_markdown("").empty(), "markdown of empty html is empty");
    std::cout << "  HTML->markdown OK (" << page.size() << " html bytes -> " << md.size() << " md bytes, "
              << (page.size() ? 100.0 * static_cast<double>(md.size()) / static_cast<double>(page.size()) : 0.0)
              << "% retained)\n";
}

} // namespace

int main() {
    test_workspace_indexer_and_watcher();
    test_git_delta_parsers();
    test_shared_memory_ipc();
    test_wasm_sandbox();
    test_conpty_and_mmap_and_flywheel();
    test_uia_compact_text();
    test_uia_element_matcher();
    test_html_to_markdown();
    std::cout << "ALL TESTS PASSED\n";
    return 0;
}
