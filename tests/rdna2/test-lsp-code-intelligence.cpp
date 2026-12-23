// 1182 - LSP-grade parsing: the bounded language-server client and the
// workspace-index diagnostics consumer, driven by the Python stub fixture.
#include "server-lsp-client.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using server_workspace_index::WorkspaceIndexer;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("lsp-code-intel-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        struct cleanup {
            fs::path path;
            ~cleanup() { std::error_code ec; fs::remove_all(path, ec); }
        } guard{root};
        const fs::path source = root / "sample.cpp";
        {
            std::ofstream out(source, std::ios::binary | std::ios::trunc);
            out << "int main() {\n    int x = 1\n    return x\n}\n\n// trailing\n";
        }
        WorkspaceIndexer indexer;
        std::string error;
        CHECK(indexer.open(root.u8string(), ":memory:", &error));
        CHECK(indexer.index_file("sample.cpp"));
        server_lsp::config cfg;
        cfg.command = LLAMA_TEST_PYTHON_EXECUTABLE;
        cfg.arguments = { LLAMA_TEST_LSP_STUB };
        cfg.root_path = root.u8string();
        cfg.language_id = "cpp";
        cfg.file_path = source.u8string();
        cfg.timeout_ms = 20000;
        std::string bridge_error;
        if (!server_lsp::bridge_file(indexer, cfg, bridge_error)) {
            throw std::runtime_error("first bridge failed: " + bridge_error);
        }
        ++checks;
        const auto diagnostics = indexer.get_diagnostics("sample.cpp");
        bool has_line3 = false, has_line6 = false;
        for (const auto & d : diagnostics) {
            if (d.line == 3 && d.message.find("expected ';' after expression") != std::string::npos) has_line3 = true;
            if (d.line == 6 && d.message.find("unused variable") != std::string::npos) has_line6 = true;
        }
        CHECK(has_line3 && has_line6);
        // A second run rewrites the same rows instead of duplicating them.
        CHECK(server_lsp::bridge_file(indexer, cfg, bridge_error));
        CHECK(indexer.get_diagnostics("sample.cpp").size() == diagnostics.size());
        // A missing server is a clean refusal, not a hang or a crash.
        cfg.command = "llama-not-a-real-language-server-xyz";
        CHECK(!server_lsp::bridge_file(indexer, cfg, bridge_error));
        CHECK(!bridge_error.empty());
        // Discovery, documented lookup order: an explicit override wins.
        const fs::path fake_bin = root / "fake-bin";
        fs::create_directories(fake_bin);
        {
            std::ofstream fake(fake_bin / "clangd.exe", std::ios::binary | std::ios::trunc);
            fake << "not a real server";
        }
        auto set_env = [](const char * name, const char * value) {
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            if (value && *value) {
                setenv(name, value, 1);
            } else {
                unsetenv(name);
            }
#endif
        };
        set_env("LLAMA_LSP_CLANGD", (fake_bin / "clangd.exe").string().c_str());
        server_lsp::server_info info;
        std::string reason;
        CHECK(server_lsp::find_server("cpp", {}, info, reason));
        CHECK(info.command == (fake_bin / "clangd.exe").string());
        CHECK(info.source == "env:LLAMA_LSP_CLANGD");
        CHECK(info.language_id == "cpp");
        set_env("LLAMA_LSP_CLANGD", "");
        // Without the override, PATH then the known/extra directories are used.
        CHECK(server_lsp::find_server("cpp", {fake_bin.string()}, info, reason));
        CHECK(fs::exists(info.command));
        CHECK(info.source == "path" || info.source.rfind("dir:", 0) == 0);
        // No server for an unknown language: unavailable, with the reason.
        server_lsp::server_info none;
        std::string none_reason;
        CHECK(!server_lsp::find_server("no-such-language", {}, none, none_reason));
        CHECK(none_reason.rfind("unavailable:", 0) == 0);
        // An unknown extension is unavailable too.
        server_lsp::config missing;
        std::string missing_reason;
        CHECK(!server_lsp::configure_for_file((root / "notes.xyz").string(), root.string(), {}, missing, missing_reason));
        CHECK(missing_reason.rfind("unavailable:", 0) == 0);
        // collect() reports the absence cleanly instead of failing the session.
        server_lsp::config auto_cfg;
        auto_cfg.file_path = (root / "notes.xyz").string();
        const auto auto_result = server_lsp::collect(auto_cfg);
        CHECK(!auto_result.ok);
        CHECK(auto_result.unavailable);
        CHECK(auto_result.error.rfind("unavailable:", 0) == 0);
        // The discovered command really drives a session: point the override at
        // the Python interpreter and let the stub be the "server".
        set_env("LLAMA_LSP_CLANGD", LLAMA_TEST_PYTHON_EXECUTABLE);
        server_lsp::config discovered;
        std::string discovered_reason;
        CHECK(server_lsp::configure_for_file(source.string(), root.string(), {}, discovered, discovered_reason));
        CHECK(discovered.command == LLAMA_TEST_PYTHON_EXECUTABLE);
        CHECK(discovered.language_id == "cpp");
        discovered.arguments = { LLAMA_TEST_LSP_STUB };
        discovered.timeout_ms = 20000;
        const auto discovered_result = server_lsp::collect(discovered);
        CHECK(discovered_result.ok);
        CHECK(!discovered_result.diagnostics.empty());
        set_env("LLAMA_LSP_CLANGD", "");
        // A silent server is bounded by the session deadline.
        cfg.command = LLAMA_TEST_PYTHON_EXECUTABLE;
        cfg.arguments = { LLAMA_TEST_LSP_STUB, "silent" };
        cfg.timeout_ms = 1200;
        const auto started = std::chrono::steady_clock::now();
        const auto silent = server_lsp::collect(cfg);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started).count();
        CHECK(!silent.ok);
        CHECK(!silent.error.empty());
        CHECK(elapsed < 15000);
        std::cout << "PASS lsp_code_intelligence checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL lsp_code_intelligence checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
