#include "server-argument-domain.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace server_argument_domain;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool contains(const std::vector<std::string> & values, const std::string & needle) {
    for (const auto & value : values) {
        if (value.find(needle) != std::string::npos) return true;
    }
    return false;
}

static void write_text(const fs::path & path, const std::string & text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

static std::vector<std::string> demo_enums(const std::string & source, std::string & error) {
    if (source == "features") return {"zeta", "alpha", "alpha"};
    if (source == "huge") {
        std::vector<std::string> values;
        for (int i = 0; i < 400; ++i) values.push_back("value-" + std::to_string(i));
        return values;
    }
    error = "unknown enum source: " + source;
    return {};
}

int main() {
    try {
        reset_shared_state();
        const fs::path root = fs::temp_directory_path() / "argument-domain-unit";
        fs::remove_all(root);
        write_text(root / "README.md", "readme");
        write_text(root / "src" / "main.cpp", "int main() {}");
        write_text(root / "src" / "nested" / "deep.h", "#pragma once");
        write_text(root / ".git" / "config", "[core]");

        config cfg;

        // Explicit annotations win and carry the mode.
        nlohmann::json annotated = {{"type", "string"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "write"}};
        auto domain = resolve_property("write_file", "path", annotated, cfg);
        CHECK(domain.kind == domain_kind::filesystem_path);
        CHECK(domain.mode == path_mode::write);
        CHECK(domain.annotated);

        nlohmann::json read_schema = {{"type", "string"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}};
        CHECK(resolve_property("read_file", "path", read_schema, cfg).mode == path_mode::read);

        nlohmann::json enum_schema = {{"type", "string"}, {"x-rdna-domain", "live_enum"}, {"x-rdna-enum-source", "features"}};
        domain = resolve_property("runtime_tool", "mode", enum_schema, cfg);
        CHECK(domain.kind == domain_kind::live_enum);
        CHECK(domain.enum_source == "features");

        // Unannotated client path properties get dir-prefix only, never
        // existing-paths-only (that silently breaks client write tools).
        nlohmann::json plain = {{"type", "string"}};
        domain = resolve_property("client_tool", "file_path", plain, cfg);
        CHECK(domain.kind == domain_kind::filesystem_path);
        CHECK(domain.mode == path_mode::write);
        CHECK(!domain.annotated);

        // Heuristic can be disabled, and non-path properties stay general.
        config off = cfg;
        off.heuristic_mode = "off";
        CHECK(resolve_property("client_tool", "file_path", plain, off).kind == domain_kind::none);
        CHECK(resolve_property("client_tool", "query", plain, cfg).kind == domain_kind::none);

        // Bounded listing: real entries, relative and absolute, no VCS dirs.
        auto listing = list_paths(root.u8string(), path_mode::read, cfg);
        CHECK(!listing.truncated);
        CHECK(listing.error.empty());
        CHECK(contains(listing.exact, "README.md"));
        CHECK(contains(listing.exact, "src"));
        CHECK(contains(listing.exact, root.u8string().substr(0, 3))); // absolute form present
        CHECK(!contains(listing.exact, ".git"));
        // A read tool may only name existing paths: no free-form filename tail.
        CHECK(listing.open_dirs.empty());

        // Depth cap.
        config shallow = cfg;
        shallow.trie_depth_cap = 1;
        auto shallow_listing = list_paths(root.u8string(), path_mode::read, shallow);
        CHECK(!contains(shallow_listing.exact, "deep.h"));

        // Entry cap: read mode keeps only real listed paths (never a
        // free-form tail); write mode keeps directory prefixes so a new
        // filename can still be created.
        config tiny = cfg;
        tiny.trie_entry_cap = 4;
        auto tiny_listing = list_paths(root.u8string(), path_mode::read, tiny);
        CHECK(tiny_listing.truncated);
        CHECK(!tiny_listing.exact.empty());
        CHECK(tiny_listing.open_dirs.empty());
        auto tiny_write = list_paths(root.u8string(), path_mode::write, tiny);
        CHECK(!tiny_write.open_dirs.empty());
        auto small_write = list_paths(root.u8string(), path_mode::write, cfg);
        CHECK(contains(small_write.open_dirs, "src"));

        // Missing root is an error, not an empty domain.
        auto missing = list_paths((root / "does-not-exist").u8string(), path_mode::read, cfg);
        CHECK(!missing.error.empty());

        // Live enums: deduplicated, sorted, escaped and capped.
        auto enums = resolve_enum("features", demo_enums, 8);
        CHECK(enums.error.empty());
        CHECK(enums.values.size() == 2);
        CHECK(enums.values[0] == "alpha");
        CHECK(!enums.truncated);
        auto capped = resolve_enum("huge", demo_enums, 16);
        CHECK(capped.truncated);
        CHECK(capped.values.size() == 16);
        auto unknown = resolve_enum("bogus", demo_enums, 8);
        CHECK(!unknown.error.empty());

        // Per-request resolver: listing and grammar caches.
        resolver r(cfg, demo_enums);
        r.set_root(root.u8string());
        nlohmann::json schema = {{"type", "string"}, {"x-rdna-domain", "filesystem_path"}, {"x-rdna-mode", "read"}};
        const auto first = r.resolve("read_file", "path", schema);
        CHECK(first.constrained);
        CHECK(!first.exact_paths.empty());
        CHECK(first.open_dirs.empty()); // read domain is exact-only
        const auto second = r.resolve("read_file", "path", schema);
        CHECK(second.exact_paths == first.exact_paths);

        const auto key = grammar_cache_key(first, schema);
        CHECK(key == grammar_cache_key(first, schema));
        std::string grammar;
        CHECK(!grammar_cache_lookup(key, grammar));
        grammar_cache_store(key, "domain ::= \"a\"\n");
        CHECK(grammar_cache_lookup(key, grammar));
        CHECK(grammar == "domain ::= \"a\"\n");
        r.invalidate();
        CHECK(!grammar_cache_lookup(key, grammar));

        const auto diag = r.diag();
        CHECK(diag.grammar_cache_misses >= 2);
        CHECK(diag.to_json().contains("grammar_cache_hits"));

        fs::remove_all(root);
        std::cout << "PASS argument_domain checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL argument_domain checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
