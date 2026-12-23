#pragma once
// 1133 - Argument-domain constraints.
//
// Tool arguments are constrained to domains that actually exist: path
// arguments to a trie of the real filesystem and enum arguments to live
// runtime state, so structurally invalid arguments cannot be sampled.
//
// The constraint is a generation hint, never an authority. Execution-time
// verification (path allow-listing, permissions, destructive-action gating -
// the broker's job) remains the security boundary. The trie only narrows what
// the model can write.

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_argument_domain {

using json = nlohmann::json;

enum class domain_kind {
    none,
    filesystem_path,
    live_enum,
};

enum class path_mode {
    read,
    write,
    readwrite,
};

struct config {
    bool enabled = true;
    size_t trie_entry_cap = 4096;
    size_t trie_depth_cap = 8;
    size_t grammar_node_cap = 200000;
    int64_t compile_budget_ms = 150;
    std::string heuristic_mode = "dir_prefix_only"; // off | dir_prefix_only
};

struct property_domain {
    domain_kind kind = domain_kind::none;
    path_mode mode = path_mode::read;
    std::string enum_source;
    bool annotated = false; // explicit schema annotation, not a name heuristic
};

// Explicit annotation wins over the heuristic. Unannotated client path-like
// arguments get the directory-prefix form (never existing-paths-only, which
// would silently break client write tools).
property_domain resolve_property(const std::string & tool_name,
        const std::string & property_name, const json & schema, const config & cfg);

struct path_listing {
    std::vector<std::string> exact;     // JSON-escaped existing paths
    std::vector<std::string> open_dirs; // JSON-escaped directory prefixes, trailing separator
    bool truncated = false;
    uint64_t scanned = 0;
    std::string error;
};

// Bounded recursive listing of `root`. Entries are emitted relative to the
// root and in absolute form. Symlinks that resolve outside the root are
// rejected. VCS directories are skipped.
path_listing list_paths(const std::string & root, path_mode mode, const config & cfg);

// Live enum values for one source. Injected so tests need no runtime.
using enum_resolver = std::function<std::vector<std::string>(const std::string & source, std::string & error)>;

struct enum_listing {
    std::vector<std::string> values; // JSON-escaped
    bool truncated = false;
    std::string error;
};

enum_listing resolve_enum(const std::string & source, const enum_resolver & resolver, size_t max_values);

struct diagnostics {
    uint64_t domain_resolution_failures = 0;
    uint64_t trie_truncations = 0;
    uint64_t grammar_cache_hits = 0;
    uint64_t grammar_cache_misses = 0;
    uint64_t grammar_timeout_fallbacks = 0;
    double last_grammar_compilation_ms = 0.0;

    json to_json() const;
};

struct resolved_domain {
    domain_kind kind = domain_kind::none;
    std::vector<std::string> exact_paths;
    std::vector<std::string> open_dirs;
    std::vector<std::string> enum_values;
    bool constrained = false;
    int64_t compile_budget_ms = 150;
    size_t grammar_node_cap = 200000;
    std::string diagnostic;
};

// Per-request resolver. It owns the filesystem root, the live enum sources
// and a small compile cache keyed by the resolved content, so a workspace with
// many concurrent chats shares one compiled grammar until a file changes.
class resolver {
public:
    resolver(config cfg, enum_resolver enums);
    ~resolver();
    resolver(const resolver &) = delete;
    resolver & operator=(const resolver &) = delete;

    // Quality hint: where the client is working. Not a security boundary.
    void set_root(const std::string & root);
    const std::string & root() const;

    resolved_domain resolve(const std::string & tool_name,
            const std::string & property_name, const json & schema);

    diagnostics diag() const;
    // After a write tool executes: the next resolution re-lists the tree.
    void invalidate();
    void note_compilation(double elapsed_ms, bool timed_out, bool truncated);
    void note_cache(bool hit);

private:
    config cfg_;
    enum_resolver enums_;
    mutable std::mutex mutex_;
    std::string root_;
    std::map<std::string, std::string> dir_cache_; // root|mode -> cached listing text
    diagnostics diag_;
};

// Grammar compile cache: content-addressed by the resolved domain and the
// schema, shared across conversations because the grammar is stateless.
std::string grammar_cache_key(const resolved_domain & domain, const json & schema);
bool grammar_cache_lookup(const std::string & key, std::string & grammar);
void grammar_cache_store(const std::string & key, std::string grammar);
// Test/reset hook: clears the shared compile cache and diagnostics.
void reset_shared_state();

} // namespace server_argument_domain
