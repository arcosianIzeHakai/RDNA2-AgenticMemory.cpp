#include "server-argument-domain.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <set>

namespace server_argument_domain {

namespace fs = std::filesystem;

namespace {

std::string to_lower_ascii(std::string value) {
    for (char & c : value) c = char(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

// The grammar emits inside a JSON string, so path text must be JSON-escaped
// before it reaches the trie (a Windows separator becomes "\\").
std::string json_escape(const std::string & value) {
    std::string out;
    out.reserve(value.size() + 8);
    for (char c : value) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
                    out += buffer;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

bool is_path_field_name(const std::string & name) {
    const std::string low = to_lower_ascii(name);
    return low == "path" || low == "file" || low == "file_path" || low == "filepath" ||
           low == "dir" || low == "directory" || low == "cwd" || low == "target" ||
           low == "source" || low == "dest" || low == "destination" || low == "output_path";
}

uint64_t fnv1a(const std::string & value) {
    uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : value) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string fnv_hex(const std::string & value) {
    char buffer[24];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(fnv1a(value)));
    return buffer;
}

// Process-wide compile cache: content-addressed, stateless, safe to share
// across conversations. Cleared when a write tool changes the tree.
struct shared_cache_state {
    std::mutex mutex;
    std::map<std::string, std::string> entries; // key -> GBNF rule text
    std::deque<std::string> order;
    diagnostics diag;
    static constexpr size_t max_entries = 16;
};

shared_cache_state & shared_cache() {
    static shared_cache_state state;
    return state;
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

json diagnostics::to_json() const {
    return {
        {"domain_resolution_failures", domain_resolution_failures},
        {"trie_truncations", trie_truncations},
        {"grammar_cache_hits", grammar_cache_hits},
        {"grammar_cache_misses", grammar_cache_misses},
        {"grammar_timeout_fallbacks", grammar_timeout_fallbacks},
        {"last_grammar_compilation_ms", last_grammar_compilation_ms},
    };
}

property_domain resolve_property(const std::string & tool_name,
        const std::string & property_name, const json & schema, const config & cfg) {
    (void) tool_name;
    property_domain out;
    if (!schema.is_object()) return out;

    const std::string annotated = schema.value("x-rdna-domain", std::string());
    if (annotated == "filesystem_path" || annotated == "live_enum") {
        out.annotated = true;
        if (annotated == "filesystem_path") {
            out.kind = domain_kind::filesystem_path;
            const std::string mode = schema.value("x-rdna-mode", std::string("read"));
            out.mode = mode == "write" ? path_mode::write
                    : mode == "readwrite" ? path_mode::readwrite : path_mode::read;
        } else {
            out.kind = domain_kind::live_enum;
            out.enum_source = schema.value("x-rdna-enum-source", std::string());
        }
        return out;
    }

    if (cfg.heuristic_mode == "off") return out;
    // Conservative client heuristic: constrain the directory part only. It
    // must never break a client write tool by forbidding a new filename.
    if (schema.value("type", std::string()) == "string" && is_path_field_name(property_name)) {
        out.kind = domain_kind::filesystem_path;
        out.mode = path_mode::write;
        out.annotated = false;
    }
    return out;
}

path_listing list_paths(const std::string & root, path_mode mode, const config & cfg) {
    path_listing out;
    if (root.empty()) {
        out.error = "no filesystem root";
        return out;
    }
    std::error_code ec;
    fs::path base = fs::absolute(fs::u8path(root), ec).lexically_normal();
    if (ec || !fs::is_directory(base, ec)) {
        out.error = "filesystem root is not a directory: " + root;
        return out;
    }
    const std::string base_text = base.u8string();
    const std::string separator(1, fs::path::preferred_separator);

    struct pending {
        fs::path dir;
        size_t depth;
    };
    std::deque<pending> queue{pending{base, 0}};
    std::set<std::string> seen;
    const size_t cap = cfg.trie_entry_cap;
    // A read tool can only name something that exists. A write tool may create
    // one new filename inside a listed directory, so only write/readwrite get
    // the free-form filename tail after a directory prefix.
    const bool allow_new_names = mode != path_mode::read;

    while (!queue.empty()) {
        const auto item = queue.front();
        queue.pop_front();
        fs::directory_iterator it(item.dir, ec);
        if (ec) {
            ec.clear();
            continue;
        }
        for (const auto & entry : it) {
            if (out.scanned >= cap) {
                out.truncated = true;
                break;
            }
            ++out.scanned;
            const std::string name = entry.path().filename().u8string();
            if (name == ".git" || name == ".hg" || name == ".svn") continue;
            std::error_code entry_ec;
            // Reject symlinks that resolve outside the root: the trie must not
            // advertise paths the sandbox would refuse anyway.
            const auto canonical = fs::weakly_canonical(entry.path(), entry_ec);
            if (entry_ec) {
                entry_ec.clear();
            } else {
                const auto base_canonical = fs::weakly_canonical(base, entry_ec);
                if (!entry_ec && canonical.u8string().rfind(base_canonical.u8string(), 0) != 0) continue;
            }
            const bool directory = entry.is_directory(entry_ec);
            if (entry_ec) {
                entry_ec.clear();
                continue;
            }
            fs::path relative = entry.path().lexically_relative(base);
            const std::string relative_text = relative.u8string();
            if (relative_text.empty()) continue;
            const std::string absolute_text = (base / relative).u8string();

            for (const std::string & text : {relative_text, absolute_text}) {
                if (!seen.insert(text).second) continue;
                out.exact.push_back(json_escape(text));
            }
            if (directory) {
                if (item.depth + 1 <= cfg.trie_depth_cap) queue.push_back(pending{entry.path(), item.depth + 1});
                if (allow_new_names) {
                    for (const std::string & text : {relative_text, absolute_text}) {
                        const std::string prefix = text + separator;
                        if (seen.insert(prefix).second) out.open_dirs.push_back(json_escape(prefix));
                    }
                }
            }
        }
        if (out.scanned >= cap) break;
    }
    // Truncation never degrades to unconstrained: every emitted entry is a
    // real path, so the trie stays a subset of the filesystem even when it is
    // incomplete. The diagnostic counter records the truncation.
    return out;
}

enum_listing resolve_enum(const std::string & source, const enum_resolver & resolver, size_t max_values) {
    enum_listing out;
    if (!resolver) {
        out.error = "no enum resolver";
        return out;
    }
    std::sort(out.values.begin(), out.values.end());
    auto raw = resolver(source, out.error);
    if (!out.error.empty()) return out;
    std::sort(raw.begin(), raw.end());
    raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
    if (raw.size() > max_values) {
        out.truncated = true;
        raw.resize(max_values);
    }
    for (const auto & value : raw) out.values.push_back(json_escape(value));
    return out;
}

resolver::resolver(config cfg, enum_resolver enums) : cfg_(std::move(cfg)), enums_(std::move(enums)) {}

resolver::~resolver() = default;

void resolver::set_root(const std::string & root) {
    std::lock_guard<std::mutex> lock(mutex_);
    root_ = root;
    dir_cache_.clear();
}

const std::string & resolver::root() const {
    return root_;
}

void resolver::invalidate() {
    std::lock_guard<std::mutex> lock(mutex_);
    dir_cache_.clear();
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> shared_lock(shared.mutex);
    shared.entries.clear();
    shared.order.clear();
}

resolved_domain resolver::resolve(const std::string & tool_name,
        const std::string & property_name, const json & schema) {
    std::lock_guard<std::mutex> lock(mutex_);
    resolved_domain out;
    out.compile_budget_ms = cfg_.compile_budget_ms;
    out.grammar_node_cap = cfg_.grammar_node_cap;
    if (!cfg_.enabled) {
        out.diagnostic = "disabled";
        return out;
    }
    const auto domain = resolve_property(tool_name, property_name, schema, cfg_);
    if (domain.kind == domain_kind::none) return out;
    out.kind = domain.kind;

    if (domain.kind == domain_kind::filesystem_path) {
        const std::string listing_key = root_ + "|" + std::to_string(static_cast<int>(domain.mode));
        path_listing listing;
        const auto cached = dir_cache_.find(listing_key);
        if (cached != dir_cache_.end()) {
            // the listing text is the signature; re-list only on invalidation
            listing.exact = json::parse(cached->second).value("exact", std::vector<std::string>());
            listing.open_dirs = json::parse(cached->second).value("open", std::vector<std::string>());
        } else {
            listing = list_paths(root_, domain.mode, cfg_);
            if (!listing.error.empty()) {
                auto & shared = shared_cache();
                std::lock_guard<std::mutex> shared_lock(shared.mutex);
                ++shared.diag.domain_resolution_failures;
                out.diagnostic = listing.error;
                return out;
            }
            dir_cache_[listing_key] = json{{"exact", listing.exact}, {"open", listing.open_dirs}}.dump();
            if (listing.truncated) {
                auto & shared = shared_cache();
                std::lock_guard<std::mutex> shared_lock(shared.mutex);
                ++shared.diag.trie_truncations;
            }
        }
        out.exact_paths = std::move(listing.exact);
        out.open_dirs = std::move(listing.open_dirs);
        out.constrained = !out.exact_paths.empty() || !out.open_dirs.empty();
    } else {
        const auto listing = resolve_enum(domain.enum_source, enums_, 256);
        if (!listing.error.empty() || listing.truncated) {
            auto & shared = shared_cache();
            std::lock_guard<std::mutex> shared_lock(shared.mutex);
            ++shared.diag.domain_resolution_failures;
            out.diagnostic = listing.error.empty() ? "enum source is too large" : listing.error;
            return out;
        }
        out.enum_values = listing.values;
        out.constrained = !out.enum_values.empty();
    }
    if (!out.constrained) {
        out.diagnostic = "domain is empty";
        auto & shared = shared_cache();
        std::lock_guard<std::mutex> shared_lock(shared.mutex);
        ++shared.diag.domain_resolution_failures;
    }
    return out;
}

diagnostics resolver::diag() const {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> shared_lock(shared.mutex);
    return shared.diag;
}

void resolver::note_compilation(double elapsed_ms, bool timed_out, bool truncated) {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> shared_lock(shared.mutex);
    shared.diag.last_grammar_compilation_ms = elapsed_ms;
    if (timed_out) ++shared.diag.grammar_timeout_fallbacks;
    if (truncated) ++shared.diag.trie_truncations;
}

void resolver::note_cache(bool hit) {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> shared_lock(shared.mutex);
    if (hit) ++shared.diag.grammar_cache_hits;
    else ++shared.diag.grammar_cache_misses;
}

void reset_shared_state() {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> shared_lock(shared.mutex);
    shared.entries.clear();
    shared.order.clear();
    shared.diag = {};
}

std::string grammar_cache_key(const resolved_domain & domain, const json & schema) {
    std::string material = std::to_string(static_cast<int>(domain.kind));
    for (const auto & value : domain.exact_paths) material += "|e:" + value;
    for (const auto & value : domain.open_dirs) material += "|d:" + value;
    for (const auto & value : domain.enum_values) material += "|n:" + value;
    material += "|s:" + schema.dump();
    return fnv_hex(material);
}

bool grammar_cache_lookup(const std::string & key, std::string & grammar) {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> lock(shared.mutex);
    const auto it = shared.entries.find(key);
    if (it == shared.entries.end()) {
        ++shared.diag.grammar_cache_misses;
        return false;
    }
    grammar = it->second;
    ++shared.diag.grammar_cache_hits;
    return true;
}

void grammar_cache_store(const std::string & key, std::string grammar) {
    auto & shared = shared_cache();
    std::lock_guard<std::mutex> lock(shared.mutex);
    if (!shared.entries.emplace(key, std::move(grammar)).second) return;
    shared.order.push_back(key);
    while (shared.order.size() > shared_cache_state::max_entries) {
        shared.entries.erase(shared.order.front());
        shared.order.pop_front();
    }
}

} // namespace server_argument_domain
