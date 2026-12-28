#include "server-memory-archive.h"
#include "server-archive-blob-lease.h"

#include "hash/hash.h"
#include "llama-storage-stream.h"
#include "miniz.h"
#include "server-archive-text-range.h"
#include "server-archive-text-stream.h"
#include "server-file-clone.h"
#include "sqlite3.h"
#include "ggml.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <random>
#include <stdexcept>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#    define NOMINMAX
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace server_memory_archive {
namespace fs = std::filesystem;

namespace {

constexpr uint64_t default_quota_bytes                    = 0ull; // 0 = unlimited
constexpr uint64_t default_reserve_bytes                  = 0ull; // 0 = disabled
constexpr uint64_t max_payload_bytes                      = 0ull; // 0 = unlimited (SQLite still uses INT_MAX)
constexpr char     temporary_storage_unavailable_prefix[] = "memory archive storage temporarily unavailable:";

// Overflow-safe 64-bit equivalent of mz_deflateBound(NULL, source_len).
// On Windows, mz_ulong is 32-bit and (source_len * 110) / 100 wraps above ~39 MiB.
uint64_t compress_bound_u64(uint64_t source_len) noexcept {
    constexpr uint64_t k_max = std::numeric_limits<uint64_t>::max();
    const uint64_t extra_a = source_len / 10 + (source_len % 10 != 0 ? 1 : 0);
    const uint64_t a = (source_len > k_max - 128 || source_len + 128 > k_max - extra_a)
            ? k_max : 128 + source_len + extra_a;
    const uint64_t blocks = source_len / (31 * 1024) + 1;
    const uint64_t extra_b = blocks > k_max / 5 ? k_max : blocks * 5;
    const uint64_t b = (source_len > k_max - 128 || source_len + 128 > k_max - extra_b)
            ? k_max : 128 + source_len + extra_b;
    return std::max(a, b);
}

bool has_prefix(const char * value, const char * prefix) noexcept {
    return value && std::strncmp(value, prefix, std::strlen(prefix)) == 0;
}

std::string temporary_storage_unavailable(const std::exception & error) {
    if (has_prefix(error.what(), temporary_storage_unavailable_prefix)) {
        return error.what();
    }
    return std::string(temporary_storage_unavailable_prefix) + " " + error.what();
}

// Admission refusals name the requester and the held budget so a receipt can
// distinguish transient contention (an SSD state save owns the workspace for
// about a second) from a leaked ticket.
std::string workspace_denial(const char * purpose, uint64_t bytes) {
    const auto stats = llama_storage::shared_workspace().snapshot();
    std::ostringstream text;
    text << purpose << ": " << bytes << " bytes requested, " << stats.reserved_bytes << " of "
         << stats.limit_bytes << " held (peak " << stats.peak_reserved_bytes << ')';
    return text.str();
}
#if defined(LLAMA_MEMORY_ARCHIVE_TESTING)
std::atomic<bool> archive_quota_walk_test_failure{ false };
#endif

std::string env_value(const char * name) {
    const char * value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

uint64_t env_u64(const char * name, uint64_t fallback) {
    const auto text = env_value(name);
    if (text.empty()) {
        return fallback;
    }
    char *     end   = nullptr;
    const auto value = std::strtoull(text.c_str(), &end, 10);
    return end != text.c_str() && *end == '\0' ? static_cast<uint64_t>(value) : fallback;
}

fs::path default_root() {
    const auto explicit_root = env_value("LLAMA_MEMORY_ARCHIVE_DIR");
    if (!explicit_root.empty()) {
        return fs::u8path(explicit_root);
    }

    const auto llama_cache = env_value("LLAMA_CACHE");
    if (!llama_cache.empty()) {
        return fs::u8path(llama_cache) / "memory-archive";
    }

#if defined(_WIN32)
    auto base = env_value("LOCALAPPDATA");
    if (base.empty()) {
        base = env_value("USERPROFILE");
    }
    if (base.empty()) {
        throw std::runtime_error("memory archive needs LLAMA_MEMORY_ARCHIVE_DIR or LOCALAPPDATA");
    }
    return fs::u8path(base) / "llama.cpp" / "memory-archive";
#elif defined(__APPLE__)
    auto base = env_value("HOME");
    if (base.empty()) {
        throw std::runtime_error("memory archive needs LLAMA_MEMORY_ARCHIVE_DIR or HOME");
    }
    return fs::u8path(base) / "Library" / "Caches" / "llama.cpp" / "memory-archive";
#else
    auto base = env_value("XDG_CACHE_HOME");
    if (base.empty()) {
        base = env_value("HOME");
        if (base.empty()) {
            throw std::runtime_error("memory archive needs LLAMA_MEMORY_ARCHIVE_DIR, XDG_CACHE_HOME or HOME");
        }
        return fs::u8path(base) / ".cache" / "llama.cpp" / "memory-archive";
    }
    return fs::u8path(base) / "llama.cpp" / "memory-archive";
#endif
}

std::string digest(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

std::string digest(const void * value, size_t size) {
    return hash_sha256_hex(value, size);
}

std::string now_ms() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

std::string anonymous_branch_nonce() {
    static std::atomic<uint64_t> counter{ 0 };
    const auto                   thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
    return now_ms() + ":" + std::to_string(thread) + ":" +
           std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

bool valid_identity_part(const std::string & value, size_t max_bytes) {
    if (value.empty() || value.size() > max_bytes) {
        return false;
    }
    for (const unsigned char c : value) {
        if (c < 0x21 || c == 0x7f) {
            return false;
        }
    }
    return true;
}

std::string header_value(const std::map<std::string, std::string> & headers, const std::string & key) {
    for (const auto & item : headers) {
        if (item.first.size() != key.size()) {
            continue;
        }
        bool equal = true;
        for (size_t i = 0; i < key.size(); ++i) {
            unsigned char c = static_cast<unsigned char>(item.first[i]);
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<unsigned char>(c + ('a' - 'A'));
            }
            if (c != static_cast<unsigned char>(key[i])) {
                equal = false;
                break;
            }
        }
        if (equal) {
            return item.second;
        }
    }
    return {};
}

std::string json_string(const json & object, const char * key) {
    if (!object.is_object() || !object.contains(key) || !object.at(key).is_string()) {
        return {};
    }
    return object.at(key).get<std::string>();
}

std::string status_for(const json & message) {
    if (!message.is_object()) {
        return "unknown";
    }
    if (message.contains("isError") && message.at("isError").is_boolean()) {
        return message.at("isError").get<bool>() ? "failure" : "success";
    }
    if (message.contains("error") && !message.at("error").is_null() && message.at("error") != false) {
        return "failure";
    }
    return "unknown";
}

void append_strings(const json & value, std::string & output, size_t max_bytes, const std::string & key = {}) {
    if (output.size() >= max_bytes) {
        return;
    }
    if (value.is_string()) {
        // Do not index image/audio payloads, base64, or data URLs as searchable prose.
        if (key == "data" || key == "image_url" || key == "audio" || key == "video" || key == "base64") {
            return;
        }
        const auto text = value.get<std::string>();
        if (text.rfind("data:", 0) == 0) {
            return;
        }
        const size_t take = std::min(max_bytes - output.size(), text.size());
        output.append(text.data(), take);
        if (output.size() < max_bytes) {
            output.push_back('\n');
        }
    } else if (value.is_array()) {
        for (const auto & child : value) {
            append_strings(child, output, max_bytes);
        }
    } else if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (it.key() == "data" || it.key() == "image_url" || it.key() == "audio" || it.key() == "video" ||
                it.key() == "base64") {
                continue;
            }
            append_strings(it.value(), output, max_bytes, it.key());
        }
    }
}

// Only the process atomically creating a previously absent database can
// automatically declare the current-reader deployment epoch. An existing
// database, including an empty one left by interrupted initialization, never
// receives this declaration implicitly.
bool create_fresh_archive_database(const fs::path & path) {
#if defined(_WIN32)
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_NEW,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        CloseHandle(file);
        return true;
    }
    const DWORD error = GetLastError();
    if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) return false;
#else
    const int file = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (file >= 0) {
        ::close(file);
        return true;
    }
    if (errno == EEXIST) return false;
#endif
    throw std::runtime_error("memory archive database exclusive creation failed");
}

struct sqlite_db {
    // Declare before handle: the lease spans construction and SQLite close,
    // including WAL snapshots whose blob path has not yet been opened.
    std::unique_ptr<archive_blob_lease> blob_lease;
    sqlite3 * handle = nullptr;

    explicit sqlite_db(const fs::path & path, const archive_blob_lease * exclusive = nullptr) {
        if (exclusive) {
            if (!exclusive->owns_exclusive(path.parent_path())) {
                throw std::runtime_error("memory archive exclusive reader lease belongs to another profile");
            }
        } else {
            blob_lease = std::make_unique<archive_blob_lease>(path.parent_path());
        }
        const bool fresh_database = create_fresh_archive_database(path);
        const auto filename = path.u8string();
        const int  code     = sqlite3_open_v2(filename.c_str(), &handle,
                                              SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr);
        if (code != SQLITE_OK) {
            const std::string detail = handle ? sqlite3_errmsg(handle) : "allocation failed";
            if (handle) {
                sqlite3_close(handle);
            }
            handle = nullptr;
            throw std::runtime_error("memory archive database open failed: " + detail);
        }
        sqlite3_busy_timeout(handle, 30000);
        execute("PRAGMA journal_mode=WAL");
        execute("PRAGMA synchronous=FULL");
        execute("PRAGMA foreign_keys=ON");
        execute("PRAGMA trusted_schema=OFF");
        sqlite3_limit(handle, SQLITE_LIMIT_LENGTH, max_payload_bytes > 0 ? static_cast<int>(max_payload_bytes) : std::numeric_limits<int>::max());
        execute(
            "CREATE TABLE IF NOT EXISTS branches ("
            "conversation_id TEXT NOT NULL, branch_id TEXT NOT NULL, parent_branch_id TEXT, fork_seq INTEGER NOT NULL "
            "DEFAULT 0, created_ms INTEGER NOT NULL, last_active_ms INTEGER NOT NULL DEFAULT 0, source_revision "
            "INTEGER NOT NULL DEFAULT 0,"
            "PRIMARY KEY(conversation_id,branch_id))");
        execute(
            "CREATE TABLE IF NOT EXISTS profile_meta ("
            "key TEXT PRIMARY KEY, value INTEGER NOT NULL)");
        bool           has_last_active = false;
        sqlite3_stmt * branch_columns  = nullptr;
        if (sqlite3_prepare_v2(handle, "PRAGMA table_info(branches)", -1, &branch_columns, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive branch schema inspection failed");
        }
        while (sqlite3_step(branch_columns) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(branch_columns, 1);
            if (name && std::string(reinterpret_cast<const char *>(name)) == "last_active_ms") {
                has_last_active = true;
                break;
            }
        }
        sqlite3_finalize(branch_columns);
        if (!has_last_active) {
            execute("ALTER TABLE branches ADD COLUMN last_active_ms INTEGER NOT NULL DEFAULT 0");
        }
        execute(
            "CREATE TABLE IF NOT EXISTS blobs ("
            "sha256 TEXT PRIMARY KEY, relative_path TEXT NOT NULL, raw_bytes INTEGER NOT NULL, compressed_bytes "
            "INTEGER NOT NULL)");
        // Additive, lazy metadata evolution. Existing ordinary-SHA IDs and
        // legacy deflate files are neither renamed nor rewritten.
        bool           has_storage_format = false, has_storage_metadata = false;
        sqlite3_stmt * blob_columns = nullptr;
        if (sqlite3_prepare_v2(handle, "PRAGMA table_info(blobs)", -1, &blob_columns, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive blob schema inspection failed");
        }
        while (sqlite3_step(blob_columns) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(blob_columns, 1);
            if (!name) {
                continue;
            }
            const std::string column(reinterpret_cast<const char *>(name));
            has_storage_format |= column == "storage_format";
            has_storage_metadata |= column == "storage_metadata";
        }
        sqlite3_finalize(blob_columns);
        blob_columns = nullptr;
        if (!has_storage_format || !has_storage_metadata) {
            // Serialize first-use upgrades, then recheck after obtaining the
            // lock. Concurrent readers must not race duplicate ALTERs.
            execute("BEGIN IMMEDIATE");
            try {
                has_storage_format   = false;
                has_storage_metadata = false;
                if (sqlite3_prepare_v2(handle, "PRAGMA table_info(blobs)", -1, &blob_columns, nullptr) != SQLITE_OK) {
                    throw std::runtime_error("memory archive locked blob schema inspection failed");
                }
                while (sqlite3_step(blob_columns) == SQLITE_ROW) {
                    const auto * name = sqlite3_column_text(blob_columns, 1);
                    if (!name) {
                        continue;
                    }
                    const std::string column(reinterpret_cast<const char *>(name));
                    has_storage_format |= column == "storage_format";
                    has_storage_metadata |= column == "storage_metadata";
                }
                sqlite3_finalize(blob_columns);
                blob_columns = nullptr;
                if (!has_storage_format) {
                    execute("ALTER TABLE blobs ADD COLUMN storage_format INTEGER NOT NULL DEFAULT 0");
                }
                if (!has_storage_metadata) {
                    execute("ALTER TABLE blobs ADD COLUMN storage_metadata TEXT NOT NULL DEFAULT ''");
                }
                execute("COMMIT");
            } catch (...) {
                if (blob_columns) {
                    sqlite3_finalize(blob_columns);
                }
                try {
                    execute("ROLLBACK");
                } catch (...) {
                }
                throw;
            }
        }
        execute(
            "CREATE TABLE IF NOT EXISTS events ("
            "source_id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, blob_sha256 TEXT NOT NULL, role TEXT NOT NULL, "
            "kind TEXT NOT NULL, status TEXT NOT NULL,"
            "text TEXT NOT NULL, created_ms INTEGER NOT NULL, payload_schema_version INTEGER NOT NULL DEFAULT 1,"
            "FOREIGN KEY(blob_sha256) REFERENCES blobs(sha256))");
        bool           has_payload_schema_version = false;
        sqlite3_stmt * columns                    = nullptr;
        if (sqlite3_prepare_v2(handle, "PRAGMA table_info(events)", -1, &columns, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive schema inspection failed");
        }
        while (sqlite3_step(columns) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(columns, 1);
            if (name && std::string(reinterpret_cast<const char *>(name)) == "payload_schema_version") {
                has_payload_schema_version = true;
                break;
            }
        }
        sqlite3_finalize(columns);
        if (!has_payload_schema_version) {
            execute("ALTER TABLE events ADD COLUMN payload_schema_version INTEGER NOT NULL DEFAULT 1");
        }
        execute(
            "CREATE TABLE IF NOT EXISTS branch_events ("
            "conversation_id TEXT NOT NULL, branch_id TEXT NOT NULL, seq INTEGER NOT NULL, source_id TEXT NOT NULL,"
            "PRIMARY KEY(conversation_id,branch_id,seq), FOREIGN KEY(conversation_id,branch_id) REFERENCES "
            "branches(conversation_id,branch_id),"
            "FOREIGN KEY(source_id) REFERENCES events(source_id))");
        execute("CREATE INDEX IF NOT EXISTS branch_events_source ON branch_events(source_id)");
        execute(
            "CREATE TABLE IF NOT EXISTS branch_archive_events ("
            "conversation_id TEXT NOT NULL, branch_id TEXT NOT NULL, source_id TEXT NOT NULL, visible_after_seq "
            "INTEGER NOT NULL DEFAULT 0,"
            "PRIMARY KEY(conversation_id,branch_id,source_id), FOREIGN KEY(conversation_id,branch_id) REFERENCES "
            "branches(conversation_id,branch_id),"
            "FOREIGN KEY(source_id) REFERENCES events(source_id))");
        bool           has_visibility_boundary = false;
        sqlite3_stmt * archive_columns         = nullptr;
        if (sqlite3_prepare_v2(handle, "PRAGMA table_info(branch_archive_events)", -1, &archive_columns, nullptr) !=
            SQLITE_OK) {
            throw std::runtime_error("memory archive lineage schema inspection failed");
        }
        while (sqlite3_step(archive_columns) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(archive_columns, 1);
            if (name && std::string(reinterpret_cast<const char *>(name)) == "visible_after_seq") {
                has_visibility_boundary = true;
                break;
            }
        }
        sqlite3_finalize(archive_columns);
        if (!has_visibility_boundary) {
            execute("ALTER TABLE branch_archive_events ADD COLUMN visible_after_seq INTEGER NOT NULL DEFAULT 0");
            // Older development archives did not record when compacted-away
            // sources became visible. Keep those records available; new writes
            // use the exact boundary below.
        }
        execute("CREATE INDEX IF NOT EXISTS branch_archive_source ON branch_archive_events(source_id)");
        // A private index manifest is a branch-local active pointer, never an
        // archive source. Appending this metadata must not change source_scan's
        // rowid frontier or source revision.
        execute(
            "CREATE TABLE IF NOT EXISTS source_index_manifests("
            "conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,owner_key_sha256 TEXT NOT NULL,"
            "generation_id TEXT NOT NULL,catalog_sha256 TEXT NOT NULL,snapshot_identity TEXT NOT NULL,"
            "rowid_cutoff INTEGER NOT NULL,source_revision INTEGER NOT NULL,payload_json TEXT NOT NULL,"
            "PRIMARY KEY(conversation_id,branch_id,owner_key_sha256),"
            "FOREIGN KEY(conversation_id,branch_id) REFERENCES branches(conversation_id,branch_id))");
        execute(
            "CREATE TABLE IF NOT EXISTS source_index_files("
            "file_id TEXT PRIMARY KEY,conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,owner_key_sha256 TEXT NOT NULL,"
            "generation_id TEXT,volume_id TEXT,file_identity TEXT,physical_bytes INTEGER NOT NULL DEFAULT 0,"
            "state INTEGER NOT NULL,claim_id TEXT,claim_pid INTEGER,claim_instance TEXT,build_pid INTEGER NOT NULL,"
            "build_instance TEXT NOT NULL,created_ms INTEGER NOT NULL,"
            "FOREIGN KEY(conversation_id,branch_id) REFERENCES branches(conversation_id,branch_id))");
        execute("CREATE INDEX IF NOT EXISTS source_index_files_owner ON source_index_files(owner_key_sha256,state)");
        execute(
            "CREATE TABLE IF NOT EXISTS source_index_leases("
            "lease_id TEXT PRIMARY KEY,file_id TEXT NOT NULL,conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,"
            "owner_key_sha256 TEXT NOT NULL,generation_id TEXT NOT NULL,process_pid INTEGER NOT NULL,"
            "process_instance TEXT NOT NULL,created_ms INTEGER NOT NULL,"
            "FOREIGN KEY(file_id) REFERENCES source_index_files(file_id) ON DELETE CASCADE)");
        execute("CREATE INDEX IF NOT EXISTS source_index_leases_file ON source_index_leases(file_id)");
        // 1153 - prefill-derived embedding vectors. Space-bound: rows are only
        // ever compared inside one exact embedding space, and the table is
        // archive-scoped (it dies with the archive, never with model snapshots).
        execute(
            "CREATE TABLE IF NOT EXISTS source_embeddings("
            "branch_id TEXT NOT NULL,space_id TEXT NOT NULL,source_id TEXT NOT NULL,"
            "dim INTEGER NOT NULL,dtype INTEGER NOT NULL,n_tokens INTEGER NOT NULL,"
            "vector BLOB NOT NULL,created_ms INTEGER NOT NULL,last_used_ms INTEGER NOT NULL,"
            "lsh INTEGER NOT NULL DEFAULT 0,"
            "PRIMARY KEY(branch_id,space_id,source_id))");
        execute("CREATE INDEX IF NOT EXISTS source_embeddings_lru ON source_embeddings(space_id,last_used_ms)");
        {
            // Older development archives predate the ANN sketch column.
            bool           has_lsh           = false;
            sqlite3_stmt * embedding_columns = nullptr;
            if (sqlite3_prepare_v2(handle, "PRAGMA table_info(source_embeddings)", -1, &embedding_columns, nullptr) != SQLITE_OK) {
                throw std::runtime_error("source embedding schema inspection failed");
            }
            while (sqlite3_step(embedding_columns) == SQLITE_ROW) {
                const auto * name = sqlite3_column_text(embedding_columns, 1);
                if (name && std::string(reinterpret_cast<const char *>(name)) == "lsh") {
                    has_lsh = true;
                    break;
                }
            }
            sqlite3_finalize(embedding_columns);
            if (!has_lsh) {
                execute("ALTER TABLE source_embeddings ADD COLUMN lsh INTEGER NOT NULL DEFAULT 0");
            }
        }
        // Revision invalidation covers every archive-link deletion or update,
        // including legacy writers and maintenance/GC SQL paths. Appends are
        // deliberately not invalidations: source scans pin a rowid cutoff.
        bool           has_source_revision = false;
        sqlite3_stmt * revision_columns    = nullptr;
        if (sqlite3_prepare_v2(handle, "PRAGMA table_info(branches)", -1, &revision_columns, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive source revision schema inspection failed");
        }
        while (sqlite3_step(revision_columns) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(revision_columns, 1);
            if (name && std::string(reinterpret_cast<const char *>(name)) == "source_revision") {
                has_source_revision = true;
                break;
            }
        }
        sqlite3_finalize(revision_columns);
        bool           has_delete_trigger = false, has_update_trigger = false;
        sqlite3_stmt * trigger_rows = nullptr;
        if (sqlite3_prepare_v2(handle,
                               "SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name IN "
                               "('branch_archive_revision_delete','branch_archive_revision_update')",
                               -1, &trigger_rows, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive source revision trigger inspection failed");
        }
        while (sqlite3_step(trigger_rows) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(trigger_rows, 0);
            const auto * sql  = sqlite3_column_text(trigger_rows, 1);
            if (!name || !sql) {
                continue;
            }
            const std::string trigger(reinterpret_cast<const char *>(name));
            const std::string definition(reinterpret_cast<const char *>(sql));
            const bool overflow_guarded = definition.find("branch source revision exhausted") != std::string::npos;
            has_delete_trigger |= trigger == "branch_archive_revision_delete" && overflow_guarded;
            has_update_trigger |= trigger == "branch_archive_revision_update" && overflow_guarded;
        }
        sqlite3_finalize(trigger_rows);
        if (!has_source_revision || !has_delete_trigger || !has_update_trigger) {
            // Serialize first-use upgrades, then recheck after obtaining the
            // write lock so concurrent openers never race duplicate ALTERs.
            execute("BEGIN IMMEDIATE");
            try {
                has_source_revision = false;
                if (sqlite3_prepare_v2(handle, "PRAGMA table_info(branches)", -1, &revision_columns, nullptr) !=
                    SQLITE_OK) {
                    throw std::runtime_error("memory archive locked source revision inspection failed");
                }
                while (sqlite3_step(revision_columns) == SQLITE_ROW) {
                    const auto * name = sqlite3_column_text(revision_columns, 1);
                    if (name && std::string(reinterpret_cast<const char *>(name)) == "source_revision") {
                        has_source_revision = true;
                        break;
                    }
                }
                sqlite3_finalize(revision_columns);
                revision_columns = nullptr;
                if (!has_source_revision) {
                    execute("ALTER TABLE branches ADD COLUMN source_revision INTEGER NOT NULL DEFAULT 0");
                }
                execute("DROP TRIGGER IF EXISTS branch_archive_revision_delete");
                execute("DROP TRIGGER IF EXISTS branch_archive_revision_update");
                execute(
                    "CREATE TRIGGER branch_archive_revision_delete AFTER DELETE ON branch_archive_events "
                    "BEGIN "
                    "SELECT CASE WHEN EXISTS(SELECT 1 FROM branches WHERE conversation_id=OLD.conversation_id AND "
                    "branch_id=OLD.branch_id "
                    "AND source_revision>=9223372036854775807) THEN RAISE(ABORT,'branch source revision exhausted') "
                    "END; "
                    "UPDATE branches SET source_revision=source_revision+1 "
                    "WHERE conversation_id=OLD.conversation_id AND branch_id=OLD.branch_id; END");
                execute(
                    "CREATE TRIGGER branch_archive_revision_update "
                    "AFTER UPDATE ON branch_archive_events "
                    "WHEN OLD.rowid IS NOT NEW.rowid OR OLD.conversation_id IS NOT NEW.conversation_id OR "
                    "OLD.branch_id IS NOT NEW.branch_id OR "
                    "OLD.source_id IS NOT NEW.source_id OR OLD.visible_after_seq IS NOT NEW.visible_after_seq "
                    "BEGIN "
                    "SELECT CASE WHEN EXISTS(SELECT 1 FROM branches WHERE "
                    "((conversation_id=OLD.conversation_id AND branch_id=OLD.branch_id) OR "
                    "(conversation_id=NEW.conversation_id AND branch_id=NEW.branch_id)) "
                    "AND source_revision>=9223372036854775807) "
                    "THEN RAISE(ABORT,'branch source revision exhausted') END; "
                    "UPDATE branches SET source_revision=source_revision+1 WHERE "
                    "(conversation_id=OLD.conversation_id AND branch_id=OLD.branch_id) OR "
                    "(conversation_id=NEW.conversation_id AND branch_id=NEW.branch_id); "
                    "END");
                execute("COMMIT");
            } catch (...) {
                if (revision_columns) {
                    sqlite3_finalize(revision_columns);
                }
                try {
                    execute("ROLLBACK");
                } catch (...) {
                }
                throw;
            }
        }
        bool           has_rowid_frontier = false;
        sqlite3_stmt * frontier_table     = nullptr;
        if (sqlite3_prepare_v2(
                handle, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='branch_archive_rowid_frontier'", -1,
                &frontier_table, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive rowid frontier schema inspection failed");
        }
        has_rowid_frontier = sqlite3_step(frontier_table) == SQLITE_ROW;
        sqlite3_finalize(frontier_table);
        bool           has_duplicate_guard = false, has_rowid_guard = false;
        sqlite3_stmt * frontier_triggers = nullptr;
        if (sqlite3_prepare_v2(handle,
                               "SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name IN "
                               "('branch_archive_duplicate_guard','branch_archive_rowid_frontier_guard')",
                               -1, &frontier_triggers, nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive rowid frontier trigger inspection failed");
        }
        while (sqlite3_step(frontier_triggers) == SQLITE_ROW) {
            const auto * name = sqlite3_column_text(frontier_triggers, 0);
            const auto * sql  = sqlite3_column_text(frontier_triggers, 1);
            if (!name || !sql) {
                continue;
            }
            const std::string trigger(reinterpret_cast<const char *>(name));
            const std::string definition(reinterpret_cast<const char *>(sql));
            has_duplicate_guard |= trigger == "branch_archive_duplicate_guard" &&
                                   definition.find("duplicate archive link metadata conflict") != std::string::npos;
            has_rowid_guard |= trigger == "branch_archive_rowid_frontier_guard" &&
                               definition.find("archive rowid frontier invalid") != std::string::npos &&
                               definition.find("branch source revision exhausted") != std::string::npos;
        }
        sqlite3_finalize(frontier_triggers);
        if (!has_rowid_frontier || !has_duplicate_guard || !has_rowid_guard) {
            // Serialize the high-water initialization and trigger upgrade.
            // Recheck under the write lock so concurrent openers cannot race
            // initialization or install only part of the invalidation scheme.
            execute("BEGIN IMMEDIATE");
            try {
                execute(
                    "CREATE TABLE IF NOT EXISTS branch_archive_rowid_frontier (singleton INTEGER PRIMARY KEY "
                    "CHECK(singleton=1), max_rowid INTEGER NOT NULL)");
                sqlite3_stmt * frontier_value = nullptr;
                if (sqlite3_prepare_v2(handle, "SELECT max_rowid FROM branch_archive_rowid_frontier WHERE singleton=1",
                                       -1, &frontier_value, nullptr) != SQLITE_OK) {
                    throw std::runtime_error("memory archive rowid frontier value inspection failed");
                }
                const int frontier_step = sqlite3_step(frontier_value);
                if (frontier_step == SQLITE_DONE) {
                    sqlite3_finalize(frontier_value);
                    frontier_value             = nullptr;
                    sqlite3_stmt * current_max = nullptr;
                    if (sqlite3_prepare_v2(handle, "SELECT COALESCE(MAX(rowid),0) FROM branch_archive_events", -1,
                                           &current_max, nullptr) != SQLITE_OK) {
                        throw std::runtime_error("memory archive rowid frontier initialization failed");
                    }
                    if (sqlite3_step(current_max) != SQLITE_ROW ||
                        sqlite3_column_type(current_max, 0) != SQLITE_INTEGER) {
                        sqlite3_finalize(current_max);
                        throw std::runtime_error("memory archive rowid frontier initial maximum is malformed");
                    }
                    const sqlite3_int64 initial_max = sqlite3_column_int64(current_max, 0);
                    sqlite3_finalize(current_max);
                    if (initial_max < 0) {
                        throw std::runtime_error("memory archive rowid frontier initial maximum is negative");
                    }
                    sqlite3_stmt * insert_frontier = nullptr;
                    if (sqlite3_prepare_v2(
                            handle, "INSERT INTO branch_archive_rowid_frontier(singleton,max_rowid) VALUES(1,?1)", -1,
                            &insert_frontier, nullptr) != SQLITE_OK) {
                        throw std::runtime_error("memory archive rowid frontier insert preparation failed");
                    }
                    sqlite3_bind_int64(insert_frontier, 1, initial_max);
                    const int insert_step = sqlite3_step(insert_frontier);
                    sqlite3_finalize(insert_frontier);
                    if (insert_step != SQLITE_DONE) {
                        throw std::runtime_error("memory archive rowid frontier initialization failed");
                    }
                } else {
                    if (frontier_step != SQLITE_ROW || sqlite3_column_type(frontier_value, 0) != SQLITE_INTEGER ||
                        sqlite3_column_int64(frontier_value, 0) < 0) {
                        sqlite3_finalize(frontier_value);
                        throw std::runtime_error("memory archive rowid frontier is malformed");
                    }
                    sqlite3_finalize(frontier_value);
                }
                sqlite3_stmt * frontier_count = nullptr;
                if (sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM branch_archive_rowid_frontier", -1,
                                       &frontier_count, nullptr) != SQLITE_OK) {
                    throw std::runtime_error("memory archive rowid frontier cardinality inspection failed");
                }
                if (sqlite3_step(frontier_count) != SQLITE_ROW || sqlite3_column_int64(frontier_count, 0) != 1) {
                    sqlite3_finalize(frontier_count);
                    throw std::runtime_error("memory archive rowid frontier cardinality is invalid");
                }
                sqlite3_finalize(frontier_count);
                sqlite3_stmt * max_link = nullptr;
                if (sqlite3_prepare_v2(handle, "SELECT COALESCE(MAX(rowid),0) FROM branch_archive_events", -1,
                                       &max_link, nullptr) != SQLITE_OK) {
                    throw std::runtime_error("memory archive rowid frontier consistency inspection failed");
                }
                if (sqlite3_step(max_link) != SQLITE_ROW || sqlite3_column_type(max_link, 0) != SQLITE_INTEGER) {
                    sqlite3_finalize(max_link);
                    throw std::runtime_error("memory archive rowid frontier maximum is malformed");
                }
                const sqlite3_int64 current_max_rowid = sqlite3_column_int64(max_link, 0);
                sqlite3_finalize(max_link);
                sqlite3_stmt * stored_frontier = nullptr;
                if (sqlite3_prepare_v2(handle, "SELECT max_rowid FROM branch_archive_rowid_frontier WHERE singleton=1",
                                       -1, &stored_frontier, nullptr) != SQLITE_OK) {
                    throw std::runtime_error("memory archive rowid frontier consistency lookup failed");
                }
                if (sqlite3_step(stored_frontier) != SQLITE_ROW ||
                    sqlite3_column_type(stored_frontier, 0) != SQLITE_INTEGER ||
                    sqlite3_column_int64(stored_frontier, 0) < current_max_rowid) {
                    sqlite3_finalize(stored_frontier);
                    throw std::runtime_error("memory archive rowid frontier is behind existing links");
                }
                sqlite3_finalize(stored_frontier);
                execute("DROP TRIGGER IF EXISTS branch_archive_duplicate_guard");
                execute("DROP TRIGGER IF EXISTS branch_archive_rowid_frontier_guard");
                execute(
                    "CREATE TRIGGER branch_archive_duplicate_guard BEFORE INSERT ON branch_archive_events "
                    "WHEN EXISTS(SELECT 1 FROM branch_archive_events WHERE conversation_id=NEW.conversation_id AND "
                    "branch_id=NEW.branch_id AND source_id=NEW.source_id) "
                    "BEGIN "
                    "SELECT CASE WHEN EXISTS(SELECT 1 FROM branch_archive_events WHERE "
                    "conversation_id=NEW.conversation_id AND branch_id=NEW.branch_id AND source_id=NEW.source_id "
                    "AND visible_after_seq IS NOT NEW.visible_after_seq) THEN RAISE(ABORT,'duplicate archive link "
                    "metadata conflict') END; "
                    "SELECT RAISE(IGNORE); END");
                execute(
                    "CREATE TRIGGER branch_archive_rowid_frontier_guard AFTER INSERT ON branch_archive_events "
                    "BEGIN "
                    "SELECT CASE WHEN (SELECT COUNT(*) FROM branch_archive_rowid_frontier)!=1 OR "
                    "NOT EXISTS(SELECT 1 FROM branch_archive_rowid_frontier WHERE singleton=1 AND "
                    "typeof(max_rowid)='integer' AND max_rowid>=0) "
                    "THEN RAISE(ABORT,'archive rowid frontier invalid') END; "
                    "SELECT CASE WHEN NEW.rowid<=(SELECT max_rowid FROM branch_archive_rowid_frontier WHERE "
                    "singleton=1) AND "
                    "EXISTS(SELECT 1 FROM branches WHERE typeof(source_revision)!='integer' OR source_revision<0 OR "
                    "source_revision>=9223372036854775807) "
                    "THEN RAISE(ABORT,'branch source revision exhausted') END; "
                    "UPDATE branches SET source_revision=source_revision+1 WHERE NEW.rowid<=(SELECT max_rowid FROM "
                    "branch_archive_rowid_frontier WHERE singleton=1); "
                    "UPDATE branch_archive_rowid_frontier SET max_rowid=MAX(max_rowid,NEW.rowid) WHERE singleton=1; "
                    "END");
                execute("COMMIT");
            } catch (...) {
                try {
                    execute("ROLLBACK");
                } catch (...) {
                }
                throw;
            }
        } else {
            sqlite3_stmt * frontier_value = nullptr;
            if (sqlite3_prepare_v2(handle,
                                   "SELECT f.max_rowid,COALESCE((SELECT MAX(rowid) FROM branch_archive_events),0), "
                                   "(SELECT COUNT(*) FROM branch_archive_rowid_frontier) "
                                   "FROM branch_archive_rowid_frontier AS f WHERE f.singleton=1",
                                   -1, &frontier_value, nullptr) != SQLITE_OK) {
                throw std::runtime_error("memory archive rowid frontier value inspection failed");
            }
            if (sqlite3_step(frontier_value) != SQLITE_ROW ||
                sqlite3_column_type(frontier_value, 0) != SQLITE_INTEGER ||
                sqlite3_column_type(frontier_value, 1) != SQLITE_INTEGER ||
                sqlite3_column_int64(frontier_value, 2) != 1 || sqlite3_column_int64(frontier_value, 0) < 0 ||
                sqlite3_column_int64(frontier_value, 1) > sqlite3_column_int64(frontier_value, 0)) {
                sqlite3_finalize(frontier_value);
                throw std::runtime_error("memory archive rowid frontier is malformed or behind existing links");
            }
            sqlite3_finalize(frontier_value);
        }
        execute("CREATE TABLE IF NOT EXISTS archive_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)");
        execute(
            "CREATE TABLE IF NOT EXISTS stream_branch_forks ("
            "conversation_id TEXT NOT NULL,parent_branch_id TEXT NOT NULL,outer_operation TEXT NOT NULL,choice_key "
            "TEXT NOT NULL,"
            "child_branch_id TEXT NOT NULL,snapshot_sha256 TEXT NOT NULL,"
            "PRIMARY KEY(conversation_id,parent_branch_id,outer_operation,choice_key),"
            "UNIQUE(conversation_id,child_branch_id))");
        bool           has_archive_lineage = false;
        sqlite3_stmt * meta                = nullptr;
        if (sqlite3_prepare_v2(handle, "SELECT 1 FROM archive_meta WHERE key='branch-archive-v1'", -1, &meta,
                               nullptr) != SQLITE_OK) {
            throw std::runtime_error("memory archive lineage migration inspection failed");
        }
        has_archive_lineage = sqlite3_step(meta) == SQLITE_ROW;
        sqlite3_finalize(meta);
        if (!has_archive_lineage) {
            execute("BEGIN IMMEDIATE");
            try {
                execute(
                    "INSERT OR IGNORE INTO branch_archive_events(conversation_id,branch_id,source_id) SELECT "
                    "conversation_id,branch_id,source_id FROM branch_events");
                execute("INSERT OR REPLACE INTO archive_meta(key,value) VALUES('branch-archive-v1','1')");
                execute("COMMIT");
            } catch (...) {
                try {
                    execute("ROLLBACK");
                } catch (...) {
                }
                throw;
            }
        }
        execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5(source_id UNINDEXED, text, tokenize='unicode61 "
            "remove_diacritics 2')");
        execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS event_fts_segments USING fts5(source_id UNINDEXED, byte_offset "
            "UNINDEXED, text, tokenize='unicode61 remove_diacritics 2')");
        execute("CREATE TABLE IF NOT EXISTS archive_blob_reader_protocol ("
                "id INTEGER PRIMARY KEY CHECK(id=1),protocol INTEGER NOT NULL CHECK(protocol=1))");
        if (fresh_database) {
            execute("INSERT OR IGNORE INTO archive_blob_reader_protocol(id,protocol) VALUES(1,1)");
        }
    }

    ~sqlite_db() {
        if (handle) {
            sqlite3_close(handle);
        }
    }

    sqlite_db(const sqlite_db &)             = delete;
    sqlite_db & operator=(const sqlite_db &) = delete;

    void execute(const char * sql) {
        char *    message = nullptr;
        const int code    = sqlite3_exec(handle, sql, nullptr, nullptr, &message);
        if (code != SQLITE_OK) {
            const std::string detail = message ? message : sqlite3_errmsg(handle);
            sqlite3_free(message);
            throw std::runtime_error("memory archive SQL failed: " + detail);
        }
    }
};

// Source scans use a fresh read-only connection per page so a long scan never
// pins a WAL snapshot or creates a missing archive database as a side effect.
struct sqlite_read_db {
    std::unique_ptr<archive_blob_lease> blob_lease;
    sqlite3 * handle = nullptr;

    explicit sqlite_read_db(const fs::path & path) {
        blob_lease = std::make_unique<archive_blob_lease>(path.parent_path());
        const auto filename = path.u8string();
        const int  code =
            sqlite3_open_v2(filename.c_str(), &handle, SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr);
        if (code != SQLITE_OK) {
            const std::string detail = handle ? sqlite3_errmsg(handle) : "allocation failed";
            if (handle) {
                sqlite3_close(handle);
            }
            handle = nullptr;
            throw std::runtime_error("memory archive read-only database open failed: " + detail);
        }
        sqlite3_busy_timeout(handle, 30000);
        sqlite3_limit(handle, SQLITE_LIMIT_LENGTH, max_payload_bytes > 0 ? static_cast<int>(max_payload_bytes) : std::numeric_limits<int>::max());
        char * message = nullptr;
        if (sqlite3_exec(handle, "PRAGMA trusted_schema=OFF", nullptr, nullptr, &message) != SQLITE_OK) {
            const std::string detail = message ? message : sqlite3_errmsg(handle);
            sqlite3_free(message);
            sqlite3_close(handle);
            handle = nullptr;
            throw std::runtime_error("memory archive read-only configuration failed: " + detail);
        }
    }

    ~sqlite_read_db() {
        if (handle) {
            sqlite3_close(handle);
        }
    }

    sqlite_read_db(const sqlite_read_db &)             = delete;
    sqlite_read_db & operator=(const sqlite_read_db &) = delete;

    void execute(const char * sql) {
        char *    message = nullptr;
        const int code    = sqlite3_exec(handle, sql, nullptr, nullptr, &message);
        if (code != SQLITE_OK) {
            const std::string detail = message ? message : sqlite3_errmsg(handle);
            sqlite3_free(message);
            throw std::runtime_error("memory archive read-only SQL failed: " + detail);
        }
    }
};

struct statement {
    sqlite3_stmt * value = nullptr;

    statement(sqlite_db & db, const char * sql) {
        if (sqlite3_prepare_v2(db.handle, sql, -1, &value, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("memory archive SQL prepare failed: ") + sqlite3_errmsg(db.handle));
        }
    }

    statement(sqlite_read_db & db, const char * sql) {
        if (sqlite3_prepare_v2(db.handle, sql, -1, &value, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("memory archive read-only SQL prepare failed: ") +
                                     sqlite3_errmsg(db.handle));
        }
    }

    ~statement() {
        if (value) {
            sqlite3_finalize(value);
        }
    }

    statement(const statement &)             = delete;
    statement & operator=(const statement &) = delete;
};

void bind_text(sqlite3_stmt * stmt, int index, const std::string & text) {
    if (sqlite3_bind_text(stmt, index, text.data(), static_cast<int>(text.size()), SQLITE_TRANSIENT) != SQLITE_OK) {
        throw std::runtime_error("memory archive SQL text bind failed");
    }
}

void bind_i64(sqlite3_stmt * stmt, int index, sqlite3_int64 value) {
    if (sqlite3_bind_int64(stmt, index, value) != SQLITE_OK) {
        throw std::runtime_error("memory archive SQL integer bind failed");
    }
}

uint64_t sql_u64(sqlite_db & db, const char * sql) {
    statement stmt(db, sql);
    if (sqlite3_step(stmt.value) != SQLITE_ROW) {
        throw std::runtime_error("memory archive SQL count failed");
    }
    return static_cast<uint64_t>(sqlite3_column_int64(stmt.value, 0));
}

constexpr size_t archive_io_chunk = 64 * 1024;

std::string hex_digest(const unsigned char * bytes) {
    static const char digits[] = "0123456789abcdef";
    std::string       result;
    result.reserve(64);
    for (size_t i = 0; i < 32; ++i) {
        result.push_back(digits[bytes[i] >> 4]);
        result.push_back(digits[bytes[i] & 15]);
    }
    return result;
}

bool hex64(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool hex32(const std::string & value) {
    return value.size() == 32 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string random_hex_id() {
    std::random_device random;
    std::array<unsigned char, 16> bytes{};
    for (auto & byte : bytes) byte = static_cast<unsigned char>(random());
    static constexpr char digits[] = "0123456789abcdef";
    std::string result(32, '0');
    for (size_t i = 0; i < bytes.size(); ++i) {
        result[2 * i] = digits[bytes[i] >> 4];
        result[2 * i + 1] = digits[bytes[i] & 15];
    }
    return result;
}

uint64_t current_process_id() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(GetCurrentProcessId());
#else
    return static_cast<uint64_t>(getpid());
#endif
}

std::string current_process_instance() {
#if defined(_WIN32)
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        throw std::runtime_error("cannot identify current process instance for source-index lease");
    const uint64_t value = (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
    std::ostringstream out;
    out << std::hex << value;
    return out.str();
#else
    std::ifstream boot_file("/proc/sys/kernel/random/boot_id");
    std::string boot_id;
    if (!std::getline(boot_file, boot_id) || boot_id.empty())
        throw std::runtime_error("cannot identify system boot for source-index lease");
    std::ifstream stat_file("/proc/self/stat");
    std::string stat_line;
    if (!std::getline(stat_file, stat_line))
        throw std::runtime_error("cannot identify current process instance for source-index lease");
    const size_t close = stat_line.rfind(')');
    if (close == std::string::npos || close + 2 >= stat_line.size())
        throw std::runtime_error("current process identity record is malformed");
    std::istringstream fields(stat_line.substr(close + 2));
    std::string value;
    for (unsigned field = 3; field <= 22; ++field) {
        if (!(fields >> value)) throw std::runtime_error("current process identity record is truncated");
    }
    return boot_id + ":" + value;
#endif
}

enum class process_liveness { alive, dead, unknown };

process_liveness check_process_instance(uint64_t pid, const std::string & expected) noexcept {
#if defined(_WIN32)
    if (!pid || pid > static_cast<uint64_t>(std::numeric_limits<DWORD>::max())) return process_liveness::unknown;
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!process) return GetLastError() == ERROR_INVALID_PARAMETER ? process_liveness::dead : process_liveness::unknown;
    FILETIME created{}, exited{}, kernel{}, user{};
    const bool ok = GetProcessTimes(process, &created, &exited, &kernel, &user) != 0;
    CloseHandle(process);
    if (!ok) return process_liveness::unknown;
    const uint64_t value = (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
    std::ostringstream out;
    out << std::hex << value;
    return out.str() == expected ? process_liveness::alive : process_liveness::dead;
#else
    if (pid == 0 || pid > static_cast<uint64_t>(std::numeric_limits<pid_t>::max())) return process_liveness::unknown;
    const fs::path proc_dir = fs::path("/proc") / std::to_string(pid);
    std::ifstream stat_file(proc_dir / "stat");
    std::string stat_line;
    if (!std::getline(stat_file, stat_line)) {
        std::error_code ec;
        return fs::exists(proc_dir, ec) ? process_liveness::unknown : process_liveness::dead;
    }
    const size_t close = stat_line.rfind(')');
    if (close == std::string::npos || close + 2 >= stat_line.size()) return process_liveness::unknown;
    std::istringstream fields(stat_line.substr(close + 2));
    std::string value;
    for (unsigned field = 3; field <= 22; ++field) if (!(fields >> value)) return process_liveness::unknown;
    std::ifstream boot_file("/proc/sys/kernel/random/boot_id");
    std::string boot_id;
    if (!std::getline(boot_file, boot_id) || boot_id.empty()) return process_liveness::unknown;
    return (boot_id + ":" + value) == expected ? process_liveness::alive : process_liveness::dead;
#endif
}

bool exact_archive_source_id(const std::string & value) {
    if (value.size() != 68 || (value.compare(0, 4, "evt-") != 0 && value.compare(0, 4, "aux-") != 0)) {
        return false;
    }
    return std::all_of(value.begin() + 4, value.end(),
                       [](unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

class manifest_sha256_builder {
  public:
    manifest_sha256_builder() { sha256_init(&state_); }

    void bytes(const void * data, size_t size) {
        if (size) {
            sha256_update(&state_, static_cast<const unsigned char *>(data), size);
        }
    }

    void integer(uint64_t value) {
        std::array<unsigned char, 8> encoded{};
        for (unsigned i = 0; i < encoded.size(); ++i) {
            encoded[i] = static_cast<unsigned char>(value >> (i * 8));
        }
        bytes(encoded.data(), encoded.size());
    }

    void field(std::string_view value) {
        integer(static_cast<uint64_t>(value.size()));
        bytes(value.data(), value.size());
    }

    std::string finish() {
        std::array<unsigned char, 32> result{};
        sha256_final(&state_, result.data());
        return hex_digest(result.data());
    }
  private:
    sha256_t state_{};
};

std::string source_scan_identity(const std::string & profile,
                                 const std::string & conversation,
                                 const std::string & branch,
                                 uint64_t            cutoff,
                                 uint64_t            revision) {
    json record               = json::object();
    record["format"]          = "memory-archive-source-scan-v1";
    record["profile_id"]      = profile;
    record["conversation_id"] = conversation;
    record["branch_id"]       = branch;
    record["rowid_cutoff"]    = cutoff;
    record["source_revision"] = revision;
    return digest(record.dump());
}

bool manifest_json_depth_bounded(std::string_view text, size_t maximum_depth) {
    size_t depth     = 0;
    bool   in_string = false, escaped = false;
    for (const unsigned char c : text) {
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            if (++depth > maximum_depth) {
                return false;
            }
        } else if (c == '}' || c == ']') {
            if (!depth) {
                return false;
            }
            --depth;
        }
    }
    return !in_string && !escaped && depth == 0;
}

bool validate_manifest_json(const std::string & text,
                            const std::string & snapshot,
                            const std::string & catalog,
                            std::string &       error) {
    error.clear();
    if (text.empty() || text.size() > 32 * 1024 || text.find('\0') != std::string::npos ||
        !manifest_json_depth_bounded(text, 64)) {
        error = "source index manifest JSON is empty, oversized, or exceeds its nesting bound";
        return false;
    }
    try {
        const json value = json::parse(text);
        if (!value.is_object() || !value.contains("snapshot_identity") || !value.at("snapshot_identity").is_string() ||
            value.at("snapshot_identity").get<std::string>() != snapshot || !value.contains("catalog_sha256") ||
            !value.at("catalog_sha256").is_string() || value.at("catalog_sha256").get<std::string>() != catalog) {
            error = "source index manifest envelope does not match its scan and catalog";
            return false;
        }
    } catch (const std::exception & e) {
        error = std::string("source index manifest JSON is invalid: ") + e.what();
        return false;
    }
    return true;
}

std::string manifest_column_text(sqlite3_stmt * row, int column, size_t maximum, const char * label) {
    if (sqlite3_column_type(row, column) != SQLITE_TEXT) {
        throw std::runtime_error(std::string("source index manifest ") + label + " is not text");
    }
    const int    bytes = sqlite3_column_bytes(row, column);
    const auto * text  = sqlite3_column_text(row, column);
    if (bytes < 0 || static_cast<size_t>(bytes) > maximum || !text ||
        std::memchr(text, 0, static_cast<size_t>(bytes))) {
        throw std::runtime_error(std::string("source index manifest ") + label + " is invalid or oversized");
    }
    return std::string(reinterpret_cast<const char *>(text), static_cast<size_t>(bytes));
}

source_metadata archive_source_metadata(sqlite3_stmt * row) {
    source_metadata item;
    item.source_id = manifest_column_text(row, 0, 128, "source ID");
    item.role = manifest_column_text(row, 1, 128, "role");
    item.kind = manifest_column_text(row, 2, 128, "kind");
    item.status = manifest_column_text(row, 3, 64, "status");
    item.payload_sha256 = manifest_column_text(row, 4, 64, "payload hash");
    const std::string blob_sha256 = manifest_column_text(row, 5, 64, "blob hash");
    if (!exact_archive_source_id(item.source_id) || item.role.empty() || item.kind.empty() || item.status.empty() ||
            !hex64(item.payload_sha256) || !hex64(blob_sha256) || item.payload_sha256 != blob_sha256 ||
            sqlite3_column_type(row, 6) != SQLITE_INTEGER) {
        throw std::runtime_error("memory archive source metadata or payload hash is invalid");
    }
    const sqlite3_int64 raw_bytes = sqlite3_column_int64(row, 6);
    if (raw_bytes < 0 || (max_payload_bytes > 0 && static_cast<uint64_t>(raw_bytes) > max_payload_bytes)) {
        throw std::runtime_error("memory archive source metadata blob length exceeds the archive bound");
    }
    item.raw_bytes = static_cast<uint64_t>(raw_bytes);
    return item;
}

template <typename Database>
std::string archive_source_catalog_digest(Database &          db,
                                          const std::string & conversation,
                                          const std::string & branch,
                                          uint64_t            cutoff,
                                          uint64_t &          count) {
    if (cutoff > static_cast<uint64_t>(std::numeric_limits<sqlite3_int64>::max())) {
        throw std::runtime_error("source index catalog cutoff exceeds SQLite integer range");
    }
    manifest_sha256_builder hash;
    hash.field("archive-source-catalog-v1");
    statement rows(db,
                   "SELECT link.source_id,e.role,e.kind,e.status,e.payload_sha256,e.blob_sha256,b.raw_bytes "
                   "FROM branch_archive_events AS link LEFT JOIN events AS e ON e.source_id=link.source_id "
                   "LEFT JOIN blobs AS b ON b.sha256=e.blob_sha256 "
                   "WHERE link.conversation_id=?1 AND link.branch_id=?2 AND link.rowid<=?3 "
                   "ORDER BY link.source_id");
    bind_text(rows.value, 1, conversation);
    bind_text(rows.value, 2, branch);
    bind_i64(rows.value, 3, static_cast<sqlite3_int64>(cutoff));
    count  = 0;
    int rc = SQLITE_OK;
    while ((rc = sqlite3_step(rows.value)) == SQLITE_ROW) {
        const source_metadata item = archive_source_metadata(rows.value);
        hash.field(item.source_id);
        hash.field(item.role);
        hash.field(item.kind);
        hash.field(item.status);
        hash.field(item.payload_sha256);
        hash.integer(item.raw_bytes);
        if (count == std::numeric_limits<uint64_t>::max()) {
            throw std::overflow_error("source index catalog count overflow");
        }
        ++count;
    }
    if (rc != SQLITE_DONE) {
        throw std::runtime_error("source index catalog query failed");
    }
    hash.integer(count);
    return hash.finish();
}

std::string source_index_generation_id(const std::string & owner,
                                       const std::string & catalog,
                                       const std::string & snapshot,
                                       const std::string & payload) {
    manifest_sha256_builder hash;
    hash.field("memory-archive-source-index-manifest-v1");
    hash.field(owner);
    hash.field(catalog);
    hash.field(snapshot);
    hash.field(payload);
    return hash.finish();
}

int blob_storage_format(sqlite3_stmt * row, int column) {
    if (sqlite3_column_type(row, column) != SQLITE_INTEGER) {
        throw std::runtime_error("memory archive blob format must be an integer");
    }
    const auto value = sqlite3_column_int64(row, column);
    if (value != 0 && value != 1) {
        throw std::runtime_error("memory archive blob format is unsupported");
    }
    return static_cast<int>(value);
}

std::string blob_text(sqlite3_stmt * row, int column, size_t limit) {
    if (sqlite3_column_type(row, column) != SQLITE_TEXT) {
        throw std::runtime_error("memory archive blob text metadata is invalid");
    }
    const int bytes = sqlite3_column_bytes(row, column);
    if (bytes < 0 || static_cast<size_t>(bytes) > limit) {
        throw std::runtime_error("memory archive blob text metadata exceeds its bound");
    }
    const auto * text = sqlite3_column_text(row, column);
    if (!text || std::memchr(text, 0, static_cast<size_t>(bytes))) {
        throw std::runtime_error("memory archive blob text metadata contains invalid NUL");
    }
    return std::string(reinterpret_cast<const char *>(text), static_cast<size_t>(bytes));
}

fs::path checked_blob_path(const fs::path &    profile,
                           const fs::path &    relative,
                           const std::string & raw_hash,
                           int                 format) {
    if (!hex64(raw_hash) || relative.is_absolute() || relative.has_root_name() || relative.has_root_directory()) {
        throw std::runtime_error("memory archive blob identity/path is invalid");
    }
    const auto filename = relative.filename().u8string();
    if (relative.parent_path() != fs::path("blobs") / raw_hash.substr(0, 2)) {
        throw std::runtime_error("memory archive blob path escapes its content directory");
    }
    if (format == 0) {
        if (filename != raw_hash + ".deflate") {
            throw std::runtime_error("memory archive legacy blob name is invalid");
        }
    } else if (format == 1) {
        const std::string prefix = raw_hash + ".sdeflate-v1-";
        if (filename.size() != prefix.size() + 24 || filename.compare(0, prefix.size(), prefix) ||
            filename.substr(prefix.size()).find_first_not_of("0123456789abcdef") != std::string::npos) {
            throw std::runtime_error("memory archive streamed blob name is invalid");
        }
    } else {
        throw std::runtime_error("memory archive blob format is unsupported");
    }
    return profile / relative;
}

// Miniz state is small but dynamically allocated. Charge every state allocation
// to the SAME process-wide storage budget before malloc, including headers.
struct alignas(std::max_align_t) codec_allocation {
    llama_storage::workspace_ticket ticket;

    explicit codec_allocation(llama_storage::workspace_ticket t) : ticket(std::move(t)) {}
};

void * codec_alloc(void * state, size_t items, size_t bytes) noexcept {
    if (!items || !bytes || items > 8 * 1024 * 1024 / bytes) {
        return nullptr;
    }
    const size_t size   = items * bytes;
    auto         ticket = llama_storage::shared_workspace().try_acquire(size + sizeof(codec_allocation) + 64);
    if (!ticket) {
        if (state) {
            *static_cast<bool *>(state) = true;
        }
        return nullptr;
    }
    void * memory = std::malloc(sizeof(codec_allocation) + size);
    if (!memory) {
        return nullptr;
    }
    auto * header = new (memory) codec_allocation(std::move(ticket));
    return header + 1;
}

void codec_free(void *, void * pointer) noexcept {
    if (!pointer) {
        return;
    }
    auto * header = static_cast<codec_allocation *>(pointer) - 1;
    // Free actual storage before the ticket can be reused by another producer.
    auto   ticket = std::move(header->ticket);
    header->~codec_allocation();
    std::free(header);
}

struct codec_stream {
    mz_stream value{};
    bool      deflating = false, initialized = false;
    bool      workspace_refused = false;

    explicit codec_stream(bool compress) : deflating(compress) {
        value.zalloc   = codec_alloc;
        value.zfree    = codec_free;
        value.opaque   = &workspace_refused;
        const int code = compress ? mz_deflateInit(&value, MZ_BEST_SPEED) : mz_inflateInit(&value);
        if (code == MZ_MEM_ERROR && workspace_refused) {
            throw llama_storage::workspace_busy_error("archive codec reservation unavailable");
        }
        if (code != MZ_OK) {
            throw std::runtime_error("memory archive bounded codec initialization failed");
        }
        initialized = true;
    }

    ~codec_stream() {
        if (initialized) {
            if (deflating) {
                mz_deflateEnd(&value);
            } else {
                mz_inflateEnd(&value);
            }
        }
    }
};

std::string storage_metadata(const llama_storage::stream_result & r) {
    return json({
                    { "format",          r.format_version          },
                    { "algorithm",       r.integrity_algorithm     },
                    { "logical_bytes",   r.logical_bytes           },
                    { "physical_bytes",  r.physical_bytes          },
                    { "chunk_bytes",     r.chunk_bytes             },
                    { "leaf_count",      r.leaf_count              },
                    { "alignment_bytes", r.alignment_bytes         },
                    { "root",            hex_digest(r.root.data()) }
    })
        .dump();
}

llama_storage::stream_result parse_storage_metadata(const std::string & text, uint64_t expected_raw) {
    if (text.empty() || text.size() > 4096) {
        throw std::runtime_error("memory archive streamed descriptor is invalid");
    }
    const auto j = json::parse(text);
    if (!j.is_object() || j.size() != 8) {
        throw std::runtime_error("memory archive streamed descriptor fields are invalid");
    }
    for (const char * key :
         { "format", "algorithm", "logical_bytes", "physical_bytes", "chunk_bytes", "leaf_count", "alignment_bytes" }) {
        if (!j.at(key).is_number_integer() || j.at(key).get<int64_t>() < 0) {
            throw std::runtime_error("memory archive streamed descriptor integer is invalid");
        }
    }
    if (j.at("format").get<uint64_t>() != 1 || j.at("algorithm").get<uint64_t>() != 1 ||
        j.at("alignment_bytes").get<uint64_t>() > 64 * 1024) {
        throw std::runtime_error("memory archive streamed descriptor version/alignment is invalid");
    }
    llama_storage::stream_result r;
    r.format_version      = j.at("format").get<uint32_t>();
    r.integrity_algorithm = j.at("algorithm").get<uint32_t>();
    r.logical_bytes       = j.at("logical_bytes").get<uint64_t>();
    r.physical_bytes      = j.at("physical_bytes").get<uint64_t>();
    r.chunk_bytes         = j.at("chunk_bytes").get<uint64_t>();
    r.leaf_count          = j.at("leaf_count").get<uint64_t>();
    r.alignment_bytes     = j.at("alignment_bytes").get<uint64_t>();
    const auto     root   = j.at("root").get<std::string>();
    const uint64_t bound  = compress_bound_u64(expected_raw);
    if (r.format_version != 1 || r.integrity_algorithm != 1 || !hex64(root) || !r.logical_bytes ||
        r.logical_bytes > bound || r.chunk_bytes < 64 * 1024 || r.chunk_bytes > 64 * 1024 * 1024 ||
        (r.chunk_bytes & (r.chunk_bytes - 1)) ||
        r.leaf_count != r.logical_bytes / r.chunk_bytes + (r.logical_bytes % r.chunk_bytes != 0) ||
        r.alignment_bytes < 512 || r.alignment_bytes > 64 * 1024 || (r.alignment_bytes & (r.alignment_bytes - 1)) ||
        r.physical_bytes < r.logical_bytes || r.physical_bytes > bound + 16 * 1024 * 1024) {
        throw std::runtime_error("memory archive streamed descriptor bounds are invalid");
    }
    auto nibble = [](char c) {
        return c <= '9' ? unsigned(c - '0') : unsigned(c - 'a' + 10);
    };
    for (size_t i = 0; i < 32; ++i) {
        r.root[i] = static_cast<unsigned char>((nibble(root[2 * i]) << 4) | nibble(root[2 * i + 1]));
    }
    return r;
}

class payload_inflater {
    llama_storage::workspace_ticket                    scratch;
    codec_stream                                       codec;
    std::array<unsigned char, archive_io_chunk>        output{};
    std::string                                        result;
    sha256_t                                           raw_sha{};
    uint64_t                                           expected;
    uint64_t                                           produced_bytes = 0;
    bool                                               retain_payload = true;
    bool                                               ended          = false;
    // Consumers stage private state only. Neither their output nor a range is
    // published until finish() has checked the complete raw digest.
    std::function<void(const unsigned char *, size_t)> consume_payload;
  public:
    explicit payload_inflater(uint64_t                                           raw,
                              bool                                               retain   = true,
                              std::function<void(const unsigned char *, size_t)> consumer = {}) :
        scratch(llama_storage::shared_workspace().try_acquire(archive_io_chunk + 8192)),
        codec(false),
        expected(raw),
        retain_payload(retain),
        consume_payload(std::move(consumer)) {
        if (!scratch) {
            throw llama_storage::workspace_busy_error(
                workspace_denial("memory archive decompression scratch", archive_io_chunk + 8192));
        }
        // This is the existing application return value, not a serialized I/O
        // staging copy. It is private until BOTH Merkle and ordinary raw SHA pass.
        if (retain_payload) {
            result.reserve(static_cast<size_t>(raw));
        }
        sha256_init(&raw_sha);
    }

    void consume(const unsigned char * bytes, size_t size) {
        if (ended && size) {
            throw std::runtime_error("memory archive deflate stream has trailing bytes");
        }
        while (size) {
            const auto n         = static_cast<unsigned>(std::min<size_t>(size, std::numeric_limits<unsigned>::max()));
            codec.value.next_in  = bytes;
            codec.value.avail_in = n;
            bool again           = true;
            while (again) {
                codec.value.next_out  = output.data();
                codec.value.avail_out = static_cast<unsigned>(output.size());
                const auto before     = codec.value.avail_in;
                const int  code       = mz_inflate(&codec.value, MZ_NO_FLUSH);
                if (code == MZ_MEM_ERROR && codec.workspace_refused) {
                    throw llama_storage::workspace_busy_error("archive inflater reservation unavailable");
                }
                const size_t produced = output.size() - codec.value.avail_out;
                if (produced > expected - produced_bytes) {
                    throw std::runtime_error("memory archive decompression exceeds the recorded raw length");
                }
                if (produced) {
                    sha256_update(&raw_sha, output.data(), produced);
                    produced_bytes += produced;
                    if (retain_payload) {
                        result.append(reinterpret_cast<const char *>(output.data()), produced);
                    }
                    if (consume_payload) {
                        consume_payload(output.data(), produced);
                    }
                }
                if (code == MZ_STREAM_END) {
                    ended = true;
                    if (codec.value.avail_in || size > n) {
                        throw std::runtime_error("memory archive deflate stream has trailing bytes");
                    }
                    break;
                }
                if (code != MZ_OK && code != MZ_BUF_ERROR) {
                    throw std::runtime_error("memory archive blob decompression failed");
                }
                again = codec.value.avail_in || produced == output.size();
                if (again && !produced && before == codec.value.avail_in) {
                    throw std::runtime_error("memory archive deflate stream made no progress");
                }
            }
            bytes += n;
            size -= n;
        }
    }

    std::string finish(const std::string & expected_hash) {
        if (!ended || produced_bytes != expected) {
            throw std::runtime_error("memory archive blob decompression or size validation failed");
        }
        unsigned char hash[32];
        sha256_final(&raw_sha, hash);
        if (hex_digest(hash) != expected_hash) {
            throw std::runtime_error("memory archive blob SHA-256 mismatch");
        }
        return std::move(result);
    }
};

std::string read_blob(const fs::path &                                   path,
                      uint64_t                                           expected_raw,
                      const std::string &                                expected_hash,
                      int                                                format         = 0,
                      const std::string &                                descriptor     = {},
                      const fs::path &                                   cache_root     = {},
                      bool                                               retain_payload = true,
                      std::function<void(const unsigned char *, size_t)> consumer       = {},
                      bool                                               rethrow_workspace_busy = false) {
    if ((max_payload_bytes > 0 && expected_raw > max_payload_bytes) || !hex64(expected_hash)) {
        throw std::runtime_error("memory archive record exceeds the read limit or has invalid identity");
    }
    try {
        payload_inflater inflater(expected_raw, retain_payload, std::move(consumer));
        if (format == 0) {
            const auto compressed_size = fs::file_size(path);
            if (!descriptor.empty() || !compressed_size || (max_payload_bytes > 0 && compressed_size > max_payload_bytes + 1024 * 1024)) {
                throw std::runtime_error("memory archive legacy blob size/descriptor is invalid");
            }
            auto scratch = llama_storage::shared_workspace().try_acquire(archive_io_chunk + 8192);
            if (!scratch) {
                throw llama_storage::workspace_busy_error(
                    workspace_denial("memory archive legacy-read scratch", archive_io_chunk + 8192));
            }
            std::array<unsigned char, archive_io_chunk> input{};
            std::ifstream                               stream(path, std::ios::binary);
            if (!stream) {
                throw std::runtime_error("memory archive blob is unavailable");
            }
            uint64_t remaining = compressed_size;
            while (remaining) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(remaining, input.size()));
                stream.read(reinterpret_cast<char *>(input.data()), static_cast<std::streamsize>(n));
                if (static_cast<size_t>(stream.gcount()) != n) {
                    throw std::runtime_error("memory archive blob read was incomplete");
                }
                inflater.consume(input.data(), n);
                remaining -= n;
            }
        } else if (format == 1) {
            const auto                    expected = parse_storage_metadata(descriptor, expected_raw);
            llama_storage::stream_options options;
            options.cache_root            = cache_root.u8string();
            options.logical_bytes         = expected.logical_bytes;
            options.maximum_logical_bytes = expected.logical_bytes;
            options.integrity_chunk_bytes = expected.chunk_bytes;
            auto reader                   = llama_storage::stream_reader::open(path.u8string(), expected, options);
            reader->visit_verified(0, reader->logical_size(), [&](uint64_t, const unsigned char * bytes, size_t n) {
                inflater.consume(bytes, n);
            });
            reader->verify_all();  // Already visited leaves are not reread by the engine.
        } else {
            throw std::runtime_error("memory archive blob format is unsupported");
        }
        return inflater.finish(expected_hash);
    } catch (const llama_storage::workspace_busy_error & e) {
        if (rethrow_workspace_busy) throw;
        throw std::runtime_error(temporary_storage_unavailable(e));
    } catch (const std::exception & e) {
        throw std::runtime_error(std::string("memory archive blob integrity/decompression validation failed: ") +
                                 e.what());
    }
}

struct stored_blob {
    fs::path    relative;
    uint64_t    bytes  = 0;
    int         format = 0;
    std::string metadata;
};

class archive_directory_pins {
#if defined(_WIN32)
    struct close_handle {
        void operator()(void * h) const noexcept {
            if (h) {
                CloseHandle(h);
            }
        }
    };

    llama_storage::workspace_ticket                  metadata;
    std::vector<std::unique_ptr<void, close_handle>> handles;
#endif
  public:
    explicit archive_directory_pins(const fs::path & target) {
#if defined(_WIN32)
        metadata = llama_storage::shared_workspace().try_acquire(512 * 1024);
        if (!metadata) {
            throw llama_storage::workspace_busy_error(
                workspace_denial("memory archive directory metadata", 512 * 1024));
        }
        const auto absolute = fs::absolute(target).lexically_normal();
        if (absolute.native().size() > 32767) {
            throw std::runtime_error("memory archive directory path is too long");
        }
        handles.reserve(128);
        fs::path current = absolute.root_path();
        auto     pin     = [&](const fs::path & path, bool create) {
            if (handles.size() >= 128) {
                throw std::runtime_error("memory archive directory nesting limit exceeded");
            }
            if (create && !CreateDirectoryW(path.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) {
                throw std::runtime_error("memory archive blob directory cannot be created");
            }
            HANDLE h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                           OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                throw std::runtime_error("memory archive blob directory cannot be pinned");
            }
            std::unique_ptr<void, close_handle> owned(h);
            BY_HANDLE_FILE_INFORMATION          info{};
            if (!GetFileInformationByHandle(h, &info) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                throw std::runtime_error("memory archive blob directory is unsafe/reparse");
            }
            handles.push_back(std::move(owned));
        };
        pin(current, false);
        for (const auto & part : absolute.relative_path()) {
            current /= part;
            pin(current, true);
        }
#else
        fs::create_directories(target);
#endif
    }
};

stored_blob write_blob_streamed(const fs::path &    profile,
                                const fs::path &    cache_root,
                                const std::string & raw_hash,
                                const std::string & payload,
                                uint64_t            admitted_bound,
                                uint64_t            disk_reserve_bytes) {
    // A concurrent archive or SSD state save can hold the shared workspace
    // briefly; wait for it instead of failing the request on the first attempt.
    llama_storage::workspace_wait_scope wait(std::chrono::seconds(30));
    auto scratch = llama_storage::shared_workspace().try_acquire(archive_io_chunk + 8192);
    if (!scratch) {
        throw llama_storage::workspace_busy_error(
            workspace_denial("memory archive compression scratch", archive_io_chunk + 8192));
    }
    codec_stream                                compressor(true);
    std::array<unsigned char, archive_io_chunk> output{};
    const std::string                           nonce     = digest(anonymous_branch_nonce()).substr(0, 24);
    const auto                                  directory = profile / "blobs" / raw_hash.substr(0, 2);
    archive_directory_pins                      directory_pins(directory);
    const auto                                  temporary = directory / (raw_hash + ".tmp-" + nonce);
    const auto                                  final     = directory / (raw_hash + ".sdeflate-v1-" + nonce);
    llama_storage::stream_options               options;
    options.cache_root            = cache_root.u8string();
    options.reserve_disk_bytes    = disk_reserve_bytes;
    options.maximum_logical_bytes = compress_bound_u64(payload.size());
    auto   writer                 = llama_storage::stream_writer::create(temporary.u8string(), options);
    size_t offset                 = 0;
    bool   finished               = false;
    while (!finished) {
        if (!compressor.value.avail_in && offset < payload.size()) {
            const auto n = static_cast<unsigned>(std::min<size_t>(payload.size() - offset, archive_io_chunk));
            compressor.value.next_in  = reinterpret_cast<const unsigned char *>(payload.data() + offset);
            compressor.value.avail_in = n;
            offset += n;
        }
        compressor.value.next_out  = output.data();
        compressor.value.avail_out = static_cast<unsigned>(output.size());
        const auto   before        = compressor.value.avail_in;
        const int    code          = mz_deflate(&compressor.value, offset == payload.size() ? MZ_FINISH : MZ_NO_FLUSH);
        const size_t produced      = output.size() - compressor.value.avail_out;
        if (produced) {
            writer->append(output.data(), produced);
        }
        if (code == MZ_STREAM_END) {
            finished = true;
        } else if (code != MZ_OK) {
            throw std::runtime_error("memory archive streaming compression failed");
        } else if (!produced && before == compressor.value.avail_in) {
            throw std::runtime_error("memory archive compression made no progress");
        }
    }
    const auto result = writer->finish();
    if (result.physical_bytes > admitted_bound || !result.logical_bytes ||
        result.logical_bytes > options.maximum_logical_bytes) {
        throw std::runtime_error("memory archive streamed generation exceeded its checked quota bound");
    }
    stored_blob blob;
    blob.format   = 1;
    blob.relative = fs::path("blobs") / raw_hash.substr(0, 2) / final.filename();
    blob.bytes    = result.physical_bytes;
    blob.metadata = storage_metadata(result);
    writer->publish_as(final.u8string());  // Held-handle NO-replace, before SQLite commit.
    return blob;
}

void begin(sqlite_db & db) {
    db.execute("BEGIN IMMEDIATE");
}

void commit(sqlite_db & db) {
    db.execute("COMMIT");
}

void rollback(sqlite_db & db) noexcept {
    try {
        db.execute("ROLLBACK");
    } catch (...) {
    }
}

uint64_t archive_used_bytes(sqlite_db & db, const fs::path & directory) {
    (void) db;
#if defined(LLAMA_MEMORY_ARCHIVE_TESTING)
    if (archive_quota_walk_test_failure.load(std::memory_order_relaxed)) {
        throw fs::filesystem_error("injected memory archive profile quota accounting failure", directory,
                                   std::make_error_code(std::errc::permission_denied));
    }
#endif
    // Count the physical profile tree, including orphaned blobs left by a
    // crash between durable blob publication and SQLite commit. Counting only
    // indexed blobs would make those bytes invisible to the quota.
    uint64_t                         bytes = 0;
    std::error_code                  ec;
    fs::recursive_directory_iterator it(directory, fs::directory_options::none, ec), end;
    if (ec) {
        throw std::runtime_error("memory archive profile quota accounting could not enumerate the profile tree: " +
                                 ec.message());
    }
    while (it != end) {
        const auto status = it->symlink_status(ec);
        if (ec) {
            throw std::runtime_error("memory archive profile quota accounting could not inspect an entry: " +
                                     ec.message());
        }
        if (fs::is_symlink(status)) {
            throw std::runtime_error(
                "memory archive profile quota accounting refuses symbolic links in the profile tree");
        }
        if (fs::is_regular_file(status)) {
            const auto size = it->file_size(ec);
            if (ec) {
                throw std::runtime_error("memory archive profile quota accounting could not stat a file: " +
                                         ec.message());
            }
            if (size > std::numeric_limits<uint64_t>::max() - bytes) {
                throw std::runtime_error("memory archive profile quota accounting overflowed");
            }
            bytes += size;
        }
        it.increment(ec);
        if (ec) {
            throw std::runtime_error("memory archive profile quota accounting failed during directory traversal: " +
                                     ec.message());
        }
    }
    return bytes;
}

bool read_stored_used_bytes(sqlite_db & db, uint64_t & out) {
    statement q(db, "SELECT value FROM profile_meta WHERE key='used_bytes'");
    if (sqlite3_step(q.value) == SQLITE_ROW && sqlite3_column_type(q.value, 0) == SQLITE_INTEGER) {
        const int64_t v = sqlite3_column_int64(q.value, 0);
        if (v >= 0) {
            out = static_cast<uint64_t>(v);
            return true;
        }
    }
    return false;
}

void write_stored_used_bytes(sqlite_db & db, uint64_t bytes) {
    const int64_t clamped = bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
            ? std::numeric_limits<int64_t>::max() : static_cast<int64_t>(bytes);
    statement up(db, "INSERT OR REPLACE INTO profile_meta(key,value) VALUES('used_bytes',?1)");
    sqlite3_bind_int64(up.value, 1, clamped);
    if (sqlite3_step(up.value) != SQLITE_DONE) {
        throw std::runtime_error("memory archive used_bytes counter update failed");
    }
}

uint64_t reconcile_and_store_used_bytes(sqlite_db & db, const fs::path & directory) {
    const uint64_t walked = archive_used_bytes(db, directory);
    write_stored_used_bytes(db, walked);
    return walked;
}

uint64_t get_effective_used_bytes(sqlite_db & db, const fs::path & directory, bool force_reconcile) {
    if (!force_reconcile) {
        uint64_t cached = 0;
        if (read_stored_used_bytes(db, cached)) {
            return cached;
        }
    }
    return reconcile_and_store_used_bytes(db, directory);
}

std::string quote_fts_query(const std::string & query) {
    static const std::set<std::string> stop_words = {
        "a",      "an",   "and",    "are",   "as",    "at",    "be",   "but",   "by",    "can",  "could", "did", "do",
        "does",   "for",  "from",   "had",   "has",   "have",  "he",   "her",   "here",  "hers", "him",   "his", "how",
        "if",     "in",   "into",   "is",    "it",    "its",   "me",   "my",    "of",    "on",   "or",    "our", "ours",
        "please", "she",  "should", "that",  "the",   "their", "them", "there", "they",  "this", "to",    "was", "we",
        "were",   "what", "when",   "where", "which", "who",   "will", "with",  "would", "you",  "your",
    };
    std::vector<std::string> raw_terms;
    std::string              current;
    for (const unsigned char c : query) {
        if (std::isalnum(c) || c >= 0x80 || c == '_') {
            current.push_back(static_cast<char>(c));
        } else if (!current.empty()) {
            raw_terms.push_back(std::move(current));
            current.clear();
        }
        if (raw_terms.size() >= 128) {
            break;
        }
    }
    if (!current.empty() && raw_terms.size() < 128) {
        raw_terms.push_back(std::move(current));
    }

    std::vector<std::string> prioritized;
    std::set<std::string>    seen;
    for (const auto & term : raw_terms) {
        if (term.size() < 2) {
            continue;
        }
        std::string folded = term;
        std::transform(folded.begin(), folded.end(), folded.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (stop_words.count(folded) || !seen.insert(folded).second) {
            continue;
        }
        prioritized.push_back(term);
    }
    if (prioritized.empty()) {
        for (const auto & term : raw_terms) {
            if (term.size() < 2) {
                continue;
            }
            std::string folded = term;
            std::transform(folded.begin(), folded.end(), folded.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (seen.insert(folded).second) {
                prioritized.push_back(term);
            }
        }
    }
    if (prioritized.size() > 24) {
        std::stable_sort(prioritized.begin(), prioritized.end(), [](const std::string & a, const std::string & b) {
            auto has_digit = [](const std::string & s) {
                return std::any_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
            };
            const bool da = has_digit(a);
            const bool db = has_digit(b);
            if (da != db) {
                return da > db;
            }
            return a.size() > b.size();
        });
        prioritized.resize(24);
    }
    std::string result;
    for (const auto & term : prioritized) {
        if (!result.empty()) {
            result += " OR ";
        }
        result += '"';
        for (const char c : term) {
            if (c == '"') {
                result += '"';
            }
            result += c;
        }
        result += '"';
    }
    return result;
}

void index_event_text(sqlite_db & db, const std::string & source_id, const std::string & text) {
    constexpr size_t segment_bytes = 32 * 1024;
    constexpr size_t overlap_bytes = 256;
    size_t           start         = 0;
    do {
        size_t end = std::min(text.size(), start + segment_bytes);
        while (end < text.size() && end > start && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) {
            ++end;
        }
        const auto segment = text.substr(start, end - start);
        statement  fts(db, "INSERT INTO event_fts_segments(source_id,byte_offset,text) VALUES(?1,?2,?3)");
        bind_text(fts.value, 1, source_id);
        sqlite3_bind_int64(fts.value, 2, static_cast<sqlite3_int64>(start));
        bind_text(fts.value, 3, segment);
        if (sqlite3_step(fts.value) != SQLITE_DONE) {
            throw std::runtime_error("memory archive segmented search index write failed");
        }
        if (end >= text.size()) {
            break;
        }
        start = end > overlap_bytes ? end - overlap_bytes : end;
        while (start > 0 && start < text.size() && (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) {
            --start;
        }
        if (start >= end) {
            start = end;
        }
    } while (start < text.size());
}

bool is_working_state_v2_kind(const std::string & kind) {
    return kind == "working_state_v2_head" || kind == "working_state_v2_page" || kind == "working_state_v2_entry" ||
           kind == "working_state_v2_chunk";
}

std::string auxiliary_index_text(const std::string & kind, const json & payload) {
    if (kind == "working_state_v2_chunk") {
        if (!payload.is_object() || !payload.contains("text") || !payload.at("text").is_string()) {
            throw std::runtime_error("working-state v2 chunk has no searchable exact text");
        }
        return payload.at("text").get<std::string>();
    }
    if (kind == "working_state_v2_head" || kind == "working_state_v2_page" || kind == "working_state_v2_entry") {
        return {};
    }
    return extract_text(payload, max_payload_bytes > 0 ? max_payload_bytes : std::numeric_limits<size_t>::max());
}

void repair_event_text_index(sqlite_db & db, const std::string & source_id, const std::string & text) {
    statement remove_segments(db, "DELETE FROM event_fts_segments WHERE source_id=?1");
    bind_text(remove_segments.value, 1, source_id);
    if (sqlite3_step(remove_segments.value) != SQLITE_DONE) {
        throw std::runtime_error("memory archive existing segmented index repair failed");
    }
    statement remove_legacy(db, "DELETE FROM event_fts WHERE source_id=?1");
    bind_text(remove_legacy.value, 1, source_id);
    if (sqlite3_step(remove_legacy.value) != SQLITE_DONE) {
        throw std::runtime_error("memory archive existing legacy index repair failed");
    }
    if (!text.empty()) {
        index_event_text(db, source_id, text);
    }
}

struct stored_event {
    std::string source_id;
    std::string payload_hash;
    std::string role;
    std::string kind;
    std::string text;
};

std::vector<stored_event> branch_events(sqlite_db & db, const std::string & conversation, const std::string & branch) {
    statement stmt(db,
                   "SELECT e.source_id,e.payload_sha256,e.role,e.kind,e.text FROM branch_events b JOIN events e ON "
                   "e.source_id=b.source_id "
                   "WHERE b.conversation_id=?1 AND b.branch_id=?2 ORDER BY b.seq");
    bind_text(stmt.value, 1, conversation);
    bind_text(stmt.value, 2, branch);
    std::vector<stored_event> result;
    while (sqlite3_step(stmt.value) == SQLITE_ROW) {
        auto col = [&](int i) {
            const auto * p = sqlite3_column_text(stmt.value, i);
            return p ? std::string(reinterpret_cast<const char *>(p)) : std::string();
        };
        result.push_back({ col(0), col(1), col(2), col(3), col(4) });
    }
    return result;
}

bool bounded_branch_sources(const std::vector<std::string> & source_ids) {
    if (source_ids.empty() || source_ids.size() > MAX_BRANCH_VIEW_SOURCE_IDS) {
        return false;
    }
    size_t bytes = 0;
    for (const auto & source : source_ids) {
        if (!valid_identity_part(source, 128) || source.size() > MAX_BRANCH_VIEW_SOURCE_BYTES - bytes) {
            return false;
        }
        bytes += source.size();
    }
    return true;
}

std::string branch_view_tag(const identity &                 id,
                            const std::string &              branch,
                            const std::vector<std::string> & source_ids,
                            uint64_t                         watermark) {
    return digest(id.profile_id + "\n" + id.conversation_id + "\n" + branch + "\n" + json(source_ids).dump() + "\n" +
                  std::to_string(watermark));
}

json normalize_assistant_echo(const json & message) {
    if (!message.is_object()) {
        return message;
    }
    json copy = message;
    copy.erase("reasoning_content");
    for (const auto * key : { "name", "tool_call_id" }) {
        if (copy.contains(key) &&
            (copy.at(key).is_null() || (copy.at(key).is_string() && copy.at(key).get<std::string>().empty()))) {
            copy.erase(key);
        }
    }
    if (copy.contains("tool_calls") &&
        (copy.at("tool_calls").is_null() || (copy.at("tool_calls").is_array() && copy.at("tool_calls").empty()))) {
        copy.erase("tool_calls");
    }
    if (!copy.contains("content") || copy.at("content").is_null()) {
        copy["content"] = "";
    }
    return copy;
}

// Responses represents ordinary text as [{"type":"text","text":...}],
// while the archive also contains the equivalent OpenAI chat string form.
// Canonicalize only that lossless subset. Any extra fields or non-text part
// make the shape ineligible, preserving multimodal/typed payload identity.
bool normalize_plain_text_content(json & message) {
    if (!message.is_object() || !message.contains("content")) {
        return false;
    }
    auto & content = message["content"];
    if (content.is_string()) {
        return true;
    }
    if (!content.is_array() || content.size() != 1) {
        return false;
    }
    const auto & part = content.front();
    if (!part.is_object() || part.size() != 2 || !part.contains("type") || !part.at("type").is_string() ||
        part.at("type") != "text" || !part.contains("text") || !part.at("text").is_string()) {
        return false;
    }
    content = part.at("text");
    return true;
}

bool load_event_payload(sqlite_db & db, const fs::path & profile, const stored_event & saved, json & payload) {
    statement stmt(db,
                   "SELECT e.payload_sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata FROM "
                   "events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1");
    bind_text(stmt.value, 1, saved.source_id);
    if (sqlite3_step(stmt.value) != SQLITE_ROW) {
        return false;
    }
    const auto * hash_ptr = sqlite3_column_text(stmt.value, 0);
    const auto * path_ptr = sqlite3_column_text(stmt.value, 1);
    if (!hash_ptr || !path_ptr) {
        return false;
    }
    const auto        raw_bytes  = static_cast<uint64_t>(sqlite3_column_int64(stmt.value, 2));
    const int         format     = blob_storage_format(stmt.value, 3);
    const std::string descriptor = blob_text(stmt.value, 4, 4096);
    const std::string hash       = blob_text(stmt.value, 0, 64);
    payload = json::parse(read_blob(checked_blob_path(profile, fs::u8path(blob_text(stmt.value, 1, 512)), hash, format),
                                    raw_bytes, hash, format, descriptor, profile.parent_path()));
    return true;
}

bool json_equal_unordered(const json & a, const json & b) {
    if (a.is_object()) {
        if (!b.is_object() || a.size() != b.size()) {
            return false;
        }
        for (auto it = a.begin(); it != a.end(); ++it) {
            if (!b.contains(it.key()) || !json_equal_unordered(it.value(), b.at(it.key()))) {
                return false;
            }
        }
        return true;
    }
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!json_equal_unordered(a.at(i), b.at(i))) {
                return false;
            }
        }
        return true;
    }
    if (b.is_object() || b.is_array()) {
        return false;
    }
    return a == b;
}

bool assistant_echo_matches(sqlite_db &          db,
                            const fs::path &     profile,
                            const stored_event & saved,
                            const json &         incoming_msg) {
    if (saved.kind != "assistant_output" || !incoming_msg.is_object() ||
        json_string(incoming_msg, "role") != "assistant") {
        return false;
    }
    try {
        json saved_json;
        if (!load_event_payload(db, profile, saved, saved_json)) {
            return false;
        }
        // Key-order-independent exact match accepts clients (such as Argus
        // member loops) that echo reasoning_content verbatim alongside
        // tool_calls, without relaxing non-matching reasoning rejections.
        // Note: server_memory_archive::json is ordered_json, whose operator==
        // is key-order-sensitive.
        if (json_equal_unordered(saved_json, incoming_msg)) {
            return true;
        }
        if (incoming_msg.contains("reasoning_content") && incoming_msg.at("reasoning_content").is_string() &&
            !incoming_msg.at("reasoning_content").get<std::string>().empty()) {
            return false;
        }
        auto saved_echo    = normalize_assistant_echo(saved_json);
        auto incoming_echo = normalize_assistant_echo(incoming_msg);
        if (saved_echo == incoming_echo) {
            return true;
        }
        if (!normalize_plain_text_content(saved_echo) || !normalize_plain_text_content(incoming_echo)) {
            return false;
        }
        return saved_echo.dump() == incoming_echo.dump();
    } catch (...) {
        return false;
    }
}

bool transcript_text_shape_matches(sqlite_db &          db,
                                   const fs::path &     profile,
                                   const stored_event & saved,
                                   const json &         incoming_msg) {
    if ((saved.kind != "message" && saved.kind != "compaction_summary") || !incoming_msg.is_object() ||
        json_string(incoming_msg, "role") != saved.role) {
        return false;
    }
    auto incoming_normalized = incoming_msg;
    if (!normalize_plain_text_content(incoming_normalized)) {
        return false;
    }
    try {
        json saved_payload;
        if (!load_event_payload(db, profile, saved, saved_payload) || !saved_payload.is_object() ||
            json_string(saved_payload, "role") != saved.role) {
            return false;
        }
        if (!normalize_plain_text_content(saved_payload)) {
            return false;
        }
        return saved_payload.dump() == incoming_normalized.dump();
    } catch (...) {
        return false;
    }
}

bool transcript_message_matches(sqlite_db &          db,
                                const fs::path &     profile,
                                const stored_event & saved,
                                const json &         incoming_msg) {
    return assistant_echo_matches(db, profile, saved, incoming_msg) ||
           transcript_text_shape_matches(db, profile, saved, incoming_msg);
}

void link_branch_archive_event(sqlite_db &         db,
                               const std::string & conversation,
                               const std::string & branch,
                               const std::string & source_id,
                               uint64_t            visible_after_seq) {
    // The duplicate guard aborts when this source is already linked to the
    // branch with different metadata. The recorded link is authoritative:
    // re-linking is idempotent, and a conflicting retry must not fail the turn.
    {
        statement existing(db,
                "SELECT visible_after_seq FROM branch_archive_events "
                "WHERE conversation_id=?1 AND branch_id=?2 AND source_id=?3");
        bind_text(existing.value, 1, conversation);
        bind_text(existing.value, 2, branch);
        bind_text(existing.value, 3, source_id);
        const int rc = sqlite3_step(existing.value);
        if (rc == SQLITE_ROW) {
            const auto have = static_cast<uint64_t>(sqlite3_column_int64(existing.value, 0));
            if (have != visible_after_seq) {
                std::fprintf(stderr, "archive link %s already recorded at visible_after_seq=%llu (requested %llu); keeping the existing link\n",
                        source_id.c_str(), static_cast<unsigned long long>(have),
                        static_cast<unsigned long long>(visible_after_seq));
            }
            return;
        }
        if (rc != SQLITE_DONE) {
            throw std::runtime_error(std::string("memory archive source lineage lookup failed: ") +
                    sqlite3_errmsg(db.handle) + " (source=" + source_id + ")");
        }
    }
    statement link(db,
                   "INSERT OR IGNORE INTO branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) "
                   "VALUES(?1,?2,?3,?4)");
    bind_text(link.value, 1, conversation);
    bind_text(link.value, 2, branch);
    bind_text(link.value, 3, source_id);
    sqlite3_bind_int64(link.value, 4, static_cast<sqlite3_int64>(visible_after_seq));
    int rc = SQLITE_DONE;
    for (int attempt = 0; attempt < 4; ++attempt) {
        rc = sqlite3_step(link.value);
        if (rc == SQLITE_DONE) return;
        // A concurrent archive writer can hold the database briefly; the
        // connection's busy timeout covers most of it, retry the rest.
        if (rc == SQLITE_BUSY || rc == SQLITE_LOCKED) {
            sqlite3_reset(link.value);
            std::this_thread::sleep_for(std::chrono::milliseconds(100 * (attempt + 1)));
            continue;
        }
        break;
    }
    throw std::runtime_error(std::string("memory archive source lineage update failed: ") +
            sqlite3_errmsg(db.handle) + " (rc=" + std::to_string(rc) + ", source=" + source_id + ")");
}

std::string new_source_id(const std::string & profile_id,
                          const std::string & conversation,
                          const std::string & branch,
                          uint64_t            seq,
                          const std::string & payload_hash) {
    return "evt-" +
           digest(profile_id + "\n" + conversation + "\n" + branch + "\n" + std::to_string(seq) + "\n" + payload_hash);
}

std::string new_auxiliary_source_id(const identity &    id,
                                    const std::string & branch,
                                    const std::string & kind,
                                    const std::string & dedupe_key) {
    return "aux-" + digest(id.profile_id + "\n" + id.conversation_id + "\n" + branch + "\n" + kind + "\n" + dedupe_key);
}

bool insert_event(sqlite_db &         db,
                  const std::string & profile_id,
                  const fs::path &    profile,
                  const fs::path &    profile_root,
                  uint64_t            quota_bytes,
                  uint64_t            reserve_bytes,
                  const std::string & conversation,
                  const std::string & branch,
                  uint64_t            seq,
                  const std::string & role,
                  const std::string & kind,
                  const std::string & status,
                  const std::string & payload,
                  const std::string & text,
                  std::string &       source_id,
                  bool                transcript_event = true,
                  const std::string & forced_source_id = {},
                  uint64_t *          running_used_io  = nullptr,
                  bool                force_reconcile  = false) {
    const std::string payload_hash = digest(payload);
    source_id = forced_source_id.empty() ? new_source_id(profile_id, conversation, branch, seq, payload_hash) :
                                           forced_source_id;
    if (transcript_event) {
        statement exists(db, "SELECT 1 FROM branch_events WHERE conversation_id=?1 AND branch_id=?2 AND seq=?3");
        bind_text(exists.value, 1, conversation);
        bind_text(exists.value, 2, branch);
        sqlite3_bind_int64(exists.value, 3, static_cast<sqlite3_int64>(seq));
        if (sqlite3_step(exists.value) == SQLITE_ROW) {
            return false;
        }
    }

    if (max_payload_bytes > 0 && payload.size() > max_payload_bytes) {
        throw std::runtime_error("memory archive source exceeds the per-record size limit");
    }
    stored_blob blob;
    blob.relative   = fs::path("blobs") / payload_hash.substr(0, 2) / (payload_hash + ".deflate");
    bool blob_known = false;
    {
        statement existing(db,
                           "SELECT relative_path,raw_bytes,compressed_bytes,storage_format,storage_metadata FROM blobs "
                           "WHERE sha256=?1");
        bind_text(existing.value, 1, payload_hash);
        if (sqlite3_step(existing.value) == SQLITE_ROW) {
            if (sqlite3_column_int64(existing.value, 1) != static_cast<sqlite3_int64>(payload.size()) ||
                sqlite3_column_int64(existing.value, 2) <= 0) {
                throw std::runtime_error("memory archive existing blob metadata is invalid");
            }
            blob.relative   = fs::u8path(blob_text(existing.value, 0, 512));
            blob.bytes      = static_cast<uint64_t>(sqlite3_column_int64(existing.value, 2));
            blob.format     = blob_storage_format(existing.value, 3);
            blob.metadata   = blob_text(existing.value, 4, 4096);
            const auto path = checked_blob_path(profile, blob.relative, payload_hash, blob.format);
            if (!fs::is_regular_file(path) || fs::file_size(path) != blob.bytes) {
                throw std::runtime_error("memory archive index refers to a missing or resized content blob");
            }
            if (blob.format == 1 &&
                parse_storage_metadata(blob.metadata, payload.size()).physical_bytes != blob.bytes) {
                throw std::runtime_error("memory archive indexed descriptor size is inconsistent");
            }
            if (blob.format == 0 && !blob.metadata.empty()) {
                throw std::runtime_error("memory archive legacy descriptor must be empty");
            }
            blob_known = true;
        }
    }
    const auto legacy_path = checked_blob_path(
        profile, fs::path("blobs") / payload_hash.substr(0, 2) / (payload_hash + ".deflate"), payload_hash, 0);
    const bool legacy_orphan = !blob_known && fs::exists(legacy_path);
    if (legacy_orphan) {
        read_blob(legacy_path, payload.size(), payload_hash);
        blob.bytes = fs::file_size(legacy_path);
    }
    uint64_t blob_estimate = 0;
    if (!blob_known && !legacy_orphan) {
        llama_storage::stream_options options;
        options.cache_root            = profile_root.u8string();
        options.maximum_logical_bytes = compress_bound_u64(payload.size());
        blob_estimate = llama_storage::stream_physical_size_bound(options.maximum_logical_bytes, options);
    }
    // Charge physical frames, including table/footer/padding; orphan files are
    // already included in archive_used_bytes. Never silently raise the quota.
    const uint64_t index_estimate = static_cast<uint64_t>(text.size()) * 3 + 64 * 1024;
    const bool     owns_used_row  = (running_used_io == nullptr);
    uint64_t       used           = owns_used_row
            ? get_effective_used_bytes(db, profile, force_reconcile)
            : *running_used_io;
    if (quota_bytes > 0 && (used > quota_bytes || index_estimate > quota_bytes - used ||
        blob_estimate > quota_bytes - used - index_estimate)) {
        throw std::runtime_error(
            "memory archive profile quota reached; existing archive and prompt projection were preserved");
    }
    if (reserve_bytes > 0) {
        std::error_code ec;
        const auto      free = fs::space(profile_root, ec).available;
        if (ec || free < reserve_bytes || index_estimate > free - reserve_bytes ||
            blob_estimate > free - reserve_bytes - index_estimate) {
            throw std::runtime_error(
                "memory archive free-space reserve would be crossed; existing archive and prompt projection were "
                "preserved");
        }
    }
    if (!blob_known) {
        if (!legacy_orphan) {
            const uint64_t blob_reserve = reserve_bytes > 0
                ? (reserve_bytes > std::numeric_limits<uint64_t>::max() - index_estimate
                    ? std::numeric_limits<uint64_t>::max() : reserve_bytes + index_estimate)
                : 0ull;
            blob = write_blob_streamed(profile, profile_root, payload_hash, payload, blob_estimate, blob_reserve);
        }
        if (blob.bytes <= std::numeric_limits<uint64_t>::max() - used) {
            used += blob.bytes;
        }
        if (owns_used_row) {
            write_stored_used_bytes(db, used);
        } else {
            *running_used_io = used;
        }
        statement insert_blob(
            db,
            "INSERT INTO blobs(sha256,relative_path,raw_bytes,compressed_bytes,storage_format,storage_metadata) "
            "VALUES(?1,?2,?3,?4,?5,?6)");
        bind_text(insert_blob.value, 1, payload_hash);
        bind_text(insert_blob.value, 2, blob.relative.generic_u8string());
        sqlite3_bind_int64(insert_blob.value, 3, static_cast<sqlite3_int64>(payload.size()));
        sqlite3_bind_int64(insert_blob.value, 4, static_cast<sqlite3_int64>(blob.bytes));
        sqlite3_bind_int(insert_blob.value, 5, blob.format);
        bind_text(insert_blob.value, 6, blob.metadata);
        if (sqlite3_step(insert_blob.value) != SQLITE_DONE) {
            throw std::runtime_error("memory archive blob index failed");
        }
    }

    {
        statement insert(db,
                         "INSERT INTO "
                         "events(source_id,payload_sha256,blob_sha256,role,kind,status,text,created_ms,payload_schema_"
                         "version) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,1)");
        bind_text(insert.value, 1, source_id);
        bind_text(insert.value, 2, payload_hash);
        bind_text(insert.value, 3, payload_hash);
        bind_text(insert.value, 4, role);
        bind_text(insert.value, 5, kind);
        bind_text(insert.value, 6, status);
        bind_text(insert.value, 7, text);
        const auto timestamp = std::stoll(now_ms());
        sqlite3_bind_int64(insert.value, 8, timestamp);
        if (sqlite3_step(insert.value) != SQLITE_DONE) {
            throw std::runtime_error("memory archive event journal write failed");
        }
    }
    if (transcript_event) {
        statement link(db, "INSERT INTO branch_events(conversation_id,branch_id,seq,source_id) VALUES(?1,?2,?3,?4)");
        bind_text(link.value, 1, conversation);
        bind_text(link.value, 2, branch);
        sqlite3_bind_int64(link.value, 3, static_cast<sqlite3_int64>(seq));
        bind_text(link.value, 4, source_id);
        if (sqlite3_step(link.value) != SQLITE_DONE) {
            throw std::runtime_error("memory archive branch index write failed");
        }
    }
    if (!is_working_state_v2_kind(kind) || !text.empty()) {
        index_event_text(db, source_id, text);
    }
    return true;
}

}  // namespace

#if defined(LLAMA_MEMORY_ARCHIVE_TESTING)
namespace test_support {
void set_archive_quota_walk_failure(bool fail) {
    archive_quota_walk_test_failure.store(fail, std::memory_order_relaxed);
}
}  // namespace test_support
#endif

struct source_scan::impl {
    fs::path      database_path;
    std::string   profile_id;
    std::string   conversation_id;
    std::string   branch_id;
    uint64_t      rowid_cutoff    = 0;
    sqlite3_int64 source_revision = 0;
    std::string   snapshot_identity;
    std::string   after_source_id;
    bool          valid    = true;
    bool          finished = false;
};

struct source_index_lease::impl {
    fs::path database_path;
    std::string lease_id;
};

source_index_lease::source_index_lease() = default;
source_index_lease::~source_index_lease() { reset(); }
source_index_lease::source_index_lease(source_index_lease && other) noexcept = default;
source_index_lease & source_index_lease::operator=(source_index_lease && other) noexcept {
    if (this != &other) {
        reset();
        pimpl = std::move(other.pimpl);
    }
    return *this;
}
source_index_lease::operator bool() const noexcept { return pimpl && !pimpl->lease_id.empty(); }
void source_index_lease::reset() noexcept {
    if (!pimpl) return;
    try {
        sqlite_db db(pimpl->database_path);
        begin(db);
        statement remove(db, "DELETE FROM source_index_leases WHERE lease_id=?1");
        bind_text(remove.value, 1, pimpl->lease_id);
        if (sqlite3_step(remove.value) == SQLITE_DONE) commit(db);
        else rollback(db);
    } catch (...) {
        // Keep the durable lease for conservative stale-process recovery.
    }
    pimpl.reset();
}

source_scan::source_scan(std::unique_ptr<impl> state) : pimpl(std::move(state)) {}

source_scan::~source_scan()                                         = default;
source_scan::source_scan(source_scan && other) noexcept             = default;
source_scan & source_scan::operator=(source_scan && other) noexcept = default;

std::string source_scan::snapshot_identity() const {
    return pimpl && pimpl->valid ? pimpl->snapshot_identity : std::string();
}

std::string source_scan::source_revision_identity() const {
    return pimpl && pimpl->valid
            ? source_scan_identity(pimpl->profile_id, pimpl->conversation_id, pimpl->branch_id,
                    0, static_cast<uint64_t>(pimpl->source_revision))
            : std::string();
}

std::unique_ptr<source_scan> source_scan::restart_snapshot(std::string & error) {
    error.clear();
    if (!pimpl || !pimpl->valid) {
        error = "memory archive source scan is invalid";
        return {};
    }
    try {
        auto state = std::make_unique<impl>(*pimpl);
        state->after_source_id.clear();
        state->finished                        = false;
        auto                         restarted = std::unique_ptr<source_scan>(new source_scan(std::move(state)));
        std::vector<source_metadata> probe;
        bool                         done = false;
        if (!restarted->next(1, probe, done, error)) {
            pimpl->valid = false;
            return {};
        }
        restarted->pimpl->after_source_id.clear();
        restarted->pimpl->finished = false;
        return restarted;
    } catch (const std::exception & e) {
        pimpl->valid = false;
        error        = e.what();
        return {};
    }
}

bool source_scan::next(size_t page_entries, std::vector<source_metadata> & out, bool & done, std::string & error) {
    out.clear();
    done = false;
    error.clear();
    if (!pimpl || !pimpl->valid) {
        error = "memory archive source scan is invalid";
        return false;
    }
    if (page_entries == 0 || page_entries > 4096) {
        pimpl->valid = false;
        error        = "memory archive source scan page size must be between 1 and 4096";
        return false;
    }
    try {
        sqlite_read_db db(pimpl->database_path);
        db.execute("BEGIN");
        sqlite3_int64 revision = -1;
        {
            statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, pimpl->conversation_id);
            bind_text(branch.value, 2, pimpl->branch_id);
            if (sqlite3_step(branch.value) != SQLITE_ROW || sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER) {
                throw std::runtime_error("memory archive source scan branch/revision is missing or malformed");
            }
            revision = sqlite3_column_int64(branch.value, 0);
        }
        if (revision < 0 || revision != pimpl->source_revision) {
            throw std::runtime_error("memory archive source scan was invalidated by branch-source revocation");
        }
        if (pimpl->finished) {
            db.execute("COMMIT");
            done = true;
            return true;
        }

        statement query(db,
                        "SELECT link.source_id,e.role,e.kind,e.status,e.payload_sha256,e.blob_sha256,b.raw_bytes "
                        "FROM branch_archive_events AS link LEFT JOIN events AS e ON e.source_id=link.source_id "
                        "LEFT JOIN blobs AS b ON b.sha256=e.blob_sha256 "
                        "WHERE link.conversation_id=?1 AND link.branch_id=?2 AND link.rowid<=?3 AND link.source_id>?4 "
                        "ORDER BY link.source_id LIMIT ?5");
        bind_text(query.value, 1, pimpl->conversation_id);
        bind_text(query.value, 2, pimpl->branch_id);
        sqlite3_bind_int64(query.value, 3, static_cast<sqlite3_int64>(pimpl->rowid_cutoff));
        bind_text(query.value, 4, pimpl->after_source_id);
        sqlite3_bind_int64(query.value, 5, static_cast<sqlite3_int64>(page_entries + 1));

        std::vector<source_metadata> page;
        page.reserve(page_entries);
        std::string page_last_source;
        bool        has_more = false;
        int         step     = SQLITE_OK;
        while ((step = sqlite3_step(query.value)) == SQLITE_ROW) {
            if (page.size() == page_entries) {
                has_more = true;
                break;
            }
            source_metadata item = archive_source_metadata(query.value);
            page_last_source = item.source_id;
            page.push_back(std::move(item));
        }
        if (!has_more && step != SQLITE_DONE) {
            throw std::runtime_error(std::string("memory archive source scan page query failed: ") +
                                     sqlite3_errmsg(db.handle));
        }

        db.execute("COMMIT");
        out = std::move(page);
        if (!page_last_source.empty()) {
            pimpl->after_source_id = std::move(page_last_source);
        }
        pimpl->finished = !has_more;
        done            = pimpl->finished;
        return true;
    } catch (const std::exception & e) {
        out.clear();
        done         = false;
        pimpl->valid = false;
        error        = e.what();
        return false;
    } catch (...) {
        out.clear();
        done         = false;
        pimpl->valid = false;
        error        = "memory archive source scan failed with an unknown error";
        return false;
    }
}

bool source_scan::find(const std::string & source_id, source_metadata & out, bool & found, std::string & error) {
    out = {};
    found = false;
    error.clear();
    if (!pimpl || !pimpl->valid) {
        error = "memory archive source scan is invalid";
        return false;
    }
    try {
        if (!exact_archive_source_id(source_id) || pimpl->source_revision < 0 ||
                pimpl->rowid_cutoff > static_cast<uint64_t>(std::numeric_limits<sqlite3_int64>::max()) ||
                pimpl->snapshot_identity != source_scan_identity(pimpl->profile_id, pimpl->conversation_id,
                        pimpl->branch_id, pimpl->rowid_cutoff, static_cast<uint64_t>(pimpl->source_revision))) {
            throw std::runtime_error("memory archive source lookup ID or scan capability is malformed");
        }
        sqlite_read_db db(pimpl->database_path);
        db.execute("BEGIN");
        {
            statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, pimpl->conversation_id);
            bind_text(branch.value, 2, pimpl->branch_id);
            if (sqlite3_step(branch.value) != SQLITE_ROW || sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER ||
                    sqlite3_column_int64(branch.value, 0) != pimpl->source_revision) {
                throw std::runtime_error("memory archive source lookup was invalidated by branch-source revocation");
            }
        }
        statement query(db,
                "SELECT link.source_id,e.role,e.kind,e.status,e.payload_sha256,e.blob_sha256,b.raw_bytes "
                "FROM branch_archive_events AS link LEFT JOIN events AS e ON e.source_id=link.source_id "
                "LEFT JOIN blobs AS b ON b.sha256=e.blob_sha256 "
                "WHERE link.conversation_id=?1 AND link.branch_id=?2 AND link.rowid<=?3 AND link.source_id=?4");
        bind_text(query.value, 1, pimpl->conversation_id);
        bind_text(query.value, 2, pimpl->branch_id);
        bind_i64(query.value, 3, static_cast<sqlite3_int64>(pimpl->rowid_cutoff));
        bind_text(query.value, 4, source_id);
        const int rc = sqlite3_step(query.value);
        if (rc == SQLITE_ROW) {
            out = archive_source_metadata(query.value);
            if (out.source_id != source_id || sqlite3_step(query.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive source lookup returned duplicate or mismatched metadata");
            }
            found = true;
        } else if (rc != SQLITE_DONE) {
            throw std::runtime_error(std::string("memory archive source lookup failed: ") + sqlite3_errmsg(db.handle));
        }
        db.execute("COMMIT");
        return true;
    } catch (const std::exception & e) {
        out = {};
        found = false;
        pimpl->valid = false;
        error = e.what();
        return false;
    } catch (...) {
        out = {};
        found = false;
        pimpl->valid = false;
        error = "memory archive source lookup failed with an unknown error";
        return false;
    }
}

frozen_summary_prepare_result frozen_summary_prepare_result::ready(json state) {
    frozen_summary_prepare_result result;
    result.status = frozen_summary_prepare_status::ready;
    result.state  = std::move(state);
    return result;
}

frozen_summary_prepare_result frozen_summary_prepare_result::unavailable(std::string reason) {
    frozen_summary_prepare_result result;
    result.status = frozen_summary_prepare_status::unavailable;
    result.error  = std::move(reason);
    return result;
}

frozen_summary_prepare_result frozen_summary_prepare_result::archive_failure(std::string reason) {
    frozen_summary_prepare_result result;
    result.status = frozen_summary_prepare_status::archive_failure;
    result.error  = std::move(reason);
    return result;
}

archive::archive() :
    archive(default_root(),
            env_u64("LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES", default_quota_bytes),
            env_u64("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", default_reserve_bytes)) {}

archive::archive(fs::path root, uint64_t quota_bytes, uint64_t reserve_bytes) :
    root_(std::move(root)),
    quota_bytes_(quota_bytes),
    reserve_bytes_(reserve_bytes),
    quota_mu_(std::make_shared<std::mutex>()),
    reconciled_profiles_(std::make_shared<std::set<std::string>>()) {}

bool archive::ensure_quota_reconciled(const fs::path & profile) const {
    if (!quota_mu_ || !reconciled_profiles_) return true;
    const std::string key = profile.lexically_normal().u8string();
    std::lock_guard<std::mutex> lock(*quota_mu_);
    return reconciled_profiles_->insert(key).second;
}

void archive::mark_quota_dirty(const fs::path & profile) const {
    if (!quota_mu_ || !reconciled_profiles_) return;
    const std::string key = profile.lexically_normal().u8string();
    std::lock_guard<std::mutex> lock(*quota_mu_);
    reconciled_profiles_->erase(key);
}

#include "server-memory-archive-cold-tier.inc"

fs::path archive::profile_dir(const identity & id) const {
    return root_ / digest(id.profile_id);
}

std::unique_ptr<source_scan> archive::open_source_scan(const identity &    id,
                                                       const std::string & branch_id,
                                                       std::string &       error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512)) {
        error = "profile, conversation and bounded branch are required for an archive source scan";
        return {};
    }
    try {
        const auto profile       = profile_dir(id);
        const auto database_path = profile / "archive.sqlite";
        if (!fs::is_regular_file(database_path)) {
            error = "archive source scan branch does not exist";
            return {};
        }
        sqlite_db db(database_path);  // Apply serialized additive schema migrations.
        db.execute("BEGIN");          // Pin cutoff and revocation revision to one short read snapshot.
        sqlite3_int64 revision     = 0;
        bool          branch_found = false;
        {
            statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, id.conversation_id);
            bind_text(branch.value, 2, branch_id);
            branch_found =
                sqlite3_step(branch.value) == SQLITE_ROW && sqlite3_column_type(branch.value, 0) == SQLITE_INTEGER;
            if (branch_found) {
                revision = sqlite3_column_int64(branch.value, 0);
            }
        }
        if (!branch_found) {
            db.execute("ROLLBACK");
            error = "archive source scan branch does not exist";
            return {};
        }
        if (revision < 0) {
            throw std::runtime_error("archive source scan branch revision is invalid");
        }
        sqlite3_int64 rowid_cutoff = 0;
        {
            statement cutoff(
                db,
                "SELECT COALESCE(MAX(rowid),0) FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(cutoff.value, 1, id.conversation_id);
            bind_text(cutoff.value, 2, branch_id);
            if (sqlite3_step(cutoff.value) != SQLITE_ROW || sqlite3_column_type(cutoff.value, 0) != SQLITE_INTEGER) {
                throw std::runtime_error("archive source scan link watermark is invalid");
            }
            rowid_cutoff = sqlite3_column_int64(cutoff.value, 0);
        }
        if (rowid_cutoff < 0) {
            throw std::runtime_error("archive source scan link watermark is negative");
        }
        db.execute("COMMIT");

        auto state             = std::make_unique<source_scan::impl>();
        state->database_path   = database_path;
        state->profile_id      = id.profile_id;
        state->conversation_id = id.conversation_id;
        state->branch_id       = branch_id;
        state->source_revision = revision;
        state->rowid_cutoff    = static_cast<uint64_t>(rowid_cutoff);
        state->snapshot_identity =
            source_scan_identity(id.profile_id, id.conversation_id, branch_id, static_cast<uint64_t>(rowid_cutoff),
                                 static_cast<uint64_t>(revision));
        return std::unique_ptr<source_scan>(new source_scan(std::move(state)));
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    }
}

bool archive::publish_source_index_manifest(source_scan &       scan,
                                            const std::string & owner_key_sha256,
                                            const std::string & catalog_sha256,
                                            const std::string & bounded_json_payload,
                                            std::string &       generation_id,
                                            std::string &       error) {
    generation_id.clear();
    error.clear();
    if (!hex64(owner_key_sha256) || !hex64(catalog_sha256)) {
        error = "source index owner key or catalog SHA-256 is invalid";
        return false;
    }
    if (!scan.pimpl || !scan.pimpl->valid || !scan.pimpl->finished) {
        error = "source index publication requires a completed valid source scan";
        return false;
    }

    bool stale_scan = false;
    try {
        const auto & capability = *scan.pimpl;
        identity     scan_identity{ capability.profile_id, capability.conversation_id, capability.branch_id, false };
        if (!scan_identity || !valid_identity_part(capability.branch_id, 512) || capability.source_revision < 0 ||
            capability.rowid_cutoff > static_cast<uint64_t>(std::numeric_limits<sqlite3_int64>::max()) ||
            capability.snapshot_identity != source_scan_identity(capability.profile_id, capability.conversation_id,
                                                                 capability.branch_id, capability.rowid_cutoff,
                                                                 static_cast<uint64_t>(capability.source_revision))) {
            throw std::runtime_error("source index publication scan capability is malformed");
        }
        const auto expected_path = fs::absolute(profile_dir(scan_identity) / "archive.sqlite").lexically_normal();
        const auto captured_path = fs::absolute(capability.database_path).lexically_normal();
        if (expected_path != captured_path || !fs::is_regular_file(expected_path)) {
            throw std::runtime_error("source index publication scan belongs to another archive profile");
        }
        std::string payload_error;
        if (!validate_manifest_json(bounded_json_payload, capability.snapshot_identity, catalog_sha256,
                                    payload_error)) {
            throw std::invalid_argument(payload_error);
        }
        const std::string new_generation = source_index_generation_id(
            owner_key_sha256, catalog_sha256, capability.snapshot_identity, bounded_json_payload);

        sqlite_db db(expected_path);
        begin(db);
        try {
            sqlite3_int64 current_revision = -1;
            {
                statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(branch.value, 1, capability.conversation_id);
                bind_text(branch.value, 2, capability.branch_id);
                const int rc = sqlite3_step(branch.value);
                if (rc != SQLITE_ROW || sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER) {
                    stale_scan = true;
                    throw std::runtime_error("source index publication branch/revision is missing or malformed");
                }
                current_revision = sqlite3_column_int64(branch.value, 0);
            }
            if (current_revision < 0 || current_revision != capability.source_revision) {
                stale_scan = true;
                throw std::runtime_error("source index publication scan was invalidated by branch-source revocation");
            }
            uint64_t          catalog_count  = 0;
            const std::string actual_catalog = archive_source_catalog_digest(
                db, capability.conversation_id, capability.branch_id, capability.rowid_cutoff, catalog_count);
            (void) catalog_count;
            if (actual_catalog != catalog_sha256) {
                stale_scan = true;
                throw std::runtime_error("source index publication catalog does not match its pinned scan");
            }

            const json payload_document = json::parse(bounded_json_payload);
            if (!payload_document.is_object() || !payload_document.contains("file_id") ||
                !payload_document["file_id"].is_string()) {
                throw std::invalid_argument("source index manifest is missing its registered immutable file ID");
            }
            const std::string file_id = payload_document["file_id"].get<std::string>();
            if (!hex32(file_id)) throw std::invalid_argument("source index manifest immutable file ID is invalid");

            bool          exists = false;
            std::string   old_generation, old_catalog, old_snapshot, old_payload;
            sqlite3_int64 old_cutoff = 0, old_revision = 0;
            {
                statement existing(
                    db,
                    "SELECT generation_id,catalog_sha256,snapshot_identity,rowid_cutoff,source_revision,payload_json "
                    "FROM source_index_manifests WHERE conversation_id=?1 AND branch_id=?2 AND owner_key_sha256=?3");
                bind_text(existing.value, 1, capability.conversation_id);
                bind_text(existing.value, 2, capability.branch_id);
                bind_text(existing.value, 3, owner_key_sha256);
                const int rc = sqlite3_step(existing.value);
                if (rc == SQLITE_ROW) {
                    exists         = true;
                    old_generation = manifest_column_text(existing.value, 0, 64, "generation ID");
                    old_catalog    = manifest_column_text(existing.value, 1, 64, "stored catalog hash");
                    old_snapshot   = manifest_column_text(existing.value, 2, 64, "stored snapshot identity");
                    if (sqlite3_column_type(existing.value, 3) != SQLITE_INTEGER ||
                        sqlite3_column_type(existing.value, 4) != SQLITE_INTEGER) {
                        throw std::runtime_error("source index active manifest cutoff or revision is malformed");
                    }
                    old_cutoff   = sqlite3_column_int64(existing.value, 3);
                    old_revision = sqlite3_column_int64(existing.value, 4);
                    old_payload  = manifest_column_text(existing.value, 5, 32 * 1024, "stored JSON payload");
                    if (!hex64(old_generation) || !hex64(old_catalog) || !hex64(old_snapshot) || old_cutoff < 0 ||
                        old_revision < 0) {
                        throw std::runtime_error("source index active manifest metadata is malformed");
                    }
                    std::string old_payload_error;
                    if (old_snapshot != source_scan_identity(capability.profile_id, capability.conversation_id,
                                                             capability.branch_id, static_cast<uint64_t>(old_cutoff),
                                                             static_cast<uint64_t>(old_revision)) ||
                        !validate_manifest_json(old_payload, old_snapshot, old_catalog, old_payload_error) ||
                        source_index_generation_id(owner_key_sha256, old_catalog, old_snapshot, old_payload) !=
                            old_generation) {
                        throw std::runtime_error(old_payload_error.empty() ?
                                                     "source index active manifest generation identity is invalid" :
                                                     old_payload_error);
                    }
                } else if (rc != SQLITE_DONE) {
                    throw std::runtime_error("source index active manifest lookup failed");
                }
            }

            if (exists && old_revision == capability.source_revision) {
                if (static_cast<uint64_t>(old_cutoff) > capability.rowid_cutoff) {
                    throw std::runtime_error("older source scan cannot replace a newer active manifest");
                }
                if (static_cast<uint64_t>(old_cutoff) == capability.rowid_cutoff) {
                    if (old_generation == new_generation && old_catalog == catalog_sha256 &&
                        old_snapshot == capability.snapshot_identity && old_payload == bounded_json_payload) {
                        commit(db);
                        generation_id = new_generation;
                        return true;
                    }
                    throw std::runtime_error("conflicting source index manifest already exists for this scan");
                }
            } else if (exists && old_revision > capability.source_revision) {
                throw std::runtime_error("source index manifest revision is newer than the publication scan");
            }

            {
                statement registered(db,
                    "SELECT generation_id,state FROM source_index_files WHERE file_id=?1 AND conversation_id=?2 "
                    "AND branch_id=?3 AND owner_key_sha256=?4");
                bind_text(registered.value, 1, file_id);
                bind_text(registered.value, 2, capability.conversation_id);
                bind_text(registered.value, 3, capability.branch_id);
                bind_text(registered.value, 4, owner_key_sha256);
                const int ready_rc = sqlite3_step(registered.value);
                const bool generation_matches = ready_rc == SQLITE_ROW &&
                    (sqlite3_column_type(registered.value, 0) == SQLITE_NULL ||
                     manifest_column_text(registered.value, 0, 64, "registered generation ID") == new_generation);
                if (!generation_matches || sqlite3_column_type(registered.value, 1) != SQLITE_INTEGER ||
                    sqlite3_column_int(registered.value, 1) != 1) {
                    throw std::runtime_error("source index manifest does not reference a ready, registered immutable file");
                }
                if (sqlite3_column_type(registered.value, 0) == SQLITE_NULL) {
                    statement bind_generation(db, "UPDATE source_index_files SET generation_id=?2 WHERE file_id=?1 AND state=1 AND generation_id IS NULL");
                    bind_text(bind_generation.value, 1, file_id); bind_text(bind_generation.value, 2, new_generation);
                    if (sqlite3_step(bind_generation.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1)
                        throw std::runtime_error("source index file generation binding failed");
                }
            }

            if (exists) {
                statement update(
                    db,
                    "UPDATE source_index_manifests SET generation_id=?4,catalog_sha256=?5,snapshot_identity=?6,"
                    "rowid_cutoff=?7,source_revision=?8,payload_json=?9 "
                    "WHERE conversation_id=?1 AND branch_id=?2 AND owner_key_sha256=?3");
                bind_text(update.value, 1, capability.conversation_id);
                bind_text(update.value, 2, capability.branch_id);
                bind_text(update.value, 3, owner_key_sha256);
                bind_text(update.value, 4, new_generation);
                bind_text(update.value, 5, catalog_sha256);
                bind_text(update.value, 6, capability.snapshot_identity);
                bind_i64(update.value, 7, static_cast<sqlite3_int64>(capability.rowid_cutoff));
                bind_i64(update.value, 8, capability.source_revision);
                bind_text(update.value, 9, bounded_json_payload);
                if (sqlite3_step(update.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1) {
                    throw std::runtime_error("source index active manifest update failed");
                }
            } else {
                statement insert(
                    db,
                    "INSERT INTO source_index_manifests(conversation_id,branch_id,owner_key_sha256,generation_id,"
                    "catalog_sha256,snapshot_identity,rowid_cutoff,source_revision,payload_json) "
                    "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)");
                bind_text(insert.value, 1, capability.conversation_id);
                bind_text(insert.value, 2, capability.branch_id);
                bind_text(insert.value, 3, owner_key_sha256);
                bind_text(insert.value, 4, new_generation);
                bind_text(insert.value, 5, catalog_sha256);
                bind_text(insert.value, 6, capability.snapshot_identity);
                bind_i64(insert.value, 7, static_cast<sqlite3_int64>(capability.rowid_cutoff));
                bind_i64(insert.value, 8, capability.source_revision);
                bind_text(insert.value, 9, bounded_json_payload);
                if (sqlite3_step(insert.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1) {
                    throw std::runtime_error("source index active manifest insert failed");
                }
            }

            statement final_revision(db,
                                     "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(final_revision.value, 1, capability.conversation_id);
            bind_text(final_revision.value, 2, capability.branch_id);
            if (sqlite3_step(final_revision.value) != SQLITE_ROW ||
                sqlite3_column_type(final_revision.value, 0) != SQLITE_INTEGER ||
                sqlite3_column_int64(final_revision.value, 0) != capability.source_revision) {
                stale_scan = true;
                throw std::runtime_error("source index publication scan changed before commit");
            }
            const auto profile = profile_dir(scan_identity);
            const uint64_t used = get_effective_used_bytes(db, profile, ensure_quota_reconciled(profile));
            if (quota_bytes_ > 0 && used > quota_bytes_) {
                throw std::runtime_error("source index publication exceeds the archive profile quota");
            }
            if (reserve_bytes_ > 0) {
                std::error_code space_error;
                const auto free_bytes = fs::space(profile, space_error).available;
                if (space_error || free_bytes < reserve_bytes_) {
                    throw std::runtime_error("source index publication would cross the archive free-space reserve");
                }
            }
            commit(db);
            generation_id = new_generation;
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        if (stale_scan && scan.pimpl) {
            scan.pimpl->valid = false;
        }
        error = e.what();
        generation_id.clear();
        return false;
    } catch (...) {
        if (stale_scan && scan.pimpl) {
            scan.pimpl->valid = false;
        }
        error = "source index manifest publication failed";
        generation_id.clear();
        return false;
    }
}

bool archive::begin_source_index_build(const identity & id, const std::string & branch_id,
                                       const std::string & owner_key_sha256, const std::string & file_id,
                                       std::string & error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !hex64(owner_key_sha256) || !hex32(file_id)) {
        error = "source index build identity is invalid";
        return false;
    }
    try {
        const auto database_path = profile_dir(id) / "archive.sqlite";
        sqlite_db db(database_path);
        begin(db);
        try {
            statement branch(db, "SELECT 1 FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, id.conversation_id);
            bind_text(branch.value, 2, branch_id);
            if (sqlite3_step(branch.value) != SQLITE_ROW)
                throw std::runtime_error("source index build requires an existing archive branch");
            statement insert(db,
                "INSERT INTO source_index_files(file_id,conversation_id,branch_id,owner_key_sha256,generation_id,"
                "volume_id,file_identity,physical_bytes,state,claim_id,claim_pid,claim_instance,build_pid,build_instance,created_ms) "
                "VALUES(?1,?2,?3,?4,NULL,NULL,NULL,0,0,NULL,NULL,NULL,?5,?6,?7)");
            bind_text(insert.value, 1, file_id);
            bind_text(insert.value, 2, id.conversation_id);
            bind_text(insert.value, 3, branch_id);
            bind_text(insert.value, 4, owner_key_sha256);
            bind_i64(insert.value, 5, static_cast<sqlite3_int64>(current_process_id()));
            bind_text(insert.value, 6, current_process_instance());
            bind_i64(insert.value, 7, std::stoll(now_ms()));
            if (sqlite3_step(insert.value) != SQLITE_DONE)
                throw std::runtime_error("source index build intent already exists or could not be recorded");
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    } catch (...) {
        error = "source index build intent failed";
        return false;
    }
}

bool archive::record_source_index_file_ready(const identity & id, const std::string & branch_id,
                                             const std::string & owner_key_sha256, const std::string & file_id,
                                             const std::string & generation_id,
                                             const source_index_file_identity & filesystem_id,
                                             uint64_t physical_bytes, std::string & error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !hex64(owner_key_sha256) || !hex32(file_id) ||
        (!generation_id.empty() && !hex64(generation_id)) || !valid_identity_part(filesystem_id.volume_id, 256) ||
        !valid_identity_part(filesystem_id.file_id, 256) ||
        physical_bytes > static_cast<uint64_t>(std::numeric_limits<sqlite3_int64>::max())) {
        error = "source index immutable file identity is invalid";
        return false;
    }
    try {
        sqlite_db db(profile_dir(id) / "archive.sqlite");
        begin(db);
        try {
            const auto process_instance = current_process_instance();
            statement update(db,
                "UPDATE source_index_files SET generation_id=?5,volume_id=?6,file_identity=?7,physical_bytes=?8,state=1 "
                "WHERE file_id=?1 AND conversation_id=?2 AND branch_id=?3 AND owner_key_sha256=?4 AND state=0 "
                "AND build_pid=?9 AND build_instance=?10");
            bind_text(update.value, 1, file_id);
            bind_text(update.value, 2, id.conversation_id);
            bind_text(update.value, 3, branch_id);
            bind_text(update.value, 4, owner_key_sha256);
            if (generation_id.empty()) sqlite3_bind_null(update.value, 5); else bind_text(update.value, 5, generation_id);
            bind_text(update.value, 6, filesystem_id.volume_id);
            bind_text(update.value, 7, filesystem_id.file_id);
            bind_i64(update.value, 8, static_cast<sqlite3_int64>(physical_bytes));
            bind_i64(update.value, 9, static_cast<sqlite3_int64>(current_process_id()));
            bind_text(update.value, 10, process_instance);
            if (sqlite3_step(update.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1)
                throw std::runtime_error("source index build intent is missing, stale, or already finalized");
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    } catch (...) {
        error = "source index immutable file registration failed";
        return false;
    }
}

bool archive::get_source_index_manifest(const identity &    id,
                                        const std::string & branch_id,
                                        const std::string & owner_key_sha256,
                                        std::string &       json_payload,
                                        std::string &       generation_id,
                                        std::string &       error) {
    json_payload.clear();
    generation_id.clear();
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !hex64(owner_key_sha256)) {
        error = "source index manifest lookup identity or owner key is invalid";
        return false;
    }
    try {
        const auto database_path = profile_dir(id) / "archive.sqlite";
        if (!fs::is_regular_file(database_path)) {
            error = "source index manifest does not exist";
            return false;
        }
        sqlite_db db(database_path);
        db.execute("BEGIN");
        try {
            statement manifest(
                db,
                "SELECT generation_id,catalog_sha256,snapshot_identity,rowid_cutoff,source_revision,payload_json "
                "FROM source_index_manifests WHERE conversation_id=?1 AND branch_id=?2 AND owner_key_sha256=?3");
            bind_text(manifest.value, 1, id.conversation_id);
            bind_text(manifest.value, 2, branch_id);
            bind_text(manifest.value, 3, owner_key_sha256);
            if (sqlite3_step(manifest.value) != SQLITE_ROW) {
                throw std::runtime_error("source index manifest does not exist for this branch and owner");
            }
            const std::string stored_generation = manifest_column_text(manifest.value, 0, 64, "generation ID");
            const std::string stored_catalog    = manifest_column_text(manifest.value, 1, 64, "catalog hash");
            const std::string stored_snapshot   = manifest_column_text(manifest.value, 2, 64, "snapshot identity");
            if (sqlite3_column_type(manifest.value, 3) != SQLITE_INTEGER ||
                sqlite3_column_type(manifest.value, 4) != SQLITE_INTEGER) {
                throw std::runtime_error("source index manifest cutoff or revision is malformed");
            }
            const sqlite3_int64 cutoff         = sqlite3_column_int64(manifest.value, 3);
            const sqlite3_int64 revision       = sqlite3_column_int64(manifest.value, 4);
            const std::string   stored_payload = manifest_column_text(manifest.value, 5, 32 * 1024, "JSON payload");
            if (!hex64(stored_generation) || !hex64(stored_catalog) || !hex64(stored_snapshot) || cutoff < 0 ||
                revision < 0 ||
                stored_snapshot != source_scan_identity(id.profile_id, id.conversation_id, branch_id,
                                                        static_cast<uint64_t>(cutoff),
                                                        static_cast<uint64_t>(revision))) {
                throw std::runtime_error("source index manifest scope or metadata is invalid");
            }
            {
                statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(branch.value, 1, id.conversation_id);
                bind_text(branch.value, 2, branch_id);
                if (sqlite3_step(branch.value) != SQLITE_ROW ||
                    sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER ||
                    sqlite3_column_int64(branch.value, 0) != revision) {
                    throw std::runtime_error("source index manifest was invalidated by branch-source revocation");
                }
            }
            uint64_t catalog_count = 0;
            if (archive_source_catalog_digest(db, id.conversation_id, branch_id, static_cast<uint64_t>(cutoff),
                                              catalog_count) != stored_catalog) {
                throw std::runtime_error("source index manifest catalog is stale or corrupt");
            }
            (void) catalog_count;
            std::string payload_error;
            if (!validate_manifest_json(stored_payload, stored_snapshot, stored_catalog, payload_error) ||
                source_index_generation_id(owner_key_sha256, stored_catalog, stored_snapshot, stored_payload) !=
                    stored_generation) {
                throw std::runtime_error(
                    payload_error.empty() ? "source index manifest generation identity is invalid" : payload_error);
            }
            db.execute("COMMIT");
            json_payload  = stored_payload;
            generation_id = stored_generation;
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        json_payload.clear();
        generation_id.clear();
        return false;
    } catch (...) {
        error = "source index manifest lookup failed";
        json_payload.clear();
        generation_id.clear();
        return false;
    }
}

bool archive::acquire_source_index_manifest(const identity & id, const std::string & branch_id,
        const std::string & owner_key_sha256, std::string & json_payload, std::string & generation_id,
        std::string & file_id, source_index_file_identity & filesystem_id,
        source_index_lease & lease, std::string & error) {
    json_payload.clear(); generation_id.clear(); file_id.clear(); filesystem_id = {}; lease.reset(); error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !hex64(owner_key_sha256)) {
        error = "source index lease identity is invalid"; return false;
    }
    try {
        const auto database_path = profile_dir(id) / "archive.sqlite";
        sqlite_db db(database_path); begin(db);
        try {
            statement row(db, "SELECT generation_id,catalog_sha256,snapshot_identity,rowid_cutoff,source_revision,payload_json "
                "FROM source_index_manifests WHERE conversation_id=?1 AND branch_id=?2 AND owner_key_sha256=?3");
            bind_text(row.value, 1, id.conversation_id); bind_text(row.value, 2, branch_id); bind_text(row.value, 3, owner_key_sha256);
            if (sqlite3_step(row.value) != SQLITE_ROW) throw std::runtime_error("source index manifest does not exist");
            const auto gen = manifest_column_text(row.value, 0, 64, "generation ID");
            const auto cat = manifest_column_text(row.value, 1, 64, "catalog hash");
            const auto snap = manifest_column_text(row.value, 2, 64, "snapshot identity");
            if (sqlite3_column_type(row.value, 3) != SQLITE_INTEGER || sqlite3_column_type(row.value, 4) != SQLITE_INTEGER)
                throw std::runtime_error("source index manifest cutoff or revision is malformed");
            const auto cutoff = sqlite3_column_int64(row.value, 3), revision = sqlite3_column_int64(row.value, 4);
            const auto payload = manifest_column_text(row.value, 5, 32 * 1024, "JSON payload");
            if (!hex64(gen) || !hex64(cat) || !hex64(snap) || cutoff < 0 || revision < 0 ||
                snap != source_scan_identity(id.profile_id, id.conversation_id, branch_id, uint64_t(cutoff), uint64_t(revision)))
                throw std::runtime_error("source index manifest scope is invalid");
            statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, id.conversation_id); bind_text(branch.value, 2, branch_id);
            if (sqlite3_step(branch.value) != SQLITE_ROW || sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER ||
                sqlite3_column_int64(branch.value, 0) != revision)
                throw std::runtime_error("source index manifest was invalidated by source revocation");
            uint64_t count = 0;
            if (archive_source_catalog_digest(db, id.conversation_id, branch_id, uint64_t(cutoff), count) != cat)
                throw std::runtime_error("source index manifest catalog is stale or corrupt");
            std::string payload_error;
            if (!validate_manifest_json(payload, snap, cat, payload_error)) throw std::runtime_error(payload_error);
            const json doc = json::parse(payload);
            if (!doc.is_object() || !doc.contains("file_id") || !doc["file_id"].is_string())
                throw std::runtime_error("source index manifest file ID is missing");
            const auto fid = doc["file_id"].get<std::string>();
            if (!hex32(fid) || source_index_generation_id(owner_key_sha256, cat, snap, payload) != gen)
                throw std::runtime_error("source index manifest generation identity is invalid");
            statement file(db, "SELECT generation_id,volume_id,file_identity,state FROM source_index_files WHERE file_id=?1 "
                "AND conversation_id=?2 AND branch_id=?3 AND owner_key_sha256=?4");
            bind_text(file.value, 1, fid); bind_text(file.value, 2, id.conversation_id); bind_text(file.value, 3, branch_id);
            bind_text(file.value, 4, owner_key_sha256);
            const int file_rc = sqlite3_step(file.value);
            if (file_rc == SQLITE_DONE) {
                // Legacy manifests have no identity provenance. Preserve them
                // permanently from automatic retirement rather than guessing.
                statement legacy(db, "INSERT INTO source_index_files(file_id,conversation_id,branch_id,owner_key_sha256,generation_id,"
                    "volume_id,file_identity,physical_bytes,state,claim_id,claim_pid,claim_instance,build_pid,build_instance,created_ms) "
                    "VALUES(?1,?2,?3,?4,?5,NULL,NULL,0,3,NULL,NULL,NULL,0,'legacy',?6)");
                bind_text(legacy.value, 1, fid); bind_text(legacy.value, 2, id.conversation_id); bind_text(legacy.value, 3, branch_id);
                bind_text(legacy.value, 4, owner_key_sha256); bind_text(legacy.value, 5, gen); bind_i64(legacy.value, 6, std::stoll(now_ms()));
                if (sqlite3_step(legacy.value) != SQLITE_DONE) throw std::runtime_error("legacy source index could not be protected");
            } else {
                if (file_rc != SQLITE_ROW || sqlite3_column_type(file.value, 3) != SQLITE_INTEGER ||
                    manifest_column_text(file.value, 0, 64, "registered generation ID") != gen)
                    throw std::runtime_error("source index file registration is malformed");
                const int state = sqlite3_column_int(file.value, 3);
                if (state != 1 && state != 3) throw std::runtime_error("active source index file is being retired");
                if (state == 1) {
                    filesystem_id.volume_id = manifest_column_text(file.value, 1, 256, "filesystem volume ID");
                    filesystem_id.file_id = manifest_column_text(file.value, 2, 256, "filesystem file ID");
                }
            }
            const auto lease_id = random_hex_id();
            statement add(db, "INSERT INTO source_index_leases(lease_id,file_id,conversation_id,branch_id,owner_key_sha256,generation_id,"
                "process_pid,process_instance,created_ms) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)");
            bind_text(add.value, 1, lease_id); bind_text(add.value, 2, fid); bind_text(add.value, 3, id.conversation_id);
            bind_text(add.value, 4, branch_id); bind_text(add.value, 5, owner_key_sha256); bind_text(add.value, 6, gen);
            bind_i64(add.value, 7, sqlite3_int64(current_process_id())); bind_text(add.value, 8, current_process_instance());
            bind_i64(add.value, 9, std::stoll(now_ms()));
            if (sqlite3_step(add.value) != SQLITE_DONE) throw std::runtime_error("source index lease insert failed");
            commit(db);
            auto state = std::make_unique<source_index_lease::impl>(); state->database_path = database_path; state->lease_id = lease_id;
            lease.pimpl = std::move(state); json_payload = payload; generation_id = gen; file_id = fid;
            return true;
        } catch (...) { rollback(db); throw; }
    } catch (const std::exception & e) {
        json_payload.clear(); generation_id.clear(); file_id.clear(); filesystem_id = {}; lease.reset(); error = e.what(); return false;
    }
}

bool archive::page_source_index_retirement_candidates(const identity & id, const std::string & after_file_id,
        size_t page_entries, std::vector<source_index_retirement_candidate> & out,
        std::string & next_after_file_id, bool & done, std::string & error) {
    out.clear(); next_after_file_id.clear(); done = false; error.clear();
    if (!id || (!after_file_id.empty() && !hex32(after_file_id)) || !page_entries || page_entries > 256) {
        error = "source index retirement page request is invalid"; return false;
    }
    try {
        sqlite_db db(profile_dir(id) / "archive.sqlite");
        statement rows(db, "SELECT f.conversation_id,f.branch_id,f.owner_key_sha256,f.generation_id,f.file_id,"
            "f.volume_id,f.file_identity,f.physical_bytes,f.state,f.claim_id,f.claim_pid,f.claim_instance "
            "FROM source_index_files f WHERE f.state IN (1,2) AND f.file_id>?1 "
            "AND NOT EXISTS(SELECT 1 FROM source_index_manifests m JOIN branches b "
            "ON b.conversation_id=m.conversation_id AND b.branch_id=m.branch_id "
            "WHERE m.conversation_id=f.conversation_id AND m.branch_id=f.branch_id "
            "AND m.owner_key_sha256=f.owner_key_sha256 AND m.generation_id=f.generation_id "
            "AND m.source_revision=b.source_revision) "
            "AND NOT EXISTS(SELECT 1 FROM source_index_leases l WHERE l.file_id=f.file_id) ORDER BY f.file_id LIMIT ?2");
        bind_text(rows.value, 1, after_file_id);
        bind_i64(rows.value, 2, static_cast<sqlite3_int64>(page_entries + 1));
        int rc = SQLITE_OK;
        bool has_more = false;
        while ((rc = sqlite3_step(rows.value)) == SQLITE_ROW) {
            if (out.size() == page_entries) { has_more = true; break; }
            source_index_retirement_candidate c;
            c.conversation_id = manifest_column_text(rows.value, 0, 512, "retirement conversation ID");
            c.branch_id = manifest_column_text(rows.value, 1, 512, "retirement branch ID");
            c.owner_key_sha256 = manifest_column_text(rows.value, 2, 64, "retirement owner key");
            if (sqlite3_column_type(rows.value, 3) != SQLITE_NULL)
                c.generation_id = manifest_column_text(rows.value, 3, 64, "retirement generation ID");
            c.file_id = manifest_column_text(rows.value, 4, 32, "retirement file ID");
            c.filesystem_id.volume_id = manifest_column_text(rows.value, 5, 256, "retirement volume ID");
            c.filesystem_id.file_id = manifest_column_text(rows.value, 6, 256, "retirement file identity");
            if (sqlite3_column_type(rows.value, 7) != SQLITE_INTEGER || sqlite3_column_int64(rows.value, 7) < 0 ||
                sqlite3_column_type(rows.value, 8) != SQLITE_INTEGER)
                throw std::runtime_error("source index retirement record is malformed");
            c.physical_bytes = static_cast<uint64_t>(sqlite3_column_int64(rows.value, 7));
            const int state = sqlite3_column_int(rows.value, 8);
            if (state == 2) {
                c.existing_claim_id = manifest_column_text(rows.value, 9, 32, "retirement claim ID");
                if (sqlite3_column_type(rows.value, 10) != SQLITE_INTEGER || sqlite3_column_int64(rows.value, 10) <= 0)
                    throw std::runtime_error("source index retirement process ID is malformed");
                c.claim_process_id = static_cast<uint64_t>(sqlite3_column_int64(rows.value, 10));
                c.claim_process_instance = manifest_column_text(rows.value, 11, 256, "retirement claim process instance");
            } else if (state != 1 || c.existing_claim_id.size()) {
                throw std::runtime_error("source index retirement state is invalid");
            }
            next_after_file_id = c.file_id;
            out.push_back(std::move(c));
        }
        if (!has_more && rc != SQLITE_DONE) throw std::runtime_error("source index retirement scan failed");
        done = !has_more;
        return true;
    } catch (const std::exception & e) { out.clear(); next_after_file_id.clear(); done = false; error = e.what(); return false; }
}

bool archive::claim_source_index_retirement(const identity & id,
        const source_index_retirement_candidate & c, std::string & claim_id, std::string & error) {
    claim_id.clear(); error.clear();
    if (!id || !hex32(c.file_id) || (!c.generation_id.empty() && !hex64(c.generation_id)) || !hex64(c.owner_key_sha256) ||
        !valid_identity_part(c.filesystem_id.volume_id, 256) || !valid_identity_part(c.filesystem_id.file_id, 256)) {
        error = "source index retirement candidate is invalid"; return false;
    }
    try {
        sqlite_db db(profile_dir(id) / "archive.sqlite"); begin(db);
        try {
            statement row(db, "SELECT state,claim_id,claim_pid,claim_instance FROM source_index_files WHERE file_id=?1 "
                "AND conversation_id=?2 AND branch_id=?3 AND owner_key_sha256=?4 AND generation_id IS ?5 "
                "AND volume_id=?6 AND file_identity=?7");
            bind_text(row.value,1,c.file_id); bind_text(row.value,2,c.conversation_id); bind_text(row.value,3,c.branch_id);
            bind_text(row.value,4,c.owner_key_sha256); if(c.generation_id.empty())sqlite3_bind_null(row.value,5);else bind_text(row.value,5,c.generation_id);
            bind_text(row.value,6,c.filesystem_id.volume_id); bind_text(row.value,7,c.filesystem_id.file_id);
            if (sqlite3_step(row.value) != SQLITE_ROW || sqlite3_column_type(row.value,0) != SQLITE_INTEGER)
                throw std::runtime_error("source index retirement record changed");
            const int state = sqlite3_column_int(row.value,0);
            if (state == 2) {
                if (sqlite3_column_type(row.value,1) != SQLITE_TEXT || sqlite3_column_type(row.value,2) != SQLITE_INTEGER ||
                    sqlite3_column_type(row.value,3) != SQLITE_TEXT ||
                    check_process_instance(static_cast<uint64_t>(sqlite3_column_int64(row.value,2)),
                        manifest_column_text(row.value,3,256,"retirement claim owner")) != process_liveness::dead)
                    throw std::runtime_error("source index retirement is claimed or claim liveness is uncertain");
            } else if (state != 1) throw std::runtime_error("source index generation is not ready for retirement");
            statement active(db,"SELECT 1 FROM source_index_manifests m JOIN branches b ON b.conversation_id=m.conversation_id AND b.branch_id=m.branch_id "
                "WHERE m.conversation_id=?1 AND m.branch_id=?2 AND m.owner_key_sha256=?3 AND m.generation_id=?4 AND m.source_revision=b.source_revision");
            bind_text(active.value,1,c.conversation_id);bind_text(active.value,2,c.branch_id);bind_text(active.value,3,c.owner_key_sha256);bind_text(active.value,4,c.generation_id);
            if(sqlite3_step(active.value)==SQLITE_ROW)throw std::runtime_error("active source index generation cannot be retired");
            statement lease(db,"SELECT 1 FROM source_index_leases WHERE file_id=?1 LIMIT 1");bind_text(lease.value,1,c.file_id);
            if(sqlite3_step(lease.value)==SQLITE_ROW)throw std::runtime_error("leased source index generation cannot be retired");
            claim_id=random_hex_id();
            statement update(db,"UPDATE source_index_files SET state=2,claim_id=?2,claim_pid=?3,claim_instance=?4 WHERE file_id=?1");
            bind_text(update.value,1,c.file_id);bind_text(update.value,2,claim_id);
            bind_i64(update.value,3,static_cast<sqlite3_int64>(current_process_id()));bind_text(update.value,4,current_process_instance());
            if(sqlite3_step(update.value)!=SQLITE_DONE||sqlite3_changes(db.handle)!=1)throw std::runtime_error("source index retirement claim failed");
            commit(db);return true;
        } catch (...) { rollback(db); throw; }
    } catch (const std::exception & e) { claim_id.clear();error=e.what();return false; }
}

bool archive::finish_source_index_retirement(const identity & id,
        const source_index_retirement_candidate & c, const std::string & claim_id, bool file_removed,
        std::string & error) {
    error.clear();
    if (!id || !hex32(c.file_id) || !hex32(claim_id)) { error="source index retirement claim is invalid";return false; }
    try {
        sqlite_db db(profile_dir(id)/"archive.sqlite");begin(db);
        try {
            const char * sql = file_removed
                ? "DELETE FROM source_index_files WHERE file_id=?1 AND generation_id IS ?2 AND state=2 AND claim_id=?3"
                : "UPDATE source_index_files SET state=1,claim_id=NULL,claim_pid=NULL,claim_instance=NULL WHERE file_id=?1 AND generation_id IS ?2 AND state=2 AND claim_id=?3";
            statement done(db,sql);bind_text(done.value,1,c.file_id);if(c.generation_id.empty())sqlite3_bind_null(done.value,2);else bind_text(done.value,2,c.generation_id);bind_text(done.value,3,claim_id);
            if(sqlite3_step(done.value)!=SQLITE_DONE||sqlite3_changes(db.handle)!=1)throw std::runtime_error("source index retirement claim changed");
            commit(db);return true;
        } catch (...) {rollback(db);throw;}
    } catch(const std::exception & e){error=e.what();return false;}
}

bool archive::reap_stale_source_index_leases(const identity & id, uint64_t & removed,
        std::string & error, const archive_cancel_fn & cancelled) {
    removed = 0; error.clear();
    if (!id) { error = "source index lease recovery requires an archive profile"; return false; }
    struct lease_row { std::string id; uint64_t pid; std::string instance; };
    try {
        const auto database_path = profile_dir(id) / "archive.sqlite";
        std::string cursor;
        for (;;) {
            if (cancelled && cancelled()) { error = "source index lease recovery was cancelled"; return false; }
            std::vector<lease_row> page;
            {
                sqlite_read_db read(database_path);
                statement rows(read, "SELECT lease_id,process_pid,process_instance FROM source_index_leases "
                    "WHERE lease_id>?1 ORDER BY lease_id LIMIT 64");
                bind_text(rows.value, 1, cursor);
                int rc = SQLITE_OK;
                while ((rc = sqlite3_step(rows.value)) == SQLITE_ROW) {
                    lease_row row;
                    row.id = manifest_column_text(rows.value, 0, 32, "source index lease ID");
                    if (sqlite3_column_type(rows.value, 1) != SQLITE_INTEGER || sqlite3_column_int64(rows.value, 1) <= 0)
                        throw std::runtime_error("source index lease process ID is malformed");
                    row.pid = static_cast<uint64_t>(sqlite3_column_int64(rows.value, 1));
                    row.instance = manifest_column_text(rows.value, 2, 256, "source index process instance");
                    page.push_back(std::move(row));
                }
                if (rc != SQLITE_DONE) throw std::runtime_error("source index lease page query failed");
            }
            if (page.empty()) return true;
            std::vector<lease_row> dead;
            for (const auto & row : page) {
                if (cancelled && cancelled()) { error = "source index lease recovery was cancelled"; return false; }
                cursor = row.id;
                if (check_process_instance(row.pid, row.instance) == process_liveness::dead) dead.push_back(row);
            }
            if (!dead.empty()) {
                sqlite_db write(database_path); begin(write);
                try {
                    uint64_t page_removed = 0;
                    for (const auto & stale : dead) {
                        statement erase(write, "DELETE FROM source_index_leases WHERE lease_id=?1 AND process_pid=?2 AND process_instance=?3");
                        bind_text(erase.value, 1, stale.id);
                        bind_i64(erase.value, 2, static_cast<sqlite3_int64>(stale.pid));
                        bind_text(erase.value, 3, stale.instance);
                        if (sqlite3_step(erase.value) != SQLITE_DONE) throw std::runtime_error("stale source index lease delete failed");
                        page_removed += sqlite3_changes(write.handle) == 1 ? 1 : 0;
                    }
                    commit(write);
                    removed += page_removed;
                } catch (...) { rollback(write); throw; }
            }
        }
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool archive::source_index_admission_remaining(const identity & id, uint64_t & remaining_bytes,
        std::string & error) {
    remaining_bytes = 0;
    error.clear();
    if (!id) {
        error = "source index admission requires a complete archive identity";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        const auto database_path = profile / "archive.sqlite";
        if (!fs::is_regular_file(database_path)) {
            error = "source index admission requires an existing archive profile";
            return false;
        }
        sqlite_db db(database_path);
        begin(db);
        try {
            const uint64_t used = get_effective_used_bytes(db, profile, ensure_quota_reconciled(profile));
            const uint64_t quota_remaining = quota_bytes_ == 0
                ? std::numeric_limits<uint64_t>::max()
                : (used < quota_bytes_ ? quota_bytes_ - used : 0);
            std::error_code space_error;
            const auto free_bytes = fs::space(profile, space_error).available;
            if (space_error) {
                throw std::runtime_error("source index admission could not inspect archive profile free space");
            }
            const uint64_t free_remaining = reserve_bytes_ == 0
                ? free_bytes
                : (free_bytes > reserve_bytes_ ? free_bytes - reserve_bytes_ : 0);
            remaining_bytes = std::min(quota_remaining, free_remaining);
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        remaining_bytes = 0;
        error = e.what();
        return false;
    } catch (...) {
        remaining_bytes = 0;
        error = "source index admission failed";
        return false;
    }
}

bool archive::visit_source_text_staged(source_scan &             scan,
                                       const source_metadata &   expected,
                                       const source_text_sink &  sink,
                                       const archive_cancel_fn & cancelled,
                                       std::string &             error) {
    error.clear();
    bool abort_called = false;
    auto abort_sink   = [&]() noexcept {
        if (abort_called) {
            return;
        }
        abort_called = true;
        if (sink.abort) {
            try {
                sink.abort();
            } catch (...) {
            }
        }
    };
    auto invalidate_scan = [&]() noexcept {
        if (scan.pimpl) {
            scan.pimpl->valid = false;
        }
    };
    bool cancellation_seen = false;
    auto check_cancelled   = [&]() {
        if (cancelled && cancelled()) {
            cancellation_seen = true;
            throw std::runtime_error("memory archive source text visit was cancelled");
        }
    };

    try {
        if (!scan.pimpl || !scan.pimpl->valid || scan.pimpl->snapshot_identity.empty()) {
            throw std::runtime_error("memory archive source scan is invalid");
        }
        if (!sink.stage || (!sink.commit && !sink.commit_with_semantics) || !sink.abort) {
            throw std::invalid_argument("memory archive source text sink requires stage, commit and abort callbacks");
        }
        if (!exact_archive_source_id(expected.source_id) || !hex64(expected.payload_sha256) || expected.role.empty() ||
            expected.kind.empty() || expected.status.empty() || (max_payload_bytes > 0 && expected.raw_bytes > max_payload_bytes)) {
            throw std::invalid_argument("memory archive expected source metadata is invalid");
        }
        const identity scan_identity{ scan.pimpl->profile_id, scan.pimpl->conversation_id, scan.pimpl->branch_id };
        if (!scan_identity || !valid_identity_part(scan.pimpl->branch_id, 512) ||
            scan.pimpl->rowid_cutoff > static_cast<uint64_t>(std::numeric_limits<sqlite3_int64>::max()) ||
            scan.pimpl->source_revision < 0) {
            throw std::runtime_error("memory archive source scan identity or watermarks are invalid");
        }
        const auto expected_database = profile_dir(scan_identity) / "archive.sqlite";
        if (fs::absolute(expected_database).lexically_normal() !=
            fs::absolute(scan.pimpl->database_path).lexically_normal()) {
            throw std::runtime_error("memory archive source scan belongs to a different archive root");
        }
        // This method intentionally closes its first SQLite snapshot before
        // staging. Keep the selected generation pinned through the file open,
        // all callback execution and final snapshot revalidation.
        archive_blob_lease blob_lease(expected_database.parent_path());

        struct checked_blob {
            fs::path        relative;
            int             format = 0;
            std::string     descriptor;
            uint64_t        physical_bytes = 0;
            source_metadata metadata;
        };

        auto load_metadata = [&](sqlite_read_db & db) {
            statement query(
                db,
                "SELECT link.source_id,e.payload_sha256,e.role,e.kind,e.status,e.blob_sha256,"
                "b.sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata,b.compressed_bytes "
                "FROM branch_archive_events AS link "
                "JOIN events AS e ON e.source_id=link.source_id "
                "JOIN blobs AS b ON b.sha256=e.blob_sha256 "
                "WHERE link.conversation_id=?1 AND link.branch_id=?2 AND link.source_id=?3 AND link.rowid<=?4");
            bind_text(query.value, 1, scan.pimpl->conversation_id);
            bind_text(query.value, 2, scan.pimpl->branch_id);
            bind_text(query.value, 3, expected.source_id);
            sqlite3_bind_int64(query.value, 4, static_cast<sqlite3_int64>(scan.pimpl->rowid_cutoff));
            if (sqlite3_step(query.value) != SQLITE_ROW) {
                throw std::runtime_error("memory archive source is not linked in the pinned scan snapshot");
            }
            auto text_field = [&](int column, size_t max_bytes, const char * label, bool allow_empty = false) {
                if (sqlite3_column_type(query.value, column) != SQLITE_TEXT) {
                    throw std::runtime_error(std::string("memory archive source text visit ") + label + " is not text");
                }
                const int    bytes = sqlite3_column_bytes(query.value, column);
                const auto * data  = sqlite3_column_text(query.value, column);
                if (bytes < 0 || (!allow_empty && bytes == 0) || static_cast<size_t>(bytes) > max_bytes || !data) {
                    throw std::runtime_error(std::string("memory archive source text visit ") + label +
                                             " exceeds its bound");
                }
                std::string value(reinterpret_cast<const char *>(data), static_cast<size_t>(bytes));
                if (value.find('\0') != std::string::npos) {
                    throw std::runtime_error(std::string("memory archive source text visit ") + label +
                                             " contains NUL");
                }
                return value;
            };
            checked_blob blob;
            blob.metadata.source_id            = text_field(0, 128, "source ID");
            blob.metadata.payload_sha256       = text_field(1, 64, "payload hash");
            blob.metadata.role                 = text_field(2, 128, "role");
            blob.metadata.kind                 = text_field(3, 128, "kind");
            blob.metadata.status               = text_field(4, 64, "status");
            const std::string event_blob_hash  = text_field(5, 64, "event blob hash");
            const std::string stored_blob_hash = text_field(6, 64, "blob hash");
            blob.relative                      = fs::u8path(text_field(7, 512, "blob relative path"));
            if (sqlite3_column_type(query.value, 8) != SQLITE_INTEGER) {
                throw std::runtime_error("memory archive source text visit raw length is missing");
            }
            const sqlite3_int64 raw_bytes = sqlite3_column_int64(query.value, 8);
            if (raw_bytes < 0 || (max_payload_bytes > 0 && static_cast<uint64_t>(raw_bytes) > max_payload_bytes)) {
                throw std::runtime_error("memory archive source text visit raw length exceeds the archive bound");
            }
            blob.metadata.raw_bytes = static_cast<uint64_t>(raw_bytes);
            blob.format             = blob_storage_format(query.value, 9);
            blob.descriptor         = text_field(10, 4096, "storage metadata", true);
            if (sqlite3_column_type(query.value, 11) != SQLITE_INTEGER || sqlite3_column_int64(query.value, 11) <= 0) {
                throw std::runtime_error("memory archive source physical length is invalid");
            }
            blob.physical_bytes = static_cast<uint64_t>(sqlite3_column_int64(query.value, 11));
            if (!exact_archive_source_id(blob.metadata.source_id) || !hex64(blob.metadata.payload_sha256) ||
                !hex64(event_blob_hash) || !hex64(stored_blob_hash) ||
                blob.metadata.payload_sha256 != event_blob_hash || event_blob_hash != stored_blob_hash ||
                blob.format < 0 || blob.format > 1 || blob.metadata.source_id != expected.source_id ||
                blob.metadata.payload_sha256 != expected.payload_sha256 || blob.metadata.role != expected.role ||
                blob.metadata.kind != expected.kind || blob.metadata.status != expected.status ||
                blob.metadata.raw_bytes != expected.raw_bytes) {
                throw std::runtime_error("memory archive source text visit metadata changed from the scan page");
            }
            if (sqlite3_step(query.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive source text visit found duplicate branch links");
            }
            return blob;
        };
        auto check_revision = [&](sqlite_read_db & db) {
            statement branch(db, "SELECT source_revision FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(branch.value, 1, scan.pimpl->conversation_id);
            bind_text(branch.value, 2, scan.pimpl->branch_id);
            if (sqlite3_step(branch.value) != SQLITE_ROW || sqlite3_column_type(branch.value, 0) != SQLITE_INTEGER) {
                throw std::runtime_error("memory archive source scan branch revision disappeared");
            }
            const sqlite3_int64 revision = sqlite3_column_int64(branch.value, 0);
            if (revision < 0 || revision != scan.pimpl->source_revision) {
                throw std::runtime_error("memory archive source scan was invalidated by branch-source revocation");
            }
        };

        check_cancelled();
        const auto   profile = profile_dir(scan_identity);
        checked_blob blob;
        {
            sqlite_read_db db(scan.pimpl->database_path);
            db.execute("BEGIN");
            check_revision(db);
            blob = load_metadata(db);
            db.execute("COMMIT");
        }
        check_cancelled();
        const auto path = checked_blob_path(profile, blob.relative, blob.metadata.payload_sha256, blob.format);
        auto verify_generation_transition = [&](sqlite_read_db & db, const checked_blob & latest) {
            if (latest.relative == blob.relative && latest.format == blob.format &&
                latest.descriptor == blob.descriptor && latest.physical_bytes == blob.physical_bytes) return;
            // A branch/source identity match alone does not authorize an
            // arbitrary metadata edit. Require the exact journal published in
            // the same transaction as this lossless cold replacement.
            statement lineage(db, "SELECT original_path,replacement_path,raw_bytes,original_bytes,"
                                  "original_format,original_metadata,state FROM cold_generation_retirements WHERE sha256=?1");
            bind_text(lineage.value, 1, blob.metadata.payload_sha256);
            if (sqlite3_step(lineage.value) != SQLITE_ROW ||
                blob_text(lineage.value, 0, 512) != blob.relative.generic_u8string() ||
                blob_text(lineage.value, 1, 512) != latest.relative.generic_u8string() ||
                sqlite3_column_type(lineage.value, 2) != SQLITE_INTEGER ||
                sqlite3_column_int64(lineage.value, 2) != static_cast<sqlite3_int64>(blob.metadata.raw_bytes) ||
                sqlite3_column_type(lineage.value, 3) != SQLITE_INTEGER ||
                sqlite3_column_int64(lineage.value, 3) != static_cast<sqlite3_int64>(blob.physical_bytes) ||
                blob_storage_format(lineage.value, 4) != blob.format ||
                blob_text(lineage.value, 5, 4096) != blob.descriptor ||
                blob_text(lineage.value, 6, 64) != "retained" || latest.format != 1 ||
                latest.relative == blob.relative || latest.physical_bytes >= blob.physical_bytes) {
                throw std::runtime_error("memory archive source generation changed without exact cold lineage");
            }
            const auto current = checked_blob_path(profile, latest.relative, latest.metadata.payload_sha256, latest.format);
            if (fs::file_size(current) != latest.physical_bytes) {
                throw std::runtime_error("memory archive cold replacement physical length changed");
            }
            check_cancelled();
            read_blob(current, latest.metadata.raw_bytes, latest.metadata.payload_sha256, latest.format,
                      latest.descriptor, root_, false,
                      [&](const unsigned char *, size_t) { check_cancelled(); }, true);
        };

        const server_archive_text_stream::limits parser_limits{ 4096, 4096 };
        size_t                                   parser_bound = 0;
        if (!server_archive_text_stream::extractor::resident_bytes_bound(parser_limits, parser_bound)) {
            throw std::runtime_error("memory archive source text parser admission overflow");
        }
        auto parser_workspace =
            llama_storage::shared_workspace().try_acquire(static_cast<uint64_t>(parser_bound) + 8192);
        if (!parser_workspace) {
            throw llama_storage::workspace_busy_error(
                workspace_denial("archive source text parser", static_cast<uint64_t>(parser_bound) + 8192));
        }

        server_archive_text_stream::semantic_emit_fn semantic_emit;
        if (sink.semantic_stage) {
            semantic_emit = [&](std::string_view text, server_archive_text_stream::semantic_kind kind) {
                check_cancelled();
                return sink.semantic_stage(text, kind == server_archive_text_stream::semantic_kind::tool_call);
            };
        }
        server_archive_text_stream::extractor parser(
            server_archive_text_stream::mode::all_strings,
            [&](std::string_view text, bool in_root_content) {
                check_cancelled();
                return sink.stage(text, in_root_content);
            },
            std::move(semantic_emit), parser_limits);
        read_blob(path, blob.metadata.raw_bytes, blob.metadata.payload_sha256, blob.format, blob.descriptor, root_,
                  false, [&](const unsigned char * bytes, size_t count) {
                      check_cancelled();
                      parser.consume(reinterpret_cast<const char *>(bytes), count);
                  }, true);
        parser.finish();
        check_cancelled();

        // Verify the exact pinned source and branch revision immediately before
        // handing this completed source to the caller's private generation.
        {
            sqlite_read_db db(scan.pimpl->database_path);
            db.execute("BEGIN");
            check_revision(db);
            const checked_blob latest = load_metadata(db);
            verify_generation_transition(db, latest);
            db.execute("COMMIT");
        }
        check_cancelled();
        const bool committed = sink.commit_with_semantics
                ? sink.commit_with_semantics(blob.metadata, parser.has_root_content(), parser.has_root_tool_calls())
                : sink.commit(blob.metadata, parser.has_root_content());
        if (!committed) {
            throw std::runtime_error("memory archive private source generation rejected verified text");
        }

        // Commit only stages into a private generation. Check again afterward;
        // the complete scan identity must still validate before final publish.
        check_cancelled();
        {
            sqlite_read_db db(scan.pimpl->database_path);
            db.execute("BEGIN");
            check_revision(db);
            const checked_blob latest = load_metadata(db);
            verify_generation_transition(db, latest);
            db.execute("COMMIT");
        }
        return true;
    } catch (const llama_storage::workspace_busy_error &) {
        abort_sink();
        error.clear();
        throw;
    } catch (const std::exception & e) {
        invalidate_scan();
        abort_sink();
        error = cancellation_seen ? "memory archive source text visit was cancelled" : e.what();
        return false;
    } catch (...) {
        invalidate_scan();
        abort_sink();
        error = cancellation_seen ? "memory archive source text visit was cancelled" :
                                    "memory archive source text visit failed with an unknown error";
        return false;
    }
}

identity archive::identity_from_request(const std::map<std::string, std::string> & headers, const json & request) {
    identity result;
    result.profile_id      = header_value(headers, "x-llama-profile-id");
    result.conversation_id = header_value(headers, "x-llama-conversation-id");
    result.branch_id       = header_value(headers, "x-llama-branch-id");
    if (request.is_object() && request.contains("_llama_memory_archive") &&
        request.at("_llama_memory_archive").is_object()) {
        const auto & saved = request.at("_llama_memory_archive");
        if (result.profile_id.empty()) {
            result.profile_id = json_string(saved, "profile_id");
        }
        if (result.conversation_id.empty()) {
            result.conversation_id = json_string(saved, "conversation_id");
        }
        if (result.branch_id.empty()) {
            result.branch_id = json_string(saved, "branch_id");
        }
        result.transcript_scoped = saved.contains("transcript_scoped") && saved.at("transcript_scoped").is_boolean() &&
                                   saved.at("transcript_scoped").get<bool>();
    }
    if (request.is_object() && request.contains("metadata") && request.at("metadata").is_object()) {
        const auto & meta = request.at("metadata");
        if (result.profile_id.empty()) {
            result.profile_id = json_string(meta, "provider_profile_id");
        }
        if (result.conversation_id.empty()) {
            for (const auto * key : { "conversation_id", "chat_id", "cache_chat_id" }) {
                result.conversation_id = json_string(meta, key);
                if (!result.conversation_id.empty()) {
                    break;
                }
            }
        }
        if (result.branch_id.empty()) {
            result.branch_id = json_string(meta, "branch_id");
        }
    }
    if (result.conversation_id.empty() && request.is_object()) {
        result.conversation_id = json_string(request, "conversation_id");
    }
    if (result.profile_id.empty() && request.is_object()) {
        result.profile_id = json_string(request, "profile_id");
    }
    if (result.branch_id.empty() && request.is_object()) {
        result.branch_id = json_string(request, "branch_id");
    }
    // X-Conversation-Id is also used for per-model stream identity by some
    // clients. Prefer a stable transcript ID from metadata or the request
    // body so the durable archive follows a chat across model switches.
    if (result.conversation_id.empty()) {
        result.conversation_id = header_value(headers, "x-conversation-id");
    }
    if (result.conversation_id.empty() && request.is_object() && request.contains("messages") &&
        request.at("messages").is_array()) {
        bool has_user_message = false;
        for (const auto & message : request.at("messages")) {
            if (message.is_object() && json_string(message, "role") == "user") {
                has_user_message = true;
                break;
            }
        }
        if (has_user_message) {
            // The identifier is a shared namespace, not an inferred chat ID.
            // capture_messages separates conversations by exact transcript
            // lineage and prevents ambiguous shorter prefixes from inheriting
            // branch-specific derived records.
            result.conversation_id   = "anonymous-transcript-lineage-v1";
            result.transcript_scoped = true;
        }
    }
    if (result.profile_id.empty()) {
        result.profile_id = "default";
    }
    if (result.branch_id.empty()) {
        result.branch_id = "main";
    }
    if (!valid_identity_part(result.profile_id, 512) || !valid_identity_part(result.conversation_id, 1024) ||
        !valid_identity_part(result.branch_id, 512)) {
        return {};
    }
    return result;
}

std::string archive::active_branch(const identity & id, std::string & error) {
    if (!id) {
        error = "profile and conversation ID are required";
        return {};
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return id.branch_id;
        }
        sqlite_db db(profile / "archive.sqlite");
        statement stmt(db,
                       "SELECT branch_id FROM branches WHERE conversation_id=?1 "
                       "ORDER BY last_active_ms DESC,created_ms DESC,branch_id LIMIT 1");
        bind_text(stmt.value, 1, id.conversation_id);
        if (sqlite3_step(stmt.value) != SQLITE_ROW) {
            return id.branch_id;
        }
        const auto * branch = sqlite3_column_text(stmt.value, 0);
        return branch ? reinterpret_cast<const char *>(branch) : id.branch_id;
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    }
}

std::string archive::find_choice_with_checkpoint(const identity &                                 id,
                                                 const std::function<bool(const std::string &)> & has_checkpoint) {
    if (!id || id.branch_id.rfind("choice-", 0) != 0) {
        return {};
    }
    const auto file = profile_dir(id) / "archive.sqlite";
    if (!fs::is_regular_file(file)) {
        return {};
    }
    sqlite_db db(file);
    // An interrupted choice can itself be reused as the input-only parent.
    // Walk those choice ancestors only while the immutable input boundary
    // stays identical. The runtime still verifies the evaluated tokens.
    statement siblings(
        db,
        "WITH RECURSIVE input_choices(branch_id,parent_branch_id,fork_seq) AS ("
        " SELECT choice.child_branch_id,choice.parent_branch_id,anchor.fork_seq FROM stream_branch_forks choice "
        " JOIN branches anchor ON anchor.conversation_id=choice.conversation_id AND "
        "anchor.branch_id=choice.child_branch_id "
        " WHERE choice.conversation_id=?1 AND choice.child_branch_id=?2 "
        " UNION "
        " SELECT parent.child_branch_id,parent.parent_branch_id,anchor.fork_seq FROM input_choices child "
        " JOIN stream_branch_forks parent ON parent.conversation_id=?1 AND "
        "parent.child_branch_id=child.parent_branch_id "
        " JOIN branches anchor ON anchor.conversation_id=parent.conversation_id AND "
        "anchor.branch_id=parent.child_branch_id "
        "  AND anchor.fork_seq=child.fork_seq) "
        "SELECT sibling.child_branch_id FROM input_choices anchor "
        "JOIN stream_branch_forks sibling ON sibling.conversation_id=?1 AND "
        "sibling.parent_branch_id=anchor.parent_branch_id "
        "JOIN branches history ON history.conversation_id=sibling.conversation_id AND "
        "history.branch_id=sibling.child_branch_id "
        " AND history.fork_seq=anchor.fork_seq "
        "WHERE sibling.child_branch_id<>?2 "
        "ORDER BY history.last_active_ms DESC,history.created_ms DESC,history.branch_id");
    bind_text(siblings.value, 1, id.conversation_id);
    bind_text(siblings.value, 2, id.branch_id);
    int status;
    while ((status = sqlite3_step(siblings.value)) == SQLITE_ROW) {
        const auto *      name   = sqlite3_column_text(siblings.value, 0);
        const std::string branch = name ? reinterpret_cast<const char *>(name) : "";
        if (!valid_identity_part(branch, 512)) {
            throw std::runtime_error("invalid archived choice branch identity");
        }
        if (has_checkpoint(branch)) {
            return branch;
        }
    }
    if (status != SQLITE_DONE) {
        throw std::runtime_error("memory archive choice checkpoint lookup failed");
    }
    return {};
}

std::string extract_text(const json & value, size_t max_bytes) {
    std::string result;
    append_strings(value, result, max_bytes);
    return result;
}

std::string extract_message_query_text(const json & content, size_t max_bytes) {
    if (content.is_string()) {
        return extract_text(content, max_bytes);
    }
    if (!content.is_array()) {
        return {};
    }

    // Protocol fields such as a part's image_url type are not user search terms.
    std::string result;
    for (const auto & part : content) {
        if (result.size() >= max_bytes) {
            break;
        }
        if (part.is_string()) {
            append_strings(part, result, max_bytes);
            continue;
        }
        if (!part.is_object()) {
            continue;
        }
        const auto type = json_string(part, "type");
        if (!type.empty() && type != "text" && type != "input_text") {
            continue;
        }
        if (part.contains("text") && part.at("text").is_string()) {
            append_strings(part.at("text"), result, max_bytes);
        }
    }
    return result;
}

static json canonicalize_json_keys(const json & value) {
    if (value.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto & item : value.items()) {
            sorted.emplace(item.key(), canonicalize_json_keys(item.value()));
        }
        json out = json::object();
        for (auto & kv : sorted) {
            out[kv.first] = std::move(kv.second);
        }
        return out;
    }
    if (value.is_array()) {
        json out = json::array();
        for (const auto & elem : value) {
            out.push_back(canonicalize_json_keys(elem));
        }
        return out;
    }
    return value;
}

static std::vector<json> validate_and_canonicalize_tool_entries(const json & tools) {
    if (!tools.is_array()) {
        throw std::invalid_argument("OpenAI tool manifest must be an array");
    }
    std::vector<json>     entries;
    std::set<std::string> names;
    auto                  name_of = [](const json & tool) {
        if (!tool.is_object() || !tool.contains("function") || !tool.at("function").is_object() ||
            !tool.at("function").contains("name") || !tool.at("function").at("name").is_string()) {
            return std::string();
        }
        return tool.at("function").at("name").get<std::string>();
    };
    for (const auto & tool : tools) {
        if (!tool.is_object() || !tool.contains("type") || !tool.at("type").is_string() ||
            tool.at("type") != "function") {
            throw std::invalid_argument("OpenAI tool manifest entries must use type=function");
        }
        const std::string name = name_of(tool);
        if (name.empty()) {
            throw std::invalid_argument("OpenAI function tools require a non-empty function.name");
        }
        if (!names.insert(name).second) {
            throw std::invalid_argument("OpenAI function tool names must be unique: " + name);
        }
        entries.push_back(canonicalize_json_keys(tool));
    }
    return entries;
}

json canonical_tool_manifest(const json & tools) {
    auto entries = validate_and_canonicalize_tool_entries(tools);
    auto name_of = [](const json & tool) {
        return tool.at("function").at("name").get<std::string>();
    };
    std::stable_sort(entries.begin(), entries.end(), [&](const json & a, const json & b) {
        const auto an = name_of(a), bn = name_of(b);
        return an == bn ? a.dump() < b.dump() : an < bn;
    });
    json result = json::array();
    for (auto & entry : entries) {
        result.push_back(std::move(entry));
    }
    return result;
}

json canonical_tool_manifest_preserve_order(const json & tools) {
    auto entries = validate_and_canonicalize_tool_entries(tools);
    json result  = json::array();
    for (auto & entry : entries) {
        result.push_back(std::move(entry));
    }
    return result;
}

json runtime_retrieval_tools() {
    return json::array({
        { { "type", "function" },
         { "function",
            { { "name", "archive_search" },
              { "description",
                "Search this conversation's durable archive for relevant prior messages, tool results, and document "
                "notes. Returns source IDs and short excerpts; use archive_get to retrieve exact source text." },
              { "parameters",
                { { "type", "object" },
                  { "properties",
                    { { "query",
                        { { "type", "string" },
                          { "description",
                            "Specific terms, identifiers, or a question to find in archived evidence." } } },
                      { "limit",
                        { { "type", "integer" },
                          { "minimum", 1 },
                          { "maximum", 8 },
                          { "description", "Maximum number of results (1-8). Defaults to 4." } } },
                      { "exclude_source_ids",
                        { { "type", "array" },
                          { "items", { { "type", "string" } } },
                          { "description", "Optional source IDs to exclude." } } } } },
                  { "required", json::array({ "query" }) },
                  { "additionalProperties", false } } } } } },
        { { "type", "function" },
         { "function",
            { { "name", "archive_get" },
              { "description",
                "Retrieve an exact bounded text range from a source returned by archive_search. Use next_offset to "
                "fetch the next range. The original source remains in the durable archive." },
              { "parameters",
                { { "type", "object" },
                  { "properties",
                    { { "source_id", { { "type", "string" }, { "description", "Exact archive source ID." } } },
                      { "text_offset",
                        { { "type", "integer" },
                          { "minimum", 0 },
                          { "description", "Byte offset, usually 0 or the previous result's next_offset." } } },
                      { "max_bytes",
                        { { "type", "integer" },
                          { "minimum", 1 },
                          { "maximum", 16000 },
                          { "description",
                            "Maximum exact source bytes to return (1-16000). Defaults to 12000." } } } } },
                  { "required", json::array({ "source_id" }) },
                  { "additionalProperties", false } } } } } }
    });
}

bool is_runtime_retrieval_tool(const std::string & name) {
    return name == "archive_search" || name == "archive_get";
}

static json merge_reserved_runtime_tools(
        const json & canonical_list,
        const json & reserved_tools,
        bool sort_result,
        const std::string & reserved_group) {
    const json                  runtime = canonical_tool_manifest(reserved_tools);
    std::map<std::string, json> expected;
    for (const auto & tool : runtime) {
        expected.emplace(tool.at("function").at("name").get<std::string>(), tool);
    }

    json                  merged = canonical_list;
    std::set<std::string> found;
    for (const auto & tool : canonical_list) {
        const std::string name = tool.at("function").at("name").get<std::string>();
        const auto expected_it = expected.find(name);
        if (expected_it == expected.end()) continue;
        json supplied = tool;
        json pinned   = expected_it->second;
        // Responses API marks function tools strict by default. That wrapper
        // setting does not change the reserved tool's runtime behavior.
        supplied["function"].erase("strict");
        pinned["function"].erase("strict");
        if (supplied != pinned) {
            throw std::invalid_argument("reserved " + reserved_group + " tool schema changed: " + name);
        }
        found.insert(name);
    }
    for (const auto & tool : runtime) {
        const std::string name = tool.at("function").at("name").get<std::string>();
        if (found.find(name) == found.end()) {
            merged.push_back(tool);
        }
    }
    return sort_result ? canonical_tool_manifest(merged) : canonical_tool_manifest_preserve_order(merged);
}

static json merge_runtime_retrieval_tools(const json & canonical_list, bool sort_result) {
    return merge_reserved_runtime_tools(
            canonical_list, runtime_retrieval_tools(), sort_result, "runtime retrieval");
}

json with_runtime_retrieval_tools(const json & tools) {
    return merge_runtime_retrieval_tools(canonical_tool_manifest(tools), true);
}

json with_runtime_retrieval_tools_preserve_order(const json & tools) {
    return merge_runtime_retrieval_tools(canonical_tool_manifest_preserve_order(tools), false);
}

json with_reserved_runtime_tools(const json & tools, const json & reserved_tools, bool preserve_order) {
    const json canonical = preserve_order ? canonical_tool_manifest_preserve_order(tools)
                                          : canonical_tool_manifest(tools);
    return merge_reserved_runtime_tools(canonical, reserved_tools, !preserve_order, "runtime memory");
}

json build_working_state(const json &                     messages,
                         const std::vector<std::string> & source_ids,
                         const json &                     previous_state,
                         const std::string &              frontier_sha256,
                         size_t                           frontier_count) {
    auto string_field = [](const json & value, const char * key) {
        if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) {
            return std::string();
        }
        return value.at(key).get<std::string>();
    };
    auto has_schema_one = [](const json & value) {
        return value.is_object() && value.contains("schema") && value.at("schema").is_number_integer() &&
               value.at("schema").get<int>() == 1;
    };
    auto bounded_previous = [](const json & previous, const char * key, size_t limit) {
        json result = json::array();
        if (!previous.is_object() || !previous.contains("schema") || !previous.at("schema").is_number_integer() ||
            previous.at("schema").get<int>() != 1 || !previous.contains(key) || !previous.at(key).is_array()) {
            return result;
        }
        const auto & values = previous.at(key);
        const size_t begin  = values.size() > limit ? values.size() - limit : 0;
        for (size_t i = begin; i < values.size(); ++i) {
            const auto & value = values[i];
            if (value.is_object() && value.contains("text") && value.at("text").is_string() &&
                value.at("text").get<std::string>().size() <= 512 && value.contains("source_id") &&
                value.at("source_id").is_string() && !value.at("source_id").get<std::string>().empty()) {
                result.push_back(value);
            }
        }
        return result;
    };
    auto bounded_previous_tool_activity = [](const json & previous, size_t limit) {
        json result = json::array();
        if (!previous.is_object() || !previous.contains("schema") || !previous.at("schema").is_number_integer() ||
            previous.at("schema").get<int>() != 1 || !previous.contains("tool_activity") ||
            !previous.at("tool_activity").is_array()) {
            return result;
        }
        const auto & values = previous.at("tool_activity");
        const size_t begin  = values.size() > limit ? values.size() - limit : 0;
        for (size_t i = begin; i < values.size(); ++i) {
            const auto & value = values[i];
            if (!value.is_object()) {
                continue;
            }
            const bool has_call_source = value.contains("source_id") && value.at("source_id").is_string() &&
                                         !value.at("source_id").get<std::string>().empty();
            const bool has_result_source = value.contains("result_source_id") &&
                                           value.at("result_source_id").is_string() &&
                                           !value.at("result_source_id").get<std::string>().empty();
            const bool has_call = value.contains("call") && value.at("call").is_object();
            const bool has_tool_result =
                value.contains("tool_name") && value.at("tool_name").is_string() && has_result_source;
            if ((has_call_source && has_call) || has_tool_result) {
                result.push_back(value);
            }
        }
        return result;
    };
    auto add_claim = [](json & values, const std::string & text, const std::string & source_id,
                        const std::string & role, size_t limit) {
        if (text.empty() || source_id.empty() || !values.is_array()) {
            return;
        }
        const json claim = {
            { "text",      text      },
            { "source_id", source_id },
            { "role",      role      }
        };
        for (const auto & old : values) {
            if (old == claim) {
                return;
            }
        }
        values.push_back(claim);
        while (values.size() > limit) {
            values.erase(size_t(0));
        }
    };
    auto lower = [](std::string text) {
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text;
    };
    auto has_any = [](const std::string & text, const std::vector<std::string> & needles) {
        for (const auto & needle : needles) {
            if (text.find(needle) != std::string::npos) {
                return true;
            }
        }
        return false;
    };

    json state = {
        { "schema", 1 },
        { "goal", json::object() },
        { "decisions", bounded_previous(previous_state, "decisions", 16) },
        { "constraints", bounded_previous(previous_state, "constraints", 16) },
        { "open_items", bounded_previous(previous_state, "open_items", 16) },
        { "key_values", bounded_previous(previous_state, "key_values", 48) },
        { "current_step", json::object() },
        { "tool_activity", bounded_previous_tool_activity(previous_state, 8) },
        { "tool_activity_manifest",
         { { "schema", 1 },
            { "executions", json::array() },
            { "command_attempts", json::array() },
            { "search_attempts", json::array() },
            { "file_operation_attempts", json::array() },
            { "pending_calls", json::array() } } },
        { "identifier_ledger", bounded_previous(previous_state, "identifier_ledger", 48) },
        { "frontier", { { "sha256", frontier_sha256 }, { "count", frontier_count } } },
    };
    std::map<std::string, json> pending_tool_calls;
    if (has_schema_one(previous_state) && previous_state.contains("tool_activity_manifest") &&
        previous_state.at("tool_activity_manifest").is_object()) {
        const auto & previous_manifest = previous_state.at("tool_activity_manifest");
        if (previous_manifest.contains("schema") && previous_manifest.at("schema").is_number_integer() &&
            previous_manifest.at("schema").get<int>() == 1) {
            auto carry_recent = [&](const char * field) {
                if (!previous_manifest.contains(field) || !previous_manifest.at(field).is_array()) {
                    return;
                }
                const auto & values = previous_manifest.at(field);
                const size_t begin  = values.size() > 8 ? values.size() - 8 : 0;
                for (size_t i = begin; i < values.size(); ++i) {
                    if (values[i].is_object()) {
                        state["tool_activity_manifest"][field].push_back(values[i]);
                    }
                }
            };
            carry_recent("executions");
            carry_recent("command_attempts");
            carry_recent("search_attempts");
            carry_recent("file_operation_attempts");
            if (previous_manifest.contains("pending_calls") && previous_manifest.at("pending_calls").is_array()) {
                for (const auto & call : previous_manifest.at("pending_calls")) {
                    const auto id = string_field(call, "call_id");
                    if (!id.empty() && call.is_object()) {
                        pending_tool_calls[id] = call;
                    }
                }
            }
        }
    }
    if (has_schema_one(previous_state)) {
        for (const auto * field : { "goal", "current_step" }) {
            if (previous_state.contains(field) && previous_state.at(field).is_object() &&
                !string_field(previous_state.at(field), "source_id").empty()) {
                state[field] = previous_state.at(field);
            }
        }
    }
    auto append_recent_activity = [&](const char * field, const json & entry) {
        auto & values = state["tool_activity_manifest"][field];
        if (!values.is_array()) {
            values = json::array();
        }
        for (const auto & old : values) {
            if (old == entry) {
                return;
            }
        }
        values.push_back(entry);
        while (values.size() > 8) {
            values.erase(size_t(0));
        }
    };

    const size_t count = std::min(messages.is_array() ? messages.size() : size_t(0), source_ids.size());
    for (size_t i = 0; i < count; ++i) {
        const auto & message   = messages[i];
        const auto & source_id = source_ids[i];
        if (!message.is_object() || source_id.empty()) {
            continue;
        }
        const std::string role = message.contains("role") && message.at("role").is_string() ?
                                     message.at("role").get<std::string>() :
                                     "unknown";
        std::string       text =
            message.contains("content") ? extract_text(message.at("content"), 2 * 1024 * 1024) : std::string();
        if (text.find("[[llama-runtime-working-state:v1:") != std::string::npos) {
            continue;
        }
        if (role == "user") {
            std::string exact = text.substr(0, std::min<size_t>(2048, text.size()));
            state["goal"]     = {
                { "text",      std::move(exact) },
                { "source_id", source_id        },
                { "role",      role             }
            };
        }
        if (role != "user" && role != "assistant" && role != "tool" && role != "function") {
            continue;
        }
        size_t line_start    = 0;
        size_t emitted_lines = 0;
        while (line_start < text.size() && emitted_lines < 2048) {
            size_t line_end = text.find('\n', line_start);
            if (line_end == std::string::npos) {
                line_end = text.size();
            }
            size_t first = line_start;
            size_t last  = line_end;
            while (first < last && std::isspace(static_cast<unsigned char>(text[first]))) {
                ++first;
            }
            while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
                --last;
            }
            if (last > first && last - first <= 512) {
                const std::string line       = text.substr(first, last - first);
                const std::string normalized = lower(line);
                if (has_any(normalized, { "decided", "decision:", "we chose", "we choose",
                                          "selected:", "adopted:", "approved:" })) {
                    add_claim(state["decisions"], line, source_id, role, 16);
                }
                if (role == "user" &&
                    has_any(normalized, { "must", "never", "only", "do not", "don't", "required", "requirement",
                                          "at least", "at most", "maximum", "minimum", "limit:" })) {
                    add_claim(state["constraints"], line, source_id, role, 16);
                }
                if (line.find('?') != std::string::npos ||
                    has_any(normalized, { "todo", "pending", "blocked", "remaining", "still need", "needs to be done",
                                          "open item" })) {
                    add_claim(state["open_items"], line, source_id, role, 16);
                }
                // Preserve exact labeled numeric/path lines as an aid for recall;
                // the full source remains authoritative in the archive.
                if (line.find_first_of("=:") != std::string::npos &&
                    std::any_of(line.begin(), line.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                    add_claim(state["key_values"], line, source_id, role, 48);
                }
            }
            line_start = line_end == text.size() ? text.size() : line_end + 1;
            ++emitted_lines;
        }

        // A compact exact-token ledger keeps paths, URLs, hashes, error numbers,
        // and code-shaped identifiers verbatim with their source ID.
        std::string token;
        auto looks_machine_identifier = [](const std::string & value) {
            const bool has_digit =
                std::any_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
            const bool has_locator = value.find("://") != std::string::npos || value.find('\\') != std::string::npos ||
                                     value.find('/') != std::string::npos || value.find('#') != std::string::npos;
            const bool has_separator = value.find('_') != std::string::npos || value.find("::") != std::string::npos;
            const bool has_case_transition = [&]() {
                for (size_t i = 1; i < value.size(); ++i) {
                    if (std::islower(static_cast<unsigned char>(value[i - 1])) &&
                            std::isupper(static_cast<unsigned char>(value[i]))) {
                        return true;
                    }
                }
                return false;
            }();
            const bool looks_sha256 = value.size() == 64 &&
                    value.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
            return has_digit || has_locator || has_separator || has_case_transition || looks_sha256;
        };
        auto        flush_token = [&]() {
            if (!token.empty() && token.size() <= 256 && looks_machine_identifier(token)) {
                add_claim(state["identifier_ledger"], token, source_id, role, 48);
                add_claim(state["key_values"], token, source_id, role, 48);
            }
            token.clear();
        };
        for (unsigned char c : text) {
            if (std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '/' || c == '\\' || c == ':' || c == '#' ||
                c == '@' || c == '%') {
                token.push_back(static_cast<char>(c));
            } else {
                flush_token();
            }
        }
        flush_token();

        if (message.contains("tool_calls") && message.at("tool_calls").is_array()) {
            for (const auto & call : message.at("tool_calls")) {
                if (!call.is_object()) {
                    continue;
                }
                const json function =
                    call.contains("function") && call.at("function").is_object() ? call.at("function") : json::object();
                const std::string call_id         = string_field(call, "id");
                const std::string tool_name       = string_field(function, "name");
                const json        arguments_value = function.contains("arguments") ? function.at("arguments") : json();
                const std::string argument_bytes =
                    arguments_value.is_string() ? arguments_value.get<std::string>() : arguments_value.dump();
                json invocation = {
                    { "call_id",             call_id                },
                    { "tool_name",           tool_name              },
                    { "call_source_id",      source_id              },
                    { "arguments_sha256",    digest(argument_bytes) },
                    { "arguments_source_id", source_id              }
                };
                if (argument_bytes.size() <= 4096) {
                    invocation["arguments"] = arguments_value;
                }
                const std::string pending_key =
                    call_id.empty() ? source_id + ":" + std::to_string(pending_tool_calls.size()) : call_id;
                pending_tool_calls[pending_key]   = invocation;
                const std::string serialized_call = call.dump();
                json              compact_call    = call;
                if (serialized_call.size() > 2048) {
                    const std::string arguments_hash = digest(argument_bytes);
                    compact_call                     = {
                        { "id", string_field(call, "id") },
                        { "type", string_field(call, "type") },
                        { "function",
                         { { "name", string_field(function, "name") },
                                                { "arguments_sha256", arguments_hash },
                                                { "arguments_in_source", true } } }
                    };
                }
                const json entry = {
                    { "call",      compact_call },
                    { "source_id", source_id    },
                    { "role",      role         }
                };
                bool duplicate = false;
                for (const auto & old : state["tool_activity"]) {
                    if (old == entry) {
                        duplicate = true;
                        break;
                    }
                }
                if (!duplicate) {
                    state["tool_activity"].push_back(entry);
                }
                while (state["tool_activity"].size() > 8) {
                    state["tool_activity"].erase(size_t(0));
                }
            }
        } else if (role == "tool" || role == "function") {
            const json entry = {
                { "tool_name", string_field(message, "name") },
                { "tool_call_id", string_field(message, "tool_call_id") },
                { "result_source_id", source_id },
                { "role", role }
            };
            bool duplicate = false;
            for (const auto & old : state["tool_activity"]) {
                if (old == entry) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                state["tool_activity"].push_back(entry);
            }
            while (state["tool_activity"].size() > 8) {
                state["tool_activity"].erase(size_t(0));
            }

            const std::string call_id = string_field(message, "tool_call_id");
            auto              pending = pending_tool_calls.find(call_id);
            if (pending != pending_tool_calls.end()) {
                json execution                = pending->second;
                execution["result_source_id"] = source_id;
                execution["result_received"]  = true;
                json result_is_error;
                for (const auto * key : { "isError", "is_error" }) {
                    if (message.contains(key) && message.at(key).is_boolean()) {
                        result_is_error = message.at(key);
                        break;
                    }
                }
                execution["result_is_error"] = result_is_error;
                append_recent_activity("executions", execution);

                const std::string tool_name            = string_field(execution, "tool_name");
                const std::string normalized_tool_name = lower(tool_name);
                json              arguments = execution.contains("arguments") ? execution.at("arguments") : json();
                if (arguments.is_string()) {
                    try {
                        arguments = json::parse(arguments.get<std::string>());
                    } catch (...) {
                    }
                }
                std::string command;
                if (arguments.is_object()) {
                    for (const auto * key : { "command", "cmd", "script", "shell_command", "powershell" }) {
                        if (arguments.contains(key) && arguments.at(key).is_string()) {
                            command = arguments.at(key).get<std::string>();
                            break;
                        }
                    }
                } else if (arguments.is_string()) {
                    command = arguments.get<std::string>();
                }
                const bool command_like =
                    !command.empty() ||
                    has_any(normalized_tool_name, { "command", "powershell", "shell", "terminal", "execute" });
                if (command_like) {
                    json command_attempt = {
                        { "tool_name", tool_name },
                        { "call_id", call_id },
                        { "call_source_id", string_field(execution, "call_source_id") },
                        { "result_source_id", source_id },
                        { "result_is_error", result_is_error }
                    };
                    if (!command.empty() && command.size() <= 2048) {
                        command_attempt["command"] = command;
                    } else {
                        command_attempt["arguments_sha256"] = string_field(execution, "arguments_sha256");
                    }
                    append_recent_activity("command_attempts", command_attempt);
                }

                const bool search_like = has_any(normalized_tool_name, { "search", "grep", "find", "query" });
                if (search_like) {
                    std::string query;
                    if (arguments.is_object()) {
                        for (const auto * key : { "query", "pattern", "search_term", "text" }) {
                            if (arguments.contains(key) && arguments.at(key).is_string()) {
                                query = arguments.at(key).get<std::string>();
                                break;
                            }
                        }
                    } else if (arguments.is_string()) {
                        query = arguments.get<std::string>();
                    }
                    json search_attempt = {
                        { "tool_name", tool_name },
                        { "call_id", call_id },
                        { "call_source_id", string_field(execution, "call_source_id") },
                        { "result_source_id", source_id },
                        { "result_is_error", result_is_error }
                    };
                    if (!query.empty() && query.size() <= 2048) {
                        search_attempt["query"] = query;
                    } else {
                        search_attempt["arguments_sha256"] = string_field(execution, "arguments_sha256");
                    }
                    append_recent_activity("search_attempts", search_attempt);
                }

                const bool mutating_file_tool =
                    has_any(normalized_tool_name,
                            { "write", "edit", "create", "delete", "remove", "move", "copy", "patch", "save" });
                if (mutating_file_tool && arguments.is_object()) {
                    std::vector<std::pair<std::string, std::string>> requested_paths;
                    std::function<void(const json &, size_t)> collect_paths = [&](const json & value, size_t depth) {
                        if (depth > 8 || requested_paths.size() >= 8) {
                            return;
                        }
                        if (value.is_object()) {
                            for (auto it = value.begin(); it != value.end() && requested_paths.size() < 8; ++it) {
                                std::string key = it.key();
                                std::transform(key.begin(), key.end(), key.begin(),
                                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                                const bool path_key = key == "path" || key == "file_path" || key == "filepath" ||
                                                      key == "filename" || key == "destination" || key == "target_path";
                                if (path_key && it.value().is_string()) {
                                    const auto path = it.value().get<std::string>();
                                    if (!path.empty() && path.size() <= 1024) {
                                        requested_paths.emplace_back(key, path);
                                    }
                                } else {
                                    collect_paths(it.value(), depth + 1);
                                }
                            }
                        } else if (value.is_array()) {
                            for (const auto & child : value) {
                                collect_paths(child, depth + 1);
                            }
                        }
                    };
                    collect_paths(arguments, 0);
                    for (const auto & requested : requested_paths) {
                        append_recent_activity("file_operation_attempts",
                                               {
                                                   { "tool_name", tool_name },
                                                   { "call_id", call_id },
                                                   { "path_field", requested.first },
                                                   { "requested_path", requested.second },
                                                   { "call_source_id", string_field(execution, "call_source_id") },
                                                   { "result_source_id", source_id },
                                                   { "result_is_error", result_is_error }
                        });
                    }
                }
                pending_tool_calls.erase(pending);
            }
        }

        if (role == "assistant" || role == "tool" || role == "function") {
            std::string exact = text.substr(0, std::min<size_t>(1024, text.size()));
            if (!exact.empty()) {
                state["current_step"] = {
                    { "text",      std::move(exact) },
                    { "source_id", source_id        },
                    { "role",      role             }
                };
            }
        }
    }

    json pending_calls = json::array();
    for (const auto & pending : pending_tool_calls) {
        pending_calls.push_back(pending.second);
    }
    while (pending_calls.size() > 8) {
        pending_calls.erase(size_t(0));
    }
    state["tool_activity_manifest"]["pending_calls"] = std::move(pending_calls);

    // Keep the serialized working-state projection small enough to serve as
    // tail context. Full text and every omitted value remain in immutable blobs.
    const std::vector<std::string> prune_order = { "identifier_ledger", "key_values", "tool_activity",
                                                   "open_items",        "decisions",  "constraints" };
    for (const auto & field : prune_order) {
        while (state.dump().size() > 16 * 1024 && state[field].is_array() && !state[field].empty()) {
            state[field].erase(size_t(0));
        }
    }
    for (const auto * field :
         { "file_operation_attempts", "command_attempts", "search_attempts", "executions", "pending_calls" }) {
        auto & values = state["tool_activity_manifest"][field];
        while (state.dump().size() > 16 * 1024 && values.is_array() && !values.empty()) {
            values.erase(size_t(0));
        }
    }
    state.erase("revision_sha256");
    const std::string canonical = state.dump();
    state["revision_sha256"]    = digest(canonical);
    return state;
}

std::string extract_requested_labeled_fields(const std::string & query, const std::string & source, size_t max_bytes) {
    if (query.empty() || source.empty() || max_bytes == 0) {
        return {};
    }

    std::vector<std::string> fields;
    std::set<std::string>    seen_fields;
    std::string              token;
    auto                     flush = [&]() {
        if (token.empty()) {
            return;
        }
        const auto letters = static_cast<size_t>(
            std::count_if(token.begin(), token.end(), [](unsigned char c) { return std::isalpha(c) != 0; }));
        const bool has_separator = token.find('_') != std::string::npos;
        if (((has_separator && letters >= 2) || letters >= 5) && seen_fields.insert(token).second) {
            fields.push_back(token);
        }
        token.clear();
    };
    for (const unsigned char c : query) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
            token.push_back(static_cast<char>(std::tolower(c)));
        } else {
            flush();
        }
    }
    flush();
    if (fields.empty()) {
        return {};
    }

    auto aliases_for = [](const std::string & field) {
        if (field == "document_id" || field == "documentid") {
            return std::vector<std::string>{ "document_id", "document id", "document marker", "record id" };
        }
        if (field == "source_path" || field == "sourcepath") {
            return std::vector<std::string>{ "source_path", "source path" };
        }
        return std::vector<std::string>{ field };
    };

    std::string lower_source = source;
    std::transform(lower_source.begin(), lower_source.end(), lower_source.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::string           result;
    std::set<std::string> seen_lines;
    for (const auto & field : fields) {
        for (const auto & label : aliases_for(field)) {
            size_t pos = lower_source.find(label);
            while (pos != std::string::npos) {
                const bool left_boundary =
                    pos == 0 ||
                    (!std::isalnum(static_cast<unsigned char>(lower_source[pos - 1])) && lower_source[pos - 1] != '_');
                size_t value_start = pos + label.size();
                while (value_start < source.size() && (source[value_start] == ' ' || source[value_start] == '\t')) {
                    ++value_start;
                }
                if (left_boundary && value_start < source.size() &&
                    (source[value_start] == ':' || source[value_start] == '=')) {
                    ++value_start;
                    while (value_start < source.size() && (source[value_start] == ' ' || source[value_start] == '\t')) {
                        ++value_start;
                    }
                    size_t value_end = value_start;
                    while (value_end < source.size() && source[value_end] != '\n' && source[value_end] != '\r' &&
                           source[value_end] != ';') {
                        ++value_end;
                    }
                    size_t line_start = source.rfind('\n', pos);
                    line_start        = line_start == std::string::npos ? 0 : line_start + 1;
                    size_t line_end   = source.find_first_of("\r\n", value_end);
                    if (line_end == std::string::npos) {
                        line_end = source.size();
                    }
                    const std::string evidence        = source.substr(line_start, line_end - line_start);
                    const size_t      separator_bytes = result.empty() ? 0 : 1;
                    if (!evidence.empty() && seen_lines.insert(evidence).second &&
                        result.size() + separator_bytes <= max_bytes &&
                        evidence.size() <= max_bytes - result.size() - separator_bytes) {
                        if (separator_bytes) {
                            result.push_back('\n');
                        }
                        result += evidence;
                    }
                }
                pos = lower_source.find(label, pos + label.size());
            }
        }
    }
    return result;
}

std::string make_prompt_projection(const std::string & source_id,
                                   const std::string & task_text,
                                   const std::string & retrieved_evidence,
                                   size_t              edge_bytes) {
    auto utf8_end = [](const std::string & text, size_t at) {
        at = std::min(at, text.size());
        while (at < text.size() && at > 0 && (static_cast<unsigned char>(text[at]) & 0xc0) == 0x80) {
            ++at;
        }
        return at;
    };
    auto utf8_start = [](const std::string & text, size_t at) {
        at = std::min(at, text.size());
        while (at > 0 && at < text.size() && (static_cast<unsigned char>(text[at]) & 0xc0) == 0x80) {
            --at;
        }
        return at;
    };

    std::string result =
        "[Runtime archive projection. The complete original user message is preserved as source " + source_id +
        ". Only the following opening/closing text and retrieved excerpts are present in this prompt; " +
        "the runtime has not evaluated omitted source text. The runtime may add relevant archived excerpts on later "
        "requests.]\n";
    edge_bytes = std::max<size_t>(1, edge_bytes);
    if (task_text.size() <= edge_bytes * 2) {
        result += task_text;
    } else {
        const size_t first_end  = utf8_end(task_text, std::min(edge_bytes, task_text.size()));
        const size_t last_start = utf8_start(task_text, task_text.size() - edge_bytes);
        result.append(task_text.data(), first_end);
        result += "\n\n[Middle of the archived source omitted from this prompt.]\n\n";
        if (last_start < task_text.size()) {
            result.append(task_text.data() + last_start, task_text.size() - last_start);
        }
    }
    if (!retrieved_evidence.empty()) {
        result += "\n\n" + retrieved_evidence;
    }
    return result;
}

json make_frozen_summary_message(const std::string & layer_source_id, const json & summary_state) {
    if (layer_source_id.empty() || !summary_state.is_object()) {
        throw std::invalid_argument("frozen summary message requires a durable layer ID and an object state");
    }
    return {
        { "role",    "assistant"    },
        { "content",
         "[[llama-runtime-frozen-summary:v1:" + layer_source_id +
              "]]\n"
              "Frozen conversation memory. Exact original messages remain in the durable archive; use "
              "archive_search/archive_get with the source IDs in each claim when exact details are needed.\n" +
              summary_state.dump(2) }
    };
}

bool parse_frozen_summary_message(const json & message, std::string & layer_source_id) {
    layer_source_id.clear();
    if (!message.is_object() || !message.contains("content") || !message.at("content").is_string()) {
        return false;
    }
    const std::string content = message.at("content").get<std::string>();
    const std::string marker  = "[[llama-runtime-frozen-summary:v1:";
    if (content.compare(0, marker.size(), marker) != 0) {
        return false;
    }
    const size_t end = content.find("]]", marker.size());
    if (end == std::string::npos || end == marker.size()) {
        return false;
    }
    layer_source_id = content.substr(marker.size(), end - marker.size());
    return true;
}

std::vector<text_chunk> split_text_chunks(const std::string & text, size_t target_bytes) {
    std::vector<text_chunk> result;
    if (text.empty()) {
        return result;
    }
    target_bytes = std::max<size_t>(1, target_bytes);
    size_t start = 0;
    while (start < text.size()) {
        size_t end = std::min(text.size(), start + target_bytes);
        while (end < text.size() && end > start && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) {
            ++end;
        }
        if (end < text.size()) {
            const size_t search_floor = start + (end - start) / 2;
            const size_t newline      = text.rfind('\n', end - 1);
            if (newline != std::string::npos && newline >= search_floor && newline >= start) {
                end = newline + 1;
            }
        }
        if (end <= start) {
            end = std::min(text.size(), start + 1);
            while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) {
                ++end;
            }
        }
        result.push_back({ static_cast<uint64_t>(start), text.substr(start, end - start) });
        start = end;
    }
    return result;
}

capture_result archive::capture_messages(const identity & id, const json & messages) {
    capture_result result;
    if (!id || !messages.is_array()) {
        return result;
    }
    result.enabled   = true;
    result.branch_id = id.branch_id;
    try {
        fs::create_directories(profile_dir(id));
        const auto profile = profile_dir(id);
        sqlite_db  db(profile / "archive.sqlite");

        std::vector<json>        incoming;
        std::vector<std::string> hashes;
        std::vector<std::string> roles;
        std::vector<std::string> kinds;
        std::vector<std::string> texts;
        incoming.reserve(messages.size());
        for (const auto & message : messages) {
            const std::string raw = message.dump();
            incoming.push_back(message);
            hashes.push_back(digest(raw));
            roles.push_back(message.is_object() ? json_string(message, "role") : "unknown");
            texts.push_back(extract_text(message, max_payload_bytes > 0 ? max_payload_bytes : std::numeric_limits<size_t>::max()));
            kinds.push_back(texts.back().find("This conversation was compacted.") != std::string::npos ?
                                "compaction_summary" :
                                "message");
        }

        struct candidate {
            std::string               branch;
            std::vector<stored_event> events;
            size_t                    common      = 0;
            bool                      full_prefix = false;
        };

        std::vector<candidate> candidates;
        {
            statement list(db, "SELECT branch_id FROM branches WHERE conversation_id=?1");
            bind_text(list.value, 1, id.conversation_id);
            while (sqlite3_step(list.value) == SQLITE_ROW) {
                const auto * name = sqlite3_column_text(list.value, 0);
                if (!name) {
                    continue;
                }
                candidate item;
                item.branch = reinterpret_cast<const char *>(name);
                item.events = branch_events(db, id.conversation_id, item.branch);
                while (item.common < item.events.size() && item.common < hashes.size() &&
                       (item.events[item.common].payload_hash == hashes[item.common] ||
                        transcript_message_matches(db, profile, item.events[item.common], incoming[item.common]))) {
                    ++item.common;
                }
                item.full_prefix = item.common == std::min(item.events.size(), hashes.size());
                candidates.push_back(std::move(item));
            }
        }

        candidate * best = nullptr;
        for (auto & item : candidates) {
            if (item.full_prefix && item.events.size() <= hashes.size()) {
                const bool longer = !best || item.events.size() > best->events.size();
                const bool tie_prefers_requested = best && item.events.size() == best->events.size() &&
                    item.branch == id.branch_id && best->branch != id.branch_id;
                if (longer || tie_prefers_requested) {
                    best = &item;
                }
            }
        }
        // An identityless client cannot prove that a shorter exact transcript
        // is a resume of the longer transcript it matches. Treat that case as
        // an ambiguous new lineage and let the fork path below copy only the
        // exact transcript prefix, excluding the parent's derived archive data.
        if (best && id.transcript_scoped && hashes.size() < best->events.size()) {
            best = nullptr;
        }
        if (best) {
            result.branch_id = best->branch;
            if (hashes.size() < best->events.size()) {
                result.is_prefix_only = true;
                for (size_t i = 0; i < hashes.size(); ++i) {
                    result.source_ids.push_back(best->events[i].source_id);
                }
                statement active(db,
                                 "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 "
                                 "FROM branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
                sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
                bind_text(active.value, 2, id.conversation_id);
                bind_text(active.value, 3, result.branch_id);
                if (sqlite3_step(active.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch activity update failed");
                }
                return result;
            }
            begin(db);
            try {
                for (size_t i = 0; i < best->events.size(); ++i) {
                    result.source_ids.push_back(best->events[i].source_id);
                }
                uint64_t seq = best->events.size();
                for (size_t i = best->events.size(); i < incoming.size(); ++i, ++seq) {
                    std::string source;
                    insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id,
                                 result.branch_id, seq, roles[i], kinds[i], status_for(incoming[i]), incoming[i].dump(),
                                 texts[i], source);
                    link_branch_archive_event(db, id.conversation_id, result.branch_id, source, seq + 1);
                    result.source_ids.push_back(std::move(source));
                }
                statement active(db,
                                 "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 "
                                 "FROM branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
                sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
                bind_text(active.value, 2, id.conversation_id);
                bind_text(active.value, 3, result.branch_id);
                if (sqlite3_step(active.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch activity update failed");
                }
                commit(db);
                return result;
            } catch (...) {
                rollback(db);
                throw;
            }
        }

        // No saved branch is a prefix of this prompt. Fork at the longest
        // unchanged event prefix; the old transcript and branch stay intact.
        candidate * parent = nullptr;
        for (auto & item : candidates) {
            if (!parent || item.common > parent->common ||
                (item.common == parent->common && item.events.size() > parent->events.size())) {
                parent = &item;
            }
        }
        const size_t      common         = parent ? parent->common : 0;
        const std::string parent_id      = parent ? parent->branch : id.branch_id;
        size_t            compaction_seq = hashes.size();
        for (size_t i = common; i < kinds.size(); ++i) {
            if (kinds[i] == "compaction_summary") {
                compaction_seq = i;
                break;
            }
        }
        const bool is_compaction_projection = compaction_seq < hashes.size();
        const bool ambiguous_anonymous_prefix =
            id.transcript_scoped && parent && common == hashes.size() && parent->events.size() > hashes.size();
        std::string fork_seed = parent_id + "\n" + std::to_string(common);
        if (ambiguous_anonymous_prefix) {
            fork_seed += "\nnew-anonymous-prefix:" + anonymous_branch_nonce();
        }
        for (size_t i = common; i < hashes.size(); ++i) {
            fork_seed += "\n" + hashes[i];
        }
        std::string branch =
            common == 0 && !parent && id.branch_id == "main" ? "main" : "branch-" + digest(fork_seed).substr(0, 32);
        result.branch_id = branch;
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,?3,?4,?5,?5)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch);
                if (parent) {
                    bind_text(create.value, 3, parent_id);
                } else {
                    sqlite3_bind_null(create.value, 3);
                }
                sqlite3_bind_int64(create.value, 4, static_cast<sqlite3_int64>(common));
                sqlite3_bind_int64(create.value, 5, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch creation failed");
                }
            }
            if (parent) {
                statement copy(db,
                               "INSERT OR IGNORE INTO branch_events(conversation_id,branch_id,seq,source_id) SELECT "
                               "conversation_id,?1,seq,source_id FROM branch_events WHERE conversation_id=?2 AND "
                               "branch_id=?3 AND seq<?4 ORDER BY seq");
                bind_text(copy.value, 1, branch);
                bind_text(copy.value, 2, id.conversation_id);
                bind_text(copy.value, 3, parent_id);
                sqlite3_bind_int64(copy.value, 4, static_cast<sqlite3_int64>(common));
                if (sqlite3_step(copy.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch prefix copy failed");
                }
                if (ambiguous_anonymous_prefix) {
                    // Copy only exact transcript events in the common prefix.
                    // Derived notes/projections from the longer parent branch
                    // are not evidence that this shorter anonymous transcript
                    // belongs to the same chat.
                    for (size_t i = 0; i < common && i < parent->events.size(); ++i) {
                        link_branch_archive_event(db, id.conversation_id, branch, parent->events[i].source_id, i + 1);
                    }
                    result.is_prefix_only = true;
                } else if (is_compaction_projection) {
                    statement archive_list(
                        db, "SELECT source_id FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2");
                    bind_text(archive_list.value, 1, id.conversation_id);
                    bind_text(archive_list.value, 2, parent_id);
                    while (sqlite3_step(archive_list.value) == SQLITE_ROW) {
                        const auto * source = sqlite3_column_text(archive_list.value, 0);
                        if (!source) {
                            continue;
                        }
                        const std::string source_id(reinterpret_cast<const char *>(source));
                        uint64_t          visible_after = compaction_seq + 1;
                        const auto        parent_event =
                            std::find_if(parent->events.begin(), parent->events.end(),
                                         [&](const stored_event & event) { return event.source_id == source_id; });
                        if (parent_event != parent->events.end()) {
                            for (size_t i = compaction_seq; i < hashes.size(); ++i) {
                                if (hashes[i] == parent_event->payload_hash) {
                                    visible_after = i + 1;
                                    break;
                                }
                            }
                        }
                        link_branch_archive_event(db, id.conversation_id, branch, source_id, visible_after);
                    }
                } else {
                    // Auxiliary event boundary N means visible after the first
                    // N transcript messages. A child sharing exactly N messages
                    // must inherit it; strict comparison loses projections and
                    // notes on ordinary agent-tool continuations.
                    statement archive_copy(
                        db,
                        "INSERT OR IGNORE INTO "
                        "branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) SELECT "
                        "conversation_id,?1,source_id,visible_after_seq FROM branch_archive_events WHERE "
                        "conversation_id=?2 AND branch_id=?3 AND visible_after_seq<=?4");
                    bind_text(archive_copy.value, 1, branch);
                    bind_text(archive_copy.value, 2, id.conversation_id);
                    bind_text(archive_copy.value, 3, parent_id);
                    sqlite3_bind_int64(archive_copy.value, 4, static_cast<sqlite3_int64>(common));
                    if (sqlite3_step(archive_copy.value) != SQLITE_DONE) {
                        throw std::runtime_error("memory archive branch source prefix copy failed");
                    }
                }
                for (size_t i = 0; i < common; ++i) {
                    result.source_ids.push_back(parent->events[i].source_id);
                }
            }
            for (size_t i = common; i < incoming.size(); ++i) {
                std::string source;
                insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id,
                             branch, i, roles[i], kinds[i], status_for(incoming[i]), incoming[i].dump(), texts[i],
                             source);
                link_branch_archive_event(db, id.conversation_id, branch, source, i + 1);
                result.source_ids.push_back(std::move(source));
            }
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, result.branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive branch activity update failed");
            }
            commit(db);
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        result.error = e.what();
    }
    return result;
}

bool archive::snapshot_current_branch(const identity &                 id,
                                      const std::string &              branch_id,
                                      const std::vector<std::string> & expected_raw_source_ids,
                                      branch_view &                    view,
                                      std::string &                    error) {
    view = {};
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !bounded_branch_sources(expected_raw_source_ids)) {
        error = "branch snapshot identity or bounded raw source list is invalid";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "branch snapshot source archive does not exist";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        db.execute("BEGIN");  // One SQLite read snapshot for transcript and visibility watermark.
        try {
            const auto events = branch_events(db, id.conversation_id, branch_id);
            if (events.size() != expected_raw_source_ids.size()) {
                throw std::runtime_error("branch raw source count changed before snapshot");
            }
            for (size_t i = 0; i < events.size(); ++i) {
                if (events[i].source_id != expected_raw_source_ids[i]) {
                    throw std::runtime_error("branch raw source identity changed before snapshot");
                }
            }
            int64_t raw_watermark = 0;
            {
                statement watermark(db,
                                    "SELECT COALESCE(MAX(rowid),0) FROM branch_archive_events WHERE conversation_id=?1 "
                                    "AND branch_id=?2");
                bind_text(watermark.value, 1, id.conversation_id);
                bind_text(watermark.value, 2, branch_id);
                if (sqlite3_step(watermark.value) != SQLITE_ROW) {
                    throw std::runtime_error("branch visibility watermark lookup failed");
                }
                raw_watermark = sqlite3_column_int64(watermark.value, 0);
            }
            if (raw_watermark < 0) {
                throw std::runtime_error("branch visibility watermark is invalid");
            }
            view.parent_branch_id               = branch_id;
            view.exact_raw_source_ids           = expected_raw_source_ids;
            view.auxiliary_visibility_watermark = static_cast<uint64_t>(raw_watermark);
            view.validation_tag_ =
                branch_view_tag(id, branch_id, view.exact_raw_source_ids, view.auxiliary_visibility_watermark);
            db.execute("COMMIT");
            return true;
        } catch (...) {
            try {
                db.execute("ROLLBACK");
            } catch (...) {
            }
            throw;
        }
    } catch (const std::exception & e) {
        view  = {};
        error = e.what();
        return false;
    }
}

bool archive::fork_branch_view(const identity &    id,
                               const branch_view & view,
                               const std::string & stable_outer_operation,
                               const std::string & choice_key,
                               capture_result &    result,
                               std::string &       error) {
    result = {};
    error.clear();
    if (!id || !valid_identity_part(view.parent_branch_id, 512) || !valid_identity_part(stable_outer_operation, 256) ||
        !valid_identity_part(choice_key, 256) || !bounded_branch_sources(view.exact_raw_source_ids) ||
        view.validation_tag_.empty() ||
        view.validation_tag_ != branch_view_tag(id, view.parent_branch_id, view.exact_raw_source_ids,
                                                view.auxiliary_visibility_watermark)) {
        error = "branch fork identity, snapshot integrity, or bounded metadata is invalid";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "branch fork source archive does not exist";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            const auto events = branch_events(db, id.conversation_id, view.parent_branch_id);
            if (events.size() != view.exact_raw_source_ids.size()) {
                throw std::runtime_error("branch raw source changed after its snapshot; refusing a stale fork");
            }
            for (size_t i = 0; i < events.size(); ++i) {
                if (events[i].source_id != view.exact_raw_source_ids[i]) {
                    throw std::runtime_error("branch raw source changed after its snapshot; refusing a stale fork");
                }
            }

            const std::string snapshot_sha = branch_view_tag(id, view.parent_branch_id, view.exact_raw_source_ids,
                                                             view.auxiliary_visibility_watermark);
            const std::string child_branch =
                "choice-" + digest(id.profile_id + "\n" + id.conversation_id + "\n" + view.parent_branch_id + "\n" +
                                   stable_outer_operation + "\n" + choice_key)
                                .substr(0, 48);
            bool        has_previous = false;
            std::string previous_child, previous_snapshot;
            {
                statement previous(
                    db,
                    "SELECT child_branch_id,snapshot_sha256 FROM stream_branch_forks WHERE conversation_id=?1 AND "
                    "parent_branch_id=?2 AND outer_operation=?3 AND choice_key=?4");
                bind_text(previous.value, 1, id.conversation_id);
                bind_text(previous.value, 2, view.parent_branch_id);
                bind_text(previous.value, 3, stable_outer_operation);
                bind_text(previous.value, 4, choice_key);
                if (sqlite3_step(previous.value) == SQLITE_ROW) {
                    const auto * old_child    = sqlite3_column_text(previous.value, 0);
                    const auto * old_snapshot = sqlite3_column_text(previous.value, 1);
                    if (!old_child || !old_snapshot) {
                        throw std::runtime_error("choice branch retry record is malformed");
                    }
                    has_previous      = true;
                    previous_child    = reinterpret_cast<const char *>(old_child);
                    previous_snapshot = reinterpret_cast<const char *>(old_snapshot);
                }
            }
            if (has_previous) {
                if (child_branch != previous_child || snapshot_sha != previous_snapshot) {
                    throw std::runtime_error("stable choice branch key was reused with a different source snapshot");
                }
                bool child_lineage_matches = false;
                {
                    statement child(
                        db, "SELECT parent_branch_id,fork_seq FROM branches WHERE conversation_id=?1 AND branch_id=?2");
                    bind_text(child.value, 1, id.conversation_id);
                    bind_text(child.value, 2, child_branch);
                    if (sqlite3_step(child.value) != SQLITE_ROW) {
                        throw std::runtime_error("idempotent choice branch is missing its branch record");
                    }
                    const auto * parent = sqlite3_column_text(child.value, 0);
                    child_lineage_matches =
                        parent && view.parent_branch_id == reinterpret_cast<const char *>(parent) &&
                        sqlite3_column_int64(child.value, 1) == static_cast<sqlite3_int64>(events.size());
                }
                if (!child_lineage_matches) {
                    throw std::runtime_error("idempotent choice branch lineage does not match its snapshot");
                }
                const auto child_events = branch_events(db, id.conversation_id, child_branch);
                if (child_events.size() != view.exact_raw_source_ids.size()) {
                    throw std::runtime_error("idempotent choice branch transcript link set changed");
                }
                for (size_t i = 0; i < child_events.size(); ++i) {
                    if (child_events[i].source_id != view.exact_raw_source_ids[i]) {
                        throw std::runtime_error("idempotent choice branch transcript link set changed");
                    }
                }
                result.enabled    = true;
                result.branch_id  = child_branch;
                result.source_ids = view.exact_raw_source_ids;
                db.execute("COMMIT");
                return true;
            }

            int64_t current_watermark_i64 = 0;
            {
                statement watermark(db,
                                    "SELECT COALESCE(MAX(rowid),0) FROM branch_archive_events WHERE conversation_id=?1 "
                                    "AND branch_id=?2");
                bind_text(watermark.value, 1, id.conversation_id);
                bind_text(watermark.value, 2, view.parent_branch_id);
                if (sqlite3_step(watermark.value) != SQLITE_ROW) {
                    throw std::runtime_error("branch visibility watermark recheck failed");
                }
                current_watermark_i64 = sqlite3_column_int64(watermark.value, 0);
            }
            if (current_watermark_i64 < 0 ||
                view.auxiliary_visibility_watermark > static_cast<uint64_t>(current_watermark_i64)) {
                throw std::runtime_error("branch visibility watermark is no longer valid");
            }

            int64_t inherited_links_i64 = 0;
            {
                statement inherited_count(db,
                                          "SELECT COUNT(*) FROM branch_archive_events WHERE conversation_id=?1 AND "
                                          "branch_id=?2 AND visible_after_seq<=?3 AND rowid<=?4");
                bind_text(inherited_count.value, 1, id.conversation_id);
                bind_text(inherited_count.value, 2, view.parent_branch_id);
                sqlite3_bind_int64(inherited_count.value, 3, static_cast<sqlite3_int64>(events.size()));
                sqlite3_bind_int64(inherited_count.value, 4,
                                   static_cast<sqlite3_int64>(view.auxiliary_visibility_watermark));
                if (sqlite3_step(inherited_count.value) != SQLITE_ROW) {
                    throw std::runtime_error("branch inherited-link estimate failed");
                }
                inherited_links_i64 = sqlite3_column_int64(inherited_count.value, 0);
            }
            if (inherited_links_i64 < 0) {
                throw std::runtime_error("branch inherited-link count is invalid");
            }
            const uint64_t     inherited_links      = static_cast<uint64_t>(inherited_links_i64);
            constexpr uint64_t fixed_index_estimate = 64 * 1024;
            const uint64_t     per_link_estimate    = 128;
            if (inherited_links > (std::numeric_limits<uint64_t>::max() - fixed_index_estimate) / per_link_estimate) {
                throw std::runtime_error("branch fork metadata estimate overflow");
            }
            const uint64_t index_estimate = fixed_index_estimate + inherited_links * per_link_estimate;
            const uint64_t used           = get_effective_used_bytes(db, profile, ensure_quota_reconciled(profile));
            if (quota_bytes_ > 0 && (used > quota_bytes_ || index_estimate > quota_bytes_ - used)) {
                throw std::runtime_error(
                    "memory archive profile quota reached; existing archive and prompt projection were preserved");
            }
            if (reserve_bytes_ > 0) {
                std::error_code space_error;
                const auto      free_bytes = fs::space(root_, space_error).available;
                if (space_error || free_bytes < reserve_bytes_ || index_estimate > free_bytes - reserve_bytes_) {
                    throw std::runtime_error(
                        "memory archive free-space reserve would be crossed; existing archive and prompt projection were "
                        "preserved");
                }
            }

            statement insert_branch(
                db,
                "INSERT INTO branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_ms) "
                "VALUES(?1,?2,?3,?4,?5,?5)");
            bind_text(insert_branch.value, 1, id.conversation_id);
            bind_text(insert_branch.value, 2, child_branch);
            bind_text(insert_branch.value, 3, view.parent_branch_id);
            sqlite3_bind_int64(insert_branch.value, 4, static_cast<sqlite3_int64>(events.size()));
            sqlite3_bind_int64(insert_branch.value, 5, std::stoll(now_ms()));
            if (sqlite3_step(insert_branch.value) != SQLITE_DONE) {
                throw std::runtime_error("choice branch record insert failed");
            }

            statement copy_transcript(db,
                                      "INSERT INTO branch_events(conversation_id,branch_id,seq,source_id) SELECT "
                                      "conversation_id,?1,seq,source_id FROM branch_events WHERE conversation_id=?2 "
                                      "AND branch_id=?3 ORDER BY seq");
            bind_text(copy_transcript.value, 1, child_branch);
            bind_text(copy_transcript.value, 2, id.conversation_id);
            bind_text(copy_transcript.value, 3, view.parent_branch_id);
            if (sqlite3_step(copy_transcript.value) != SQLITE_DONE ||
                static_cast<size_t>(sqlite3_changes(db.handle)) != events.size()) {
                throw std::runtime_error("choice branch transcript reference copy failed");
            }

            statement copy_aux(
                db,
                "INSERT INTO branch_archive_events(conversation_id,branch_id,source_id,visible_after_seq) "
                "SELECT conversation_id,?1,source_id,visible_after_seq FROM branch_archive_events "
                "WHERE conversation_id=?2 AND branch_id=?3 AND visible_after_seq<=?4 AND rowid<=?5 ORDER BY rowid");
            bind_text(copy_aux.value, 1, child_branch);
            bind_text(copy_aux.value, 2, id.conversation_id);
            bind_text(copy_aux.value, 3, view.parent_branch_id);
            sqlite3_bind_int64(copy_aux.value, 4, static_cast<sqlite3_int64>(events.size()));
            sqlite3_bind_int64(copy_aux.value, 5, static_cast<sqlite3_int64>(view.auxiliary_visibility_watermark));
            if (sqlite3_step(copy_aux.value) != SQLITE_DONE ||
                static_cast<uint64_t>(sqlite3_changes(db.handle)) != inherited_links) {
                throw std::runtime_error("choice branch visible archive reference copy failed");
            }

            statement register_fork(db,
                                    "INSERT INTO "
                                    "stream_branch_forks(conversation_id,parent_branch_id,outer_operation,choice_key,"
                                    "child_branch_id,snapshot_sha256) VALUES(?1,?2,?3,?4,?5,?6)");
            bind_text(register_fork.value, 1, id.conversation_id);
            bind_text(register_fork.value, 2, view.parent_branch_id);
            bind_text(register_fork.value, 3, stable_outer_operation);
            bind_text(register_fork.value, 4, choice_key);
            bind_text(register_fork.value, 5, child_branch);
            bind_text(register_fork.value, 6, snapshot_sha);
            if (sqlite3_step(register_fork.value) != SQLITE_DONE) {
                throw std::runtime_error("choice branch retry identity insert failed");
            }

            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, child_branch);
            if (sqlite3_step(active.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1) {
                throw std::runtime_error("choice branch activity update failed");
            }

            result.enabled    = true;
            result.branch_id  = child_branch;
            result.source_ids = view.exact_raw_source_ids;
            db.execute("COMMIT");
            return true;
        } catch (...) {
            try {
                db.execute("ROLLBACK");
            } catch (...) {
            }
            throw;
        }
    } catch (const std::exception & e) {
        result = {};
        error  = e.what();
        return false;
    }
}

bool archive::fork_branch_store(const identity &    id,
                                const std::string & branch_id,
                                const std::string & dest_dir,
                                branch_store_fork & result,
                                std::string &       error) {
    result = {};
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || dest_dir.empty() || dest_dir.size() > 1024 ||
        dest_dir.find('\0') != std::string::npos) {
        error = "branch store fork identity or destination is invalid";
        return false;
    }
    // 9.7 - the export is built in an operation-owned staging directory and
    // only published file-by-file at the end. A failure while staging never
    // touches the destination; publication replaces only the fork's own
    // files (<hash>.blob / archive.sqlite) and never deletes unrelated or
    // sentinel contents that happen to live in the destination directory.
    fs::path staging;
    std::vector<fs::path> published;
    const auto cleanup_staging = [&]() {
        std::error_code cleanup;
        if (!staging.empty()) fs::remove_all(staging, cleanup);
        for (const auto & file : published) fs::remove(file, cleanup);
    };
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            throw std::runtime_error("branch store fork source archive does not exist");
        }
        const fs::path dest = fs::absolute(fs::u8path(dest_dir)).lexically_normal();
        std::error_code ec;
        const fs::path dest_parent = dest.parent_path().empty() ? fs::current_path() : dest.parent_path();
        fs::create_directories(dest_parent, ec);
        if (ec) {
            throw std::runtime_error("branch store fork destination parent could not be created: " + ec.message());
        }
        staging = dest_parent / (dest.filename().u8string() + ".staging-" +
                digest(dest.u8string() + ":" + anonymous_branch_nonce()).substr(0, 16));
        fs::create_directories(staging, ec);
        if (ec) {
            throw std::runtime_error("branch store fork staging could not be created: " + ec.message());
        }

        const auto caps = server_speculative_ext::ReFSBlockCloneHelper::probe_path(dest_parent.u8string());
        result.block_cloning   = caps.supports_block_ref_counting;
        result.filesystem_name = caps.filesystem_name;

        sqlite_db db(profile / "archive.sqlite");
        db.execute("BEGIN");
        try {
            statement stmt(db,
                "SELECT DISTINCT b.sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata "
                "FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 "
                "JOIN branch_archive_events m ON m.source_id=e.source_id "
                "WHERE m.conversation_id=?1 AND m.branch_id=?2 ORDER BY b.sha256");
            bind_text(stmt.value, 1, id.conversation_id);
            bind_text(stmt.value, 2, branch_id);
            while (sqlite3_step(stmt.value) == SQLITE_ROW) {
                const std::string hash     = blob_text(stmt.value, 0, 64);
                const auto        relative = fs::u8path(blob_text(stmt.value, 1, 512));
                const int         format   = blob_storage_format(stmt.value, 3);
                const auto        source   = checked_blob_path(profile, relative, hash, format);
                if (!fs::is_regular_file(source)) {
                    throw std::runtime_error("branch store payload file is missing");
                }
                const uint64_t file_bytes = fs::file_size(source);
                const auto     target     = staging / (hash + ".blob");
                const auto clone = server_speculative_ext::ReFSBlockCloneHelper::clone_file_extents(
                        source.u8string(), target.u8string(), 0, 0, file_bytes, true);
                if (clone.cloned_via_refs) {
                    ++result.cloned_files;
                } else if (clone.fallback_used && clone.bytes_cloned == file_bytes) {
                    ++result.copied_files;
                } else {
                    throw std::runtime_error("branch store payload fork failed: " + clone.message);
                }
                ++result.files;
                result.bytes += file_bytes;
            }
            db.execute("COMMIT");
        } catch (...) {
            try {
                db.execute("ROLLBACK");
            } catch (...) {
            }
            throw;
        }

        // The branch metadata database is part of the fork: a consistent
        // online copy (SQLite backup API) keeps the archive's own identity
        // structures - branches with parent links, branch_archive_events
        // source links and compaction receipt references - exactly as of this
        // fork, with no parallel format.
        {
            const fs::path metadata_target = staging / "archive.sqlite";
            sqlite3 * dst = nullptr;
            const std::string target = metadata_target.u8string();
            if (sqlite3_open_v2(target.c_str(), &dst, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr) !=
                        SQLITE_OK ||
                dst == nullptr) {
                if (dst) sqlite3_close(dst);
                throw std::runtime_error("branch store metadata fork could not open the destination");
            }
            bool ok = false;
            if (sqlite3_backup * backup = sqlite3_backup_init(dst, "main", db.handle, "main")) {
                ok = sqlite3_backup_step(backup, -1) == SQLITE_DONE;
                ok = sqlite3_backup_finish(backup) == SQLITE_OK && ok;
            }
            sqlite3_close(dst);
            if (!ok) {
                throw std::runtime_error("branch store metadata fork failed");
            }
            result.metadata_bytes = fs::file_size(metadata_target, ec);
            result.metadata_forked = !ec;
            if (ec) {
                throw std::runtime_error("branch store metadata fork size could not be read");
            }
        }
        // Publication: move each staged file into the destination. Only the
        // fork's own filenames are replaced; unrelated destination contents
        // are preserved. Track published files so a mid-publication failure
        // removes exactly what this operation placed.
        fs::create_directories(dest, ec);
        if (ec) {
            throw std::runtime_error("branch store fork destination could not be created: " + ec.message());
        }
        std::vector<fs::path> staged_files;
        for (const auto & entry : fs::directory_iterator(staging)) {
            if (entry.is_regular_file()) staged_files.push_back(entry.path());
        }
        for (const auto & staged_file : staged_files) {
            const fs::path target = dest / staged_file.filename();
            // Bounded retry: on Windows a just-closed destination file can
            // be transiently locked (antivirus/indexer), which must not fail
            // an otherwise valid publication. The retry is on the rename of
            // THIS operation's own staged file only.
            bool placed = false;
            std::string place_error;
            for (int attempt = 0; attempt < 5 && !placed; ++attempt) {
                ec.clear();
                fs::remove(target, ec);
                ec.clear();
                fs::rename(staged_file, target, ec);
                if (!ec) {
                    placed = true;
                } else {
                    place_error = ec.message();
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
            }
            if (!placed) {
                throw std::runtime_error("branch store fork publication failed for " +
                        target.filename().u8string() + ": " + place_error);
            }
            published.push_back(target);
        }
        {
            std::error_code cleanup;
            fs::remove(staging, cleanup);
        }
        staging.clear();
        return true;
    } catch (const std::exception & e) {
        cleanup_staging();
        result = {};
        error  = e.what();
        return false;
    }
}

bool archive::restore_branch_store_fork(const identity &    id,
                                       const std::string & branch_id,
                                       const std::string & fork_dir,
                                       const std::string & dest_root,
                                       branch_store_restore & result,
                                       std::string &       error) {
    result = {};
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || fork_dir.empty() || dest_root.empty() ||
            fork_dir.size() > 1024 || dest_root.size() > 1024 ||
            fork_dir.find('\0') != std::string::npos || dest_root.find('\0') != std::string::npos) {
        error = "branch store restore identity or directory is invalid";
        return false;
    }
    // 9.7 - the restore is assembled in an operation-owned staging directory
    // inside the destination root and published only after every payload has
    // been validated. Cleanup removes only that staging directory (and, for
    // a pre-existing empty profile dir, exactly the entries this operation
    // published) - never a possibly pre-existing profile tree.
    std::error_code ec;
    fs::path profile;       // staging profile under construction
    fs::path final_profile; // publication target
    fs::path staging_root;
    std::vector<fs::path> published;
    const auto cleanup_staging = [&]() {
        std::error_code cleanup;
        if (!staging_root.empty()) fs::remove_all(staging_root, cleanup);
        for (const auto & file : published) fs::remove_all(file, cleanup);
    };
    try {
        const fs::path fork = fs::u8path(fork_dir);
        const fs::path dest = fs::u8path(dest_root);
        const fs::path source_db = fork / "archive.sqlite";
        if (!fs::is_regular_file(source_db)) {
            throw std::runtime_error("branch store restore has no forked archive database");
        }
        fs::create_directories(dest, ec);
        if (ec) {
            throw std::runtime_error("branch store restore destination could not be created: " + ec.message());
        }
        final_profile = dest / digest(id.profile_id);
        if (fs::exists(final_profile / "archive.sqlite")) {
            throw std::runtime_error("branch store restore target already has a live archive profile");
        }
        const bool final_preexists = fs::exists(final_profile, ec);
        if (final_preexists && fs::is_directory(final_profile, ec) &&
                !fs::is_empty(final_profile, ec)) {
            // A profile directory without a database may still hold unrelated
            // files; refuse rather than ever deleting or overwriting them.
            throw std::runtime_error(
                "branch store restore target profile directory is not empty; refusing to touch its contents");
        }
        staging_root = dest / (digest(id.profile_id) + ".restore-staging-" +
                digest(dest.u8string() + ":" + anonymous_branch_nonce()).substr(0, 16));
        profile = staging_root;
        fs::create_directories(profile, ec);
        if (ec) {
            throw std::runtime_error("branch store restore staging could not be created: " + ec.message());
        }
        const fs::path target_db = profile / "archive.sqlite";
        // Copy the snapshot (and any WAL sidecars) so the fork directory stays a
        // pure input.
        fs::copy_file(source_db, target_db, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            throw std::runtime_error("branch store restore database copy failed: " + ec.message());
        }
        for (const char * side : { "-wal", "-shm" }) {
            const fs::path from = fork / (std::string("archive.sqlite") + side);
            if (fs::is_regular_file(from)) {
                fs::copy_file(from, profile / (std::string("archive.sqlite") + side),
                        fs::copy_options::overwrite_existing, ec);
                if (ec) {
                    throw std::runtime_error("branch store restore journal copy failed: " + ec.message());
                }
            }
        }

        sqlite3 * db = nullptr;
        if (sqlite3_open_v2(target_db.u8string().c_str(), &db,
                SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK || db == nullptr) {
            if (db) sqlite3_close(db);
            throw std::runtime_error("branch store restore could not open the copied metadata snapshot");
        }
        struct db_close {
            sqlite3 * handle;
            ~db_close() { if (handle) sqlite3_close(handle); }
        } closer{ db };
        const auto exec = [&](const char * sql) {
            char * message = nullptr;
            if (sqlite3_exec(db, sql, nullptr, nullptr, &message) != SQLITE_OK) {
                const std::string detail = message ? message : "sqlite error";
                sqlite3_free(message);
                throw std::runtime_error("branch store restore: " + detail);
            }
        };
        // Fold any WAL content into the main file and leave the restored
        // profile self-contained; the live archive re-enables WAL on open.
        exec("PRAGMA journal_mode=DELETE");
        exec("PRAGMA synchronous=FULL");

        sqlite3_stmt * stmt = nullptr;
        const auto prepare = [&](const char * sql) {
            if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
                throw std::runtime_error("branch store restore statement failed: " +
                        std::string(sqlite3_errmsg(db)));
            }
        };
        const auto bind_text_col = [&](int index, const std::string & value) {
            if (sqlite3_bind_text(stmt, index, value.c_str(), int(value.size()), SQLITE_TRANSIENT) != SQLITE_OK) {
                throw std::runtime_error("branch store restore bind failed");
            }
        };

        // The forked branch identity must be in the snapshot.
        prepare("SELECT COUNT(*) FROM branches WHERE conversation_id=?1 AND branch_id=?2");
        bind_text_col(1, id.conversation_id);
        bind_text_col(2, branch_id);
        const bool branch_found = sqlite3_step(stmt) == SQLITE_ROW && sqlite3_column_int64(stmt, 0) == 1;
        sqlite3_finalize(stmt); stmt = nullptr;
        if (!branch_found) {
            throw std::runtime_error("forked branch identity is absent from the metadata snapshot");
        }

        // Validate the whole payload set before publishing anything, so a
        // partially copied fork leaves no half-restored profile behind.
        struct blob_entry {
            std::string hash;
            fs::path    relative;
            fs::path    source;
            fs::path    target;
            int         format = 0;
            uint64_t    bytes  = 0;
        };
        std::vector<blob_entry> blobs;
        prepare("SELECT sha256,relative_path,raw_bytes,storage_format FROM blobs ORDER BY sha256");
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const auto text_column = [&](int column) {
                const auto * value = sqlite3_column_text(stmt, column);
                return value ? std::string(reinterpret_cast<const char *>(value)) : std::string();
            };
            blob_entry entry;
            entry.hash   = text_column(0);
            entry.format = sqlite3_column_int(stmt, 3);
            entry.relative = fs::u8path(text_column(1));
            entry.bytes  = uint64_t(std::max<sqlite3_int64>(0, sqlite3_column_int64(stmt, 2)));
            entry.source = fork / (entry.hash + ".blob");
            blobs.push_back(std::move(entry));
        }
        sqlite3_finalize(stmt); stmt = nullptr;
        for (auto & entry : blobs) {
            if (!fs::is_regular_file(entry.source)) {
                throw std::runtime_error("forked payload file is missing: " + entry.hash);
            }
            entry.target = checked_blob_path(profile, entry.relative, entry.hash, entry.format);
        }

        for (const auto & entry : blobs) {
            fs::create_directories(entry.target.parent_path(), ec);
            if (ec) {
                throw std::runtime_error("branch store restore payload directory failed: " + ec.message());
            }
            fs::copy_file(entry.source, entry.target, fs::copy_options::overwrite_existing, ec);
            if (ec) {
                throw std::runtime_error("branch store restore payload copy failed: " + ec.message());
            }
            ++result.files;
            result.bytes += fs::file_size(entry.target, ec);
            if (ec) {
                throw std::runtime_error("branch store restore payload size could not be read");
            }
        }
        // Publication (9.7): the fully validated staging tree becomes the
        // profile. A pre-existing empty profile directory receives the
        // staged top-level entries one by one (tracked for cleanup); a
        // nonexistent profile is a single rename of the staging root.
        // The staged database must be closed first: Windows refuses to
        // rename a directory tree containing an open sqlite handle.
        sqlite3_close(db);
        closer.handle = nullptr;
        if (!final_preexists) {
            fs::rename(staging_root, final_profile, ec);
            if (ec) {
                throw std::runtime_error("branch store restore publication failed: " + ec.message());
            }
        } else {
            std::vector<fs::path> staged_entries;
            for (const auto & entry : fs::directory_iterator(staging_root)) {
                staged_entries.push_back(entry.path());
            }
            for (const auto & staged_entry : staged_entries) {
                const fs::path target = final_profile / staged_entry.filename();
                fs::rename(staged_entry, target, ec);
                if (ec) {
                    throw std::runtime_error("branch store restore publication failed: " + ec.message());
                }
                published.push_back(target);
            }
            std::error_code cleanup;
            fs::remove(staging_root, cleanup);
        }
        staging_root.clear();
        result.profile_dir = final_profile.u8string();
        return true;
    } catch (const std::exception & e) {
        cleanup_staging();
        result = {};
        error = e.what();
        return false;
    }
}

capture_result archive::capture_messages_on_branch(const identity &    id,
                                                   const std::string & branch_id,
                                                   const json &        messages) {
    capture_result result;
    if (!id || !valid_identity_part(branch_id, 512) || !messages.is_array() || messages.empty() ||
        messages.size() > MAX_BRANCH_VIEW_SOURCE_IDS) {
        result.error = "strict branch capture identity or message count is invalid";
        return result;
    }
    result.enabled   = true;
    result.branch_id = branch_id;
    try {
        std::vector<std::string> hashes;
        hashes.reserve(messages.size());
        for (const auto & message : messages) {
            const std::string raw = message.dump();
            if (max_payload_bytes > 0 && raw.size() > max_payload_bytes) {
                throw std::runtime_error("strict branch capture record exceeds the archive size limit");
            }
            hashes.push_back(digest(raw));
        }
        if (messages.size() > MAX_BRANCH_VIEW_SOURCE_IDS ||
            messages.size() > MAX_BRANCH_VIEW_SOURCE_BYTES / std::string("source").size()) {
            throw std::runtime_error("strict branch capture metadata exceeds its bound");
        }
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            throw std::runtime_error("strict branch capture target does not exist in this profile");
        }
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            const auto events = branch_events(db, id.conversation_id, branch_id);
            if (events.size() != messages.size()) {
                throw std::runtime_error(
                    "strict branch capture transcript length does not exactly match the selected branch");
            }
            for (size_t i = 0; i < events.size(); ++i) {
                if (events[i].payload_hash != hashes[i] &&
                    !transcript_message_matches(db, profile, events[i], messages[i])) {
                    throw std::runtime_error("strict branch capture source prefix does not match the selected branch");
                }
                result.source_ids.push_back(events[i].source_id);
            }
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1) {
                throw std::runtime_error("strict branch capture target branch does not exist");
            }
            db.execute("COMMIT");
            return result;
        } catch (...) {
            try {
                db.execute("ROLLBACK");
            } catch (...) {
            }
            throw;
        }
    } catch (const std::exception & e) {
        result.source_ids.clear();
        result.enabled = false;
        result.error   = e.what();
        return result;
    }
}

capture_result archive::capture_messages_on_isolated_branch(const identity &    id,
                                                             const std::string & source_branch_id,
                                                             const std::string & target_branch_id,
                                                             const json &        messages) {
    capture_result result;
    if (!id || !id.transcript_scoped || !valid_identity_part(source_branch_id, 512) ||
        !valid_identity_part(target_branch_id, 512) || source_branch_id == target_branch_id || !messages.is_array() ||
        messages.empty() || messages.size() > MAX_BRANCH_VIEW_SOURCE_IDS) {
        result.error = "isolated branch capture identity or message count is invalid";
        return result;
    }
    result.enabled   = true;
    result.branch_id = target_branch_id;
    try {
        std::vector<std::string> hashes;
        hashes.reserve(messages.size());
        for (const auto & message : messages) {
            const std::string raw = message.dump();
            if (max_payload_bytes > 0 && raw.size() > max_payload_bytes) {
                throw std::runtime_error("isolated branch capture record exceeds the archive size limit");
            }
            hashes.push_back(digest(raw));
        }
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            throw std::runtime_error("isolated branch capture store does not exist in this profile");
        }
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            bool target_exists = false;
            {
                statement check(db, "SELECT 1 FROM branches WHERE conversation_id=?1 AND branch_id=?2 LIMIT 1");
                bind_text(check.value, 1, id.conversation_id);
                bind_text(check.value, 2, target_branch_id);
                target_exists = sqlite3_step(check.value) == SQLITE_ROW;
            }
            if (target_exists) {
                const auto events = branch_events(db, id.conversation_id, target_branch_id);
                if (events.size() != messages.size()) {
                    throw std::runtime_error(
                        "isolated branch capture target transcript length does not match the incoming messages");
                }
                for (size_t i = 0; i < events.size(); ++i) {
                    if (events[i].payload_hash != hashes[i] &&
                        !transcript_message_matches(db, profile, events[i], messages[i])) {
                        throw std::runtime_error(
                            "isolated branch capture target transcript does not match the incoming messages");
                    }
                    result.source_ids.push_back(events[i].source_id);
                }
            } else {
                bool source_exists = false;
                {
                    statement check(db, "SELECT 1 FROM branches WHERE conversation_id=?1 AND branch_id=?2 LIMIT 1");
                    bind_text(check.value, 1, id.conversation_id);
                    bind_text(check.value, 2, source_branch_id);
                    source_exists = sqlite3_step(check.value) == SQLITE_ROW;
                }
                if (!source_exists) {
                    throw std::runtime_error("isolated branch capture source branch does not exist");
                }
                const auto source_events = branch_events(db, id.conversation_id, source_branch_id);
                if (source_events.size() < messages.size()) {
                    throw std::runtime_error(
                        "isolated branch capture source transcript is shorter than the incoming messages");
                }
                for (size_t i = 0; i < messages.size(); ++i) {
                    if (source_events[i].payload_hash != hashes[i] &&
                        !transcript_message_matches(db, profile, source_events[i], messages[i])) {
                        throw std::runtime_error(
                            "isolated branch capture source transcript does not match the incoming messages");
                    }
                }
                {
                    statement create(db,
                                     "INSERT INTO "
                                     "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_"
                                     "active_ms) VALUES(?1,?2,NULL,0,?3,?3)");
                    bind_text(create.value, 1, id.conversation_id);
                    bind_text(create.value, 2, target_branch_id);
                    sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                    if (sqlite3_step(create.value) != SQLITE_DONE) {
                        throw std::runtime_error("isolated branch capture creation failed");
                    }
                }
                {
                    statement copy(db,
                                   "INSERT INTO branch_events(conversation_id,branch_id,seq,source_id) SELECT "
                                   "conversation_id,?1,seq,source_id FROM branch_events WHERE conversation_id=?2 AND "
                                   "branch_id=?3 AND seq<?4 ORDER BY seq");
                    bind_text(copy.value, 1, target_branch_id);
                    bind_text(copy.value, 2, id.conversation_id);
                    bind_text(copy.value, 3, source_branch_id);
                    sqlite3_bind_int64(copy.value, 4, static_cast<sqlite3_int64>(messages.size()));
                    if (sqlite3_step(copy.value) != SQLITE_DONE) {
                        throw std::runtime_error("isolated branch capture raw transcript copy failed");
                    }
                }
                // Intentionally link only the raw transcript messages; do NOT copy
                // auxiliary records (e.g. another model's pinned template manifest).
                for (size_t i = 0; i < messages.size(); ++i) {
                    link_branch_archive_event(db, id.conversation_id, target_branch_id, source_events[i].source_id,
                                              i + 1);
                    result.source_ids.push_back(source_events[i].source_id);
                }
            }
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, target_branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE || sqlite3_changes(db.handle) != 1) {
                throw std::runtime_error("isolated branch capture activity update failed");
            }
            commit(db);
            return result;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        result.source_ids.clear();
        result.enabled = false;
        result.error   = e.what();
        return result;
    }
}

bool archive::append_event(const identity &    id,
                           const std::string & branch_id,
                           const std::string & role,
                           const std::string & kind,
                           const std::string & status,
                           const json &        payload,
                           std::string &       source_id,
                           std::string &       error) {
    source_id.clear();
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512)) {
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        fs::create_directories(profile);
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,NULL,0,?3,?3)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch_id);
                sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch ensure failed");
                }
            }
            statement next(
                db, "SELECT COALESCE(MAX(seq)+1,0) FROM branch_events WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(next.value, 1, id.conversation_id);
            bind_text(next.value, 2, branch_id);
            if (sqlite3_step(next.value) != SQLITE_ROW) {
                throw std::runtime_error("memory archive sequence lookup failed");
            }
            const uint64_t seq  = static_cast<uint64_t>(sqlite3_column_int64(next.value, 0));
            const auto     text = auxiliary_index_text(kind, payload);
            const bool need_reconcile = ensure_quota_reconciled(profile);
            try {
                insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id, branch_id,
                             seq, role, kind, status, payload.dump(), text, source_id, true, {}, nullptr, need_reconcile);
            } catch (...) {
                mark_quota_dirty(profile);
                throw;
            }
            link_branch_archive_event(db, id.conversation_id, branch_id, source_id, seq + 1);
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive branch activity update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        source_id.clear();
        error = e.what();
        return false;
    }
}

bool archive::append_event_once(const identity &    id,
                                const std::string & branch_id,
                                const std::string & role,
                                const std::string & kind,
                                const std::string & status,
                                const std::string & dedupe_key,
                                const json &        payload,
                                std::string &       source_id,
                                std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || dedupe_key.empty() || dedupe_key.size() > 4096) {
        error = "profile, conversation, branch and a bounded transcript-event key are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        fs::create_directories(profile);
        sqlite_db         db(profile / "archive.sqlite");
        const std::string payload_text = payload.dump();
        const std::string payload_hash = digest(payload_text);
        const std::string indexed_text = auxiliary_index_text(kind, payload);
        const std::string stable_id    = new_auxiliary_source_id(id, branch_id, kind, dedupe_key);
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,NULL,0,?3,?3)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch_id);
                sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive branch ensure failed");
                }
            }

            {
                statement existing(db, "SELECT payload_sha256,role,kind,status FROM events WHERE source_id=?1");
                bind_text(existing.value, 1, stable_id);
                if (sqlite3_step(existing.value) == SQLITE_ROW) {
                    auto text_column = [&existing](int column) {
                        const auto * value = sqlite3_column_text(existing.value, column);
                        return value ? std::string(reinterpret_cast<const char *>(value)) : std::string();
                    };
                    if (text_column(0) != payload_hash || text_column(1) != role || text_column(2) != kind ||
                        text_column(3) != status) {
                        throw std::runtime_error(
                            "memory archive transcript-event key was reused with different content");
                    }
                    statement linked(
                        db, "SELECT 1 FROM branch_events WHERE conversation_id=?1 AND branch_id=?2 AND source_id=?3");
                    bind_text(linked.value, 1, id.conversation_id);
                    bind_text(linked.value, 2, branch_id);
                    bind_text(linked.value, 3, stable_id);
                    if (sqlite3_step(linked.value) != SQLITE_ROW) {
                        throw std::runtime_error(
                            "memory archive idempotent transcript event is missing its branch link");
                    }
                    statement indexed(db,
                                      "SELECT 1 FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2 "
                                      "AND source_id=?3");
                    bind_text(indexed.value, 1, id.conversation_id);
                    bind_text(indexed.value, 2, branch_id);
                    bind_text(indexed.value, 3, stable_id);
                    if (sqlite3_step(indexed.value) != SQLITE_ROW) {
                        throw std::runtime_error(
                            "memory archive idempotent transcript event is missing its archive index link");
                    }
                    source_id = stable_id;
                    commit(db);
                    return true;
                }
            }

            statement next(
                db, "SELECT COALESCE(MAX(seq)+1,0) FROM branch_events WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(next.value, 1, id.conversation_id);
            bind_text(next.value, 2, branch_id);
            if (sqlite3_step(next.value) != SQLITE_ROW) {
                throw std::runtime_error("memory archive sequence lookup failed");
            }
            const uint64_t seq = static_cast<uint64_t>(sqlite3_column_int64(next.value, 0));
            if (!insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id,
                              branch_id, seq, role, kind, status, payload_text, indexed_text, source_id, true,
                              stable_id)) {
                throw std::runtime_error("memory archive idempotent transcript event sequence was already occupied");
            }
            link_branch_archive_event(db, id.conversation_id, branch_id, source_id, seq + 1);
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive branch activity update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool archive::reconcile_quota_usage(const identity & id, uint64_t & used_bytes_out, std::string & error) {
    used_bytes_out = 0;
    error.clear();
    if (!id) {
        error = "profile identity is required to reconcile quota usage";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        fs::create_directories(profile);
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            used_bytes_out = reconcile_and_store_used_bytes(db, profile);
            commit(db);
            if (quota_mu_ && reconciled_profiles_) {
                std::lock_guard<std::mutex> lock(*quota_mu_);
                reconciled_profiles_->insert(profile.lexically_normal().u8string());
            }
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool archive::append_auxiliary_events_batch(const identity &                          id,
                                            const std::string &                       branch_id,
                                            std::vector<auxiliary_event_batch_item> & items,
                                            std::string &                             error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512)) {
        error = "profile, conversation, and branch are required for batched auxiliary append";
        return false;
    }
    if (items.empty()) return true;
    for (const auto & item : items) {
        if (item.dedupe_key.empty() || item.dedupe_key.size() > 4096) {
            error = "bounded auxiliary-event key is required in batch";
            return false;
        }
    }
    const auto profile = profile_dir(id);
    try {
        fs::create_directories(profile);
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,NULL,0,?3,?3)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch_id);
                sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive auxiliary branch ensure failed");
                }
            }

            uint64_t visible_after = 0;
            {
                statement next(
                    db, "SELECT COALESCE(MAX(seq)+1,0) FROM branch_events WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(next.value, 1, id.conversation_id);
                bind_text(next.value, 2, branch_id);
                if (sqlite3_step(next.value) != SQLITE_ROW) {
                    throw std::runtime_error("memory archive auxiliary boundary lookup failed");
                }
                visible_after = static_cast<uint64_t>(sqlite3_column_int64(next.value, 0));
            }

            // Reconcile once per archive instance (or first write), then maintain
            // the counter in-memory and commit it atomically at batch end.
            const bool need_reconcile = ensure_quota_reconciled(profile);
            uint64_t   running_used   = get_effective_used_bytes(db, profile, need_reconcile);

            for (auto & item : items) {
                const std::string payload_text = item.payload.dump();
                const std::string indexed_text = auxiliary_index_text(item.kind, item.payload);
                const std::string stable_id    = new_auxiliary_source_id(id, branch_id, item.kind, item.dedupe_key);

                bool exists = false;
                {
                    statement present(db, "SELECT payload_sha256,role,kind,status FROM events WHERE source_id=?1");
                    bind_text(present.value, 1, stable_id);
                    exists = sqlite3_step(present.value) == SQLITE_ROW;
                    if (exists && is_working_state_v2_kind(item.kind)) {
                        auto text_column = [&present](int column) {
                            const auto * value = sqlite3_column_text(present.value, column);
                            return value ? std::string(reinterpret_cast<const char *>(value)) : std::string();
                        };
                        if (text_column(0) != digest(payload_text) || text_column(1) != item.role ||
                            text_column(2) != item.kind || text_column(3) != item.status) {
                            throw std::runtime_error(
                                "memory archive working-state v2 key was reused with different content");
                        }
                        repair_event_text_index(db, stable_id, indexed_text);
                    }
                }
                if (!exists) {
                    insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_,
                                 id.conversation_id, branch_id, 0, item.role, item.kind, item.status,
                                 payload_text, indexed_text, item.source_id, false, stable_id, &running_used, false);
                } else {
                    item.source_id = stable_id;
                }
                link_branch_archive_event(db, id.conversation_id, branch_id, item.source_id, visible_after);
            }

            write_stored_used_bytes(db, running_used);
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive auxiliary branch activity update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            mark_quota_dirty(profile);
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool archive::append_auxiliary_event(const identity &    id,
                                     const std::string & branch_id,
                                     const std::string & role,
                                     const std::string & kind,
                                     const std::string & status,
                                     const std::string & dedupe_key,
                                     const json &        payload,
                                     std::string &       source_id,
                                     std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || dedupe_key.empty() || dedupe_key.size() > 4096) {
        error = "profile, conversation, branch and a bounded auxiliary-event key are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        fs::create_directories(profile);
        sqlite_db         db(profile / "archive.sqlite");
        const std::string payload_text = payload.dump();
        const std::string indexed_text = auxiliary_index_text(kind, payload);
        const std::string stable_id    = new_auxiliary_source_id(id, branch_id, kind, dedupe_key);
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,NULL,0,?3,?3)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch_id);
                sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive auxiliary branch ensure failed");
                }
            }

            uint64_t visible_after = 0;
            {
                statement next(
                    db, "SELECT COALESCE(MAX(seq)+1,0) FROM branch_events WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(next.value, 1, id.conversation_id);
                bind_text(next.value, 2, branch_id);
                if (sqlite3_step(next.value) != SQLITE_ROW) {
                    throw std::runtime_error("memory archive auxiliary boundary lookup failed");
                }
                visible_after = static_cast<uint64_t>(sqlite3_column_int64(next.value, 0));
            }

            bool exists = false;
            {
                statement present(db, "SELECT payload_sha256,role,kind,status FROM events WHERE source_id=?1");
                bind_text(present.value, 1, stable_id);
                exists = sqlite3_step(present.value) == SQLITE_ROW;
                if (exists && is_working_state_v2_kind(kind)) {
                    auto text_column = [&present](int column) {
                        const auto * value = sqlite3_column_text(present.value, column);
                        return value ? std::string(reinterpret_cast<const char *>(value)) : std::string();
                    };
                    if (text_column(0) != digest(payload_text) || text_column(1) != role || text_column(2) != kind ||
                        text_column(3) != status) {
                        throw std::runtime_error(
                            "memory archive working-state v2 key was reused with different content");
                    }
                    repair_event_text_index(db, stable_id, indexed_text);
                }
            }
            if (!exists) {
                const bool need_reconcile = ensure_quota_reconciled(profile);
                try {
                    insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id,
                                 branch_id, 0, role, kind, status, payload_text, indexed_text, source_id, false,
                                 stable_id, nullptr, need_reconcile);
                } catch (...) {
                    mark_quota_dirty(profile);
                    throw;
                }
            } else {
                source_id = stable_id;
            }
            link_branch_archive_event(db, id.conversation_id, branch_id, source_id, visible_after);
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive auxiliary branch activity update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool archive::append_auxiliary_event_if_latest(const identity &    id,
                                               const std::string & branch_id,
                                               const std::string & role,
                                               const std::string & kind,
                                               const std::string & status,
                                               const std::string & dedupe_key,
                                               const std::string & expected_latest_source_id,
                                               const json &        payload,
                                               std::string &       source_id,
                                               std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || !valid_identity_part(kind, 128) || dedupe_key.empty() ||
        dedupe_key.size() > 4096 || expected_latest_source_id.size() > 128) {
        error = "profile, conversation, branch and bounded CAS event identifiers are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        fs::create_directories(profile);
        sqlite_db         db(profile / "archive.sqlite");
        const std::string payload_text = payload.dump();
        const std::string payload_hash = digest(payload_text);
        const std::string indexed_text = auxiliary_index_text(kind, payload);
        const std::string stable_id    = new_auxiliary_source_id(id, branch_id, kind, dedupe_key);
        begin(db);
        try {
            {
                statement create(db,
                                 "INSERT OR IGNORE INTO "
                                 "branches(conversation_id,branch_id,parent_branch_id,fork_seq,created_ms,last_active_"
                                 "ms) VALUES(?1,?2,NULL,0,?3,?3)");
                bind_text(create.value, 1, id.conversation_id);
                bind_text(create.value, 2, branch_id);
                sqlite3_bind_int64(create.value, 3, std::stoll(now_ms()));
                if (sqlite3_step(create.value) != SQLITE_DONE) {
                    throw std::runtime_error("memory archive CAS branch ensure failed");
                }
            }

            // Idempotent recovery is checked first. It is safe even if a later
            // writer has advanced the head: the matching event is immutable.
            {
                statement existing(db, "SELECT payload_sha256,role,kind,status FROM events WHERE source_id=?1");
                bind_text(existing.value, 1, stable_id);
                if (sqlite3_step(existing.value) == SQLITE_ROW) {
                    auto text_column = [&existing](int column) {
                        const auto * value = sqlite3_column_text(existing.value, column);
                        return value ? std::string(reinterpret_cast<const char *>(value)) : std::string();
                    };
                    if (text_column(0) != payload_hash || text_column(1) != role || text_column(2) != kind ||
                        text_column(3) != status) {
                        throw std::runtime_error("memory archive CAS event key was reused with different content");
                    }
                    if (is_working_state_v2_kind(kind)) {
                        repair_event_text_index(db, stable_id, indexed_text);
                    }
                    statement linked(db,
                                     "SELECT 1 FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2 "
                                     "AND source_id=?3");
                    bind_text(linked.value, 1, id.conversation_id);
                    bind_text(linked.value, 2, branch_id);
                    bind_text(linked.value, 3, stable_id);
                    if (sqlite3_step(linked.value) != SQLITE_ROW) {
                        throw std::runtime_error("memory archive CAS idempotent event is missing its branch link");
                    }
                    source_id = stable_id;
                    commit(db);
                    return true;
                }
            }

            std::string actual_latest;
            {
                statement latest(
                    db,
                    "SELECT e.source_id FROM events e JOIN branch_archive_events b ON b.source_id=e.source_id "
                    "WHERE b.conversation_id=?1 AND b.branch_id=?2 AND e.kind=?3 "
                    "ORDER BY b.visible_after_seq DESC,e.rowid DESC LIMIT 1");
                bind_text(latest.value, 1, id.conversation_id);
                bind_text(latest.value, 2, branch_id);
                bind_text(latest.value, 3, kind);
                if (sqlite3_step(latest.value) == SQLITE_ROW) {
                    const auto * value = sqlite3_column_text(latest.value, 0);
                    if (value) {
                        actual_latest = reinterpret_cast<const char *>(value);
                    }
                }
            }
            if (actual_latest != expected_latest_source_id) {
                throw std::runtime_error("memory archive auxiliary compare-and-append conflict");
            }

            uint64_t visible_after = 0;
            {
                statement next(
                    db, "SELECT COALESCE(MAX(seq)+1,0) FROM branch_events WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(next.value, 1, id.conversation_id);
                bind_text(next.value, 2, branch_id);
                if (sqlite3_step(next.value) != SQLITE_ROW) {
                    throw std::runtime_error("memory archive CAS auxiliary boundary lookup failed");
                }
                visible_after = static_cast<uint64_t>(sqlite3_column_int64(next.value, 0));
            }
            const bool need_reconcile = ensure_quota_reconciled(profile);
            bool inserted = false;
            try {
                inserted = insert_event(db, id.profile_id, profile, root_, quota_bytes_, reserve_bytes_, id.conversation_id,
                                        branch_id, 0, role, kind, status, payload_text, indexed_text, source_id, false,
                                        stable_id, nullptr, need_reconcile);
            } catch (...) {
                mark_quota_dirty(profile);
                throw;
            }
            if (!inserted) {
                throw std::runtime_error("memory archive CAS auxiliary insert failed");
            }
            link_branch_archive_event(db, id.conversation_id, branch_id, source_id, visible_after);
            statement active(db,
                             "UPDATE branches SET last_active_ms=MAX(?1,(SELECT COALESCE(MAX(last_active_ms),0)+1 FROM "
                             "branches WHERE conversation_id=?2)) WHERE conversation_id=?2 AND branch_id=?3");
            sqlite3_bind_int64(active.value, 1, std::stoll(now_ms()));
            bind_text(active.value, 2, id.conversation_id);
            bind_text(active.value, 3, branch_id);
            if (sqlite3_step(active.value) != SQLITE_DONE) {
                throw std::runtime_error("memory archive CAS branch activity update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        source_id.clear();
        return false;
    }
}

bool archive::get_auxiliary_event(const identity &    id,
                                  const std::string & branch_id,
                                  const std::string & kind,
                                  const std::string & dedupe_key,
                                  json &              payload,
                                  std::string &       source_id,
                                  std::string &       error) {
    return get_auxiliary_event_bounded(id, branch_id, kind, dedupe_key, max_payload_bytes > 0 ? max_payload_bytes : std::numeric_limits<size_t>::max(), payload, source_id, error);
}

bool archive::get_auxiliary_event_bounded(const identity &    id,
                                          const std::string & branch_id,
                                          const std::string & kind,
                                          const std::string & dedupe_key,
                                          size_t              max_raw_bytes,
                                          json &              payload,
                                          std::string &       source_id,
                                          std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || dedupe_key.empty() || dedupe_key.size() > 4096) {
        error = "profile, conversation, branch and a bounded auxiliary-event key are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return false;
        }
        bool linked = false;
        {
            sqlite_db             db(profile / "archive.sqlite");
            // Auxiliary source IDs include the branch where they were created.
            // A child branch can inherit the source link while keeping the
            // original ID, so search only this branch's ancestry for its ID.
            // Sibling branches remain invisible.
            std::string           ancestor = branch_id;
            std::set<std::string> visited;
            for (size_t depth = 0; depth < 1024 && !ancestor.empty() && visited.insert(ancestor).second; ++depth) {
                const auto candidate_source = new_auxiliary_source_id(id, ancestor, kind, dedupe_key);
                statement  find(db,
                                "SELECT 1 FROM events e JOIN branch_archive_events b ON b.source_id=e.source_id "
                                 "WHERE e.source_id=?1 AND e.kind=?2 AND b.conversation_id=?3 AND b.branch_id=?4");
                bind_text(find.value, 1, candidate_source);
                bind_text(find.value, 2, kind);
                bind_text(find.value, 3, id.conversation_id);
                bind_text(find.value, 4, branch_id);
                if (sqlite3_step(find.value) == SQLITE_ROW) {
                    source_id = candidate_source;
                    linked    = true;
                    break;
                }
                statement parent(db, "SELECT parent_branch_id FROM branches WHERE conversation_id=?1 AND branch_id=?2");
                bind_text(parent.value, 1, id.conversation_id);
                bind_text(parent.value, 2, ancestor);
                if (sqlite3_step(parent.value) != SQLITE_ROW) {
                    break;
                }
                const auto * parent_name = sqlite3_column_text(parent.value, 0);
                ancestor                 = parent_name ? reinterpret_cast<const char *>(parent_name) : std::string();
            }
        }
        if (!linked) {
            source_id.clear();
            return false;
        }
        return get_json_bounded(id, branch_id, source_id, max_raw_bytes, payload, error);
    } catch (const std::exception & e) {
        error = e.what();
        source_id.clear();
        return false;
    }
}

bool archive::get_latest_auxiliary_event(const identity &    id,
                                         const std::string & branch_id,
                                         const std::string & kind,
                                         json &              payload,
                                         std::string &       source_id,
                                         std::string &       error) {
    return get_latest_auxiliary_event_bounded(id, branch_id, kind, max_payload_bytes > 0 ? max_payload_bytes : std::numeric_limits<size_t>::max(), payload, source_id, error);
}

bool archive::get_latest_auxiliary_event_bounded(const identity &    id,
                                                 const std::string & branch_id,
                                                 const std::string & kind,
                                                 size_t              max_raw_bytes,
                                                 json &              payload,
                                                 std::string &       source_id,
                                                 std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || !valid_identity_part(kind, 128)) {
        error = "profile, conversation, branch and event kind are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return false;
        }
        {
            sqlite_db db(profile / "archive.sqlite");
            statement latest(db,
                             "SELECT e.source_id FROM events e JOIN branch_archive_events b ON b.source_id=e.source_id "
                             "WHERE b.conversation_id=?1 AND b.branch_id=?2 AND e.kind=?3 "
                             // rowid preserves insertion order when multiple immutable
                             // auxiliary events share a millisecond timestamp and the same
                             // transcript boundary (for example prepared/completed status).
                             "ORDER BY b.visible_after_seq DESC,e.rowid DESC LIMIT 1");
            bind_text(latest.value, 1, id.conversation_id);
            bind_text(latest.value, 2, branch_id);
            bind_text(latest.value, 3, kind);
            if (sqlite3_step(latest.value) != SQLITE_ROW) {
                return false;
            }
            const auto * value = sqlite3_column_text(latest.value, 0);
            source_id          = value ? reinterpret_cast<const char *>(value) : std::string();
        }
        if (source_id.empty()) {
            return false;
        }
        return get_json_bounded(id, branch_id, source_id, max_raw_bytes, payload, error);
    } catch (const std::exception & e) {
        error = e.what();
        source_id.clear();
        return false;
    }
}

bool archive::get_recent_auxiliary_events_bounded(const identity & id, const std::string & branch_id,
        const std::string & kind, size_t max_events, size_t max_item_raw_bytes, size_t max_total_raw_bytes,
        std::vector<auxiliary_event_record> & events, std::string & error) {
    events.clear();
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !valid_identity_part(kind, 128) ||
            max_events == 0 || max_events > 64 || max_item_raw_bytes == 0 ||
            max_item_raw_bytes > 1024 * 1024 || max_total_raw_bytes < max_item_raw_bytes ||
            max_total_raw_bytes > 4 * 1024 * 1024) {
        error = "recent auxiliary event request is outside its bounded limits";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return true;

        struct metadata {
            std::string source_id;
            std::string role;
            std::string status;
            uint64_t raw_bytes = 0;
        };
        std::vector<metadata> rows;
        {
            sqlite_db db(profile / "archive.sqlite");
            statement recent(db,
                    "SELECT e.source_id,e.role,e.status,b.raw_bytes FROM events e "
                    "JOIN branch_archive_events v ON v.source_id=e.source_id "
                    "JOIN blobs b ON b.sha256=e.blob_sha256 "
                    "WHERE v.conversation_id=?1 AND v.branch_id=?2 AND e.kind=?3 "
                    "ORDER BY v.visible_after_seq DESC,e.rowid DESC LIMIT ?4");
            bind_text(recent.value, 1, id.conversation_id);
            bind_text(recent.value, 2, branch_id);
            bind_text(recent.value, 3, kind);
            sqlite3_bind_int64(recent.value, 4, static_cast<sqlite3_int64>(max_events));
            int rc = SQLITE_OK;
            while ((rc = sqlite3_step(recent.value)) == SQLITE_ROW) {
                const auto * source = sqlite3_column_text(recent.value, 0);
                const auto * role = sqlite3_column_text(recent.value, 1);
                const auto * status = sqlite3_column_text(recent.value, 2);
                const sqlite3_int64 raw_bytes = sqlite3_column_int64(recent.value, 3);
                if (!source || !role || !status || raw_bytes < 0) {
                    throw std::runtime_error("recent auxiliary event metadata is malformed");
                }
                rows.push_back({reinterpret_cast<const char *>(source), reinterpret_cast<const char *>(role),
                        reinterpret_cast<const char *>(status), static_cast<uint64_t>(raw_bytes)});
            }
            if (rc != SQLITE_DONE) throw std::runtime_error("recent auxiliary event query failed");
        }

        uint64_t total_raw_bytes = 0;
        for (const auto & row : rows) {
            if (row.source_id.empty() || row.source_id.size() > 128 || row.raw_bytes > max_item_raw_bytes ||
                    row.raw_bytes > max_total_raw_bytes - total_raw_bytes) {
                throw std::runtime_error("recent auxiliary event page exceeds its raw-byte budget");
            }
            auxiliary_event_record record;
            record.source_id = row.source_id;
            record.role = row.role;
            record.status = row.status;
            if (!get_json_bounded(id, branch_id, row.source_id, max_item_raw_bytes, record.payload, error)) {
                if (error.empty()) error = "recent auxiliary event could not be verified";
                throw std::runtime_error(error);
            }
            total_raw_bytes += row.raw_bytes;
            events.push_back(std::move(record));
        }
        return true;
    } catch (const std::exception & e) {
        events.clear();
        error = e.what();
        return false;
    }
}

std::vector<search_hit> archive::search(const identity &              id,
                                        const std::string &           branch_id,
                                        const std::string &           query,
                                        const std::set<std::string> & excluded_source_ids,
                                        size_t                        limit,
                                        std::string &                 error) {
    std::vector<search_hit> result;
    if (!id || branch_id.empty() || query.empty() || limit == 0) {
        return result;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return result;
        }
        sqlite_db  db(profile / "archive.sqlite");
        const auto match = quote_fts_query(query);
        if (match.empty()) {
            return result;
        }
        const bool exact_reference_query =
            query.find('_') != std::string::npos || query.find('\\') != std::string::npos ||
            query.find('/') != std::string::npos ||
            (std::any_of(query.begin(), query.end(), [](unsigned char c) { return std::isdigit(c) != 0; }) &&
             std::count_if(query.begin(), query.end(), [](unsigned char c) { return std::isspace(c) != 0; }) < 6);
        if (excluded_source_ids.size() > 30000) {
            throw std::runtime_error("memory archive query has too many already-visible source IDs");
        }
        std::set<std::string> seen_sources;
        auto                  collect = [&](bool segmented) {
            if (result.size() >= limit) {
                return;
            }
            std::string sql;
            if (segmented) {
                sql =
                    "SELECT "
                                     "event_fts_segments.source_id,e.role,e.kind,event_fts_segments.text,event_fts_segments.byte_offset,"
                                     "bm25(event_fts_segments) AS rank "
                                     "FROM event_fts_segments JOIN events e ON e.source_id=event_fts_segments.source_id "
                                     "JOIN branch_archive_events b ON b.source_id=e.source_id WHERE b.conversation_id=?1 AND "
                                     "b.branch_id=?2 "
                                     "AND e.kind IN "
                                     "('message','assistant_output','document_chunk_note','working_state','working_state_v2_chunk') "
                                     "AND event_fts_segments MATCH ?3";
            } else {
                sql =
                    "SELECT f.source_id,e.role,e.kind,f.text,0,bm25(event_fts) AS rank FROM event_fts f "
                                     "JOIN events e ON e.source_id=f.source_id JOIN branch_archive_events b ON b.source_id=e.source_id "
                                     "WHERE b.conversation_id=?1 AND b.branch_id=?2 AND e.kind IN "
                                     "('message','assistant_output','document_chunk_note','working_state','working_state_v2_chunk') "
                                     "AND event_fts MATCH ?3 AND NOT EXISTS(SELECT 1 FROM event_fts_segments s WHERE "
                                     "s.source_id=e.source_id)";
            }
            int bind_index = 5;
            for (const auto & source_id : excluded_source_ids) {
                (void) source_id;
                sql += " AND e.source_id<>?" + std::to_string(bind_index++);
            }
            // Exact identifiers, paths and numeric references should prefer
            // durable evidence over assistant narration that merely repeats
            // the query. Otherwise a long archive can crowd the source record
            // out of the result limit with its own retrieval-loop messages.
            sql +=
                " ORDER BY CASE WHEN ?4<>0 THEN CASE "
                                 "WHEN e.role='tool' THEN 0 WHEN e.kind='document_chunk_note' THEN 1 "
                                 "WHEN e.role='user' THEN 2 WHEN e.kind='assistant_output' THEN 4 "
                                 "WHEN e.role='assistant' THEN 4 ELSE 3 END ELSE 0 END, rank,e.created_ms DESC LIMIT ?" +
                std::to_string(bind_index);
            statement stmt(db, sql.c_str());
            bind_text(stmt.value, 1, id.conversation_id);
            bind_text(stmt.value, 2, branch_id);
            bind_text(stmt.value, 3, match);
            sqlite3_bind_int(stmt.value, 4, exact_reference_query ? 1 : 0);
            bind_index = 5;
            for (const auto & source_id : excluded_source_ids) {
                bind_text(stmt.value, bind_index++, source_id);
            }
            const size_t scan_limit = segmented ?
                                                           std::min<size_t>(std::max<size_t>((limit - result.size()) * 8, 32), 512) :
                                                           std::min<size_t>(limit - result.size(), 256);
            sqlite3_bind_int64(stmt.value, bind_index, static_cast<sqlite3_int64>(scan_limit));
            int step_code = SQLITE_OK;
            while ((step_code = sqlite3_step(stmt.value)) == SQLITE_ROW && result.size() < limit) {
                auto col = [&](int i) {
                    const auto * p = sqlite3_column_text(stmt.value, i);
                    return p ? std::string(reinterpret_cast<const char *>(p)) : std::string();
                };
                std::string hit_id = col(0);
                if (!seen_sources.insert(hit_id).second) {
                    continue;
                }
                search_hit item{ std::move(hit_id), col(1), col(2), col(3),
                                 static_cast<uint64_t>(sqlite3_column_int64(stmt.value, 4)) };
                result.push_back(std::move(item));
            }
            if (result.size() < limit && step_code != SQLITE_DONE) {
                throw std::runtime_error(std::string("memory archive search query failed: ") +
                                                          sqlite3_errmsg(db.handle));
            }
        };
        collect(true);
        collect(false);
    } catch (const std::exception & e) {
        error = e.what();
    }
    return result;
}

// ---------------------------------------------------------------------------
// 1153 - prefill-derived embedding store
//
// Vectors are L2-normalized before storage, so cosine similarity is a plain
// dot product. The normalization is part of the embedding space identity:
// changing it changes the space, and old vectors are never compared.
// ---------------------------------------------------------------------------
namespace {

std::string encode_embedding_blob(const std::vector<float> & values, int32_t dtype) {
    if (dtype == 1) {
        std::string blob(values.size() * sizeof(ggml_fp16_t), '\0');
        ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t *>(blob.data()), (int64_t) values.size());
        return blob;
    }
    std::string blob(values.size() * sizeof(float), '\0');
    if (!values.empty()) std::memcpy(blob.data(), values.data(), blob.size());
    return blob;
}

bool decode_embedding_blob(const void * data, size_t bytes, int32_t dtype, int32_t dim, std::vector<float> & out) {
    const size_t element = dtype == 1 ? sizeof(ggml_fp16_t) : sizeof(float);
    if (!data || dim <= 0 || bytes != (size_t) dim * element) return false;
    out.resize((size_t) dim);
    if (dtype == 1) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(data), out.data(), dim);
    } else {
        std::memcpy(out.data(), data, bytes);
    }
    return true;
}

void normalize_embedding(std::vector<float> & values) {
    double norm = 0.0;
    for (float v : values) norm += (double) v * v;
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) return;
    const float inv = (float) (1.0 / norm);
    for (float & v : values) v *= inv;
}

double embedding_dot(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < a.size(); ++i) dot += (double) a[i] * b[i];
    return dot;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Deterministic CPU fallback embedding for records that have no primary
// vector. It lives in its own labeled space and is never compared with
// primary hidden-state vectors.
constexpr const char * kFallbackSpace = "fallback-cpu-trigram-v1";

std::vector<float> trigram_embedding(const std::string & text) {
    constexpr size_t dim = 256;
    std::vector<float> out(dim, 0.0f);
    std::string lowered;
    lowered.reserve(text.size());
    for (unsigned char c : text) lowered.push_back((char) std::tolower(c));
    for (size_t i = 0; i + 3 <= lowered.size(); ++i) {
        const uint32_t code = ((uint32_t) (uint8_t) lowered[i] << 16) |
                ((uint32_t) (uint8_t) lowered[i + 1] << 8) | (uint32_t) (uint8_t) lowered[i + 2];
        out[(size_t) (splitmix64(code) % dim)] += 1.0f;
    }
    normalize_embedding(out);
    return out;
}

// Weighted SimHash over the normalized vector: similar vectors land in the
// same bucket with high probability, which is the ANN prefilter.
uint64_t simhash_bits(const std::vector<float> & values) {
    int64_t counters[64] = {0};
    for (size_t i = 0; i < values.size(); ++i) {
        const uint64_t random = splitmix64(0x9E3779B97F4A7C15ull ^ (uint64_t) i);
        const int64_t weight = (int64_t) std::llround((double) values[i] * 1024.0);
        for (int b = 0; b < 64; ++b) {
            counters[b] += ((random >> b) & 1ull) ? weight : -weight;
        }
    }
    uint64_t out = 0;
    for (int b = 0; b < 64; ++b) {
        if (counters[b] >= 0) out |= 1ull << b;
    }
    return out;
}

} // namespace

uint64_t archive::embedding_simhash(const std::vector<float> & values) {
    return simhash_bits(values);
}

bool archive::put_source_embedding(const identity & id, const std::string & branch_id,
        const source_embedding & record, int64_t cap_bytes, std::string & error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || record.source_id.empty() ||
            record.space_id.empty() || record.dim <= 0 ||
            record.values.size() != (size_t) record.dim || (record.dtype != 0 && record.dtype != 1)) {
        error = "invalid source embedding record";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "archive database is not initialized";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        std::vector<float> normalized = record.values;
        normalize_embedding(normalized);
        const std::string blob = encode_embedding_blob(normalized, record.dtype);
        const int64_t now = std::stoll(now_ms());
        {
            statement stmt(db,
                "INSERT INTO source_embeddings(branch_id,space_id,source_id,dim,dtype,n_tokens,vector,created_ms,last_used_ms,lsh) "
                "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?8,?9) ON CONFLICT(branch_id,space_id,source_id) DO UPDATE SET "
                "dim=excluded.dim,dtype=excluded.dtype,n_tokens=excluded.n_tokens,vector=excluded.vector,"
                "last_used_ms=excluded.last_used_ms,lsh=excluded.lsh");
            bind_text(stmt.value, 1, branch_id);
            bind_text(stmt.value, 2, record.space_id);
            bind_text(stmt.value, 3, record.source_id);
            bind_i64(stmt.value, 4, record.dim);
            bind_i64(stmt.value, 5, record.dtype);
            bind_i64(stmt.value, 6, record.n_tokens);
            sqlite3_bind_blob(stmt.value, 7, blob.data(), (int) blob.size(), SQLITE_TRANSIENT);
            bind_i64(stmt.value, 8, now);
            bind_i64(stmt.value, 9, (int64_t) simhash_bits(normalized));
            if (sqlite3_step(stmt.value) != SQLITE_DONE) {
                throw std::runtime_error(std::string("source embedding insert failed: ") + sqlite3_errmsg(db.handle));
            }
        }
        if (cap_bytes > 0) {
            // Bounded LRU eviction: keep the table under the configured cap.
            int64_t total = 0;
            {
                statement sum(db, "SELECT COALESCE(SUM(length(vector)),0) FROM source_embeddings");
                if (sqlite3_step(sum.value) == SQLITE_ROW) total = sqlite3_column_int64(sum.value, 0);
            }
            for (int attempt = 0; total > cap_bytes && attempt < 4096; ++attempt) {
                int64_t freed = 0;
                {
                    statement oldest(db,
                        "SELECT rowid,length(vector) FROM source_embeddings ORDER BY last_used_ms ASC,rowid ASC LIMIT 1");
                    if (sqlite3_step(oldest.value) != SQLITE_ROW) break;
                    const sqlite3_int64 rowid = sqlite3_column_int64(oldest.value, 0);
                    freed = sqlite3_column_int64(oldest.value, 1);
                    statement del(db, "DELETE FROM source_embeddings WHERE rowid=?1");
                    bind_i64(del.value, 1, rowid);
                    if (sqlite3_step(del.value) != SQLITE_DONE) {
                        throw std::runtime_error(std::string("source embedding eviction failed: ") + sqlite3_errmsg(db.handle));
                    }
                }
                total -= freed;
            }
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
    return true;
}

bool archive::get_source_embedding(const identity & id, const std::string & branch_id,
        const std::string & space_id, const std::string & source_id,
        source_embedding & out, std::string & error) {
    error.clear();
    if (!id || branch_id.empty() || space_id.empty() || source_id.empty()) {
        error = "invalid source embedding lookup";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        statement stmt(db,
            "SELECT dim,dtype,n_tokens,vector,created_ms,last_used_ms FROM source_embeddings "
            "WHERE branch_id=?1 AND space_id=?2 AND source_id=?3");
        bind_text(stmt.value, 1, branch_id);
        bind_text(stmt.value, 2, space_id);
        bind_text(stmt.value, 3, source_id);
        if (sqlite3_step(stmt.value) != SQLITE_ROW) {
            return false;
        }
        out.source_id = source_id;
        out.space_id = space_id;
        out.dim = sqlite3_column_int(stmt.value, 0);
        out.dtype = sqlite3_column_int(stmt.value, 1);
        out.n_tokens = sqlite3_column_int64(stmt.value, 2);
        const void * blob = sqlite3_column_blob(stmt.value, 3);
        const size_t bytes = (size_t) sqlite3_column_bytes(stmt.value, 3);
        out.created_ms = sqlite3_column_int64(stmt.value, 4);
        out.last_used_ms = sqlite3_column_int64(stmt.value, 5);
        if (!decode_embedding_blob(blob, bytes, out.dtype, out.dim, out.values)) {
            error = "stored source embedding is corrupt";
            return false;
        }
        statement touch(db, "UPDATE source_embeddings SET last_used_ms=?1 WHERE branch_id=?2 AND space_id=?3 AND source_id=?4");
        bind_i64(touch.value, 1, std::stoll(now_ms()));
        bind_text(touch.value, 2, branch_id);
        bind_text(touch.value, 3, space_id);
        bind_text(touch.value, 4, source_id);
        if (sqlite3_step(touch.value) != SQLITE_DONE) {
            throw std::runtime_error(std::string("source embedding touch failed: ") + sqlite3_errmsg(db.handle));
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
    return true;
}

std::vector<embedding_match> archive::search_source_embeddings(const identity & id,
        const std::string & space_id, const std::vector<float> & query,
        size_t limit, size_t max_scan, std::string & error) {
    std::vector<embedding_match> result;
    error.clear();
    if (!id || space_id.empty() || query.empty() || limit == 0) {
        return result;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return result;
        }
        sqlite_db db(profile / "archive.sqlite");
        std::vector<float> normalized = query;
        normalize_embedding(normalized);
        struct candidate {
            std::string source_id;
            std::vector<float> values;
        };
        std::vector<candidate> candidates;
        auto collect = [&](statement & rows) {
            std::vector<float> values;
            while (sqlite3_step(rows.value) == SQLITE_ROW) {
                const auto * source = sqlite3_column_text(rows.value, 0);
                if (!source) continue;
                const int32_t dim = sqlite3_column_int(rows.value, 1);
                const int32_t dtype = sqlite3_column_int(rows.value, 2);
                const void * blob = sqlite3_column_blob(rows.value, 3);
                const size_t bytes = (size_t) sqlite3_column_bytes(rows.value, 3);
                if (!decode_embedding_blob(blob, bytes, dtype, dim, values)) continue;
                candidates.push_back({reinterpret_cast<const char *>(source), values});
            }
        };
        // ANN prefilter: probe the query's SimHash bucket and four one-bit
        // neighbours. Conversation-scoped, not branch-scoped: the archive
        // assigns an internal choice branch per request, so a later request's
        // branch would otherwise never see the vectors its own history
        // produced.
        const int64_t bucket = (int64_t) ((simhash_bits(normalized) >> 48) & 0xFFFFull);
        {
            statement ann(db,
                "SELECT se.source_id,se.dim,se.dtype,se.vector FROM source_embeddings se "
                "JOIN branches b ON b.branch_id=se.branch_id WHERE b.conversation_id=?1 AND se.space_id=?2 "
                "AND ((se.lsh >> 48) & 65535) IN (?3,?4,?5,?6,?7) "
                "ORDER BY se.last_used_ms DESC,se.rowid DESC LIMIT ?8");
            bind_text(ann.value, 1, id.conversation_id);
            bind_text(ann.value, 2, space_id);
            bind_i64(ann.value, 3, bucket);
            bind_i64(ann.value, 4, bucket ^ 1);
            bind_i64(ann.value, 5, bucket ^ 2);
            bind_i64(ann.value, 6, bucket ^ 4);
            bind_i64(ann.value, 7, bucket ^ 8);
            bind_i64(ann.value, 8, (int64_t) std::max<size_t>(max_scan, limit));
            collect(ann);
        }
        if (candidates.size() < limit) {
            // Too few ANN candidates: exact scan keeps recall when the
            // sketch bucket is sparse or rows predate the sketch.
            candidates.clear();
            statement exact(db,
                "SELECT se.source_id,se.dim,se.dtype,se.vector FROM source_embeddings se "
                "JOIN branches b ON b.branch_id=se.branch_id "
                "WHERE b.conversation_id=?1 AND se.space_id=?2 ORDER BY se.last_used_ms DESC,se.rowid DESC LIMIT ?3");
            bind_text(exact.value, 1, id.conversation_id);
            bind_text(exact.value, 2, space_id);
            bind_i64(exact.value, 3, (int64_t) std::max<size_t>(max_scan, limit));
            collect(exact);
        }
        for (const auto & item : candidates) {
            result.push_back({item.source_id, embedding_dot(normalized, item.values)});
        }
        std::sort(result.begin(), result.end(), [](const embedding_match & a, const embedding_match & b) {
            if (a.score != b.score) return a.score > b.score;
            return a.source_id < b.source_id;
        });
        if (result.size() > limit) result.resize(limit);
        // Keep frequently retrieved vectors alive for the LRU cap.
        const int64_t now = std::stoll(now_ms());
        for (const auto & hit : result) {
            statement touch(db,
                "UPDATE source_embeddings SET last_used_ms=?1 WHERE space_id=?2 AND source_id=?3");
            bind_i64(touch.value, 1, now);
            bind_text(touch.value, 2, space_id);
            bind_text(touch.value, 3, hit.source_id);
            if (sqlite3_step(touch.value) != SQLITE_DONE) {
                throw std::runtime_error(std::string("source embedding touch failed: ") + sqlite3_errmsg(db.handle));
            }
        }
    } catch (const std::exception & e) {
        error = e.what();
    }
    return result;
}

std::vector<search_hit> archive::search_hybrid(const identity & id,
        const std::string & branch_id, const std::string & query,
        const std::vector<float> & query_vec, const std::string & space_id,
        const std::set<std::string> & excluded_source_ids, size_t limit,
        double alpha, bool backfill_fallback, int64_t cap_bytes, std::string & error,
        const hybrid_backfill & backfill) {
    error.clear();
    if (!id || branch_id.empty() || limit == 0) {
        return {};
    }
    const double weight = std::clamp(alpha, 0.0, 1.0);
    std::string fts_error;
    auto lexical = query.empty() ? std::vector<search_hit>() :
            search(id, branch_id, query, excluded_source_ids, std::max<size_t>(limit, 8), fts_error);
    if (!fts_error.empty() && error.empty()) error = fts_error;

    std::vector<embedding_match> dense;
    std::string dense_error;
    if (!query_vec.empty() && !space_id.empty()) {
        const size_t max_scan = std::min<size_t>(std::max<size_t>(limit * 64, 1024), 8192);
        dense = search_source_embeddings(id, space_id, query_vec, limit * 4, max_scan, dense_error);
        if (!dense_error.empty() && error.empty()) error = dense_error;
    }
    if (lexical.empty() && dense.empty()) return {};

    struct merged {
        search_hit hit;
        double score = 0.0;
        bool from_lexical = false;
        bool from_dense = false;
    };
    std::map<std::string, merged> by_source;
    for (size_t i = 0; i < lexical.size(); ++i) {
        // Rank-based lexical score: the best FTS hit is 1.0, the last is > 0.
        const double rank_score = 1.0 - (double) i / (double) std::max<size_t>(lexical.size(), 1);
        auto & item = by_source[lexical[i].source_id];
        item.hit = lexical[i];
        item.score += (1.0 - weight) * rank_score;
        item.from_lexical = true;
    }
    std::set<std::string> dense_sources;
    for (const auto & match : dense) {
        // Vectors are normalized; a negative cosine carries no relevance.
        const double cosine_score = std::max(0.0, match.score);
        auto & item = by_source[match.source_id];
        item.score += weight * cosine_score;
        item.from_dense = true;
        dense_sources.insert(match.source_id);
        if (item.hit.source_id.empty()) {
            item.hit.source_id = match.source_id;
        }
    }

    std::vector<merged> ordered;
    ordered.reserve(by_source.size());
    for (auto & pair : by_source) {
        auto & item = pair.second;
        item.hit.rank_source = item.from_lexical && item.from_dense ? "hybrid"
                : item.from_dense ? "dense" : "fts";
        ordered.push_back(std::move(item));
    }
    std::sort(ordered.begin(), ordered.end(), [](const merged & a, const merged & b) {
        if (a.score != b.score) return a.score > b.score;
        return a.hit.source_id < b.hit.source_id;
    });
    std::vector<search_hit> result;
    result.reserve(std::min(ordered.size(), limit));
    for (auto & item : ordered) {
        if (result.size() >= limit) break;
        result.push_back(std::move(item.hit));
    }

    // Fallback backfill: records without a primary vector are ranked in a
    // separate, explicitly labeled space. They are appended after the primary
    // ranking and never enter its cosine scores. The default space is the
    // deterministic character-trigram lexical baseline; a caller can supply the
    // real CPU embedding model instead, and the label says which one ran.
    if (backfill_fallback && !query.empty()) {
        const bool model_backfill = backfill.embed && !backfill.space_id.empty();
        const std::string backfill_space = model_backfill ? backfill.space_id : kFallbackSpace;
        std::vector<float> query_fallback;
        if (model_backfill) {
            if (!backfill.embed(query, query_fallback)) query_fallback.clear();
        } else {
            query_fallback = trigram_embedding(query);
        }
        std::vector<std::pair<double, search_hit>> cold;
        for (const auto & hit : lexical) {
            if (dense_sources.count(hit.source_id)) continue;
            if (hit.text.empty()) continue;
            std::vector<float> values = model_backfill ? std::vector<float>() : trigram_embedding(hit.text);
            if (model_backfill) {
                server_memory_archive::source_embedding existing;
                std::string lookup_error;
                if (get_source_embedding(id, branch_id, backfill_space, hit.source_id, existing, lookup_error) &&
                        !existing.values.empty()) {
                    values = existing.values;
                } else if (!backfill.embed(hit.text, values)) {
                    continue;
                }
            }
            if (values.empty()) continue;
            source_embedding record;
            record.source_id = hit.source_id;
            record.space_id = backfill_space;
            record.dim = (int32_t) values.size();
            record.dtype = model_backfill ? 1 : 0;
            record.n_tokens = (int64_t) hit.text.size();
            record.values = values;
            std::string store_error;
            put_source_embedding(id, branch_id, record, cap_bytes, store_error);
            const double score = embedding_dot(query_fallback, record.values);
            if (score > 0.0) {
                cold.push_back({score, hit});
            }
        }
        std::sort(cold.begin(), cold.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second.source_id < b.second.source_id;
        });
        constexpr size_t max_fallback = 4;
        for (size_t i = 0; i < cold.size() && i < max_fallback; ++i) {
            auto hit = cold[i].second;
            hit.rank_source = model_backfill ? "cpu_backfill" : "fallback_cpu";
            result.push_back(std::move(hit));
        }
    }
    return result;
}

json archive::source_embedding_status(const identity & id, const std::string & space_id,
        std::string & error) {
    error.clear();
    json status = {{"space_id", space_id}, {"vectors", 0}, {"bytes", 0}, {"sources", 0}};
    if (!id) {
        error = "invalid source embedding scope";
        return status;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return status;
        }
        sqlite_db db(profile / "archive.sqlite");
        statement stmt(db,
            "SELECT COUNT(*),COALESCE(SUM(length(se.vector)),0),COUNT(DISTINCT se.source_id) "
            "FROM source_embeddings se JOIN branches b ON b.branch_id=se.branch_id "
            "WHERE b.conversation_id=?1 AND se.space_id=?2");
        bind_text(stmt.value, 1, id.conversation_id);
        bind_text(stmt.value, 2, space_id);
        if (sqlite3_step(stmt.value) == SQLITE_ROW) {
            status["vectors"] = sqlite3_column_int64(stmt.value, 0);
            status["bytes"] = sqlite3_column_int64(stmt.value, 1);
            status["sources"] = sqlite3_column_int64(stmt.value, 2);
        }
    } catch (const std::exception & e) {
        error = e.what();
    }
    return status;
}

size_t archive::clear_source_embeddings(const identity & id, const std::string & branch_id,
        const std::string & space_id, std::string & error) {
    error.clear();
    if (!id || branch_id.empty()) {
        error = "invalid source embedding scope";
        return 0;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return 0;
        }
        sqlite_db db(profile / "archive.sqlite");
        if (space_id.empty()) {
            statement del(db, "DELETE FROM source_embeddings WHERE branch_id=?1");
            bind_text(del.value, 1, branch_id);
            if (sqlite3_step(del.value) != SQLITE_DONE) {
                throw std::runtime_error(std::string("source embedding clear failed: ") + sqlite3_errmsg(db.handle));
            }
        } else {
            statement del(db, "DELETE FROM source_embeddings WHERE branch_id=?1 AND space_id=?2");
            bind_text(del.value, 1, branch_id);
            bind_text(del.value, 2, space_id);
            if (sqlite3_step(del.value) != SQLITE_DONE) {
                throw std::runtime_error(std::string("source embedding clear failed: ") + sqlite3_errmsg(db.handle));
            }
        }
        return (size_t) sqlite3_changes(db.handle);
    } catch (const std::exception & e) {
        error = e.what();
        return 0;
    }
}

json archive::verify_citations(const identity &                 id,
                               const std::string &              branch_id,
                               const std::vector<std::string> & source_ids) {
    json receipt = {
        { "schema",           "citation_source_integrity_v1" },
        { "complete",         true                           },
        { "verified_count",   0                              },
        { "unverified_count", 0                              },
        { "citations",        json::array()                  }
    };
    std::set<std::string> seen;
    size_t                verified_count = 0, unverified_count = 0;
    auto                  exact_source_id = [](const std::string & value) {
        if (value.size() != 68 || (value.compare(0, 4, "evt-") != 0 && value.compare(0, 4, "aux-") != 0)) {
            return false;
        }
        return std::all_of(value.begin() + 4, value.end(),
                                            [](unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    };
    auto & citations = receipt["citations"];
    for (const auto & source_id : source_ids) {
        if (!seen.insert(source_id).second) {
            continue;
        }
        json item = {
            { "source_id", source_id    },
            { "status",    "unverified" }
        };
        if (!exact_source_id(source_id)) {
            item["reason"] = "invalid_source_id";
            ++unverified_count;
            citations.push_back(std::move(item));
            continue;
        }
        if (!id || !valid_identity_part(branch_id, 512)) {
            item["reason"] = "invalid_scope";
            ++unverified_count;
            citations.push_back(std::move(item));
            continue;
        }
        try {
            const auto profile = profile_dir(id);
            if (!fs::is_regular_file(profile / "archive.sqlite")) {
                item["reason"] = "not_found_or_out_of_scope";
                ++unverified_count;
                citations.push_back(std::move(item));
                continue;
            }
            sqlite_db db(profile / "archive.sqlite");
            statement stmt(
                db,
                "SELECT e.payload_sha256,b.sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata "
                "FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 "
                "JOIN branch_archive_events m ON m.source_id=e.source_id "
                "WHERE e.source_id=?1 AND m.conversation_id=?2 AND m.branch_id=?3");
            bind_text(stmt.value, 1, source_id);
            bind_text(stmt.value, 2, id.conversation_id);
            bind_text(stmt.value, 3, branch_id);
            if (sqlite3_step(stmt.value) != SQLITE_ROW) {
                item["reason"] = "not_found_or_out_of_scope";
                ++unverified_count;
                citations.push_back(std::move(item));
                continue;
            }
            const std::string payload_hash = blob_text(stmt.value, 0, 64);
            const std::string blob_hash    = blob_text(stmt.value, 1, 64);
            if (!hex64(payload_hash) || payload_hash != blob_hash) {
                throw std::runtime_error("source and blob hashes disagree");
            }
            const auto        relative   = fs::u8path(blob_text(stmt.value, 2, 512));
            const auto        raw_bytes  = static_cast<uint64_t>(sqlite3_column_int64(stmt.value, 3));
            const int         format     = blob_storage_format(stmt.value, 4);
            const std::string descriptor = blob_text(stmt.value, 5, 4096);
            read_blob(checked_blob_path(profile, relative, blob_hash, format), raw_bytes, blob_hash, format, descriptor,
                      root_, false);
            item["status"] = "verified";
            item["sha256"] = blob_hash;
            ++verified_count;
        } catch (const std::exception &) {
            // Do not expose filesystem details or archived source content.
            item["reason"] = "integrity_error";
            ++unverified_count;
        }
        citations.push_back(std::move(item));
    }
    receipt["citation_count"]   = citations.size();
    receipt["verified_count"]   = verified_count;
    receipt["unverified_count"] = unverified_count;
    receipt["status"]           = unverified_count == 0 ? "verified" : "unverified";
    return receipt;
}

bool archive::get_json(const identity &    id,
                       const std::string & branch_id,
                       const std::string & source_id,
                       json &              payload,
                       std::string &       error) {
    return get_json_bounded(id, branch_id, source_id, max_payload_bytes > 0 ? max_payload_bytes : std::numeric_limits<size_t>::max(), payload, error);
}

bool archive::is_branch_or_ancestor(const identity &    id,
                                    const std::string & ancestor_branch_id,
                                    const std::string & descendant_branch_id,
                                    std::string &       error) {
    error.clear();
    if (!id || !valid_identity_part(ancestor_branch_id, 512) || !valid_identity_part(descendant_branch_id, 512)) {
        error = "invalid branch ancestry identity";
        return false;
    }
    if (ancestor_branch_id == descendant_branch_id) return true;
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) return false;
        sqlite_db db(profile / "archive.sqlite");
        std::string current = descendant_branch_id;
        std::set<std::string> visited;
        for (size_t depth = 0; depth < 256 && !current.empty(); ++depth) {
            if (!visited.insert(current).second) return false;
            statement stmt(db, "SELECT parent_branch_id FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(stmt.value, 1, id.conversation_id);
            bind_text(stmt.value, 2, current);
            if (sqlite3_step(stmt.value) != SQLITE_ROW) return false;
            const auto * parent = sqlite3_column_text(stmt.value, 0);
            if (!parent) return false;
            current = reinterpret_cast<const char *>(parent);
            if (current == ancestor_branch_id) return true;
        }
        return false;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

json archive::diff_branch_tail(const identity &    id,
                               const std::string & parent_branch,
                               const std::string & fork_branch,
                               size_t              max_entries,
                               std::string &       error) {
    error.clear();
    if (!id || !valid_identity_part(parent_branch, 512) || !valid_identity_part(fork_branch, 512) ||
            parent_branch == fork_branch) {
        error = "counterfactual diff needs two distinct valid branches";
        return json::object();
    }
    max_entries = std::min<size_t>(max_entries, 4096);
    try {
        const auto profile = profile_dir(id);
        sqlite_db  db(profile / "archive.sqlite");
        int64_t     fork_seq = 0;
        std::string recorded_parent;
        {
            statement stmt(db, "SELECT parent_branch_id,fork_seq FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(stmt.value, 1, id.conversation_id);
            bind_text(stmt.value, 2, fork_branch);
            if (sqlite3_step(stmt.value) != SQLITE_ROW) {
                error = "unknown fork branch: " + fork_branch;
                return json::object();
            }
            if (sqlite3_column_text(stmt.value, 0)) {
                recorded_parent = reinterpret_cast<const char *>(sqlite3_column_text(stmt.value, 0));
            }
            fork_seq = sqlite3_column_int64(stmt.value, 1);
        }
        if (recorded_parent != parent_branch) {
            error = "fork branch parent does not match: " + recorded_parent;
            return json::object();
        }
        struct tail_event {
            int64_t      seq = 0;
            stored_event event;
        };
        auto tail = [&](const std::string & branch) {
            statement stmt(db,
                    "SELECT b.seq,e.source_id,e.payload_sha256,e.role,e.kind,e.text FROM branch_events b JOIN events e "
                    "ON e.source_id=b.source_id WHERE b.conversation_id=?1 AND b.branch_id=?2 AND b.seq>=?3 "
                    "ORDER BY b.seq");
            bind_text(stmt.value, 1, id.conversation_id);
            bind_text(stmt.value, 2, branch);
            sqlite3_bind_int64(stmt.value, 3, fork_seq);
            std::vector<tail_event> out;
            while (sqlite3_step(stmt.value) == SQLITE_ROW) {
                auto col = [&](int i) {
                    const auto * p = sqlite3_column_text(stmt.value, i);
                    return p ? std::string(reinterpret_cast<const char *>(p)) : std::string();
                };
                out.push_back({ sqlite3_column_int64(stmt.value, 0), { col(1), col(2), col(3), col(4), col(5) } });
            }
            return out;
        };
        const auto parent = tail(parent_branch);
        const auto fork   = tail(fork_branch);
        auto excerpt = [](const std::string & text) {
            constexpr size_t limit = 512;
            return text.size() <= limit ? text : text.substr(0, limit) + "...";
        };
        auto describe = [&](const tail_event & e) {
            return json{ {"seq", e.seq}, {"source_id", e.event.source_id}, {"role", e.event.role},
                    {"kind", e.event.kind}, {"payload_sha256", e.event.payload_hash}, {"text", excerpt(e.event.text)} };
        };
        json   entries   = json::array();
        bool   truncated = false;
        size_t pi = 0, fi = 0;
        while (pi < parent.size() || fi < fork.size()) {
            if (entries.size() >= max_entries) {
                truncated = true;
                break;
            }
            const int64_t p_seq = pi < parent.size() ? parent[pi].seq : std::numeric_limits<int64_t>::max();
            const int64_t f_seq = fi < fork.size() ? fork[fi].seq : std::numeric_limits<int64_t>::max();
            if (p_seq < f_seq) {
                entries.push_back({ {"seq", p_seq}, {"status", "removed"}, {"parent", describe(parent[pi])}, {"fork", nullptr} });
                ++pi;
            } else if (f_seq < p_seq) {
                entries.push_back({ {"seq", f_seq}, {"status", "added"}, {"parent", nullptr}, {"fork", describe(fork[fi])} });
                ++fi;
            } else {
                const bool same = parent[pi].event.payload_hash == fork[fi].event.payload_hash;
                entries.push_back({ {"seq", p_seq}, {"status", same ? "same" : "changed"},
                        {"parent", describe(parent[pi])}, {"fork", describe(fork[fi])} });
                ++pi;
                ++fi;
            }
        }
        return { {"parent_branch", parent_branch}, {"fork_branch", fork_branch}, {"fork_seq", fork_seq},
                {"entries", std::move(entries)}, {"truncated", truncated} };
    } catch (const std::exception & e) {
        error = e.what();
        return json::object();
    }
}

bool archive::set_branch_parent(const identity &    id,
                                const std::string & branch_id,
                                const std::string & parent_branch_id,
                                std::string &       error) {
    error.clear();
    if (!id || !valid_identity_part(branch_id, 512) || !valid_identity_part(parent_branch_id, 512) ||
            branch_id == parent_branch_id) {
        error = "branch reparent needs a valid identity and two distinct branches";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "branch reparent source archive does not exist";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        begin(db);
        try {
            statement parent(db, "SELECT 1 FROM branches WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(parent.value, 1, id.conversation_id);
            bind_text(parent.value, 2, parent_branch_id);
            if (sqlite3_step(parent.value) != SQLITE_ROW) {
                throw std::runtime_error("branch reparent parent branch does not exist");
            }
            // Re-anchor the fork point to the real shared transcript prefix so
            // the tail diff starts where the two branches actually diverge.
            auto read_branch_sources = [&](const std::string & branch) {
                std::vector<std::string> sources;
                statement list(db, "SELECT source_id FROM branch_events WHERE conversation_id=?1 AND branch_id=?2 ORDER BY seq");
                bind_text(list.value, 1, id.conversation_id);
                bind_text(list.value, 2, branch);
                while (sqlite3_step(list.value) == SQLITE_ROW) {
                    const auto * source = sqlite3_column_text(list.value, 0);
                    sources.push_back(source ? reinterpret_cast<const char *>(source) : "");
                }
                return sources;
            };
            const auto parent_sources = read_branch_sources(parent_branch_id);
            const auto branch_sources = read_branch_sources(branch_id);
            size_t common = 0;
            while (common < parent_sources.size() && common < branch_sources.size() &&
                    parent_sources[common] == branch_sources[common]) {
                ++common;
            }
            statement update(db,
                    "UPDATE branches SET parent_branch_id=?3, fork_seq=?4 WHERE conversation_id=?1 AND branch_id=?2");
            bind_text(update.value, 1, id.conversation_id);
            bind_text(update.value, 2, branch_id);
            bind_text(update.value, 3, parent_branch_id);
            sqlite3_bind_int64(update.value, 4, static_cast<sqlite3_int64>(common));
            if (sqlite3_step(update.value) != SQLITE_DONE) {
                throw std::runtime_error("branch reparent update failed");
            }
            commit(db);
            return true;
        } catch (...) {
            rollback(db);
            throw;
        }
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

bool archive::get_json_bounded(const identity &           id,
                               const std::string &        branch_id,
                               const std::string &        source_id,
                               size_t                     max_raw_bytes,
                               json &                     payload,
                               std::string &              error,
                               archive_json_read_status * read_status) {
    if (read_status) {
        *read_status = archive_json_read_status::failed;
    }
    if (!id || !valid_identity_part(branch_id, 512) || source_id.empty()) {
        error = "profile, conversation, branch and source ID are required";
        return false;
    }
    try {
        const uint64_t bounded_raw_bytes = max_payload_bytes > 0
            ? std::min<uint64_t>(max_raw_bytes, max_payload_bytes)
            : max_raw_bytes;
        if (bounded_raw_bytes == 0) {
            if (read_status) {
                *read_status = archive_json_read_status::size_limit;
            }
            error = "memory archive source exceeds the bounded read limit";
            return false;
        }
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "source record was not found";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        statement stmt(db,
                       "SELECT e.payload_sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata FROM "
                       "events e JOIN blobs b ON b.sha256=e.blob_sha256 "
                       "JOIN branch_archive_events m ON m.source_id=e.source_id WHERE e.source_id=?1 AND "
                       "m.conversation_id=?2 AND m.branch_id=?3");
        bind_text(stmt.value, 1, source_id);
        bind_text(stmt.value, 2, id.conversation_id);
        bind_text(stmt.value, 3, branch_id);
        if (sqlite3_step(stmt.value) != SQLITE_ROW) {
            error = "source record was not found in this conversation";
            return false;
        }
        const auto * hash_ptr = sqlite3_column_text(stmt.value, 0);
        const auto * path_ptr = sqlite3_column_text(stmt.value, 1);
        if (!hash_ptr || !path_ptr) {
            throw std::runtime_error("memory archive source metadata is incomplete");
        }
        const std::string   hash             = blob_text(stmt.value, 0, 64);
        const auto          relative         = fs::u8path(blob_text(stmt.value, 1, 512));
        const sqlite3_int64 raw_bytes_signed = sqlite3_column_int64(stmt.value, 2);
        if (raw_bytes_signed < 0 || static_cast<uint64_t>(raw_bytes_signed) > bounded_raw_bytes) {
            if (read_status) {
                *read_status = archive_json_read_status::size_limit;
            }
            error = "memory archive source exceeds the bounded read limit";
            return false;
        }
        const auto        raw_bytes  = static_cast<uint64_t>(raw_bytes_signed);
        const int         format     = blob_storage_format(stmt.value, 3);
        const std::string descriptor = blob_text(stmt.value, 4, 4096);
        const auto        path       = checked_blob_path(profile, relative, hash, format);
        if (max_payload_bytes == 0 || bounded_raw_bytes < max_payload_bytes) {
            const uint64_t compressed_bound = compress_bound_u64(bounded_raw_bytes);
            constexpr uint64_t legacy_storage_slack   = 1024 * 1024;
            constexpr uint64_t framed_alignment_slack = 16 * 1024 * 1024;
            const uint64_t     physical_slack         = format == 1 ? framed_alignment_slack : legacy_storage_slack;
            const uint64_t     max_physical_bytes =
                compressed_bound > std::numeric_limits<uint64_t>::max() - physical_slack ?
                        std::numeric_limits<uint64_t>::max() :
                        compressed_bound + physical_slack;
            const uint64_t physical_bytes = fs::file_size(path);
            if (physical_bytes == 0) {
                error = "memory archive storage stream is empty";
                return false;
            }
            if (physical_bytes > max_physical_bytes) {
                if (read_status) {
                    *read_status = archive_json_read_status::size_limit;
                }
                error = "memory archive storage stream exceeds the bounded read limit";
                return false;
            }
            if (format == 1) {
                // Format 1 stores the DEFLATE byte stream, so its framed
                // logical size is compressed_bytes, not the SQLite raw JSON
                // length. The raw allocation limit is enforced above; the
                // descriptor parser bounds compressed bytes by compressBound
                // of that raw length and validates the physical frame cap.
                const auto     expected = parse_storage_metadata(descriptor, raw_bytes);
                const uint64_t compressed_bound = compress_bound_u64(raw_bytes);
                if (!expected.logical_bytes || expected.logical_bytes > compressed_bound ||
                    expected.physical_bytes != physical_bytes) {
                    error = "memory archive compressed storage header is inconsistent";
                    return false;
                }
                llama_storage::stream_options options;
                options.cache_root            = root_.u8string();
                options.logical_bytes         = expected.logical_bytes;
                options.maximum_logical_bytes = compressed_bound;
                options.integrity_chunk_bytes = expected.chunk_bytes;
                auto preflight                = llama_storage::stream_reader::open(path.u8string(), expected, options);
                if (preflight->logical_size() != expected.logical_bytes ||
                    preflight->logical_size() > compressed_bound) {
                    error = "memory archive compressed stream header is inconsistent";
                    return false;
                }
            }
        }
        const auto raw     = read_blob(path, raw_bytes, hash, format, descriptor, root_);
        json       decoded = json::parse(raw);
        payload            = std::move(decoded);
        if (read_status) {
            *read_status = archive_json_read_status::loaded;
        }
        return true;
    } catch (const std::exception & e) {
        if (llama_storage::is_workspace_busy(e) || has_prefix(e.what(), temporary_storage_unavailable_prefix)) {
            error = temporary_storage_unavailable(e);
        } else {
            error = e.what();
        }
        return false;
    }
}

exact_source_verification_result archive::verify_exact_sources_for_compaction_fallback(
    const identity &                 id,
    const std::string &              branch_id,
    const std::vector<std::string> & source_ids) {
    exact_source_verification_result result;
    if (!id || !valid_identity_part(branch_id, 512) || source_ids.empty()) {
        result.error = "profile, conversation, branch and source IDs are required for compaction fallback";
        return result;
    }

    const json receipt = verify_citations(id, branch_id, source_ids);
    if (!receipt.is_object() || !receipt.contains("status") || !receipt.at("status").is_string() ||
        receipt.at("status") != "verified" || !receipt.contains("unverified_count") ||
        !receipt.at("unverified_count").is_number_integer() || receipt.at("unverified_count").get<int64_t>() != 0 ||
        !receipt.contains("citations") || !receipt.at("citations").is_array()) {
        std::string failed_source;
        if (receipt.is_object() && receipt.contains("citations") && receipt.at("citations").is_array()) {
            for (const auto & item : receipt.at("citations")) {
                if (!item.is_object() || !item.contains("status") || !item.at("status").is_string() ||
                    item.at("status") != "verified") {
                    if (item.is_object() && item.contains("source_id") && item.at("source_id").is_string()) {
                        failed_source = item.at("source_id").get<std::string>();
                    }
                    break;
                }
            }
        }
        result.error = "cannot verify exact archived source set for compaction fallback";
        if (!failed_source.empty()) {
            result.error += ": " + failed_source;
        }
        return result;
    }

    result.status         = exact_source_verification_status::verified;
    result.verified_count = receipt.at("citations").size();
    return result;
}

bool archive::get_source_kind(const identity &    id,
                              const std::string & branch_id,
                              const std::string & source_id,
                              std::string &       kind,
                              bool &              found,
                              bool &              visible_in_branch,
                              std::string &       error) {
    found             = false;
    visible_in_branch = false;
    kind.clear();
    if (!id || !valid_identity_part(branch_id, 512) || source_id.empty() || source_id.size() > 128) {
        error = "profile, conversation, branch and bounded source ID are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            return true;
        }
        sqlite_db db(profile / "archive.sqlite");
        {
            statement event(db, "SELECT kind FROM events WHERE source_id=?1");
            bind_text(event.value, 1, source_id);
            if (sqlite3_step(event.value) != SQLITE_ROW) {
                return true;
            }
            const auto * value = sqlite3_column_text(event.value, 0);
            if (!value) {
                throw std::runtime_error("memory archive source kind metadata is missing");
            }
            kind  = reinterpret_cast<const char *>(value);
            found = true;
        }
        statement linked(
            db, "SELECT 1 FROM branch_archive_events WHERE conversation_id=?1 AND branch_id=?2 AND source_id=?3");
        bind_text(linked.value, 1, id.conversation_id);
        bind_text(linked.value, 2, branch_id);
        bind_text(linked.value, 3, source_id);
        visible_in_branch = sqlite3_step(linked.value) == SQLITE_ROW;
        return true;
    } catch (const std::exception & e) {
        error             = e.what();
        found             = false;
        visible_in_branch = false;
        kind.clear();
        return false;
    }
}

bool archive::get_text_range(const identity &    id,
                             const std::string & branch_id,
                             const std::string & source_id,
                             uint64_t            byte_offset,
                             size_t              max_bytes,
                             text_range &        result,
                             std::string &       error) {
    if (!id || !valid_identity_part(branch_id, 512) || source_id.empty()) {
        error = "profile, conversation, branch and source ID are required";
        return false;
    }
    try {
        const auto profile = profile_dir(id);
        if (!fs::is_regular_file(profile / "archive.sqlite")) {
            error = "source record was not found";
            return false;
        }
        sqlite_db db(profile / "archive.sqlite");
        statement stmt(
            db,
            "SELECT e.payload_sha256,b.sha256,b.relative_path,b.raw_bytes,b.storage_format,b.storage_metadata "
            "FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 JOIN branch_archive_events m ON "
            "m.source_id=e.source_id "
            "WHERE e.source_id=?1 AND m.conversation_id=?2 AND m.branch_id=?3");
        bind_text(stmt.value, 1, source_id);
        bind_text(stmt.value, 2, id.conversation_id);
        bind_text(stmt.value, 3, branch_id);
        if (sqlite3_step(stmt.value) != SQLITE_ROW) {
            error = "source record was not found in this conversation";
            return false;
        }
        const auto hash = blob_text(stmt.value, 0, 64), blob_hash = blob_text(stmt.value, 1, 64);
        if (!hex64(hash) || hash != blob_hash) {
            throw std::runtime_error("memory archive source and blob hashes disagree");
        }
        const auto relative = fs::u8path(blob_text(stmt.value, 2, 512));
        if (sqlite3_column_type(stmt.value, 3) != SQLITE_INTEGER) {
            throw std::runtime_error("memory archive raw length is not an integer");
        }
        const auto raw_signed = sqlite3_column_int64(stmt.value, 3);
        if (raw_signed < 0 || (max_payload_bytes > 0 && static_cast<uint64_t>(raw_signed) > max_payload_bytes)) {
            throw std::runtime_error("memory archive source exceeds the read limit");
        }
        const auto                               raw_bytes  = static_cast<uint64_t>(raw_signed);
        const int                                format     = blob_storage_format(stmt.value, 4);
        const auto                               descriptor = blob_text(stmt.value, 5, 4096);
        const server_archive_text_stream::limits parser_limits{ 4096, 4096 };
        size_t                                   parser_bound = 0;
        if (!server_archive_text_stream::extractor::resident_bytes_bound(parser_limits, parser_bound)) {
            throw std::runtime_error("memory archive text parser admission overflow");
        }
        const uint64_t range_bound = detail::bounded_text_range::capacity_bound(byte_offset, max_bytes, raw_bytes);
        auto parser_workspace      = llama_storage::shared_workspace().try_acquire(static_cast<uint64_t>(parser_bound) +
                                                                                   8192 + 2 * (range_bound + 128));
        if (!parser_workspace) {
            throw llama_storage::workspace_busy_error(workspace_denial(
                "archive text decoder", static_cast<uint64_t>(parser_bound) + 8192 + 2 * (range_bound + 128)));
        }
        detail::bounded_text_range whole(byte_offset, max_bytes, raw_bytes), content(byte_offset, max_bytes, raw_bytes);
        server_archive_text_stream::extractor parser(
            server_archive_text_stream::mode::all_strings,
            [&](std::string_view text, bool in_root_content) {
                whole.consume(text);
                return !in_root_content || content.consume(text);
            },
            parser_limits);
        read_blob(checked_blob_path(profile, relative, hash, format), raw_bytes, hash, format, descriptor, root_, false,
                  [&](const unsigned char * bytes, size_t count) {
                      parser.consume(reinterpret_cast<const char *>(bytes), count);
                  });
        parser.finish();
        auto verified_range = parser.has_root_content() ? content.finish() : whole.finish();
        result              = std::move(verified_range);
        error.clear();
        return true;
    } catch (const llama_storage::workspace_busy_error & e) {
        error = temporary_storage_unavailable(e);
        return false;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

}  // namespace server_memory_archive
