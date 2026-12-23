#include "server-memory-intelligence.h"
#include "server-memory-mirror-publication.h"
#include <set>

#include "hash/hash.h"
#include "sqlite3.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <wincrypt.h>
#    pragma comment(lib, "crypt32.lib")
#endif

namespace server_memory_intel {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr size_t kMaxScopeFieldLen = 256;

void set_error(std::string * out, const std::string & msg) {
    if (out != nullptr) {
        *out = msg;
    }
}

bool valid_scope_field(const std::string & s) noexcept {
    return !s.empty() && s.size() <= kMaxScopeFieldLen && s.find('\0') == std::string::npos;
}

bool validate_scope(const memory_scope & scope, std::string * error) {
    if (!valid_scope_field(scope.profile_id) ||
        !valid_scope_field(scope.conversation_id) ||
        !valid_scope_field(scope.branch_id)) {
        set_error(error, "invalid memory_scope: profile_id, conversation_id, and branch_id must be non-empty and <= 256 bytes without NUL");
        return false;
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string sha256_str(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

std::string hex_encode(const uint8_t * data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[(data[i] >> 4) & 0x0f];
        out[i * 2 + 1] = kHex[data[i] & 0x0f];
    }
    return out;
}

bool hex_decode(const std::string & hex, std::vector<uint8_t> & out) {
    if (hex.size() % 2 != 0) {
        return false;
    }
    auto nibble = [](char c, uint8_t & val) -> bool {
        if (c >= '0' && c <= '9') { val = static_cast<uint8_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { val = static_cast<uint8_t>(10 + c - 'a'); return true; }
        if (c >= 'A' && c <= 'F') { val = static_cast<uint8_t>(10 + c - 'A'); return true; }
        return false;
    };
    out.clear();
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
        uint8_t hi = 0;
        uint8_t lo = 0;
        if (!nibble(hex[i], hi) || !nibble(hex[i + 1], lo)) {
            return false;
        }
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return true;
}

void append_len_field(std::string & buf, const std::string & field) {
    buf.append(std::to_string(field.size()));
    buf.push_back(':');
    buf.append(field);
    buf.push_back('|');
}

std::string compute_core_hash(
        const memory_scope & scope,
        const std::string & sections_json,
        size_t max_tokens,
        size_t max_bytes,
        int64_t updated_at) {
    std::string buf = "core_v1|";
    append_len_field(buf, scope.profile_id);
    append_len_field(buf, scope.conversation_id);
    append_len_field(buf, scope.branch_id);
    append_len_field(buf, sections_json);
    append_len_field(buf, std::to_string(max_tokens));
    append_len_field(buf, std::to_string(max_bytes));
    append_len_field(buf, std::to_string(updated_at));
    return sha256_str(buf);
}

std::string core_sections_json(const std::map<std::string, std::string> & sections) {
    json sec_obj = json::object();
    for (const auto & kv : sections) sec_obj[kv.first] = kv.second;
    return sec_obj.dump();
}

std::string compute_core_revision_hash(
        const memory_scope & scope,
        int64_t updated_at,
        const std::string & before_sections_json,
        const std::string & after_sections_json,
        const std::string & before_sha256,
        const std::string & after_sha256) {
    std::string buf = "core_revision_v1|";
    append_len_field(buf, scope.profile_id);
    append_len_field(buf, scope.conversation_id);
    append_len_field(buf, scope.branch_id);
    append_len_field(buf, std::to_string(updated_at));
    append_len_field(buf, before_sections_json);
    append_len_field(buf, after_sections_json);
    append_len_field(buf, before_sha256);
    append_len_field(buf, after_sha256);
    return sha256_str(buf);
}

std::string compute_fact_hash_v1(const memory_fact & f) {
    std::string buf = "fact_v1|";
    append_len_field(buf, f.scope.profile_id);
    append_len_field(buf, f.scope.conversation_id);
    append_len_field(buf, f.scope.branch_id);
    append_len_field(buf, to_string(f.kind));
    append_len_field(buf, f.subject);
    append_len_field(buf, f.predicate);
    append_len_field(buf, f.object_value);
    char conf_buf[64];
    std::snprintf(conf_buf, sizeof(conf_buf), "%.6f", f.confidence);
    append_len_field(buf, conf_buf);
    append_len_field(buf, f.source_id);
    append_len_field(buf, std::to_string(f.valid_from));
    append_len_field(buf, std::to_string(f.valid_to));
    append_len_field(buf, std::to_string(f.superseded_by));
    append_len_field(buf, f.is_trauma ? "1" : "0");
    return sha256_str(buf);
}

std::string compute_fact_hash_v2(const memory_fact & f) {
    std::string buf = "fact_v2|";
    append_len_field(buf, f.scope.profile_id);
    append_len_field(buf, f.scope.conversation_id);
    append_len_field(buf, f.scope.branch_id);
    append_len_field(buf, to_string(f.kind));
    append_len_field(buf, f.subject);
    append_len_field(buf, f.predicate);
    append_len_field(buf, f.object_value);
    char conf_buf[64];
    std::snprintf(conf_buf, sizeof(conf_buf), "%.6f", f.confidence);
    append_len_field(buf, conf_buf);
    append_len_field(buf, f.source_id);
    append_len_field(buf, std::to_string(f.learned_at));
    append_len_field(buf, std::to_string(f.valid_from));
    append_len_field(buf, std::to_string(f.valid_to));
    append_len_field(buf, std::to_string(f.superseded_by));
    append_len_field(buf, f.is_trauma ? "1" : "0");
    return sha256_str(buf);
}

std::string compute_fact_hash(const memory_fact & f) {
    std::string buf = "fact_v3|";
    append_len_field(buf, f.scope.profile_id);
    append_len_field(buf, f.scope.conversation_id);
    append_len_field(buf, f.scope.branch_id);
    append_len_field(buf, to_string(f.kind));
    append_len_field(buf, f.subject);
    append_len_field(buf, f.predicate);
    append_len_field(buf, f.object_value);
    char conf_buf[64];
    std::snprintf(conf_buf, sizeof(conf_buf), "%.6f", f.confidence);
    append_len_field(buf, conf_buf);
    append_len_field(buf, f.source_id);
    append_len_field(buf, std::to_string(f.learned_at));
    append_len_field(buf, std::to_string(f.valid_from));
    append_len_field(buf, std::to_string(f.valid_to));
    append_len_field(buf, std::to_string(f.superseded_by));
    append_len_field(buf, f.is_trauma ? "1" : "0");
    append_len_field(buf, to_string(f.provenance));
    append_len_field(buf, f.caveat);
    char quality_buf[64];
    std::snprintf(quality_buf, sizeof(quality_buf), "%.6f", f.quality);
    append_len_field(buf, quality_buf);
    append_len_field(buf, f.conflict_reason);
    return sha256_str(buf);
}

std::string compute_zoom_hash(const zoom_node & n) {
    std::string buf = "zoom_v1|";
    append_len_field(buf, n.scope.profile_id);
    append_len_field(buf, n.scope.conversation_id);
    append_len_field(buf, n.scope.branch_id);
    append_len_field(buf, std::to_string(static_cast<int>(n.level)));
    append_len_field(buf, std::to_string(n.parent_node_id));
    append_len_field(buf, n.source_id);
    append_len_field(buf, n.title);
    append_len_field(buf, n.content);
    append_len_field(buf, std::to_string(n.created_at));
    return sha256_str(buf);
}

std::string compute_plan_hash(const meta_plan_task & t, const std::string & deps_json) {
    std::string buf = "plan_v1|";
    append_len_field(buf, t.scope.profile_id);
    append_len_field(buf, t.scope.conversation_id);
    append_len_field(buf, t.scope.branch_id);
    append_len_field(buf, t.task_id);
    append_len_field(buf, t.title);
    append_len_field(buf, t.status);
    append_len_field(buf, deps_json);
    append_len_field(buf, std::to_string(t.priority));
    append_len_field(buf, std::to_string(t.updated_at));
    return sha256_str(buf);
}

std::string compute_order_hash(const standing_order & o) {
    std::string buf = "order_v1|";
    append_len_field(buf, o.scope.profile_id);
    append_len_field(buf, o.scope.conversation_id);
    append_len_field(buf, o.scope.branch_id);
    append_len_field(buf, o.raw_text);
    append_len_field(buf, o.rule_type);
    append_len_field(buf, o.target_tool);
    append_len_field(buf, o.pattern);
    append_len_field(buf, o.case_sensitive ? "1" : "0");
    return sha256_str(buf);
}

class sqlite_stmt {
public:
    sqlite_stmt() = default;
    ~sqlite_stmt() { reset_handle(); }

    sqlite_stmt(const sqlite_stmt &) = delete;
    sqlite_stmt & operator=(const sqlite_stmt &) = delete;

    bool prepare(sqlite3 * db, const char * sql, std::string * error) {
        reset_handle();
        const int rc = sqlite3_prepare_v2(db, sql, -1, &stmt_, nullptr);
        if (rc != SQLITE_OK) {
            set_error(error, std::string("sqlite prepare failed: ") + sqlite3_errmsg(db));
            return false;
        }
        return true;
    }

    sqlite3_stmt * get() const noexcept { return stmt_; }

    void reset_handle() {
        if (stmt_ != nullptr) {
            sqlite3_finalize(stmt_);
            stmt_ = nullptr;
        }
    }

private:
    sqlite3_stmt * stmt_ = nullptr;
};

class sqlite_tx {
public:
    explicit sqlite_tx(sqlite3 * db) : db_(db) {}
    ~sqlite_tx() {
        if (active_ && db_ != nullptr) {
            sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        }
    }

    bool begin(std::string * error) {
        char * errmsg = nullptr;
        const int rc = sqlite3_exec(db_, "BEGIN IMMEDIATE;", nullptr, nullptr, &errmsg);
        if (rc != SQLITE_OK) {
            std::string msg = errmsg != nullptr ? errmsg : sqlite3_errmsg(db_);
            sqlite3_free(errmsg);
            set_error(error, "sqlite begin failed: " + msg);
            return false;
        }
        active_ = true;
        return true;
    }

    bool commit(std::string * error) {
        if (!active_) {
            return true;
        }
        char * errmsg = nullptr;
        const int rc = sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, &errmsg);
        if (rc != SQLITE_OK) {
            std::string msg = errmsg != nullptr ? errmsg : sqlite3_errmsg(db_);
            sqlite3_free(errmsg);
            set_error(error, "sqlite commit failed: " + msg);
            return false;
        }
        active_ = false;
        return true;
    }

private:
    sqlite3 * db_ = nullptr;
    bool active_ = false;
};

bool exec_sql(sqlite3 * db, const char * sql, std::string * error) {
    char * errmsg = nullptr;
    const int rc = sqlite3_exec(db, sql, nullptr, nullptr, &errmsg);
    if (rc != SQLITE_OK) {
        std::string msg = errmsg != nullptr ? errmsg : sqlite3_errmsg(db);
        sqlite3_free(errmsg);
        set_error(error, "sqlite exec failed: " + msg);
        return false;
    }
    return true;
}

std::string col_text(sqlite3_stmt * s, int col) {
    const unsigned char * ptr = sqlite3_column_text(s, col);
    if (ptr == nullptr) {
        return {};
    }
    const int bytes = sqlite3_column_bytes(s, col);
    return std::string(reinterpret_cast<const char *>(ptr), static_cast<size_t>(bytes));
}

bool bind_text(sqlite3_stmt * s, int idx, const std::string & v) {
    return sqlite3_bind_text(s, idx, v.data(), static_cast<int>(v.size()), SQLITE_TRANSIENT) == SQLITE_OK;
}

bool bind_scope(sqlite3_stmt * s, int start_idx, const memory_scope & scope) {
    return bind_text(s, start_idx, scope.profile_id) &&
           bind_text(s, start_idx + 1, scope.conversation_id) &&
           bind_text(s, start_idx + 2, scope.branch_id);
}

// Add transaction-time provenance to databases created by older builds. The
// migration verifies every v1 row hash before rewriting it, so a legacy
// tamper is reported instead of being blessed by the schema upgrade.
bool migrate_fact_learned_at(sqlite3 * db, std::string * error) {
    bool has_learned_at = false;
    sqlite_stmt columns;
    if (!columns.prepare(db, "PRAGMA table_info(facts);", error)) return false;
    while (true) {
        const int rc = sqlite3_step(columns.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
        if (col_text(columns.get(), 1) == "learned_at") has_learned_at = true;
    }
    if (has_learned_at) return true;

    sqlite_tx tx(db);
    if (!tx.begin(error)) return false;
    if (!exec_sql(db,
            "ALTER TABLE facts ADD COLUMN learned_at INTEGER NOT NULL DEFAULT 0;"
            "UPDATE facts SET learned_at=valid_from WHERE learned_at=0;",
            error)) return false;

    struct migrated_hash { int64_t id; std::string hash; };
    std::vector<migrated_hash> updates;
    sqlite_stmt rows;
    if (!rows.prepare(db,
            "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
            "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, learned_at, sha256 "
            "FROM facts ORDER BY id;",
            error)) return false;
    while (true) {
        const int rc = sqlite3_step(rows.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
        memory_fact fact;
        fact.id = sqlite3_column_int64(rows.get(), 0);
        fact.scope.profile_id = col_text(rows.get(), 1);
        fact.scope.conversation_id = col_text(rows.get(), 2);
        fact.scope.branch_id = col_text(rows.get(), 3);
        if (!parse_fact_kind(col_text(rows.get(), 4), fact.kind)) {
            set_error(error, "invalid fact kind during learned_at migration");
            return false;
        }
        fact.subject = col_text(rows.get(), 5);
        fact.predicate = col_text(rows.get(), 6);
        fact.object_value = col_text(rows.get(), 7);
        fact.confidence = sqlite3_column_double(rows.get(), 8);
        fact.source_id = col_text(rows.get(), 9);
        fact.valid_from = sqlite3_column_int64(rows.get(), 10);
        fact.valid_to = sqlite3_column_int64(rows.get(), 11);
        fact.superseded_by = sqlite3_column_int64(rows.get(), 12);
        fact.is_trauma = sqlite3_column_int(rows.get(), 13) != 0;
        fact.learned_at = sqlite3_column_int64(rows.get(), 14);
        const std::string legacy_hash = col_text(rows.get(), 15);
        if (compute_fact_hash_v1(fact) != legacy_hash) {
            set_error(error, "tamper detected in legacy fact row during learned_at migration id=" +
                    std::to_string(fact.id));
            return false;
        }
        updates.push_back({fact.id, compute_fact_hash_v2(fact)});
    }
    rows.reset_handle();

    sqlite_stmt update;
    if (!update.prepare(db, "UPDATE facts SET sha256=?1 WHERE id=?2;", error)) return false;
    for (const auto & item : updates) {
        sqlite3_reset(update.get());
        sqlite3_clear_bindings(update.get());
        bind_text(update.get(), 1, item.hash);
        sqlite3_bind_int64(update.get(), 2, item.id);
        if (sqlite3_step(update.get()) != SQLITE_DONE || sqlite3_changes(db) != 1) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
    }
    return tx.commit(error);
}

// Adds source-authority metadata to databases created by older builds. Every
// legacy row is verified against its v2 hash before the v3 hash is written, so
// a tampered legacy fact is reported instead of being blessed by the upgrade.
bool migrate_fact_provenance(sqlite3 * db, std::string * error) {
    bool has_provenance = false;
    sqlite_stmt columns;
    if (!columns.prepare(db, "PRAGMA table_info(facts);", error)) return false;
    while (true) {
        const int rc = sqlite3_step(columns.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
        if (col_text(columns.get(), 1) == "provenance") has_provenance = true;
    }
    if (has_provenance) return true;

    sqlite_tx tx(db);
    if (!tx.begin(error)) return false;
    if (!exec_sql(db,
            "ALTER TABLE facts ADD COLUMN provenance INTEGER NOT NULL DEFAULT 2;"
            "ALTER TABLE facts ADD COLUMN caveat TEXT NOT NULL DEFAULT '';"
            "ALTER TABLE facts ADD COLUMN quality REAL NOT NULL DEFAULT 0;"
            "ALTER TABLE facts ADD COLUMN conflict_reason TEXT NOT NULL DEFAULT '';"
            "UPDATE facts SET provenance=3 WHERE source_id LIKE 'dream_%';",
            error)) return false;

    struct migrated_hash { int64_t id; std::string hash; };
    std::vector<migrated_hash> updates;
    sqlite_stmt rows;
    if (!rows.prepare(db,
            "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
            "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, learned_at, provenance, "
            "caveat, quality, conflict_reason, sha256 FROM facts ORDER BY id;",
            error)) return false;
    while (true) {
        const int rc = sqlite3_step(rows.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
        memory_fact fact;
        fact.id = sqlite3_column_int64(rows.get(), 0);
        fact.scope.profile_id = col_text(rows.get(), 1);
        fact.scope.conversation_id = col_text(rows.get(), 2);
        fact.scope.branch_id = col_text(rows.get(), 3);
        if (!parse_fact_kind(col_text(rows.get(), 4), fact.kind)) {
            set_error(error, "invalid fact kind during provenance migration");
            return false;
        }
        fact.subject = col_text(rows.get(), 5);
        fact.predicate = col_text(rows.get(), 6);
        fact.object_value = col_text(rows.get(), 7);
        fact.confidence = sqlite3_column_double(rows.get(), 8);
        fact.source_id = col_text(rows.get(), 9);
        fact.valid_from = sqlite3_column_int64(rows.get(), 10);
        fact.valid_to = sqlite3_column_int64(rows.get(), 11);
        fact.superseded_by = sqlite3_column_int64(rows.get(), 12);
        fact.is_trauma = sqlite3_column_int(rows.get(), 13) != 0;
        fact.learned_at = sqlite3_column_int64(rows.get(), 14);
        const int provenance = sqlite3_column_int(rows.get(), 15);
        if (provenance < 0 || provenance > 3) {
            set_error(error, "invalid fact provenance during migration id=" + std::to_string(fact.id));
            return false;
        }
        fact.provenance = static_cast<fact_provenance>(provenance);
        fact.caveat = col_text(rows.get(), 16);
        fact.quality = sqlite3_column_double(rows.get(), 17);
        fact.conflict_reason = col_text(rows.get(), 18);
        const std::string legacy_hash = col_text(rows.get(), 19);
        if (compute_fact_hash_v2(fact) != legacy_hash) {
            set_error(error, "tamper detected in legacy fact row during provenance migration id=" +
                    std::to_string(fact.id));
            return false;
        }
        updates.push_back({fact.id, compute_fact_hash(fact)});
    }
    rows.reset_handle();

    sqlite_stmt update;
    if (!update.prepare(db, "UPDATE facts SET sha256=?1 WHERE id=?2;", error)) return false;
    for (const auto & item : updates) {
        sqlite3_reset(update.get());
        sqlite3_clear_bindings(update.get());
        bind_text(update.get(), 1, item.hash);
        sqlite3_bind_int64(update.get(), 2, item.id);
        if (sqlite3_step(update.get()) != SQLITE_DONE || sqlite3_changes(db) != 1) {
            set_error(error, sqlite3_errmsg(db));
            return false;
        }
    }
    return tx.commit(error);
}

bool protect_secret_bytes(const std::string & plain, std::string & protected_hex, std::string & method) {
#if defined(_WIN32)
    DATA_BLOB in_blob{};
    DATA_BLOB out_blob{};
    in_blob.pbData = reinterpret_cast<BYTE *>(const_cast<char *>(plain.data()));
    in_blob.cbData = static_cast<DWORD>(plain.size());
    if (CryptProtectData(&in_blob, L"llama-server-secret-vault", nullptr, nullptr, nullptr,
                         CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
        protected_hex = hex_encode(out_blob.pbData, out_blob.cbData);
        LocalFree(out_blob.pbData);
        method = "dpapi";
        return true;
    }
#endif
    // Deterministic obfuscation fallback when DPAPI is unavailable (e.g., non-Windows or restricted service).
    const std::string mask = sha256_str("vault_mask|" + std::to_string(plain.size()));
    std::vector<uint8_t> masked(plain.size());
    for (size_t i = 0; i < plain.size(); ++i) {
        masked[i] = static_cast<uint8_t>(static_cast<uint8_t>(plain[i]) ^ static_cast<uint8_t>(mask[i % mask.size()]));
    }
    protected_hex = hex_encode(masked.data(), masked.size());
    method = "xor_sha256_fallback";
    return true;
}

bool unprotect_secret_bytes(const std::string & protected_hex, const std::string & method, std::string & plain_out) {
    std::vector<uint8_t> raw;
    if (!hex_decode(protected_hex, raw)) {
        return false;
    }
#if defined(_WIN32)
    if (method == "dpapi") {
        DATA_BLOB in_blob{};
        DATA_BLOB out_blob{};
        in_blob.pbData = raw.data();
        in_blob.cbData = static_cast<DWORD>(raw.size());
        if (!CryptUnprotectData(&in_blob, nullptr, nullptr, nullptr, nullptr,
                                CRYPTPROTECT_UI_FORBIDDEN, &out_blob)) {
            return false;
        }
        plain_out.assign(reinterpret_cast<const char *>(out_blob.pbData), out_blob.cbData);
        SecureZeroMemory(out_blob.pbData, out_blob.cbData);
        LocalFree(out_blob.pbData);
        return true;
    }
#endif
    if (method == "xor_sha256_fallback") {
        const std::string mask = sha256_str("vault_mask|" + std::to_string(raw.size()));
        plain_out.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            plain_out[i] = static_cast<char>(raw[i] ^ static_cast<uint8_t>(mask[i % mask.size()]));
        }
        return true;
    }
    return false;
}

bool is_word_char(char c) noexcept {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-';
}

bool is_b64url_char(char c) noexcept {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-' || c == '.' || c == '+' || c == '/' || c == '=';
}

struct secret_span {
    size_t start = 0;
    size_t end   = 0;
};

std::vector<secret_span> find_secret_spans(const std::string & text) {
    std::vector<secret_span> spans;
    const size_t n = text.size();

    auto at_boundary = [&](size_t pos) -> bool {
        if (pos == 0) {
            return true;
        }
        return !std::isalnum(static_cast<unsigned char>(text[pos - 1])) && text[pos - 1] != '_';
    };

    size_t i = 0;
    while (i < n) {
        // 1. sk-... (OpenAI / Anthropic style)
        if (at_boundary(i) && i + 19 <= n && text.compare(i, 3, "sk-") == 0) {
            size_t j = i + 3;
            while (j < n && is_word_char(text[j])) {
                ++j;
            }
            if (j - i >= 19) {
                spans.push_back({i, j});
                i = j;
                continue;
            }
        }

        // 2. GitHub PAT: ghp_, gho_, ghu_, ghs_, ghr_
        if (at_boundary(i) && i + 24 <= n &&
            (text.compare(i, 4, "ghp_") == 0 || text.compare(i, 4, "gho_") == 0 ||
             text.compare(i, 4, "ghu_") == 0 || text.compare(i, 4, "ghs_") == 0 ||
             text.compare(i, 4, "ghr_") == 0)) {
            size_t j = i + 4;
            while (j < n && std::isalnum(static_cast<unsigned char>(text[j]))) {
                ++j;
            }
            if (j - i >= 24) {
                spans.push_back({i, j});
                i = j;
                continue;
            }
        }

        // 3. Google API key: AIza...
        if (at_boundary(i) && i + 24 <= n && text.compare(i, 4, "AIza") == 0) {
            size_t j = i + 4;
            while (j < n && is_word_char(text[j])) {
                ++j;
            }
            if (j - i >= 24) {
                spans.push_back({i, j});
                i = j;
                continue;
            }
        }

        // 4. AWS Access Key ID: AKIA[0-9A-Z]{16}
        if (at_boundary(i) && i + 20 <= n && text.compare(i, 4, "AKIA") == 0) {
            size_t j = i + 4;
            while (j < n && (std::isdigit(static_cast<unsigned char>(text[j])) ||
                             (text[j] >= 'A' && text[j] <= 'Z'))) {
                ++j;
            }
            if (j - i == 20 && (j == n || !std::isalnum(static_cast<unsigned char>(text[j])))) {
                spans.push_back({i, j});
                i = j;
                continue;
            }
        }

        // 5. JWT: eyJ... . eyJ... . ...
        if (at_boundary(i) && i + 20 <= n && text.compare(i, 3, "eyJ") == 0) {
            size_t j = i;
            int dots = 0;
            while (j < n) {
                const char c = text[j];
                if (c == '.') {
                    ++dots;
                    ++j;
                } else if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
                    ++j;
                } else {
                    break;
                }
            }
            if (dots == 2 && j - i >= 24) {
                spans.push_back({i, j});
                i = j;
                continue;
            }
        }

        // 6. Bearer <token>
        if (at_boundary(i) && i + 7 < n &&
            (text.compare(i, 6, "Bearer") == 0 || text.compare(i, 6, "bearer") == 0) &&
            (text[i + 6] == ' ' || text[i + 6] == '\t')) {
            size_t tok_start = i + 7;
            while (tok_start < n && (text[tok_start] == ' ' || text[tok_start] == '\t')) {
                ++tok_start;
            }
            size_t tok_end = tok_start;
            while (tok_end < n && is_b64url_char(text[tok_end])) {
                ++tok_end;
            }
            if (tok_end - tok_start >= 16) {
                spans.push_back({tok_start, tok_end});
                i = tok_end;
                continue;
            }
        }

        ++i;
    }

    return spans;
}

bool read_file_bytes(const fs::path & p, std::string & out) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool write_file_bytes(const fs::path & p, const std::string & content) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    return out.good();
}

} // namespace

struct memory_intelligence_store::impl {
    sqlite3 * db = nullptr;
};

std::string to_string(fact_kind kind) {
    switch (kind) {
        case fact_kind::fact:       return "fact";
        case fact_kind::decision:   return "decision";
        case fact_kind::constraint: return "constraint";
        case fact_kind::open_item:  return "open_item";
        case fact_kind::trauma:     return "trauma";
    }
    return "fact";
}

bool parse_fact_kind(const std::string & text, fact_kind & out) {
    const std::string low = to_lower_ascii(trim_ascii(text));
    if (low == "fact")       { out = fact_kind::fact; return true; }
    if (low == "decision")   { out = fact_kind::decision; return true; }
    if (low == "constraint") { out = fact_kind::constraint; return true; }
    if (low == "open_item")  { out = fact_kind::open_item; return true; }
    if (low == "trauma")     { out = fact_kind::trauma; return true; }
    return false;
}

std::string to_string(fact_provenance provenance) {
    switch (provenance) {
        case fact_provenance::tool_observed:      return "tool_observed";
        case fact_provenance::user_asserted:      return "user_asserted";
        case fact_provenance::assistant_inferred: return "assistant_inferred";
        case fact_provenance::derived_summary:    return "derived_summary";
    }
    return "assistant_inferred";
}

bool parse_fact_provenance(const std::string & text, fact_provenance & out) {
    const std::string low = to_lower_ascii(trim_ascii(text));
    if (low == "tool_observed")      { out = fact_provenance::tool_observed; return true; }
    if (low == "user_asserted")      { out = fact_provenance::user_asserted; return true; }
    if (low == "assistant_inferred") { out = fact_provenance::assistant_inferred; return true; }
    if (low == "derived_summary")    { out = fact_provenance::derived_summary; return true; }
    return false;
}

int provenance_rank(fact_provenance provenance) {
    return static_cast<int>(provenance);
}

size_t estimate_tokens(const std::string & text) noexcept {
    if (text.empty()) {
        return 0;
    }
    return (text.size() + 3) / 4;
}

std::vector<extracted_fact_candidate> extract_fact_candidates(const std::string & text) {
    std::vector<extracted_fact_candidate> out;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        const std::string trimmed = trim_ascii(line);
        if (trimmed.empty()) {
            continue;
        }
        const std::string low = to_lower_ascii(trimmed);
        if (low.rfind("decision:", 0) == 0) {
            out.push_back({fact_kind::decision, "session", "decision", trim_ascii(trimmed.substr(9)), 0.9, false});
        } else if (low.rfind("constraint:", 0) == 0 || low.rfind("never ", 0) == 0 || low.rfind("do not ", 0) == 0) {
            const std::string val = low.rfind("constraint:", 0) == 0 ? trim_ascii(trimmed.substr(11)) : trimmed;
            out.push_back({fact_kind::constraint, "policy", "constraint", val, 0.95, false});
        } else if (low.rfind("todo:", 0) == 0 || low.rfind("open:", 0) == 0) {
            const size_t colon = trimmed.find(':');
            out.push_back({fact_kind::open_item, "task", "open_item", trim_ascii(trimmed.substr(colon + 1)), 0.85, false});
        } else if (low.rfind("trauma:", 0) == 0 || low.rfind("incident:", 0) == 0) {
            const size_t colon = trimmed.find(':');
            out.push_back({fact_kind::trauma, "incident", "failure_pattern", trim_ascii(trimmed.substr(colon + 1)), 0.95, true});
        } else {
            const size_t pos = low.find(" is ");
            if (pos != std::string::npos && pos > 0 && pos + 4 < trimmed.size()) {
                out.push_back({
                    fact_kind::fact,
                    trim_ascii(trimmed.substr(0, pos)),
                    "is",
                    trim_ascii(trimmed.substr(pos + 4)),
                    0.75,
                    false
                });
            }
        }
    }
    return out;
}

namespace {

fact_provenance provenance_for_role(const std::string & role) {
    const std::string low = to_lower_ascii(trim_ascii(role));
    if (low == "tool") return fact_provenance::tool_observed;
    if (low == "user") return fact_provenance::user_asserted;
    if (low == "system") return fact_provenance::user_asserted;
    if (low == "derived" || low == "summary") return fact_provenance::derived_summary;
    return fact_provenance::assistant_inferred;
}

double provenance_confidence(fact_provenance provenance) {
    switch (provenance) {
        case fact_provenance::tool_observed:      return 0.95;
        case fact_provenance::user_asserted:      return 0.95;
        case fact_provenance::assistant_inferred: return 0.75;
        case fact_provenance::derived_summary:    return 0.60;
    }
    return 0.75;
}

// Separates a conditional qualifier from the assertion it qualifies. The
// caveat is retained on the fact and rendered with it during retrieval.
void split_caveat(std::string & object_value, std::string & caveat) {
    const std::string low = to_lower_ascii(object_value);
    static const char * markers[] = {" unless ", " only if ", " except ", " provided that "};
    size_t best = std::string::npos;
    for (const char * marker : markers) {
        const size_t at = low.find(marker);
        if (at != std::string::npos && (best == std::string::npos || at < best)) {
            best = at;
        }
    }
    if (best == std::string::npos) {
        return;
    }
    caveat = trim_ascii(object_value.substr(best + 1));
    object_value = trim_ascii(object_value.substr(0, best));
}

bool candidate_seen(const std::vector<extracted_fact_candidate> & out,
        fact_kind kind, const std::string & subject, const std::string & predicate,
        const std::string & object_value) {
    for (const auto & c : out) {
        if (c.kind == kind && c.subject == subject && c.predicate == predicate &&
                c.object_value == object_value) {
            return true;
        }
    }
    return false;
}

std::string normalize_memory_text(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    bool prev_space = true;
    for (unsigned char c : text) {
        if (std::isspace(c)) {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::vector<std::string> memory_tokens(const std::string & normalized) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : normalized) {
        if (std::isalnum(c) || c == '_') {
            cur.push_back(static_cast<char>(c));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

double token_jaccard(const std::string & a, const std::string & b) {
    const auto ta = memory_tokens(normalize_memory_text(a));
    const auto tb = memory_tokens(normalize_memory_text(b));
    if (ta.empty() || tb.empty()) {
        return normalize_memory_text(a) == normalize_memory_text(b) ? 1.0 : 0.0;
    }
    const std::unordered_set<std::string> sa(ta.begin(), ta.end());
    std::unordered_set<std::string> sb;
    size_t intersection = 0;
    for (const auto & t : tb) {
        if (sb.insert(t).second && sa.count(t) != 0) ++intersection;
    }
    const size_t uni = sa.size() + sb.size() - intersection;
    return uni == 0 ? 0.0 : static_cast<double>(intersection) / static_cast<double>(uni);
}

double cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        norm_a += static_cast<double>(a[i]) * a[i];
        norm_b += static_cast<double>(b[i]) * b[i];
    }
    if (norm_a <= 0.0 || norm_b <= 0.0) return 0.0;
    return dot / std::sqrt(norm_a * norm_b);
}

// Embeddings when an encoder is supplied and produces vectors, lexical
// otherwise. Cached per consolidation call so repeated texts cost one call.
double semantic_similarity(const std::string & a, const std::string & b,
        const std::function<std::vector<float>(const std::string &)> & embed,
        std::map<std::string, std::vector<float>> & cache) {
    if (!embed) return token_jaccard(a, b);
    auto get = [&](const std::string & text) -> std::vector<float> {
        auto it = cache.find(text);
        if (it != cache.end()) return it->second;
        std::vector<float> v;
        try {
            v = embed(text);
        } catch (...) {
            v.clear();
        }
        cache.emplace(text, v);
        return v;
    };
    const auto va = get(a);
    const auto vb = get(b);
    if (va.empty() || vb.empty()) return token_jaccard(a, b);
    return std::max(0.0, cosine_similarity(va, vb));
}

bool insert_fact_source_unlocked(sqlite3 * db, const memory_scope & scope, int64_t fact_id,
        const extracted_fact_candidate & c, std::string * error) {
    fact_source fs;
    fs.fact_id = fact_id;
    fs.scope = scope;
    fs.source_id = c.source_id;
    fs.source_kind = c.source_kind;
    fs.byte_start = c.byte_start;
    fs.byte_end = c.byte_end;
    fs.quote_sha256 = sha256_str(c.quote);
    std::string buf = "fact_source_v1|";
    append_len_field(buf, scope.profile_id);
    append_len_field(buf, scope.conversation_id);
    append_len_field(buf, scope.branch_id);
    append_len_field(buf, std::to_string(fact_id));
    append_len_field(buf, fs.source_id);
    append_len_field(buf, fs.source_kind);
    append_len_field(buf, std::to_string(fs.byte_start));
    append_len_field(buf, std::to_string(fs.byte_end));
    append_len_field(buf, fs.quote_sha256);
    fs.sha256 = sha256_str(buf);

    sqlite_stmt ins;
    if (!ins.prepare(db,
            "INSERT OR IGNORE INTO fact_sources(fact_id, profile_id, conversation_id, branch_id, "
            "source_id, source_kind, byte_start, byte_end, quote_sha256, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);",
            error)) {
        return false;
    }
    sqlite3_bind_int64(ins.get(), 1, fact_id);
    bind_scope(ins.get(), 2, scope);
    bind_text(ins.get(), 5, fs.source_id);
    bind_text(ins.get(), 6, fs.source_kind);
    sqlite3_bind_int64(ins.get(), 7, static_cast<sqlite3_int64>(fs.byte_start));
    sqlite3_bind_int64(ins.get(), 8, static_cast<sqlite3_int64>(fs.byte_end));
    bind_text(ins.get(), 9, fs.quote_sha256);
    bind_text(ins.get(), 10, fs.sha256);
    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(db));
        return false;
    }
    return true;
}

} // namespace

std::vector<extracted_fact_candidate> extract_fact_candidates_grounded(
        const std::vector<source_record> & records) {
    std::vector<extracted_fact_candidate> out;
    for (const auto & rec : records) {
        if (rec.source_id.empty() || rec.text.empty()) {
            continue;
        }
        const fact_provenance provenance = provenance_for_role(rec.role);
        const double confidence = provenance_confidence(provenance);

        size_t pos = 0;
        while (pos <= rec.text.size()) {
            const size_t nl = rec.text.find('\n', pos);
            const size_t line_end = nl == std::string::npos ? rec.text.size() : nl;
            const std::string line = rec.text.substr(pos, line_end - pos);
            const size_t line_base = pos;
            pos = line_end + 1;

            const size_t first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos) {
                continue;
            }
            const size_t last = line.find_last_not_of(" \t\r");
            const std::string trimmed = line.substr(first, last - first + 1);
            if (trimmed.size() < 3) {
                continue;
            }
            const std::string low = to_lower_ascii(trimmed);

            auto add = [&](fact_kind kind, const std::string & subject, const std::string & predicate,
                           std::string object_value, double conf, bool is_trauma) {
                std::string caveat;
                if (kind == fact_kind::fact || kind == fact_kind::constraint ||
                        kind == fact_kind::decision) {
                    split_caveat(object_value, caveat);
                }
                if (subject.empty() || predicate.empty() || object_value.empty()) {
                    return;
                }
                if (object_value.size() > 512) {
                    object_value.resize(512);
                }
                if (candidate_seen(out, kind, subject, predicate, object_value)) {
                    return;
                }
                extracted_fact_candidate c;
                c.kind = kind;
                c.subject = subject;
                c.predicate = predicate;
                c.object_value = object_value;
                c.confidence = conf;
                c.is_trauma = is_trauma;
                c.source_id = rec.source_id;
                c.source_kind = rec.role;
                c.byte_start = rec.byte_base + line_base + first;
                c.byte_end = c.byte_start + trimmed.size();
                c.quote = trimmed;
                c.caveat = caveat;
                c.provenance = provenance;
                out.push_back(std::move(c));
            };

            if (low.rfind("decision:", 0) == 0) {
                add(fact_kind::decision, "session", "decision", trim_ascii(trimmed.substr(9)), confidence, false);
            } else if (low.rfind("constraint:", 0) == 0) {
                add(fact_kind::constraint, "policy", "constraint", trim_ascii(trimmed.substr(11)), confidence, false);
            } else if (low.rfind("never ", 0) == 0 || low.rfind("do not ", 0) == 0) {
                add(fact_kind::constraint, "policy", "constraint", trimmed, confidence, false);
            } else if (low.rfind("todo:", 0) == 0 || low.rfind("open:", 0) == 0) {
                const size_t colon = trimmed.find(':');
                add(fact_kind::open_item, "task", "open_item", trim_ascii(trimmed.substr(colon + 1)), confidence, false);
            } else if (low.rfind("trauma:", 0) == 0 || low.rfind("incident:", 0) == 0) {
                const size_t colon = trimmed.find(':');
                add(fact_kind::trauma, "incident", "failure_pattern", trim_ascii(trimmed.substr(colon + 1)),
                        std::max(confidence, 0.95), true);
            } else {
                const size_t is_not = low.find(" is not ");
                const size_t is_pos  = low.find(" is ");
                if (is_not != std::string::npos && is_not > 0 && is_not + 8 < trimmed.size()) {
                    add(fact_kind::fact, trim_ascii(trimmed.substr(0, is_not)), "is",
                            "not " + trim_ascii(trimmed.substr(is_not + 8)), confidence, false);
                } else if (is_pos != std::string::npos && is_pos > 0 && is_pos + 4 < trimmed.size()) {
                    add(fact_kind::fact, trim_ascii(trimmed.substr(0, is_pos)), "is",
                            trim_ascii(trimmed.substr(is_pos + 4)), confidence, false);
                } else {
                    const size_t colon = trimmed.find(':');
                    if (colon != std::string::npos && colon > 0 && colon + 2 < trimmed.size()) {
                        const std::string key = trim_ascii(trimmed.substr(0, colon));
                        const std::string value = trim_ascii(trimmed.substr(colon + 1));
                        if (!key.empty() && key.size() <= 48 && !value.empty() &&
                                std::isdigit(static_cast<unsigned char>(value[0]))) {
                            add(fact_kind::fact, key, "value", value, 0.70, false);
                        }
                    }
                }
            }
        }
    }
    return out;
}

std::vector<extracted_fact_candidate> extract_fact_candidates_model_assisted(
        const std::vector<source_record> & records,
        const std::function<std::string(const std::string & prompt, size_t max_tokens)> & generate,
        size_t max_candidates_per_record) {
    std::vector<extracted_fact_candidate> out = extract_fact_candidates_grounded(records);
    if (!generate) {
        return out;
    }
    // Model assistance is bounded: at most two substantial user/tool records
    // per call, so the completion path never runs an unbounded helper loop.
    size_t model_calls = 0;
    for (const auto & rec : records) {
        if (rec.source_id.empty() || rec.text.size() < 80 || max_candidates_per_record == 0) {
            continue;
        }
        if (rec.role != "user" && rec.role != "tool") {
            continue;
        }
        if (model_calls >= 2) {
            break;
        }
        ++model_calls;
        const fact_provenance provenance = provenance_for_role(rec.role);
        std::string prompt =
                "Extract durable facts from the source text. Reply with one JSON object per line, "
                "no prose. Fields: kind (fact, decision, constraint, open_item or trauma), subject, "
                "predicate, object, quote. The quote must be copied exactly from the text.\n";
        prompt += "SOURCE ROLE: " + rec.role + "\nTEXT:\n";
        prompt += rec.text.substr(0, 3072);
        prompt += "\nEND TEXT\n";

        const std::string raw = generate(prompt, 128);
        size_t added = 0;
        std::istringstream lines(raw);
        std::string line;
        while (std::getline(lines, line) && added < max_candidates_per_record) {
            const std::string trimmed = trim_ascii(line);
            if (trimmed.empty()) {
                continue;
            }
            json parsed;
            try {
                parsed = json::parse(trimmed);
            } catch (const std::exception &) {
                continue;
            }
            std::vector<json> items;
            if (parsed.is_array()) {
                for (const auto & item : parsed) items.push_back(item);
            } else if (parsed.is_object()) {
                items.push_back(parsed);
            }
            for (const auto & item : items) {
                if (added >= max_candidates_per_record || !item.is_object()) {
                    continue;
                }
                const std::string quote = item.value("quote", std::string());
                if (quote.size() < 3) {
                    continue;
                }
                const size_t at = rec.text.find(quote);
                if (at == std::string::npos) {
                    continue; // model-proposed text that is not in the source is discarded
                }
                fact_kind kind = fact_kind::fact;
                parse_fact_kind(item.value("kind", std::string("fact")), kind);
                const std::string subject = item.value("subject", std::string());
                const std::string predicate = item.value("predicate", std::string());
                std::string object_value = item.value("object",
                        item.value("object_value", std::string()));
                std::string caveat;
                split_caveat(object_value, caveat);
                if (subject.empty() || predicate.empty() || object_value.empty()) {
                    continue;
                }
                if (object_value.size() > 512) object_value.resize(512);
                if (candidate_seen(out, kind, subject, predicate, object_value)) {
                    continue;
                }
                extracted_fact_candidate c;
                c.kind = kind;
                c.subject = subject;
                c.predicate = predicate;
                c.object_value = object_value;
                c.confidence = provenance_confidence(provenance);
                c.is_trauma = kind == fact_kind::trauma;
                c.source_id = rec.source_id;
                c.source_kind = rec.role;
                c.byte_start = rec.byte_base + at;
                c.byte_end = c.byte_start + quote.size();
                c.quote = quote;
                c.caveat = caveat;
                c.provenance = provenance;
                out.push_back(std::move(c));
                ++added;
            }
        }
    }
    return out;
}

knapsack_result pack_context_knapsack(
        const std::vector<context_candidate> & candidates,
        size_t token_budget) {
    knapsack_result result;
    std::vector<size_t> eligible, pinned, chosen;
    eligible.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        if (c.pinned) {
            pinned.push_back(i);
            continue;
        }
        if (!std::isfinite(c.value) || c.value <= 0.0) continue;
        if (c.tokens == 0) {
            chosen.push_back(i);
            continue;
        }
        if (c.tokens <= token_budget) {
            eligible.push_back(i);
        }
    }

    const auto priority_order = [&](size_t a, size_t b) {
        if (candidates[a].priority != candidates[b].priority) return candidates[a].priority > candidates[b].priority;
        if (candidates[a].id != candidates[b].id) return candidates[a].id < candidates[b].id;
        return a < b;
    };
    std::sort(pinned.begin(), pinned.end(), priority_order);
    size_t remaining = token_budget;
    for (size_t i : pinned) {
        const auto & item = candidates[i];
        if (item.tokens > remaining) {
            result.omitted_pinned.push_back(item.id);
            continue;
        }
        chosen.push_back(i);
        remaining -= item.tokens;
    }
    // A missing required block is meaningful. Do not consume remaining
    // context on optional blocks while pretending all requirements fit.
    if (!result.omitted_pinned.empty()) {
        chosen.erase(std::remove_if(chosen.begin(), chosen.end(), [&](size_t i) { return !candidates[i].pinned; }), chosen.end());
        eligible.clear();
    } else {
        eligible.erase(std::remove_if(eligible.begin(), eligible.end(), [&](size_t i) {
            return candidates[i].tokens > remaining;
        }), eligible.end());
    }
    std::sort(eligible.begin(), eligible.end(), priority_order);

    // Exact 0/1 Knapsack DP when state table fits comfortably in memory/time.
    constexpr size_t max_work = 4'000'000;
    if (!eligible.empty() && remaining < max_work && eligible.size() <= max_work / (remaining + 1)) {
        const size_t n = eligible.size();
        std::vector<double> dp(remaining + 1, 0.0);
        // Flat bitset/byte table for choice reconstruction.
        std::vector<uint8_t> take(n * (remaining + 1), 0);

        for (size_t idx = 0; idx < n; ++idx) {
            const auto & item = candidates[eligible[idx]];
            const size_t w = item.tokens;
            const double v = item.value;
            for (size_t cap = remaining; cap >= w; --cap) {
                const double cand_val = dp[cap - w] + v;
                if (cand_val > dp[cap] + 1e-12) {
                    dp[cap] = cand_val;
                    take[idx * (remaining + 1) + cap] = 1;
                }
                if (cap == w) {
                    break;
                }
            }
        }

        size_t best_cap = 0;
        double best_val = -1.0;
        for (size_t cap = 0; cap <= remaining; ++cap) {
            if (dp[cap] > best_val + 1e-12) {
                best_val = dp[cap];
                best_cap = cap;
            }
        }

        size_t rem = best_cap;
        for (size_t idx = n; idx > 0; --idx) {
            const size_t i = idx - 1;
            if (take[i * (remaining + 1) + rem] != 0) {
                const auto & item = candidates[eligible[i]];
                chosen.push_back(eligible[i]);
                rem -= item.tokens;
            }
        }
    } else {
        // Large-budget fallback: deterministic greedy by value/token density.
        std::sort(eligible.begin(), eligible.end(), [&](size_t a, size_t b) {
            const double da = candidates[a].value / static_cast<double>(candidates[a].tokens);
            const double db = candidates[b].value / static_cast<double>(candidates[b].tokens);
            return da != db ? da > db : priority_order(a, b);
        });
        for (size_t i : eligible) {
            const auto & item = candidates[i];
            if (item.tokens <= remaining) {
                chosen.push_back(i);
                remaining -= item.tokens;
            }
        }
    }
    std::sort(chosen.begin(), chosen.end());
    for (size_t i : chosen) {
        const auto & item = candidates[i];
        result.selected.push_back(item);
        result.total_tokens += item.tokens;
        if (std::isfinite(item.value)) result.total_value += item.value;
    }
    return result;
}

std::vector<context_candidate> order_rampart_blocks(
        const std::vector<context_candidate> & selected) {
    if (selected.size() <= 2) {
        return selected;
    }

    auto is_critical_role = [](const std::string & role) -> int {
        const std::string low = to_lower_ascii(role);
        if (low == "constraint" || low == "system_plan" || low == "trauma" || low == "standing_order") {
            return 2;
        }
        if (low == "decision" || low == "core_memory") {
            return 1;
        }
        return 0;
    };

    std::vector<context_candidate> sorted = selected;
    std::stable_sort(sorted.begin(), sorted.end(), [&](const context_candidate & a, const context_candidate & b) {
        const int ca = is_critical_role(a.role);
        const int cb = is_critical_role(b.role);
        if (ca != cb) {
            return ca > cb;
        }
        if (a.pinned != b.pinned) {
            return a.pinned > b.pinned;
        }
        if (a.priority != b.priority) {
            return a.priority > b.priority;
        }
        if (std::fabs(a.value - b.value) > 1e-12) {
            return a.value > b.value;
        }
        return a.id < b.id;
    });

    // Place highest-criticality blocks at primacy (front) and recency (back) edges;
    // lower-criticality items fall into the middle attention cliff.
    std::vector<context_candidate> ordered(sorted.size());
    size_t left = 0;
    size_t right = sorted.size() - 1;
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (i % 2 == 0) {
            ordered[left++] = sorted[i];
        } else {
            ordered[right--] = sorted[i];
        }
    }
    return ordered;
}

// 1186 - D-Mem quality gate. The score is a weighted sum of the observed
// dimensions; hard signals escalate regardless of the weighted score. The
// decision is explainable: every dimension and the reason are returned.
dm_gate_decision dmem_gate(const dm_query_features & features,
        size_t fast_candidates, double fast_confidence) {
    auto clamp01 = [](double v) { return std::max(0.0, std::min(1.0, v)); };
    const double novelty   = clamp01(features.novelty);
    const double ambiguity = clamp01(features.ambiguity);
    const double stakes    = clamp01(features.stakes);
    const double conflict  = clamp01(features.conflict);
    const double pressure  = clamp01(features.context_pressure);
    const double confidence = clamp01(fast_confidence);

    dm_gate_decision d;
    d.dimensions = {
        {"novelty", novelty}, {"ambiguity", ambiguity}, {"stakes", stakes},
        {"conflict", conflict}, {"context_pressure", pressure},
        {"fast_candidates", fast_candidates}, {"fast_confidence", confidence},
    };
    // Weighted: uncertainty about the query and the cheap answer dominates;
    // stakes weigh in; context pressure only nudges (deliberation costs tokens).
    d.score = 0.24 * novelty + 0.22 * ambiguity + 0.20 * stakes +
              0.24 * conflict + 0.05 * pressure + 0.05 * (1.0 - confidence);
    d.dimensions["score"] = d.score;

    auto escalate = [&](const std::string & reason) {
        d.deliberate = true;
        d.reason = reason;
    };
    if (fast_candidates == 0) {
        escalate("fast path found no candidate");
    } else if (conflict >= 0.5) {
        escalate("active assertions conflict");
    } else if (stakes >= 0.7) {
        escalate("high-stakes query");
    } else if (ambiguity >= 0.6) {
        escalate("competing candidates disagree");
    } else if (novelty >= 0.8) {
        escalate("query is novel to memory");
    } else if (confidence < 0.35) {
        escalate("fast answer confidence is low");
    } else if (d.score >= 0.55) {
        escalate("combined quality score crossed the gate");
    } else {
        d.reason = "routine query: fast path is sufficient";
    }
    return d;
}

void dual_process_memory::set_fast(fast_fn fn) {
    std::lock_guard<std::mutex> lock(mu_);
    fast_ = std::move(fn);
}

void dual_process_memory::set_deliberate(deliberate_fn fn) {
    std::lock_guard<std::mutex> lock(mu_);
    deliberate_ = std::move(fn);
}

dual_process_memory::answer dual_process_memory::query(
        const std::string & q, const dm_query_features & features) {
    fast_fn fast;
    deliberate_fn deliberate;
    {
        std::lock_guard<std::mutex> lock(mu_);
        fast = fast_;
        deliberate = deliberate_;
    }

    answer out;
    if (!fast) {
        out.error = "no fast path configured";
        out.degraded = true;
        out.gate.reason = "no fast path configured";
        std::lock_guard<std::mutex> lock(mu_);
        ++degraded_calls_;
        return out;
    }
    out.fast_hits = fast(q);
    // Cheap-path confidence is the agreement of the returned candidates: one
    // hit is moderately trusted, several distinct hits are less so.
    double fast_confidence = 0.0;
    if (out.fast_hits.size() == 1) fast_confidence = 0.72;
    else if (out.fast_hits.size() > 1) fast_confidence = std::max(0.25, 0.72 - 0.1 * (out.fast_hits.size() - 1));

    {
        std::lock_guard<std::mutex> lock(mu_);
        ++fast_calls_;
    }
    out.gate = dmem_gate(features, out.fast_hits.size(), fast_confidence);
    if (!out.gate.deliberate) {
        out.path = "fast";
        out.text = out.fast_hits.empty() ? std::string() : out.fast_hits.front();
        return out;
    }

    if (!deliberate) {
        // Escalation was warranted but no high-fidelity path exists: report
        // the degradation instead of pretending the fast answer is trusted.
        out.path = "fast";
        out.text = out.fast_hits.empty() ? std::string() : out.fast_hits.front();
        out.degraded = true;
        out.error = "deliberation required but no deliberate path is configured";
        std::lock_guard<std::mutex> lock(mu_);
        ++degraded_calls_;
        return out;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++deliberate_calls_;
    }
    out.path = "deliberate";
    try {
        out.text = deliberate(q, out.fast_hits);
    } catch (const std::exception & e) {
        out.error = std::string("deliberation failed: ") + e.what();
    } catch (...) {
        out.error = "deliberation failed";
    }
    if (out.text.empty()) {
        // Never disguise a failed deliberation as a confident answer.
        out.degraded = true;
        if (out.error.empty()) out.error = "deliberation returned nothing";
        out.text = out.fast_hits.empty() ? std::string() : out.fast_hits.front();
        std::lock_guard<std::mutex> lock(mu_);
        ++degraded_calls_;
    }
    return out;
}

nlohmann::json dual_process_memory::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {
        {"fast_configured", static_cast<bool>(fast_)},
        {"deliberate_configured", static_cast<bool>(deliberate_)},
        {"fast_calls", fast_calls_},
        {"deliberate_calls", deliberate_calls_},
        {"degraded_calls", degraded_calls_},
    };
}

bool verify_markdown_mirror(const std::string & out_dir, std::string * error) {
    if (error) error->clear();
    fs::path dir;
    try { dir = server_memory_mirror::resolve(fs::u8path(out_dir)); }
    catch (const std::exception & ex) { set_error(error, ex.what()); return false; }
    try {
    const fs::path chain_path = dir / "merkle_chain.json";
    std::string chain_raw;
    if (!read_file_bytes(chain_path, chain_raw)) {
        set_error(error, "missing merkle_chain.json in " + out_dir);
        return false;
    }

    json chain_doc;
    try {
        chain_doc = json::parse(chain_raw);
    } catch (const std::exception & ex) {
        set_error(error, std::string("invalid merkle_chain.json: ") + ex.what());
        return false;
    }

    if (!chain_doc.is_object() || !chain_doc.contains("entries") || !chain_doc["entries"].is_array()) {
        set_error(error, "malformed merkle_chain.json structure");
        return false;
    }

    if (!chain_doc.contains("merkle_root") || !chain_doc["merkle_root"].is_string()) {
        set_error(error, "mirror manifest has no root"); return false;
    }
    std::set<std::string> seen_artifacts;
    std::string expected_prev(64, '0');
    const auto & entries = chain_doc["entries"];
    for (size_t idx = 0; idx < entries.size(); ++idx) {
        const auto & e = entries[idx];
        if (!e.is_object() || !e.contains("artifact") || !e.contains("content_sha256") ||
            !e.contains("prev_hash") || !e.contains("chain_hash")) {
            set_error(error, "merkle entry missing required fields");
            return false;
        }
        if (!e["artifact"].is_string() || !e["content_sha256"].is_string() ||
            !e["prev_hash"].is_string() || !e["chain_hash"].is_string()) {
            set_error(error, "mirror entry fields have invalid types"); return false;
        }
        const std::string artifact = e["artifact"].get<std::string>();
        const std::string recorded_content_sha = e["content_sha256"].get<std::string>();
        const std::string recorded_prev = e["prev_hash"].get<std::string>();
        const std::string recorded_chain = e["chain_hash"].get<std::string>();

        if (recorded_prev != expected_prev) {
            set_error(error, "merkle prev_hash mismatch at entry " + std::to_string(idx));
            return false;
        }

        // Reject path traversal in artifact name.
        if (artifact.empty() || !seen_artifacts.insert(artifact).second || artifact.find(':') != std::string::npos ||
            artifact.find("..") != std::string::npos || artifact.find('/') != std::string::npos ||
            artifact.find('\\') != std::string::npos) {
            set_error(error, "invalid artifact name in merkle_chain.json: " + artifact);
            return false;
        }

        const std::string actual_content_sha = server_memory_mirror::digest_file(dir / artifact);
        if (actual_content_sha != recorded_content_sha) {
            set_error(error, "tamper detected in markdown artifact: " + artifact);
            return false;
        }

        const std::string actual_chain = sha256_str(recorded_prev + ":" + artifact + ":" + actual_content_sha);
        if (actual_chain != recorded_chain) {
            set_error(error, "tamper detected in merkle chain_hash for: " + artifact);
            return false;
        }
        expected_prev = actual_chain;
    }

    if (chain_doc.contains("merkle_root") && chain_doc["merkle_root"].is_string()) {
        if (chain_doc["merkle_root"].get<std::string>() != expected_prev) {
            set_error(error, "merkle_root mismatch");
            return false;
        }
    }

    return true;
    } catch (const std::exception & ex) { set_error(error, std::string("invalid mirror manifest: ") + ex.what()); return false; }
}

json get_required_memory_tool_schemas() {
    auto wrap_tool = [](const std::string & name, const std::string & desc, const json & props, const std::vector<std::string> & req) {
        return json{
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", desc},
                {"parameters", {
                    {"type", "object"},
                    {"properties", props},
                    {"required", req},
                    {"additionalProperties", false}
                }}
            }}
        };
    };

    return json::array({
        wrap_tool(
            "core_memory_append",
            "Append bounded text to a mutable Core Memory tail section without altering the frozen prefix.",
            json{{"section", {{"type", "string"}}}, {"text", {{"type", "string"}}}},
            {"section", "text"}
        ),
        wrap_tool(
            "core_memory_replace",
            "Unambiguously replace existing text inside a mutable Core Memory tail section.",
            json{{"old_text", {{"type", "string"}}}, {"new_text", {{"type", "string"}}}},
            {"old_text", "new_text"}
        ),
        wrap_tool(
            "core_memory_get_as_of",
            "Retrieve an immutable Core Memory revision snapshot as of revision_id (or latest if omitted).",
            json{
                {"as_of_revision", {{"type", "integer"}, {"minimum", 1}}},
                {"as_of_unix", {{"type", "integer"}, {"minimum", 0}}}
            },
            {}
        ),
        wrap_tool(
            "archive_get_as_of",
            "Query temporal facts valid at a specific Unix timestamp in this request's conversation branch.",
            json{
                {"as_of_unix", {{"type", "integer"}, {"minimum", 0}}},
                {"subject_filter", {{"type", "string"}}},
                {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", 500}}}
            },
            {"as_of_unix"}
        )
    });
}

json get_extended_tool_schemas() {
    auto scope_props = json{
        {"profile_id", {{"type", "string"}, {"description", "User or tenant profile identifier"}}},
        {"conversation_id", {{"type", "string"}, {"description", "Conversation identifier"}}},
        {"branch_id", {{"type", "string"}, {"description", "Timeline branch identifier"}}}
    };
    auto wrap_tool = [](const std::string & name, const std::string & desc, const json & props, const std::vector<std::string> & req) {
        return json{
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", desc},
                {"parameters", {
                    {"type", "object"},
                    {"properties", props},
                    {"required", req},
                    {"additionalProperties", false}
                }}
            }}
        };
    };

    json schemas = get_required_memory_tool_schemas();
    const auto optional = json::array({
        wrap_tool(
            "zoom_in",
            "Drill down into child nodes of a zoomable memory tree node toward finer detail.",
            json{
                {"scope", {{"type", "object"}, {"properties", scope_props}, {"required", json::array({"profile_id", "conversation_id", "branch_id"})}}},
                {"node_id", {{"type", "integer"}, {"minimum", 1}}}
            },
            {"scope", "node_id"}
        ),
        wrap_tool(
            "zoom_out",
            "Climb up ancestor nodes of a zoomable memory tree node toward working_state.",
            json{
                {"scope", {{"type", "object"}, {"properties", scope_props}, {"required", json::array({"profile_id", "conversation_id", "branch_id"})}}},
                {"node_id", {{"type", "integer"}, {"minimum", 1}}}
            },
            {"scope", "node_id"}
        ),
        wrap_tool(
            "fork_timeline",
            "Fork active core memory, temporal facts as of timestamp, zoom tree, and plans into a new branch.",
            json{
                {"new_branch_id", {{"type", "string"}}},
                {"as_of_unix", {{"type", "integer"}, {"minimum", 0}}}
            },
            {"new_branch_id", "as_of_unix"}
        )
    });
    for (const auto & tool : optional) schemas.push_back(tool);
    return schemas;
}

memory_intelligence_store::memory_intelligence_store() : pimpl_(std::make_unique<impl>()) {}

memory_intelligence_store::~memory_intelligence_store() {
    close();
}

bool memory_intelligence_store::open(const std::string & db_path, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db != nullptr) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
    }

    if (db_path != ":memory:") {
        std::error_code ec;
        const fs::path p(db_path);
        if (p.has_parent_path()) {
            fs::create_directories(p.parent_path(), ec);
            if (ec) {
                set_error(error, "failed to create parent directory: " + ec.message());
                return false;
            }
        }
    }

    if (sqlite3_open_v2(db_path.c_str(), &pimpl_->db,
                        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                        nullptr) != SQLITE_OK) {
        const std::string msg = pimpl_->db != nullptr ? sqlite3_errmsg(pimpl_->db) : "sqlite3_open_v2 failed";
        if (pimpl_->db != nullptr) {
            sqlite3_close(pimpl_->db);
            pimpl_->db = nullptr;
        }
        set_error(error, msg);
        return false;
    }

    const char * pragmas =
        "PRAGMA journal_mode=WAL;"
        "PRAGMA synchronous=NORMAL;"
        "PRAGMA foreign_keys=ON;"
        "PRAGMA busy_timeout=5000;";
    if (!exec_sql(pimpl_->db, pragmas, error)) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
        return false;
    }

    const char * schema_sql = R"SQL(
        CREATE TABLE IF NOT EXISTS core_memory (
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            sections_json TEXT NOT NULL,
            max_tokens INTEGER NOT NULL DEFAULT 4096,
            max_bytes INTEGER NOT NULL DEFAULT 16384,
            updated_at INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (profile_id, conversation_id, branch_id)
        );

        CREATE TABLE IF NOT EXISTS core_memory_revisions (
            revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            updated_at INTEGER NOT NULL,
            before_sections_json TEXT NOT NULL,
            after_sections_json TEXT NOT NULL,
            before_sha256 TEXT NOT NULL,
            after_sha256 TEXT NOT NULL,
            sha256 TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_core_memory_revisions_scope
            ON core_memory_revisions(profile_id, conversation_id, branch_id, revision_id);

        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object_value TEXT NOT NULL,
            confidence REAL NOT NULL,
            source_id TEXT NOT NULL,
            learned_at INTEGER NOT NULL DEFAULT 0,
            valid_from INTEGER NOT NULL,
            valid_to INTEGER NOT NULL DEFAULT 0,
            superseded_by INTEGER NOT NULL DEFAULT 0,
            is_trauma INTEGER NOT NULL DEFAULT 0,
            salience REAL NOT NULL DEFAULT 1.0,
            access_count INTEGER NOT NULL DEFAULT 0,
            last_accessed_at INTEGER NOT NULL DEFAULT 0,
            active_projection INTEGER NOT NULL DEFAULT 1,
            provenance INTEGER NOT NULL DEFAULT 2,
            caveat TEXT NOT NULL DEFAULT '',
            quality REAL NOT NULL DEFAULT 0,
            conflict_reason TEXT NOT NULL DEFAULT '',
            sha256 TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_facts_scope_sp
            ON facts(profile_id, conversation_id, branch_id, subject, predicate, valid_to);

        CREATE TABLE IF NOT EXISTS fact_sources (
            fact_id INTEGER NOT NULL,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            source_kind TEXT NOT NULL,
            byte_start INTEGER NOT NULL,
            byte_end INTEGER NOT NULL,
            quote_sha256 TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (fact_id, source_id, byte_start)
        );
        CREATE INDEX IF NOT EXISTS idx_fact_sources_scope
            ON fact_sources(profile_id, conversation_id, branch_id, fact_id);

        CREATE TABLE IF NOT EXISTS promotion_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            pattern_key TEXT NOT NULL,
            promoted INTEGER NOT NULL,
            reason TEXT NOT NULL,
            quality REAL NOT NULL,
            created_at INTEGER NOT NULL,
            sha256 TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_promotion_decisions_scope
            ON promotion_decisions(profile_id, conversation_id, branch_id, created_at);

        CREATE TABLE IF NOT EXISTS self_quiz_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            fact_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            expected TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            correct INTEGER NOT NULL DEFAULT 0,
            last_answer TEXT NOT NULL DEFAULT '',
            last_score REAL NOT NULL DEFAULT 0,
            updated_at INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL,
            UNIQUE(profile_id, conversation_id, branch_id, fact_id)
        );

        CREATE TABLE IF NOT EXISTS zoom_nodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            level INTEGER NOT NULL,
            parent_node_id INTEGER NOT NULL DEFAULT 0,
            source_id TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            salience REAL NOT NULL DEFAULT 1.0,
            access_count INTEGER NOT NULL DEFAULT 0,
            active_projection INTEGER NOT NULL DEFAULT 1,
            sha256 TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_zoom_scope_parent
            ON zoom_nodes(profile_id, conversation_id, branch_id, parent_node_id);

        CREATE TABLE IF NOT EXISTS episodic_hits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            pattern_key TEXT NOT NULL,
            detail TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            is_trauma INTEGER NOT NULL DEFAULT 0,
            consolidated INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_hits_scope
            ON episodic_hits(profile_id, conversation_id, branch_id, consolidated);

        CREATE TABLE IF NOT EXISTS meta_plan_tasks (
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            dependencies_json TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 0,
            updated_at INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (profile_id, conversation_id, branch_id, task_id)
        );

        CREATE TABLE IF NOT EXISTS dream_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            digest TEXT NOT NULL,
            consolidated_hits INTEGER NOT NULL,
            promoted_patterns INTEGER NOT NULL,
            promoted_traumas INTEGER NOT NULL,
            sha256 TEXT NOT NULL
        );

        -- 1185 - parametric memory produced by the external trainer. Only one
        -- adapter is active per scope; the rest stay listed as history.
        CREATE TABLE IF NOT EXISTS parametric_adapters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            adapter_name TEXT NOT NULL,
            adapter_path TEXT NOT NULL,
            dataset_sha256 TEXT NOT NULL,
            adapter_sha256 TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            sha256 TEXT NOT NULL,
            UNIQUE(profile_id, conversation_id, branch_id, adapter_name)
        );
        CREATE INDEX IF NOT EXISTS idx_parametric_adapters_scope
            ON parametric_adapters(profile_id, conversation_id, branch_id, active);

        CREATE TABLE IF NOT EXISTS secret_vault (
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            handle TEXT NOT NULL,
            protected_hex TEXT NOT NULL,
            method TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (profile_id, conversation_id, branch_id, handle)
        );

        CREATE TABLE IF NOT EXISTS taint_records (
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            taint_label TEXT NOT NULL,
            origin TEXT NOT NULL,
            confirmed INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL,
            PRIMARY KEY (profile_id, conversation_id, branch_id, source_id)
        );

        CREATE TABLE IF NOT EXISTS standing_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            branch_id TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            rule_type TEXT NOT NULL,
            target_tool TEXT NOT NULL,
            pattern TEXT NOT NULL,
            case_sensitive INTEGER NOT NULL DEFAULT 0,
            sha256 TEXT NOT NULL
        );
    )SQL";

    if (!exec_sql(pimpl_->db, schema_sql, error)) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
        return false;
    }
    if (!migrate_fact_learned_at(pimpl_->db, error)) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
        return false;
    }
    if (!migrate_fact_provenance(pimpl_->db, error)) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
        return false;
    }
    return true;
}

void memory_intelligence_store::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db != nullptr) {
        sqlite3_close(pimpl_->db);
        pimpl_->db = nullptr;
    }
}

bool memory_intelligence_store::is_open() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pimpl_->db != nullptr;
}

namespace {

bool load_core_block_unlocked(
        sqlite3 * db,
        const memory_scope & scope,
        core_memory_block & out,
        bool & exists,
        std::string * error) {
    out = core_memory_block{};
    out.scope = scope;
    exists = false;

    sqlite_stmt stmt;
    if (!stmt.prepare(db,
            "SELECT sections_json, max_tokens, max_bytes, updated_at, sha256 "
            "FROM core_memory WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, scope);
    const int rc = sqlite3_step(stmt.get());
    if (rc == SQLITE_ROW) {
        exists = true;
        const std::string sec_json = col_text(stmt.get(), 0);
        out.max_tokens = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 1));
        out.max_bytes  = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 2));
        out.updated_at = sqlite3_column_int64(stmt.get(), 3);
        out.sha256     = col_text(stmt.get(), 4);

        const std::string expected = compute_core_hash(scope, sec_json, out.max_tokens, out.max_bytes, out.updated_at);
        if (expected != out.sha256) {
            set_error(error, "tamper detected in core_memory row");
            return false;
        }
        try {
            const json parsed = json::parse(sec_json);
            if (!parsed.is_object()) {
                set_error(error, "corrupt core_memory sections JSON");
                return false;
            }
            for (auto it = parsed.begin(); it != parsed.end(); ++it) {
                if (it.value().is_string()) {
                    out.sections[it.key()] = it.value().get<std::string>();
                }
            }
        } catch (const std::exception & ex) {
            set_error(error, std::string("corrupt core_memory JSON: ") + ex.what());
            return false;
        }
        for (const auto & kv : out.sections) {
            out.used_bytes += kv.second.size();
        }
        out.used_tokens = estimate_tokens(std::string(out.used_bytes, 'x'));
        // Compute exact token sum across sections deterministically.
        out.used_tokens = 0;
        for (const auto & kv : out.sections) {
            out.used_tokens += estimate_tokens(kv.second);
        }
    } else if (rc != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(db));
        return false;
    }
    return true;
}

bool save_core_block_unlocked(
        sqlite3 * db,
        core_memory_block & block,
        std::string * error) {
    const std::string sec_json = core_sections_json(block.sections);
    const std::string hash = compute_core_hash(block.scope, sec_json, block.max_tokens, block.max_bytes, block.updated_at);

    sqlite_stmt stmt;
    if (!stmt.prepare(db,
            "INSERT INTO core_memory(profile_id, conversation_id, branch_id, sections_json, max_tokens, max_bytes, updated_at, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) "
            "ON CONFLICT(profile_id, conversation_id, branch_id) DO UPDATE SET "
            "sections_json=excluded.sections_json, max_tokens=excluded.max_tokens, "
            "max_bytes=excluded.max_bytes, updated_at=excluded.updated_at, sha256=excluded.sha256;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, block.scope);
    bind_text(stmt.get(), 4, sec_json);
    sqlite3_bind_int64(stmt.get(), 5, static_cast<sqlite3_int64>(block.max_tokens));
    sqlite3_bind_int64(stmt.get(), 6, static_cast<sqlite3_int64>(block.max_bytes));
    sqlite3_bind_int64(stmt.get(), 7, block.updated_at);
    bind_text(stmt.get(), 8, hash);

    if (sqlite3_step(stmt.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(db));
        return false;
    }
    block.sha256 = hash;
    return true;
}

bool insert_core_revision_unlocked(
        sqlite3 * db,
        const memory_scope & scope,
        const core_memory_block & before,
        const core_memory_block & after,
        std::string * error) {
    const std::string before_json = core_sections_json(before.sections);
    const std::string after_json = core_sections_json(after.sections);
    const std::string revision_hash = compute_core_revision_hash(
            scope, after.updated_at, before_json, after_json, before.sha256, after.sha256);
    sqlite_stmt revision;
    if (!revision.prepare(db,
            "INSERT INTO core_memory_revisions(profile_id, conversation_id, branch_id, updated_at, "
            "before_sections_json, after_sections_json, before_sha256, after_sha256, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);", error)) return false;
    bind_scope(revision.get(), 1, scope);
    sqlite3_bind_int64(revision.get(), 4, after.updated_at);
    bind_text(revision.get(), 5, before_json);
    bind_text(revision.get(), 6, after_json);
    bind_text(revision.get(), 7, before.sha256);
    bind_text(revision.get(), 8, after.sha256);
    bind_text(revision.get(), 9, revision_hash);
    if (sqlite3_step(revision.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(db));
        return false;
    }
    return true;
}

bool parse_core_revision_row(
        sqlite3_stmt * stmt,
        const memory_scope & scope,
        core_memory_revision & revision,
        std::string * error) {
    revision.revision_id = sqlite3_column_int64(stmt, 0);
    revision.scope = scope;
    revision.updated_at = sqlite3_column_int64(stmt, 1);
    const std::string before_json = col_text(stmt, 2);
    const std::string after_json = col_text(stmt, 3);
    revision.before_sha256 = col_text(stmt, 4);
    revision.after_sha256 = col_text(stmt, 5);
    revision.sha256 = col_text(stmt, 6);
    if (compute_core_revision_hash(scope, revision.updated_at, before_json, after_json,
                                   revision.before_sha256, revision.after_sha256) != revision.sha256) {
        set_error(error, "tamper detected in core_memory_revisions row id=" + std::to_string(revision.revision_id));
        return false;
    }
    try {
        const json before = json::parse(before_json);
        const json after = json::parse(after_json);
        if (!before.is_object() || !after.is_object()) throw std::runtime_error("revision sections are not objects");
        for (auto it = before.begin(); it != before.end(); ++it) {
            if (!it.value().is_string()) throw std::runtime_error("revision section is not a string");
            revision.before_sections[it.key()] = it.value().get<std::string>();
        }
        for (auto it = after.begin(); it != after.end(); ++it) {
            if (!it.value().is_string()) throw std::runtime_error("revision section is not a string");
            revision.after_sections[it.key()] = it.value().get<std::string>();
        }
    } catch (const std::exception & ex) {
        set_error(error, std::string("corrupt core_memory revision JSON: ") + ex.what());
        return false;
    }
    return true;
}

bool read_fact_row(sqlite3_stmt * s, memory_fact & out, std::string * error) {
    out.id = sqlite3_column_int64(s, 0);
    out.scope.profile_id = col_text(s, 1);
    out.scope.conversation_id = col_text(s, 2);
    out.scope.branch_id = col_text(s, 3);
    if (!parse_fact_kind(col_text(s, 4), out.kind)) {
        set_error(error, "corrupt fact_kind in facts table");
        return false;
    }
    out.subject = col_text(s, 5);
    out.predicate = col_text(s, 6);
    out.object_value = col_text(s, 7);
    out.confidence = sqlite3_column_double(s, 8);
    out.source_id = col_text(s, 9);
    out.valid_from = sqlite3_column_int64(s, 10);
    out.valid_to = sqlite3_column_int64(s, 11);
    out.superseded_by = sqlite3_column_int64(s, 12);
    out.is_trauma = sqlite3_column_int(s, 13) != 0;
    out.salience = sqlite3_column_double(s, 14);
    out.access_count = sqlite3_column_int64(s, 15);
    out.last_accessed_at = sqlite3_column_int64(s, 16);
    out.active_projection = sqlite3_column_int(s, 17) != 0;
    out.sha256 = col_text(s, 18);
    out.learned_at = sqlite3_column_int64(s, 19);
    const int provenance = sqlite3_column_int(s, 20);
    if (provenance < 0 || provenance > 3) {
        set_error(error, "corrupt fact provenance in facts table");
        return false;
    }
    out.provenance = static_cast<fact_provenance>(provenance);
    out.caveat = col_text(s, 21);
    out.quality = sqlite3_column_double(s, 22);
    out.conflict_reason = col_text(s, 23);

    if (compute_fact_hash(out) != out.sha256) {
        set_error(error, "tamper detected in facts row id=" + std::to_string(out.id));
        return false;
    }
    return true;
}

bool read_zoom_row(sqlite3_stmt * s, zoom_node & out, std::string * error) {
    out.id = sqlite3_column_int64(s, 0);
    out.scope.profile_id = col_text(s, 1);
    out.scope.conversation_id = col_text(s, 2);
    out.scope.branch_id = col_text(s, 3);
    out.level = static_cast<zoom_level>(sqlite3_column_int(s, 4));
    out.parent_node_id = sqlite3_column_int64(s, 5);
    out.source_id = col_text(s, 6);
    out.title = col_text(s, 7);
    out.content = col_text(s, 8);
    out.created_at = sqlite3_column_int64(s, 9);
    out.salience = sqlite3_column_double(s, 10);
    out.access_count = sqlite3_column_int64(s, 11);
    out.active_projection = sqlite3_column_int(s, 12) != 0;
    out.sha256 = col_text(s, 13);

    if (compute_zoom_hash(out) != out.sha256) {
        set_error(error, "tamper detected in zoom_nodes row id=" + std::to_string(out.id));
        return false;
    }
    return true;
}

// ---- 1161 zoomable memory tree helpers -------------------------------------

const char * zoom_level_name(zoom_level level) {
    switch (level) {
        case zoom_level::raw:             return "raw";
        case zoom_level::turn_gist:       return "turn_gist";
        case zoom_level::segment_summary: return "segment_summary";
        case zoom_level::working_state:   return "working_state";
    }
    return "raw";
}

// Extractive gist: normalized text cut at a sentence boundary near max_bytes.
// This is a deterministic compression, not a model summary - it never invents
// words, it only drops them.
std::string zoom_gist_text(const std::string & text, size_t max_bytes) {
    const std::string norm = normalize_memory_text(text);
    if (norm.size() <= max_bytes) return norm;
    size_t cut = max_bytes;
    for (size_t i = max_bytes; i > max_bytes / 2; --i) {
        if (i < norm.size() && (norm[i] == '.' || norm[i] == ';' || norm[i] == '!' || norm[i] == '\n')) {
            cut = i + 1;
            break;
        }
    }
    std::string out = norm.substr(0, cut);
    return trim_ascii(out);
}

// Inserts one node after checking the level hierarchy. The caller owns the
// transaction and the mutex.
int64_t insert_zoom_node_db(sqlite3 * db, const memory_scope & scope, zoom_level level,
        int64_t parent_node_id, const std::string & source_id, const std::string & title,
        const std::string & content, int64_t created_at, std::string * error) {
    const int lvl = static_cast<int>(level);
    if (lvl < 0 || lvl > 3) {
        set_error(error, "invalid zoom_level (must be 0..3)");
        return 0;
    }
    if (parent_node_id != 0) {
        sqlite_stmt pchk;
        if (!pchk.prepare(db,
                "SELECT level FROM zoom_nodes WHERE id=?1 AND profile_id=?2 AND conversation_id=?3 AND branch_id=?4;",
                error)) {
            return 0;
        }
        sqlite3_bind_int64(pchk.get(), 1, parent_node_id);
        bind_scope(pchk.get(), 2, scope);
        const int rc = sqlite3_step(pchk.get());
        if (rc != SQLITE_ROW) {
            set_error(error, "parent_node_id not found in scope");
            return 0;
        }
        if (sqlite3_column_int(pchk.get(), 0) <= lvl) {
            set_error(error, "parent zoom node must have strictly coarser level than child");
            return 0;
        }
    }

    zoom_node n;
    n.scope = scope;
    n.level = level;
    n.parent_node_id = parent_node_id;
    n.source_id = source_id;
    n.title = title;
    n.content = content;
    n.created_at = created_at;
    n.sha256 = compute_zoom_hash(n);

    sqlite_stmt ins;
    if (!ins.prepare(db,
            "INSERT INTO zoom_nodes(profile_id, conversation_id, branch_id, level, parent_node_id, "
            "source_id, title, content, created_at, salience, access_count, active_projection, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 1.0, 0, 1, ?10);",
            error)) {
        return 0;
    }
    bind_scope(ins.get(), 1, scope);
    sqlite3_bind_int(ins.get(), 4, lvl);
    sqlite3_bind_int64(ins.get(), 5, parent_node_id);
    bind_text(ins.get(), 6, source_id);
    bind_text(ins.get(), 7, title);
    bind_text(ins.get(), 8, content);
    sqlite3_bind_int64(ins.get(), 9, created_at);
    bind_text(ins.get(), 10, n.sha256);
    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(db));
        return 0;
    }
    return sqlite3_last_insert_rowid(db);
}

bool bump_zoom_access_db(sqlite3 * db, const memory_scope & scope, int64_t node_id,
        int64_t now_unix, std::string * error) {
    (void) now_unix;
    sqlite_stmt sel;
    if (!sel.prepare(db,
            "SELECT salience, access_count FROM zoom_nodes "
            "WHERE id=?1 AND profile_id=?2 AND conversation_id=?3 AND branch_id=?4;",
            error)) {
        return false;
    }
    sqlite3_bind_int64(sel.get(), 1, node_id);
    bind_scope(sel.get(), 2, scope);
    if (sqlite3_step(sel.get()) != SQLITE_ROW) return false;
    const double salience = std::min(10.0, sqlite3_column_double(sel.get(), 0) * 1.1 + 0.1);
    const int64_t count = sqlite3_column_int64(sel.get(), 1) + 1;

    sqlite_stmt upd;
    if (!upd.prepare(db, "UPDATE zoom_nodes SET salience=?1, access_count=?2 WHERE id=?3;", error)) {
        return false;
    }
    sqlite3_bind_double(upd.get(), 1, salience);
    sqlite3_bind_int64(upd.get(), 2, count);
    sqlite3_bind_int64(upd.get(), 3, node_id);
    return sqlite3_step(upd.get()) == SQLITE_DONE;
}

// Rebuilds the hierarchy from source records. The whole scope's tree is
// replaced inside one transaction; access counts are carried over by
// (level, source_id) so a rebuild never resets navigation history.
int64_t build_zoom_hierarchy_db(sqlite3 * db, const memory_scope & scope,
        const std::vector<memory_intelligence_store::zoom_source_record> & records,
        size_t segment_tokens, int64_t now_unix, std::string * error) {
    if (records.empty()) return 0;
    if (segment_tokens == 0) segment_tokens = 512;

    std::map<std::pair<int, std::string>, std::pair<int64_t, double>> carried;
    {
        sqlite_stmt sel;
        if (!sel.prepare(db,
                "SELECT level, source_id, access_count, salience FROM zoom_nodes "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;", error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (sqlite3_step(sel.get()) == SQLITE_ROW) {
            carried[{sqlite3_column_int(sel.get(), 0), col_text(sel.get(), 1)}] =
                    {sqlite3_column_int64(sel.get(), 2), sqlite3_column_double(sel.get(), 3)};
        }
    }

    sqlite_tx tx(db);
    if (!tx.begin(error)) return 0;
    {
        sqlite_stmt del;
        if (!del.prepare(db,
                "DELETE FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return 0;
        }
        bind_scope(del.get(), 1, scope);
        if (sqlite3_step(del.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(db));
            return 0;
        }
    }

    // Working state is the coarsest level: the most salient records are
    // promoted into it, so a frequently used fact stays in the projection and
    // an unused one silently falls out (its raw node and archive row remain).
    std::vector<size_t> by_salience(records.size());
    std::iota(by_salience.begin(), by_salience.end(), size_t(0));
    std::stable_sort(by_salience.begin(), by_salience.end(), [&](size_t a, size_t b) {
        if (records[a].salience != records[b].salience) return records[a].salience > records[b].salience;
        if (records[a].created_at != records[b].created_at) return records[a].created_at > records[b].created_at;
        return records[a].source_id < records[b].source_id;
    });
    std::string summary = "records=" + std::to_string(records.size()) + "; most salient:";
    for (size_t i = 0; i < by_salience.size() && i < 3; ++i) {
        summary += " " + zoom_gist_text(records[by_salience[i]].text, 40) + ";";
    }
    if (summary.size() > 140) summary.resize(140);
    const int64_t root = insert_zoom_node_db(db, scope, zoom_level::working_state, 0,
            "working_state", "Working state", summary, now_unix, error);
    if (root == 0) return 0;

    size_t segment_index = 0;
    size_t i = 0;
    while (i < records.size()) {
        std::vector<size_t> group;
        size_t group_tokens = 0;
        while (i < records.size()) {
            const size_t cost = estimate_tokens(zoom_gist_text(records[i].text, 200)) + 4;
            if (!group.empty() && group_tokens + cost > segment_tokens) break;
            group.push_back(i);
            group_tokens += cost;
            ++i;
        }
        std::string segment_content;
        for (const size_t idx : group) {
            segment_content += "[" + records[idx].source_id + "] " + zoom_gist_text(records[idx].text, 200) + "\n";
        }
        const size_t segment_max = segment_tokens * 4;
        if (segment_content.size() > segment_max) segment_content.resize(segment_max);
        ++segment_index;
        const int64_t segment = insert_zoom_node_db(db, scope, zoom_level::segment_summary, root,
                "segment:" + std::to_string(segment_index), "Segment " + std::to_string(segment_index),
                segment_content, records[group.front()].created_at, error);
        if (segment == 0) return 0;
        for (const size_t idx : group) {
            const auto & r = records[idx];
            const int64_t gist = insert_zoom_node_db(db, scope, zoom_level::turn_gist, segment,
                    r.source_id, "Gist", zoom_gist_text(r.text, 200), r.created_at, error);
            if (gist == 0) return 0;
            if (insert_zoom_node_db(db, scope, zoom_level::raw, gist,
                    r.source_id, "Raw", r.text, r.created_at, error) == 0) {
                return 0;
            }
        }
    }

    for (const auto & kv : carried) {
        if (kv.second.first == 0) continue;
        sqlite_stmt upd;
        if (!upd.prepare(db,
                "UPDATE zoom_nodes SET access_count=?1, salience=?2 "
                "WHERE profile_id=?3 AND conversation_id=?4 AND branch_id=?5 AND level=?6 AND source_id=?7;",
                nullptr)) {
            continue;
        }
        sqlite3_bind_int64(upd.get(), 1, kv.second.first);
        sqlite3_bind_double(upd.get(), 2, kv.second.second);
        bind_scope(upd.get(), 3, scope);
        sqlite3_bind_int(upd.get(), 6, kv.first.first);
        bind_text(upd.get(), 7, kv.first.second);
        sqlite3_step(upd.get());
    }

    if (!tx.commit(error)) return 0;
    return root;
}

// Gathers the automatic hierarchy inputs from the store itself: active facts
// and recent episodic hits. Caller holds the mutex.
int64_t refresh_zoom_hierarchy_db(sqlite3 * db, const memory_scope & scope, size_t segment_tokens,
        int64_t now_unix, std::string * error) {
    std::vector<memory_intelligence_store::zoom_source_record> records;
    {
        sqlite_stmt sel;
        if (!sel.prepare(db,
                "SELECT id, subject, predicate, object_value, valid_from, salience, is_trauma "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_to=0 AND active_projection=1 ORDER BY id;", error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (sqlite3_step(sel.get()) == SQLITE_ROW) {
            memory_intelligence_store::zoom_source_record r;
            r.source_id = "fact:" + std::to_string(sqlite3_column_int64(sel.get(), 0));
            r.text = col_text(sel.get(), 1) + " " + col_text(sel.get(), 2) + ": " + col_text(sel.get(), 3);
            r.created_at = sqlite3_column_int64(sel.get(), 4);
            r.salience = sqlite3_column_double(sel.get(), 5);
            r.is_trauma = sqlite3_column_int(sel.get(), 6) != 0;
            records.push_back(std::move(r));
        }
    }
    {
        sqlite_stmt sel;
        if (!sel.prepare(db,
                "SELECT id, pattern_key, detail, created_at, is_trauma FROM episodic_hits "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "ORDER BY id DESC LIMIT 200;", error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (sqlite3_step(sel.get()) == SQLITE_ROW) {
            memory_intelligence_store::zoom_source_record r;
            r.source_id = "episodic:" + std::to_string(sqlite3_column_int64(sel.get(), 0));
            r.text = col_text(sel.get(), 1) + ": " + col_text(sel.get(), 2);
            r.created_at = sqlite3_column_int64(sel.get(), 3);
            r.is_trauma = sqlite3_column_int(sel.get(), 4) != 0;
            r.salience = r.is_trauma ? 2.0 : 1.0;
            records.push_back(std::move(r));
        }
    }
    return build_zoom_hierarchy_db(db, scope, records, segment_tokens, now_unix, error);
}

// Active query navigation. Caller holds the mutex. Nodes are admitted
// coarse-to-fine: a child is only admitted after its parent, and only if its
// rendered cost fits the remaining budget. Scores propagate upward so a
// matching raw record pulls its gist and segment in with it.
std::vector<zoom_node> zoom_query_db(sqlite3 * db, const memory_scope & scope,
        const std::string & query, size_t token_budget, int64_t now_unix, std::string * error) {
    std::vector<zoom_node> out;
    if (token_budget == 0) return out;

    std::vector<zoom_node> nodes;
    {
        sqlite_stmt sel;
        if (!sel.prepare(db,
                "SELECT id, profile_id, conversation_id, branch_id, level, parent_node_id, source_id, "
                "title, content, created_at, salience, access_count, active_projection, sha256 "
                "FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND active_projection=1 ORDER BY level DESC, id ASC;", error)) {
            return out;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(db)); return out; }
            zoom_node z;
            if (!read_zoom_row(sel.get(), z, error)) return out;
            nodes.push_back(std::move(z));
        }
    }
    if (nodes.empty()) return out;

    std::map<int64_t, size_t> by_id;
    for (size_t i = 0; i < nodes.size(); ++i) by_id[nodes[i].id] = i;

    std::map<std::string, std::vector<float>> embed_cache;
    std::vector<double> score(nodes.size(), 0.0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        const std::string text = nodes[i].title + " " + nodes[i].content;
        score[i] = query.empty() ? 1.0 : semantic_similarity(query, text, {}, embed_cache);
        score[i] += 0.01 * std::min(1.0, nodes[i].salience / 10.0);
    }
    // Propagate from fine to coarse: a matching raw record makes its summary
    // ancestors navigable instead of unreachable behind a non-matching parent.
    std::vector<size_t> fine_first(nodes.size());
    std::iota(fine_first.begin(), fine_first.end(), size_t(0));
    std::sort(fine_first.begin(), fine_first.end(), [&](size_t a, size_t b) {
        return static_cast<int>(nodes[a].level) < static_cast<int>(nodes[b].level);
    });
    for (const size_t idx : fine_first) {
        const auto it = by_id.find(nodes[idx].parent_node_id);
        if (it == by_id.end()) continue;
        score[it->second] = std::max(score[it->second], 0.8 * score[idx]);
    }

    std::vector<size_t> order(nodes.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (nodes[a].level != nodes[b].level) return static_cast<int>(nodes[a].level) > static_cast<int>(nodes[b].level);
        if (score[a] != score[b]) return score[a] > score[b];
        return nodes[a].id < nodes[b].id;
    });

    std::unordered_set<int64_t> admitted;
    size_t used = 0;
    for (const size_t idx : order) {
        const zoom_node & n = nodes[idx];
        if (score[idx] <= 0.0) continue;
        if (n.parent_node_id != 0 && admitted.count(n.parent_node_id) == 0) continue;
        const size_t cost = estimate_tokens(n.title + " " + n.content) + 8;
        if (used + cost > token_budget) continue;
        used += cost;
        admitted.insert(n.id);
        out.push_back(n);
    }
    for (auto & n : out) {
        bump_zoom_access_db(db, scope, n.id, now_unix, nullptr);
        n.access_count += 1;
    }
    return out;
}

} // namespace

bool memory_intelligence_store::verify_integrity(const memory_scope & scope, std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) {
        set_error(error, "store is not open");
        return false;
    }
    if (!validate_scope(scope, error)) {
        return false;
    }

    core_memory_block core;
    bool core_exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, core, core_exists, error)) {
        return false;
    }

    // Replacement snapshots are part of the same integrity boundary as the current projection.
    {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT revision_id, updated_at, before_sections_json, after_sections_json, "
                "before_sha256, after_sha256, sha256 FROM core_memory_revisions "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 ORDER BY revision_id;", error)) return false;
        bind_scope(stmt.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            const int64_t id = sqlite3_column_int64(stmt.get(), 0);
            const int64_t updated_at = sqlite3_column_int64(stmt.get(), 1);
            const std::string before_json = col_text(stmt.get(), 2);
            const std::string after_json = col_text(stmt.get(), 3);
            const std::string before_hash = col_text(stmt.get(), 4);
            const std::string after_hash = col_text(stmt.get(), 5);
            const std::string revision_hash = col_text(stmt.get(), 6);
            if (compute_core_revision_hash(scope, updated_at, before_json, after_json, before_hash, after_hash) != revision_hash) {
                set_error(error, "tamper detected in core_memory_revisions row id=" + std::to_string(id));
                return false;
            }
            try {
                if (!json::parse(before_json).is_object() || !json::parse(after_json).is_object()) {
                    set_error(error, "corrupt core_memory revision sections JSON");
                    return false;
                }
            } catch (const std::exception &) {
                set_error(error, "corrupt core_memory revision sections JSON");
                return false;
            }
        }
    }

    // Verify facts
    {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return false;
        }
        bind_scope(stmt.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            memory_fact f;
            if (!read_fact_row(stmt.get(), f, error)) {
                return false;
            }
        }
    }

    // Verify zoom_nodes
    {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, level, parent_node_id, source_id, "
                "title, content, created_at, salience, access_count, active_projection, sha256 "
                "FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return false;
        }
        bind_scope(stmt.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            zoom_node z;
            if (!read_zoom_row(stmt.get(), z, error)) {
                return false;
            }
        }
    }

    // Verify meta_plan_tasks
    {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT task_id, title, status, dependencies_json, priority, updated_at, sha256 "
                "FROM meta_plan_tasks WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return false;
        }
        bind_scope(stmt.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            meta_plan_task t;
            t.scope = scope;
            t.task_id = col_text(stmt.get(), 0);
            t.title = col_text(stmt.get(), 1);
            t.status = col_text(stmt.get(), 2);
            const std::string deps_json = col_text(stmt.get(), 3);
            t.priority = sqlite3_column_int(stmt.get(), 4);
            t.updated_at = sqlite3_column_int64(stmt.get(), 5);
            t.sha256 = col_text(stmt.get(), 6);
            if (compute_plan_hash(t, deps_json) != t.sha256) {
                set_error(error, "tamper detected in meta_plan_tasks task_id=" + t.task_id);
                return false;
            }
        }
    }

    // Verify standing_orders
    {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT id, raw_text, rule_type, target_tool, pattern, case_sensitive, sha256 "
                "FROM standing_orders WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return false;
        }
        bind_scope(stmt.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(stmt.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            standing_order o;
            o.id = sqlite3_column_int64(stmt.get(), 0);
            o.scope = scope;
            o.raw_text = col_text(stmt.get(), 1);
            o.rule_type = col_text(stmt.get(), 2);
            o.target_tool = col_text(stmt.get(), 3);
            o.pattern = col_text(stmt.get(), 4);
            o.case_sensitive = sqlite3_column_int(stmt.get(), 5) != 0;
            o.sha256 = col_text(stmt.get(), 6);
            if (compute_order_hash(o) != o.sha256) {
                set_error(error, "tamper detected in standing_orders id=" + std::to_string(o.id));
                return false;
            }
        }
    }

    return true;
}

bool memory_intelligence_store::set_core_memory_limits(
        const memory_scope & scope,
        size_t max_tokens,
        size_t max_bytes,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;
    if (max_tokens == 0 || max_bytes == 0) {
        set_error(error, "core memory limits must be positive");
        return false;
    }

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return false;

    core_memory_block block;
    bool exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, block, exists, error)) return false;
    if (block.used_tokens > max_tokens || block.used_bytes > max_bytes) {
        set_error(error, "current core memory exceeds requested limits");
        return false;
    }
    block.max_tokens = max_tokens;
    block.max_bytes = max_bytes;
    if (!save_core_block_unlocked(pimpl_->db, block, error)) return false;
    return tx.commit(error);
}

bool memory_intelligence_store::core_memory_append(
        const memory_scope & scope,
        const std::string & section,
        const std::string & text,
        std::string & error) {
    error.clear();
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { error = "store is not open"; return false; }
    if (!validate_scope(scope, &error)) return false;
    if (section.empty() || text.empty()) {
        error = "section and text must be non-empty";
        return false;
    }

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(&error)) return false;

    core_memory_block block;
    bool exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, block, exists, &error)) return false;
    const core_memory_block before = block;

    std::string & sec_val = block.sections[section];
    if (!sec_val.empty() && sec_val.back() != '\n') {
        sec_val.push_back('\n');
    }
    sec_val.append(text);

    size_t total_bytes = 0;
    size_t total_tokens = 0;
    for (const auto & kv : block.sections) {
        total_bytes += kv.second.size();
        total_tokens += estimate_tokens(kv.second);
    }
    if (total_tokens > block.max_tokens || total_bytes > block.max_bytes) {
        error = "core_memory_append rejected: exceeds core memory cap (" +
                std::to_string(total_tokens) + "/" + std::to_string(block.max_tokens) + " tokens, " +
                std::to_string(total_bytes) + "/" + std::to_string(block.max_bytes) + " bytes)";
        return false;
    }

    block.updated_at += 1;
    if (!save_core_block_unlocked(pimpl_->db, block, &error)) return false;
    if (!insert_core_revision_unlocked(pimpl_->db, scope, before, block, &error)) return false;
    return tx.commit(&error);
}

bool memory_intelligence_store::core_memory_replace(
        const memory_scope & scope,
        const std::string & old_text,
        const std::string & new_text,
        std::string & error) {
    error.clear();
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { error = "store is not open"; return false; }
    if (!validate_scope(scope, &error)) return false;
    if (old_text.empty()) {
        error = "old_text must be non-empty";
        return false;
    }

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(&error)) return false;

    core_memory_block block;
    bool exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, block, exists, &error)) return false;
    if (!exists) {
        error = "core_memory_replace failed: core memory block is empty";
        return false;
    }
    const core_memory_block before = block;

    std::string matched_section;
    size_t matched_pos = std::string::npos;
    size_t match_count = 0;

    for (const auto & kv : block.sections) {
        size_t pos = kv.second.find(old_text);
        while (pos != std::string::npos) {
            matched_section = kv.first;
            matched_pos = pos;
            ++match_count;
            pos = kv.second.find(old_text, pos + old_text.size());
        }
    }

    if (match_count == 0) {
        error = "core_memory_replace failed: old_text not found";
        return false;
    }
    if (match_count > 1) {
        error = "core_memory_replace failed: ambiguous old_text matched " + std::to_string(match_count) + " times";
        return false;
    }

    std::string & target = block.sections[matched_section];
    target.replace(matched_pos, old_text.size(), new_text);

    size_t total_bytes = 0;
    size_t total_tokens = 0;
    for (const auto & kv : block.sections) {
        total_bytes += kv.second.size();
        total_tokens += estimate_tokens(kv.second);
    }
    if (total_tokens > block.max_tokens || total_bytes > block.max_bytes) {
        error = "core_memory_replace rejected: exceeds core memory cap";
        return false;
    }

    block.updated_at += 1;
    if (!save_core_block_unlocked(pimpl_->db, block, &error)) return false;
    if (!insert_core_revision_unlocked(pimpl_->db, scope, before, block, &error)) return false;
    return tx.commit(&error);
}

core_memory_block memory_intelligence_store::get_core_memory(
        const memory_scope & scope,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    core_memory_block block;
    block.scope = scope;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return block; }
    if (!validate_scope(scope, error)) return block;
    bool exists = false;
    load_core_block_unlocked(pimpl_->db, scope, block, exists, error);
    return block;
}

std::vector<core_memory_revision> memory_intelligence_store::get_core_memory_revisions(
        const memory_scope & scope,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<core_memory_revision> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT revision_id, updated_at, before_sections_json, after_sections_json, "
            "before_sha256, after_sha256, sha256 FROM core_memory_revisions "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 ORDER BY revision_id;", error)) return out;
    bind_scope(stmt.get(), 1, scope);
    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        core_memory_revision revision;
        if (!parse_core_revision_row(stmt.get(), scope, revision, error)) {
            out.clear();
            return out;
        }
        out.push_back(std::move(revision));
    }
    return out;
}

bool memory_intelligence_store::core_memory_get_as_of(
        const memory_scope & scope,
        int64_t as_of_revision,
        core_memory_revision & out,
        std::string * error) const {
    out = core_memory_revision{};
    out.scope = scope;
    if (error) error->clear();
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;

    sqlite_stmt stmt;
    const char * sql_by_rev =
        "SELECT revision_id, updated_at, before_sections_json, after_sections_json, "
        "before_sha256, after_sha256, sha256 FROM core_memory_revisions "
        "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND revision_id <= ?4 "
        "ORDER BY revision_id DESC LIMIT 1;";
    const char * sql_latest =
        "SELECT revision_id, updated_at, before_sections_json, after_sections_json, "
        "before_sha256, after_sha256, sha256 FROM core_memory_revisions "
        "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
        "ORDER BY revision_id DESC LIMIT 1;";
    if (!stmt.prepare(pimpl_->db, as_of_revision > 0 ? sql_by_rev : sql_latest, error)) return false;
    bind_scope(stmt.get(), 1, scope);
    if (as_of_revision > 0) {
        sqlite3_bind_int64(stmt.get(), 4, as_of_revision);
    }
    const int rc = sqlite3_step(stmt.get());
    if (rc == SQLITE_DONE) {
        set_error(error, "core_memory revision not found");
        return false;
    }
    if (rc != SQLITE_ROW) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return parse_core_revision_row(stmt.get(), scope, out, error);
}

std::string memory_intelligence_store::render_tail_block(const memory_scope & scope) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) {
        return {};
    }
    std::string err;
    if (!validate_scope(scope, &err)) {
        return {};
    }
    core_memory_block block;
    bool exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, block, exists, &err) || !exists) {
        return {};
    }

    // Strictly tail-only block; never includes or mutates frozen system prefix.
    std::ostringstream oss;
    oss << "<core_memory_tail profile=\"" << scope.profile_id
        << "\" conversation=\"" << scope.conversation_id
        << "\" branch=\"" << scope.branch_id
        << "\" tokens=\"" << block.used_tokens << "/" << block.max_tokens << "\">\n";
    for (const auto & kv : block.sections) {
        if (!kv.second.empty()) {
            oss << "[" << kv.first << "]\n" << kv.second << "\n";
        }
    }
    oss << "</core_memory_tail>";
    return oss.str();
}

int64_t memory_intelligence_store::upsert_fact(
        const memory_scope & scope,
        fact_kind kind,
        const std::string & subject,
        const std::string & predicate,
        const std::string & object_value,
        double confidence,
        const std::string & source_id,
        int64_t now_unix,
        bool is_trauma,
        std::string * error) {
    return upsert_fact_bitemporal(scope, kind, subject, predicate, object_value, confidence, source_id,
            now_unix, now_unix, is_trauma, error);
}

int64_t memory_intelligence_store::upsert_fact_with_metadata(
        const memory_scope & scope,
        fact_kind kind,
        const std::string & subject,
        const std::string & predicate,
        const std::string & object_value,
        double confidence,
        const std::string & source_id,
        int64_t valid_from_unix,
        int64_t learned_at_unix,
        bool is_trauma,
        fact_provenance provenance,
        const std::string & caveat,
        double quality,
        const std::string & conflict_reason,
        bool hold_inactive,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;
    if (subject.empty() || predicate.empty() || object_value.empty()) {
        set_error(error, "subject, predicate, and object_value must be non-empty");
        return 0;
    }
    if (!std::isfinite(confidence) || confidence < 0.0 || confidence > 1.0) {
        set_error(error, "confidence must be in [0.0, 1.0]");
        return 0;
    }
    if (!std::isfinite(quality) || quality < 0.0 || quality > 1.0) {
        set_error(error, "quality must be in [0.0, 1.0]");
        return 0;
    }
    if (caveat.size() > 4096 || conflict_reason.size() > 1024) {
        set_error(error, "caveat or conflict reason exceeds its bound");
        return 0;
    }
    if (valid_from_unix <= 0 || learned_at_unix <= 0) {
        set_error(error, "valid_from_unix and learned_at_unix must be > 0");
        return 0;
    }

    const bool effective_trauma = is_trauma || (kind == fact_kind::trauma);
    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return 0;

    // Collect currently active facts on (subject, predicate) in this scope.
    std::vector<memory_fact> active_conflicts;
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND subject=?4 AND predicate=?5 AND valid_to=0;",
                error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        bind_text(sel.get(), 4, subject);
        bind_text(sel.get(), 5, predicate);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return 0; }
            memory_fact old_f;
            if (!read_fact_row(sel.get(), old_f, error)) return 0;
            active_conflicts.push_back(std::move(old_f));
        }
    }

    // Repeated extraction of the same active fact is idempotent. Preserve its
    // original valid_from/source provenance rather than manufacturing another
    // temporal version for a duplicate observation.
    const auto same_active = std::find_if(active_conflicts.begin(), active_conflicts.end(), [&](const memory_fact & f) {
        return f.kind == kind && f.object_value == object_value && f.is_trauma == effective_trauma;
    });
    if (same_active != active_conflicts.end()) {
        memory_fact updated = *same_active;
        updated.confidence = std::max(updated.confidence, confidence);
        updated.last_accessed_at = std::max(updated.last_accessed_at, learned_at_unix);
        updated.active_projection = true;
        updated.sha256 = compute_fact_hash(updated);
        if (updated.confidence != same_active->confidence ||
                updated.last_accessed_at != same_active->last_accessed_at ||
                !same_active->active_projection) {
            sqlite_stmt upd;
            if (!upd.prepare(pimpl_->db,
                    "UPDATE facts SET confidence=?1, last_accessed_at=?2, active_projection=1, sha256=?3 "
                    "WHERE id=?4 AND valid_to=0;",
                    error)) {
                return 0;
            }
            sqlite3_bind_double(upd.get(), 1, updated.confidence);
            sqlite3_bind_int64(upd.get(), 2, updated.last_accessed_at);
            bind_text(upd.get(), 3, updated.sha256);
            sqlite3_bind_int64(upd.get(), 4, updated.id);
            if (sqlite3_step(upd.get()) != SQLITE_DONE || sqlite3_changes(pimpl_->db) != 1) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return 0;
            }
        }
        if (!tx.commit(error)) return 0;
        return updated.id;
    }

    for (const auto & old_f : active_conflicts) {
        if (hold_inactive) {
            break;
        }
        if (valid_from_unix <= old_f.valid_from) {
            set_error(error, "replacement fact timestamp must be later than every active fact for this subject and predicate");
            return 0;
        }
    }

    memory_fact nf;
    nf.scope = scope;
    nf.kind = kind;
    nf.subject = subject;
    nf.predicate = predicate;
    nf.object_value = object_value;
    nf.confidence = confidence;
    nf.source_id = source_id;
    nf.learned_at = learned_at_unix;
    nf.valid_from = valid_from_unix;
    nf.valid_to = 0;
    nf.superseded_by = 0;
    nf.is_trauma = effective_trauma;
    nf.salience = effective_trauma ? 2.5 : 1.0;
    nf.access_count = 0;
    nf.last_accessed_at = learned_at_unix;
    nf.active_projection = !hold_inactive;
    nf.provenance = provenance;
    nf.caveat = caveat;
    nf.quality = quality;
    nf.conflict_reason = conflict_reason;
    nf.sha256 = compute_fact_hash(nf);

    int64_t new_id = 0;
    {
        sqlite_stmt ins;
        if (!ins.prepare(pimpl_->db,
                "INSERT INTO facts(profile_id, conversation_id, branch_id, kind, subject, predicate, "
                "object_value, confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, "
                "salience, access_count, last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12, 0, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20);",
                error)) {
            return 0;
        }
        bind_scope(ins.get(), 1, scope);
        bind_text(ins.get(), 4, to_string(nf.kind));
        bind_text(ins.get(), 5, nf.subject);
        bind_text(ins.get(), 6, nf.predicate);
        bind_text(ins.get(), 7, nf.object_value);
        sqlite3_bind_double(ins.get(), 8, nf.confidence);
        bind_text(ins.get(), 9, nf.source_id);
        sqlite3_bind_int64(ins.get(), 10, nf.valid_from);
        sqlite3_bind_int(ins.get(), 11, nf.is_trauma ? 1 : 0);
        sqlite3_bind_double(ins.get(), 12, nf.salience);
        sqlite3_bind_int64(ins.get(), 13, nf.last_accessed_at);
        sqlite3_bind_int(ins.get(), 14, nf.active_projection ? 1 : 0);
        bind_text(ins.get(), 15, nf.sha256);
        sqlite3_bind_int64(ins.get(), 16, nf.learned_at);
        sqlite3_bind_int(ins.get(), 17, static_cast<int>(nf.provenance));
        bind_text(ins.get(), 18, nf.caveat);
        sqlite3_bind_double(ins.get(), 19, nf.quality);
        bind_text(ins.get(), 20, nf.conflict_reason);

        if (sqlite3_step(ins.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
        new_id = sqlite3_last_insert_rowid(pimpl_->db);
    }

    // Close conflicting active facts by setting valid_to to the new fact's
    // valid-time boundary; learned_at independently records when it arrived.
    // A held-inactive fact is a lower-authority conflicting observation: it is
    // recorded for history but must not close the authoritative row.
    for (auto & old_f : active_conflicts) {
        if (hold_inactive) break;
        old_f.valid_to = valid_from_unix;
        old_f.superseded_by = new_id;
        old_f.sha256 = compute_fact_hash(old_f);

        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE facts SET valid_to=?1, superseded_by=?2, sha256=?3 WHERE id=?4;",
                error)) {
            return 0;
        }
        sqlite3_bind_int64(upd.get(), 1, old_f.valid_to);
        sqlite3_bind_int64(upd.get(), 2, old_f.superseded_by);
        bind_text(upd.get(), 3, old_f.sha256);
        sqlite3_bind_int64(upd.get(), 4, old_f.id);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
    }

    if (!tx.commit(error)) return 0;
    return new_id;
}

int64_t memory_intelligence_store::upsert_fact_bitemporal(
        const memory_scope & scope,
        fact_kind kind,
        const std::string & subject,
        const std::string & predicate,
        const std::string & object_value,
        double confidence,
        const std::string & source_id,
        int64_t valid_from_unix,
        int64_t learned_at_unix,
        bool is_trauma,
        std::string * error) {
    return upsert_fact_with_metadata(scope, kind, subject, predicate, object_value, confidence, source_id,
            valid_from_unix, learned_at_unix, is_trauma, fact_provenance::assistant_inferred,
            std::string(), 0.0, std::string(), false, error);
}

int64_t memory_intelligence_store::record_grounded_fact(
        const memory_scope & scope,
        const extracted_fact_candidate & candidate,
        int64_t now_unix,
        const std::function<std::vector<float>(const std::string &)> & embed,
        std::string * error) {
    if (error) error->clear();
    if (candidate.source_id.empty() || candidate.source_id.size() > 512) {
        set_error(error, "grounded fact requires a bounded source_id");
        return 0;
    }
    if (candidate.byte_end < candidate.byte_start) {
        set_error(error, "grounded fact byte range is inverted");
        return 0;
    }
    if (now_unix <= 0) {
        set_error(error, "grounded fact timestamp must be > 0");
        return 0;
    }

    // Snapshot active facts in scope. Conflict resolution is per scope and
    // happens before the write, so the more expensive semantic comparison is
    // never done while holding the store lock.
    std::vector<memory_fact> active;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
        if (!validate_scope(scope, error)) return 0;
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND valid_to=0 "
                "ORDER BY id;", error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return 0; }
            memory_fact f;
            if (!read_fact_row(sel.get(), f, error)) return 0;
            active.push_back(std::move(f));
        }
    }

    const std::string candidate_key =
            normalize_memory_text(candidate.subject) + "\n" + normalize_memory_text(candidate.predicate);
    memory_fact best;
    bool have_best = false;
    double best_similarity = 0.0;
    std::map<std::string, std::vector<float>> embed_cache;
    for (const auto & f : active) {
        const std::string key =
                normalize_memory_text(f.subject) + "\n" + normalize_memory_text(f.predicate);
        if (key != candidate_key) {
            continue;
        }
        const double sim = semantic_similarity(candidate.object_value, f.object_value, embed, embed_cache);
        if (!have_best || sim > best_similarity) {
            best = f;
            best_similarity = sim;
            have_best = true;
        }
        if (normalize_memory_text(f.object_value) == normalize_memory_text(candidate.object_value) &&
                f.kind == candidate.kind) {
            best = f;
            best_similarity = 1.0;
            have_best = true;
            break;
        }
    }

    // Duplicate observation (exact or semantic): merge into the existing row
    // instead of manufacturing a temporal version.
    if (have_best && best.kind == candidate.kind && best_similarity >= 0.90) {
        std::lock_guard<std::mutex> lock(mutex_);
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE id=?1 AND valid_to=0;", error)) {
            return 0;
        }
        sqlite3_bind_int64(sel.get(), 1, best.id);
        const int rc = sqlite3_step(sel.get());
        if (rc == SQLITE_ROW) {
            memory_fact merged;
            if (!read_fact_row(sel.get(), merged, error)) return 0;
            merged.confidence = std::max(merged.confidence, candidate.confidence);
            if (provenance_rank(candidate.provenance) < provenance_rank(merged.provenance)) {
                merged.provenance = candidate.provenance;
            }
            if (!candidate.caveat.empty() && merged.caveat.find(candidate.caveat) == std::string::npos) {
                merged.caveat = merged.caveat.empty()
                        ? candidate.caveat
                        : merged.caveat + " | " + candidate.caveat;
            }
            merged.last_accessed_at = std::max(merged.last_accessed_at, now_unix);
            merged.sha256 = compute_fact_hash(merged);
            sqlite_stmt upd;
            if (!upd.prepare(pimpl_->db,
                    "UPDATE facts SET confidence=?1, provenance=?2, caveat=?3, quality=?4, "
                    "last_accessed_at=?5, sha256=?6 WHERE id=?7 AND valid_to=0;", error)) {
                return 0;
            }
            sqlite3_bind_double(upd.get(), 1, merged.confidence);
            sqlite3_bind_int(upd.get(), 2, static_cast<int>(merged.provenance));
            bind_text(upd.get(), 3, merged.caveat);
            sqlite3_bind_double(upd.get(), 4, merged.quality);
            sqlite3_bind_int64(upd.get(), 5, merged.last_accessed_at);
            bind_text(upd.get(), 6, merged.sha256);
            sqlite3_bind_int64(upd.get(), 7, merged.id);
            if (sqlite3_step(upd.get()) != SQLITE_DONE || sqlite3_changes(pimpl_->db) != 1) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return 0;
            }
            if (!insert_fact_source_unlocked(pimpl_->db, scope, merged.id, candidate, error)) return 0;
            return merged.id;
        }
        // Target vanished between analysis and merge; fall through to insert.
    }

    // Same subject/predicate with a different object: a temporal replacement
    // only when the incoming source is at least as authoritative. Otherwise the
    // observation is preserved inactive against the authoritative row.
    if (have_best && best.kind == candidate.kind) {
        if (provenance_rank(candidate.provenance) <= provenance_rank(best.provenance)) {
            const int64_t id = upsert_fact_with_metadata(scope, candidate.kind, best.subject,
                    best.predicate, candidate.object_value, candidate.confidence, candidate.source_id,
                    std::max(now_unix, best.valid_from + 1), now_unix, candidate.is_trauma,
                    candidate.provenance, candidate.caveat, 0.0, std::string(), false, error);
            if (id <= 0) return 0;
            std::lock_guard<std::mutex> lock(mutex_);
            if (!insert_fact_source_unlocked(pimpl_->db, scope, id, candidate, error)) return 0;
            return id;
        }
        const std::string reason = "conflicts with fact " + std::to_string(best.id) +
                " (" + to_string(best.provenance) + ")";
        const int64_t id = upsert_fact_with_metadata(scope, candidate.kind, candidate.subject,
                candidate.predicate, candidate.object_value, candidate.confidence, candidate.source_id,
                now_unix, now_unix, candidate.is_trauma, candidate.provenance, candidate.caveat,
                0.0, reason, true, error);
        if (id <= 0) return 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!insert_fact_source_unlocked(pimpl_->db, scope, id, candidate, error)) return 0;
        }
        return id;
    }

    const int64_t id = upsert_fact_with_metadata(scope, candidate.kind, candidate.subject,
            candidate.predicate, candidate.object_value, candidate.confidence, candidate.source_id,
            now_unix, now_unix, candidate.is_trauma, candidate.provenance, candidate.caveat,
            0.0, std::string(), false, error);
    if (id <= 0) return 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!insert_fact_source_unlocked(pimpl_->db, scope, id, candidate, error)) return 0;
    }
    return id;
}

std::vector<fact_source> memory_intelligence_store::get_fact_sources(
        const memory_scope & scope,
        int64_t fact_id,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    std::vector<fact_source> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    if (fact_id <= 0) { set_error(error, "fact_id must be positive"); return out; }

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT fact_id, profile_id, conversation_id, branch_id, source_id, source_kind, "
            "byte_start, byte_end, quote_sha256, sha256 FROM fact_sources "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND fact_id=?4 "
            "ORDER BY byte_start, source_id;", error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    sqlite3_bind_int64(stmt.get(), 4, fact_id);
    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        fact_source fs;
        fs.fact_id = sqlite3_column_int64(stmt.get(), 0);
        fs.scope.profile_id = col_text(stmt.get(), 1);
        fs.scope.conversation_id = col_text(stmt.get(), 2);
        fs.scope.branch_id = col_text(stmt.get(), 3);
        fs.source_id = col_text(stmt.get(), 4);
        fs.source_kind = col_text(stmt.get(), 5);
        fs.byte_start = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 6));
        fs.byte_end = static_cast<size_t>(sqlite3_column_int64(stmt.get(), 7));
        fs.quote_sha256 = col_text(stmt.get(), 8);
        fs.sha256 = col_text(stmt.get(), 9);

        std::string buf = "fact_source_v1|";
        append_len_field(buf, fs.scope.profile_id);
        append_len_field(buf, fs.scope.conversation_id);
        append_len_field(buf, fs.scope.branch_id);
        append_len_field(buf, std::to_string(fs.fact_id));
        append_len_field(buf, fs.source_id);
        append_len_field(buf, fs.source_kind);
        append_len_field(buf, std::to_string(fs.byte_start));
        append_len_field(buf, std::to_string(fs.byte_end));
        append_len_field(buf, fs.quote_sha256);
        if (sha256_str(buf) != fs.sha256) {
            set_error(error, "tamper detected in fact_sources row fact_id=" + std::to_string(fs.fact_id));
            out.clear();
            return out;
        }
        out.push_back(std::move(fs));
    }
    return out;
}

std::vector<memory_fact> memory_intelligence_store::retrieve_facts(
        const memory_scope & scope,
        const std::string & query,
        size_t token_budget,
        int64_t now_unix,
        const std::function<std::vector<float>(const std::string &)> & embed,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    std::vector<memory_fact> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    if (token_budget == 0) return out;
    if (now_unix <= 0) { set_error(error, "now_unix must be > 0"); return out; }

    std::vector<memory_fact> rows;
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_to=0 AND active_projection=1 ORDER BY id;", error)) {
            return out;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return out; }
            memory_fact f;
            if (!read_fact_row(sel.get(), f, error)) return out;
            rows.push_back(std::move(f));
        }
    }

    std::map<std::string, std::vector<float>> embed_cache;
    std::vector<std::pair<size_t, double>> ranked;
    ranked.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const memory_fact & f = rows[i];
        const std::string text = f.subject + " " + f.predicate + " " + f.object_value;
        const double relevance = query.empty()
                ? 0.5
                : semantic_similarity(query, text, embed, embed_cache);
        const double authority = 1.0 - 0.15 * provenance_rank(f.provenance);
        const double age_days = std::max(0.0, static_cast<double>(now_unix - f.valid_from) / 86400.0);
        const double recency = std::exp(-age_days / 30.0);
        const double salience = std::min(3.0, std::max(0.0, f.salience));
        // 1162 - usage-weighted salience: measured quality and how often the
        // runtime actually retrieved this fact both raise its selection score.
        // Salience already rises on retrieval, so an unused fact keeps falling
        // behind while a frequently needed one is promoted toward the working
        // state - it is never removed from the archive by this weight.
        const double quality = std::min(1.0, std::max(0.0, f.quality));
        const double usage = std::min<double>(20.0, static_cast<double>(f.access_count));
        double score = authority * std::max(0.05, f.confidence) *
                (0.4 + 0.6 * relevance) * (0.6 + 0.4 * recency) *
                (0.7 + 0.3 * std::min(1.0, salience)) *
                (1.0 + 0.4 * quality) * (1.0 + 0.02 * usage);
        if (f.is_trauma) score *= 1.5;
        ranked.emplace_back(i, score);
    }
    std::sort(ranked.begin(), ranked.end(), [&](const auto & a, const auto & b) {
        if (a.second != b.second) return a.second > b.second;
        return rows[a.first].id < rows[b.first].id;
    });

    std::vector<size_t> selected;
    size_t used = 0;
    // 1184 - the trauma stream. Active high-salience incidents are injected
    // into every later prompt without an explicit query match: they are
    // discrete records, source-prioritized (tool-observed before user-asserted
    // before inferred before derived), then by salience and recency. They are
    // capped at half the budget so an incident can never crowd out all
    // ordinary context.
    {
        std::vector<size_t> trauma_order;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].is_trauma) trauma_order.push_back(i);
        }
        std::sort(trauma_order.begin(), trauma_order.end(), [&](size_t a, size_t b) {
            const memory_fact & fa = rows[a];
            const memory_fact & fb = rows[b];
            if (provenance_rank(fa.provenance) != provenance_rank(fb.provenance))
                return provenance_rank(fa.provenance) < provenance_rank(fb.provenance);
            if (fa.salience != fb.salience) return fa.salience > fb.salience;
            if (fa.valid_from != fb.valid_from) return fa.valid_from > fb.valid_from;
            return fa.id < fb.id;
        });
        const size_t trauma_reserve = token_budget / 2;
        for (const size_t idx : trauma_order) {
            const memory_fact & f = rows[idx];
            size_t cost = estimate_tokens(f.subject + " " + f.predicate + " " + f.object_value) + 8;
            if (!f.caveat.empty()) cost += estimate_tokens(f.caveat);
            if (used + cost > trauma_reserve) continue;
            used += cost;
            selected.push_back(idx);
        }
    }
    for (const auto & r : ranked) {
        const memory_fact & f = rows[r.first];
        if (f.is_trauma) continue; // already handled by the trauma stream above
        // Originals stay authoritative over derived notes: a summary that
        // restates an already-selected original is not rendered again.
        if (f.provenance == fact_provenance::derived_summary) {
            bool shadowed = false;
            for (const size_t idx : selected) {
                if (rows[idx].provenance != fact_provenance::derived_summary &&
                        semantic_similarity(f.object_value, rows[idx].object_value, embed, embed_cache) >= 0.90) {
                    shadowed = true;
                    break;
                }
            }
            if (shadowed) continue;
        }
        size_t cost = estimate_tokens(f.subject + " " + f.predicate + " " + f.object_value) + 8;
        if (!f.caveat.empty()) cost += estimate_tokens(f.caveat);
        if (used + cost > token_budget) continue;
        used += cost;
        selected.push_back(r.first);
    }

    // 1161 - active query use of the zoomable memory tree. The same query
    // that ranked facts walks the hierarchy coarse-to-fine under whatever
    // budget the facts left: the working state or a segment summary is
    // admitted first and raw records only when they fit. A scope without a
    // materialized hierarchy gets one built lazily from the store.
    std::vector<zoom_node> zoom_hint;
    {
        std::string zoom_error;
        bool has_tree = false;
        sqlite_stmt probe;
        if (probe.prepare(pimpl_->db,
                "SELECT 1 FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 LIMIT 1;",
                nullptr)) {
            bind_scope(probe.get(), 1, scope);
            has_tree = sqlite3_step(probe.get()) == SQLITE_ROW;
        }
        if (!has_tree) {
            refresh_zoom_hierarchy_db(pimpl_->db, scope, 512, now_unix, &zoom_error);
        }
        if (used < token_budget) {
            zoom_hint = zoom_query_db(pimpl_->db, scope, query, token_budget - used, now_unix, &zoom_error);
        }
    }

    for (const size_t idx : selected) {
        memory_fact f = rows[idx];
        f.access_count += 1;
        f.last_accessed_at = now_unix;
        f.salience = std::min(3.0, f.salience * 1.05 + 0.05);
        f.sha256 = compute_fact_hash(f);
        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE facts SET salience=?1, access_count=?2, last_accessed_at=?3, sha256=?4 WHERE id=?5;",
                error)) {
            return out;
        }
        sqlite3_bind_double(upd.get(), 1, f.salience);
        sqlite3_bind_int64(upd.get(), 2, f.access_count);
        sqlite3_bind_int64(upd.get(), 3, f.last_accessed_at);
        bind_text(upd.get(), 4, f.sha256);
        sqlite3_bind_int64(upd.get(), 5, f.id);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return out;
        }
        out.push_back(std::move(f));
    }

    // Zoom navigation entries are hints, not facts: id 0 marks them so the
    // update path above (which needs a real row) never sees them.
    for (const auto & z : zoom_hint) {
        memory_fact hint;
        hint.kind = fact_kind::fact;
        hint.subject = std::string("zoom[") + zoom_level_name(z.level) + "]";
        hint.predicate = "node=" + std::to_string(z.id);
        hint.object_value = z.title + ": " + z.content;
        hint.confidence = 1.0;
        hint.salience = z.salience;
        hint.access_count = z.access_count;
        hint.provenance = fact_provenance::derived_summary;
        out.push_back(std::move(hint));
    }
    return out;
}

std::string render_fact_block(const std::vector<memory_fact> & facts) {
    if (facts.empty()) {
        return {};
    }
    std::ostringstream oss;
    oss << "<memory_facts>\n";
    for (const auto & f : facts) {
        // 1161 - a zoom navigation hint names the node the model can expand
        // with the zoom_in tool instead of pretending to be a stored fact.
        if (f.id == 0 && f.subject.rfind("zoom[", 0) == 0) {
            oss << "- " << f.subject << " " << f.predicate << ": " << f.object_value
                << " (zoom_in for finer detail)\n";
            continue;
        }
        oss << "- [" << (f.is_trauma ? "trauma " : "") << to_string(f.provenance)
            << " c=" << f.confidence << "] "
            << f.subject << " " << f.predicate << " " << f.object_value;
        if (!f.caveat.empty()) {
            oss << " (caveat: " << f.caveat << ")";
        }
        oss << "\n";
    }
    oss << "</memory_facts>";
    return oss.str();
}

std::vector<memory_fact> memory_intelligence_store::archive_get_as_of(
        const memory_scope & scope,
        int64_t as_of_unix,
        const std::string & subject_filter,
        size_t limit,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    std::vector<memory_fact> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    if (as_of_unix < 0) {
        set_error(error, "as_of_unix must be non-negative");
        return out;
    }
    // Tool schemas cap external requests at 500. Internal bounded exports use
    // 1000 so they can preserve a complete memory snapshot without an unbounded
    // SQLite result.
    if (limit == 0 || limit > 1000) {
        set_error(error, "temporal fact query limit must be between 1 and 1000");
        return out;
    }

    sqlite_stmt stmt;
    const char * sql_all =
        "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
        "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
        "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
        "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
        "AND valid_from <= ?4 AND (valid_to = 0 OR valid_to > ?4) "
        "ORDER BY valid_from DESC, id DESC LIMIT ?5;";
    const char * sql_subj =
        "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
        "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
        "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
        "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
        "AND valid_from <= ?4 AND (valid_to = 0 OR valid_to > ?4) AND subject=?5 "
        "ORDER BY valid_from DESC, id DESC LIMIT ?6;";

    if (!stmt.prepare(pimpl_->db, subject_filter.empty() ? sql_all : sql_subj, error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    sqlite3_bind_int64(stmt.get(), 4, as_of_unix);
    if (subject_filter.empty()) {
        sqlite3_bind_int64(stmt.get(), 5, static_cast<sqlite3_int64>(limit));
    } else {
        bind_text(stmt.get(), 5, subject_filter);
        sqlite3_bind_int64(stmt.get(), 6, static_cast<sqlite3_int64>(limit));
    }

    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        memory_fact f;
        if (!read_fact_row(stmt.get(), f, error)) {
            out.clear();
            return out;
        }
        out.push_back(std::move(f));
    }
    return out;
}

std::vector<memory_fact> memory_intelligence_store::get_fact_history(
        const memory_scope & scope,
        const std::string & subject,
        const std::string & predicate,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    std::vector<memory_fact> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
            "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
            "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
            "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "AND subject=?4 AND predicate=?5 ORDER BY valid_from ASC, id ASC;",
            error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    bind_text(stmt.get(), 4, subject);
    bind_text(stmt.get(), 5, predicate);

    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        memory_fact f;
        if (!read_fact_row(stmt.get(), f, error)) {
            out.clear();
            return out;
        }
        out.push_back(std::move(f));
    }
    return out;
}

size_t memory_intelligence_store::deduplicate_facts(
        const memory_scope & scope,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;

    auto normalize = [](const std::string & text) {
        std::string out;
        out.reserve(text.size());
        bool prev_space = true;
        for (unsigned char c : text) {
            if (std::isspace(c)) {
                if (!prev_space) {
                    out.push_back(' ');
                    prev_space = true;
                }
            } else {
                out.push_back(static_cast<char>(std::tolower(c)));
                prev_space = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    };

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return 0;

    std::vector<memory_fact> active;
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND valid_to=0 "
                "ORDER BY confidence DESC, valid_from ASC, id ASC;", error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return 0; }
            memory_fact f;
            if (!read_fact_row(sel.get(), f, error)) return 0;
            active.push_back(std::move(f));
        }
    }

    std::map<std::string, size_t> winners;
    std::vector<bool> winner_dirty(active.size(), false);
    size_t closed_count = 0;

    for (size_t i = 0; i < active.size(); ++i) {
        memory_fact & f = active[i];
        const std::string key = to_string(f.kind) + "\n" + normalize(f.subject) + "\n" +
                                normalize(f.predicate) + "\n" + normalize(f.object_value);
        auto it = winners.find(key);
        if (it == winners.end()) {
            winners.emplace(key, i);
            continue;
        }
        memory_fact & w = active[it->second];
        if (f.confidence > w.confidence || (f.is_trauma && !w.is_trauma)) {
            w.confidence = std::max(w.confidence, f.confidence);
            w.is_trauma = w.is_trauma || f.is_trauma;
            w.sha256 = compute_fact_hash(w);
            winner_dirty[it->second] = true;
        }
        f.valid_to = std::max<int64_t>({int64_t(1), w.valid_from, f.valid_from, f.learned_at});
        f.superseded_by = w.id;
        f.active_projection = false;
        f.sha256 = compute_fact_hash(f);

        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE facts SET valid_to=?1, superseded_by=?2, active_projection=0, sha256=?3 WHERE id=?4;",
                error)) {
            return 0;
        }
        sqlite3_bind_int64(upd.get(), 1, f.valid_to);
        sqlite3_bind_int64(upd.get(), 2, f.superseded_by);
        bind_text(upd.get(), 3, f.sha256);
        sqlite3_bind_int64(upd.get(), 4, f.id);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
        ++closed_count;
    }

    for (size_t i = 0; i < active.size(); ++i) {
        if (!winner_dirty[i]) continue;
        const memory_fact & w = active[i];
        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE facts SET confidence=?1, is_trauma=?2, sha256=?3 WHERE id=?4;", error)) {
            return 0;
        }
        sqlite3_bind_double(upd.get(), 1, w.confidence);
        sqlite3_bind_int(upd.get(), 2, w.is_trauma ? 1 : 0);
        bind_text(upd.get(), 3, w.sha256);
        sqlite3_bind_int64(upd.get(), 4, w.id);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
    }

    if (!tx.commit(error)) return 0;
    return closed_count;
}

int64_t memory_intelligence_store::add_zoom_node(
        const memory_scope & scope,
        zoom_level level,
        int64_t parent_node_id,
        const std::string & source_id,
        const std::string & title,
        const std::string & content,
        int64_t created_at,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;
    return insert_zoom_node_db(pimpl_->db, scope, level, parent_node_id, source_id,
            title, content, created_at, error);
}

int64_t memory_intelligence_store::build_zoom_hierarchy(
        const memory_scope & scope,
        const std::vector<zoom_source_record> & records,
        size_t segment_tokens,
        int64_t now_unix,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;
    return build_zoom_hierarchy_db(pimpl_->db, scope, records, segment_tokens, now_unix, error);
}

int64_t memory_intelligence_store::refresh_zoom_hierarchy(
        const memory_scope & scope,
        size_t segment_tokens,
        int64_t now_unix,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;
    return refresh_zoom_hierarchy_db(pimpl_->db, scope, segment_tokens, now_unix, error);
}

std::vector<zoom_node> memory_intelligence_store::zoom_query(
        const memory_scope & scope,
        const std::string & query,
        size_t token_budget,
        int64_t now_unix,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return {}; }
    if (!validate_scope(scope, error)) return {};
    return zoom_query_db(pimpl_->db, scope, query, token_budget, now_unix, error);
}

std::vector<zoom_node> memory_intelligence_store::zoom_in(
        const memory_scope & scope,
        int64_t node_id,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<zoom_node> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT id, profile_id, conversation_id, branch_id, level, parent_node_id, source_id, "
            "title, content, created_at, salience, access_count, active_projection, sha256 "
            "FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "AND parent_node_id=?4 ORDER BY created_at ASC, id ASC;",
            error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    sqlite3_bind_int64(stmt.get(), 4, node_id);
    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        zoom_node z;
        if (!read_zoom_row(stmt.get(), z, error)) { out.clear(); return out; }
        out.push_back(std::move(z));
    }
    return out;
}

std::vector<zoom_node> memory_intelligence_store::zoom_out(
        const memory_scope & scope,
        int64_t node_id,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<zoom_node> chain;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return chain; }
    if (!validate_scope(scope, error)) return chain;

    int64_t cur_id = node_id;
    std::unordered_set<int64_t> seen;
    for (int hop = 0; hop < 8 && cur_id != 0; ++hop) {
        if (!seen.insert(cur_id).second) {
            break;
        }
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, level, parent_node_id, source_id, "
                "title, content, created_at, salience, access_count, active_projection, sha256 "
                "FROM zoom_nodes WHERE id=?1 AND profile_id=?2 AND conversation_id=?3 AND branch_id=?4;",
                error)) {
            chain.clear();
            return chain;
        }
        sqlite3_bind_int64(stmt.get(), 1, cur_id);
        bind_scope(stmt.get(), 2, scope);
        const int rc = sqlite3_step(stmt.get());
        if (rc != SQLITE_ROW) {
            break;
        }
        zoom_node z;
        if (!read_zoom_row(stmt.get(), z, error)) {
            chain.clear();
            return chain;
        }
        if (z.id != node_id) {
            chain.push_back(z);
        }
        cur_id = z.parent_node_id;
    }
    return chain;
}

bool memory_intelligence_store::record_usage_salience(
        const memory_scope & scope,
        int64_t fact_id,
        bool retrieved,
        int64_t now_unix,
        int64_t stale_cutoff_seconds,
        double demote_threshold,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return false;

    if (fact_id > 0) {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT salience, access_count FROM facts "
                "WHERE id=?1 AND profile_id=?2 AND conversation_id=?3 AND branch_id=?4;",
                error)) {
            return false;
        }
        sqlite3_bind_int64(sel.get(), 1, fact_id);
        bind_scope(sel.get(), 2, scope);
        if (sqlite3_step(sel.get()) == SQLITE_ROW) {
            double sal = sqlite3_column_double(sel.get(), 0);
            int64_t cnt = sqlite3_column_int64(sel.get(), 1);
            if (retrieved) {
                sal = std::min(10.0, sal + 0.5);
                cnt += 1;
            } else {
                sal = std::max(0.05, sal * 0.5);
            }
            const int active_proj = (sal >= demote_threshold) ? 1 : 0;
            sqlite_stmt upd;
            if (!upd.prepare(pimpl_->db,
                    "UPDATE facts SET salience=?1, access_count=?2, last_accessed_at=?3, active_projection=?4 "
                    "WHERE id=?5 AND profile_id=?6 AND conversation_id=?7 AND branch_id=?8;",
                    error)) {
                return false;
            }
            sqlite3_bind_double(upd.get(), 1, sal);
            sqlite3_bind_int64(upd.get(), 2, cnt);
            sqlite3_bind_int64(upd.get(), 3, retrieved ? now_unix : 0);
            sqlite3_bind_int(upd.get(), 4, active_proj);
            sqlite3_bind_int64(upd.get(), 5, fact_id);
            bind_scope(upd.get(), 6, scope);
            if (sqlite3_step(upd.get()) != SQLITE_DONE) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return false;
            }
        }
    }

    // Demote stale non-trauma items out of active projection while keeping archived.
    if (stale_cutoff_seconds > 0) {
        const int64_t cutoff_ts = now_unix - stale_cutoff_seconds;
        sqlite_stmt decay;
        if (!decay.prepare(pimpl_->db,
                "UPDATE facts SET salience = salience * 0.25 "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND is_trauma=0 AND valid_to=0 AND last_accessed_at < ?4 AND id != ?5;",
                error)) {
            return false;
        }
        bind_scope(decay.get(), 1, scope);
        sqlite3_bind_int64(decay.get(), 4, cutoff_ts);
        sqlite3_bind_int64(decay.get(), 5, fact_id);
        if (sqlite3_step(decay.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return false;
        }

        sqlite_stmt demote;
        if (!demote.prepare(pimpl_->db,
                "UPDATE facts SET active_projection=0 "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND is_trauma=0 AND salience < ?4 AND id != ?5;",
                error)) {
            return false;
        }
        bind_scope(demote.get(), 1, scope);
        sqlite3_bind_double(demote.get(), 4, demote_threshold);
        sqlite3_bind_int64(demote.get(), 5, fact_id);
        if (sqlite3_step(demote.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return false;
        }
    }

    return tx.commit(error);
}

bool memory_intelligence_store::fork_timeline(
        const memory_scope & src_scope,
        const std::string & new_branch_id,
        int64_t as_of_unix,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(src_scope, error)) return false;
    memory_scope dst_scope = src_scope;
    dst_scope.branch_id = new_branch_id;
    if (!validate_scope(dst_scope, error)) return false;
    if (new_branch_id == src_scope.branch_id) {
        set_error(error, "new_branch_id must differ from source branch_id");
        return false;
    }

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return false;

    // A fork is a one-time branch creation operation. Overwriting a populated
    // target would silently mix two histories (and duplicate temporal facts),
    // so reject it before copying anything. The immediate transaction makes
    // the check atomic with the inserts below, including when another SQLite
    // connection is using this database.
    static const char * target_scope_tables[] = {
        "core_memory", "core_memory_revisions", "facts", "zoom_nodes", "episodic_hits",
        "meta_plan_tasks", "dream_snapshots", "secret_vault",
        "taint_records", "standing_orders"
    };
    for (const char * table : target_scope_tables) {
        const std::string query = "SELECT 1 FROM " + std::string(table) +
                " WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 LIMIT 1;";
        sqlite_stmt existing;
        if (!existing.prepare(pimpl_->db, query.c_str(), error)) return false;
        bind_scope(existing.get(), 1, dst_scope);
        const int rc = sqlite3_step(existing.get());
        if (rc == SQLITE_ROW) {
            set_error(error, "fork_timeline rejected: target branch already contains memory data");
            return false;
        }
        if (rc != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return false;
        }
    }

    // 1. Copy core memory
    core_memory_block core;
    bool core_exists = false;
    if (!load_core_block_unlocked(pimpl_->db, src_scope, core, core_exists, error)) return false;
    if (core_exists) {
        core.scope = dst_scope;
        if (!save_core_block_unlocked(pimpl_->db, core, error)) return false;
    }

    // 2. Copy facts valid as_of_unix
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_from <= ?4 AND (valid_to = 0 OR valid_to > ?4);",
                error)) {
            return false;
        }
        bind_scope(sel.get(), 1, src_scope);
        sqlite3_bind_int64(sel.get(), 4, as_of_unix);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            memory_fact f;
            if (!read_fact_row(sel.get(), f, error)) return false;
            f.scope = dst_scope;
            f.valid_to = 0;
            f.superseded_by = 0;
            f.sha256 = compute_fact_hash(f);

            sqlite_stmt ins;
            if (!ins.prepare(pimpl_->db,
                    "INSERT INTO facts(profile_id, conversation_id, branch_id, kind, subject, predicate, "
                    "object_value, confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, "
                    "salience, access_count, last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason) "
                    "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, 0, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21);",
                    error)) {
                return false;
            }
            bind_scope(ins.get(), 1, dst_scope);
            bind_text(ins.get(), 4, to_string(f.kind));
            bind_text(ins.get(), 5, f.subject);
            bind_text(ins.get(), 6, f.predicate);
            bind_text(ins.get(), 7, f.object_value);
            sqlite3_bind_double(ins.get(), 8, f.confidence);
            bind_text(ins.get(), 9, f.source_id);
            sqlite3_bind_int64(ins.get(), 10, f.valid_from);
            sqlite3_bind_int(ins.get(), 11, f.is_trauma ? 1 : 0);
            sqlite3_bind_double(ins.get(), 12, f.salience);
            sqlite3_bind_int64(ins.get(), 13, f.access_count);
            sqlite3_bind_int64(ins.get(), 14, f.last_accessed_at);
            sqlite3_bind_int(ins.get(), 15, f.active_projection ? 1 : 0);
            bind_text(ins.get(), 16, f.sha256);
            sqlite3_bind_int64(ins.get(), 17, f.learned_at);
            sqlite3_bind_int(ins.get(), 18, static_cast<int>(f.provenance));
            bind_text(ins.get(), 19, f.caveat);
            sqlite3_bind_double(ins.get(), 20, f.quality);
            bind_text(ins.get(), 21, f.conflict_reason);
            if (sqlite3_step(ins.get()) != SQLITE_DONE) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return false;
            }
        }
    }

    // 3. Copy zoom nodes top-down (level DESC, id ASC) preserving parent mapping.
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, level, parent_node_id, source_id, "
                "title, content, created_at, salience, access_count, active_projection, sha256 "
                "FROM zoom_nodes WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND created_at <= ?4 ORDER BY level DESC, id ASC;",
                error)) {
            return false;
        }
        bind_scope(sel.get(), 1, src_scope);
        sqlite3_bind_int64(sel.get(), 4, as_of_unix);
        std::unordered_map<int64_t, int64_t> id_map;
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            zoom_node z;
            if (!read_zoom_row(sel.get(), z, error)) return false;
            const int64_t old_id = z.id;
            z.scope = dst_scope;
            if (z.parent_node_id != 0 && id_map.count(z.parent_node_id)) {
                z.parent_node_id = id_map[z.parent_node_id];
            } else {
                z.parent_node_id = 0;
            }
            z.sha256 = compute_zoom_hash(z);

            sqlite_stmt ins;
            if (!ins.prepare(pimpl_->db,
                    "INSERT INTO zoom_nodes(profile_id, conversation_id, branch_id, level, parent_node_id, "
                    "source_id, title, content, created_at, salience, access_count, active_projection, sha256) "
                    "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13);",
                    error)) {
                return false;
            }
            bind_scope(ins.get(), 1, dst_scope);
            sqlite3_bind_int(ins.get(), 4, static_cast<int>(z.level));
            sqlite3_bind_int64(ins.get(), 5, z.parent_node_id);
            bind_text(ins.get(), 6, z.source_id);
            bind_text(ins.get(), 7, z.title);
            bind_text(ins.get(), 8, z.content);
            sqlite3_bind_int64(ins.get(), 9, z.created_at);
            sqlite3_bind_double(ins.get(), 10, z.salience);
            sqlite3_bind_int64(ins.get(), 11, z.access_count);
            sqlite3_bind_int(ins.get(), 12, z.active_projection ? 1 : 0);
            bind_text(ins.get(), 13, z.sha256);
            if (sqlite3_step(ins.get()) != SQLITE_DONE) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return false;
            }
            id_map[old_id] = sqlite3_last_insert_rowid(pimpl_->db);
        }
    }

    // 4. Copy standing orders & meta_plan_tasks
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT raw_text, rule_type, target_tool, pattern, case_sensitive "
                "FROM standing_orders WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;",
                error)) {
            return false;
        }
        bind_scope(sel.get(), 1, src_scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return false; }
            standing_order o;
            o.scope = dst_scope;
            o.raw_text = col_text(sel.get(), 0);
            o.rule_type = col_text(sel.get(), 1);
            o.target_tool = col_text(sel.get(), 2);
            o.pattern = col_text(sel.get(), 3);
            o.case_sensitive = sqlite3_column_int(sel.get(), 4) != 0;
            o.sha256 = compute_order_hash(o);

            sqlite_stmt ins;
            if (!ins.prepare(pimpl_->db,
                    "INSERT INTO standing_orders(profile_id, conversation_id, branch_id, raw_text, "
                    "rule_type, target_tool, pattern, case_sensitive, sha256) "
                    "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
                    error)) {
                return false;
            }
            bind_scope(ins.get(), 1, dst_scope);
            bind_text(ins.get(), 4, o.raw_text);
            bind_text(ins.get(), 5, o.rule_type);
            bind_text(ins.get(), 6, o.target_tool);
            bind_text(ins.get(), 7, o.pattern);
            sqlite3_bind_int(ins.get(), 8, o.case_sensitive ? 1 : 0);
            bind_text(ins.get(), 9, o.sha256);
            if (sqlite3_step(ins.get()) != SQLITE_DONE) {
                set_error(error, sqlite3_errmsg(pimpl_->db));
                return false;
            }
        }
    }

    return tx.commit(error);
}

bool memory_intelligence_store::record_episodic_hit(
        const memory_scope & scope,
        const std::string & pattern_key,
        const std::string & detail,
        int64_t now_unix,
        bool is_trauma,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;
    if (pattern_key.empty()) { set_error(error, "pattern_key must be non-empty"); return false; }

    std::string buf = "hit_v1|";
    append_len_field(buf, scope.profile_id);
    append_len_field(buf, scope.conversation_id);
    append_len_field(buf, scope.branch_id);
    append_len_field(buf, pattern_key);
    append_len_field(buf, detail);
    append_len_field(buf, std::to_string(now_unix));
    append_len_field(buf, is_trauma ? "1" : "0");
    const std::string hash = sha256_str(buf);

    sqlite_stmt ins;
    if (!ins.prepare(pimpl_->db,
            "INSERT INTO episodic_hits(profile_id, conversation_id, branch_id, pattern_key, detail, "
            "created_at, is_trauma, consolidated, sha256) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8);",
            error)) {
        return false;
    }
    bind_scope(ins.get(), 1, scope);
    bind_text(ins.get(), 4, pattern_key);
    bind_text(ins.get(), 5, detail);
    sqlite3_bind_int64(ins.get(), 6, now_unix);
    sqlite3_bind_int(ins.get(), 7, is_trauma ? 1 : 0);
    bind_text(ins.get(), 8, hash);
    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return true;
}

dream_consolidation_report memory_intelligence_store::run_idle_dreaming(
        const memory_scope & scope,
        int64_t now_unix,
        int min_pattern_hits,
        std::string * error,
        const std::function<std::vector<float>(const std::string &)> & embed,
        const std::function<std::string(const std::string &, size_t)> & generate) {
    dream_consolidation_report report;
    std::vector<std::tuple<std::string, std::string, bool>> hits_to_process;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return report; }
        if (!validate_scope(scope, error)) return report;
        if (min_pattern_hits < 1) min_pattern_hits = 1;

        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT pattern_key, detail, is_trauma FROM episodic_hits "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND consolidated=0 "
                "ORDER BY id ASC;",
                error)) {
            return report;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return report; }
            hits_to_process.emplace_back(col_text(sel.get(), 0), col_text(sel.get(), 1), sqlite3_column_int(sel.get(), 2) != 0);
        }
    }

    report.consolidated_hits = static_cast<int64_t>(hits_to_process.size());
    std::map<std::string, std::vector<std::string>> grouped;
    std::vector<std::pair<std::string, std::string>> traumas;

    for (const auto & h : hits_to_process) {
        const auto & key = std::get<0>(h);
        const auto & detail = std::get<1>(h);
        const bool is_trauma = std::get<2>(h);
        grouped[key].push_back(detail);
        if (is_trauma) {
            traumas.emplace_back(key, detail);
        }
    }

    std::map<std::string, std::vector<float>> embed_cache;
    auto record_decision = [&](const std::string & key, bool promoted,
                               const std::string & reason, double quality) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pimpl_->db == nullptr) return;
        std::string buf = "promotion_v1|";
        append_len_field(buf, scope.profile_id);
        append_len_field(buf, scope.conversation_id);
        append_len_field(buf, scope.branch_id);
        append_len_field(buf, key);
        append_len_field(buf, promoted ? "1" : "0");
        append_len_field(buf, reason);
        char quality_buf[64];
        std::snprintf(quality_buf, sizeof(quality_buf), "%.6f", quality);
        append_len_field(buf, quality_buf);
        append_len_field(buf, std::to_string(now_unix));

        sqlite_stmt ins;
        if (!ins.prepare(pimpl_->db,
                "INSERT INTO promotion_decisions(profile_id, conversation_id, branch_id, pattern_key, "
                "promoted, reason, quality, created_at, sha256) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
                nullptr)) {
            return;
        }
        bind_scope(ins.get(), 1, scope);
        bind_text(ins.get(), 4, key);
        sqlite3_bind_int(ins.get(), 5, promoted ? 1 : 0);
        bind_text(ins.get(), 6, reason);
        sqlite3_bind_double(ins.get(), 7, quality);
        sqlite3_bind_int64(ins.get(), 8, now_unix);
        bind_text(ins.get(), 9, sha256_str(buf));
        sqlite3_step(ins.get());
    };

    for (const auto & kv : grouped) {
        const auto & key = kv.first;
        const auto & details = kv.second;
        if (static_cast<int>(details.size()) < min_pattern_hits) {
            record_decision(key, false, "insufficient_hits", 0.0);
            continue;
        }

        // Quality gate: repetition strength, source-detail diversity,
        // consistency between observations, and a grounded summary. A pattern
        // that contradicts an already-active assertion is never promoted.
        double consistency = 1.0;
        if (details.size() > 1) {
            double sum = 0.0;
            size_t pairs = 0;
            for (size_t i = 0; i < details.size(); ++i) {
                for (size_t j = i + 1; j < details.size(); ++j) {
                    sum += semantic_similarity(details[i], details[j], embed, embed_cache);
                    ++pairs;
                }
            }
            consistency = pairs == 0 ? 1.0 : sum / static_cast<double>(pairs);
        }
        std::unordered_set<std::string> distinct;
        for (const auto & d : details) distinct.insert(normalize_memory_text(d));
        const double diversity = static_cast<double>(distinct.size()) / static_cast<double>(details.size());
        const double hits_factor = std::min(1.0, static_cast<double>(details.size()) /
                static_cast<double>(min_pattern_hits));

        std::string summary;
        if (generate) {
            std::string prompt = "Summarize these repeated observations into one durable fact sentence. "
                    "Reply with the sentence only.\nObservations:\n";
            for (const auto & d : details) prompt += "- " + d + "\n";
            try {
                summary = trim_ascii(generate(prompt, 64));
            } catch (...) {
                summary.clear();
            }
        }
        if (summary.empty() || token_jaccard(summary, [&] {
                std::string joined;
                for (const auto & d : details) joined += d + " ";
                return joined;
            }()) < 0.4) {
            summary = details.back() + " (observed " + std::to_string(details.size()) + "x)";
        }

        bool contradicted = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            sqlite_stmt sel;
            if (sel.prepare(pimpl_->db,
                    "SELECT object_value FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND "
                    "branch_id=?3 AND subject='unimem_pattern' AND predicate=?4 AND valid_to=0 AND "
                    "active_projection=1;", nullptr)) {
                bind_scope(sel.get(), 1, scope);
                bind_text(sel.get(), 4, key);
                while (sqlite3_step(sel.get()) == SQLITE_ROW) {
                    if (semantic_similarity(summary, col_text(sel.get(), 0), embed, embed_cache) < 0.5) {
                        contradicted = true;
                    }
                }
            }
        }

        std::string joined;
        for (const auto & d : details) joined += d + " ";
        const double grounding = token_jaccard(summary, joined);
        const double quality = contradicted ? 0.0 :
                0.4 * hits_factor + 0.2 * diversity + 0.25 * consistency + 0.15 * grounding;

        if (contradicted) {
            record_decision(key, false, "contradicts_active_fact", quality);
            continue;
        }
        if (quality < 0.60 || consistency < 0.75) {
            record_decision(key, false, "below_quality_gate", quality);
            continue;
        }

        if (upsert_fact_with_metadata(scope, fact_kind::fact, "unimem_pattern", key, summary,
                0.92, "dream_consolidator", now_unix, now_unix, false,
                fact_provenance::derived_summary, std::string(), quality, std::string(), false, error) > 0) {
            ++report.promoted_patterns;
            report.extracted_patterns.push_back(key);
            record_decision(key, true, "promoted", quality);
        } else {
            record_decision(key, false, "store_error", quality);
        }
    }

    for (const auto & tr : traumas) {
        if (upsert_fact_with_metadata(scope, fact_kind::trauma, "trauma_guard", tr.first, tr.second,
                1.0, "dream_trauma_promoter", now_unix, now_unix, true,
                fact_provenance::derived_summary, std::string(), 1.0, std::string(), false, error) > 0) {
            ++report.promoted_traumas;
            record_decision(tr.first, true, "trauma_guard", 1.0);
        }
    }

    // 1161 - keep the zoomable memory hierarchy current with the consolidated
    // store so the next query can navigate it. A hierarchy failure is reported
    // through its own error string and never fails the dream report.
    {
        std::string zoom_error;
        refresh_zoom_hierarchy(scope, 512, now_unix, &zoom_error);
    }

    // Mark hits consolidated, compute CoreMemory snapshot digest, update MetaPlan snapshot.
    std::lock_guard<std::mutex> lock(mutex_);
    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return report;

    {
        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE episodic_hits SET consolidated=1 "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND consolidated=0;",
                error)) {
            return report;
        }
        bind_scope(upd.get(), 1, scope);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return report;
        }
    }

    core_memory_block core;
    bool core_exists = false;
    if (!load_core_block_unlocked(pimpl_->db, scope, core, core_exists, error)) {
        return report;
    }

    std::string digest_input = core.sha256 + "|" + std::to_string(now_unix) + "|" +
                               std::to_string(report.promoted_patterns) + "|" +
                               std::to_string(report.promoted_traumas);
    for (const auto & p : report.extracted_patterns) {
        digest_input += "|" + p;
    }
    report.core_snapshot_digest = sha256_str(digest_input);

    {
        sqlite_stmt ins;
        if (!ins.prepare(pimpl_->db,
                "INSERT INTO dream_snapshots(profile_id, conversation_id, branch_id, created_at, digest, "
                "consolidated_hits, promoted_patterns, promoted_traumas, sha256) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
                error)) {
            return report;
        }
        bind_scope(ins.get(), 1, scope);
        sqlite3_bind_int64(ins.get(), 4, now_unix);
        bind_text(ins.get(), 5, report.core_snapshot_digest);
        sqlite3_bind_int64(ins.get(), 6, report.consolidated_hits);
        sqlite3_bind_int64(ins.get(), 7, report.promoted_patterns);
        sqlite3_bind_int64(ins.get(), 8, report.promoted_traumas);
        bind_text(ins.get(), 9, sha256_str("snap|" + report.core_snapshot_digest));
        if (sqlite3_step(ins.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return report;
        }
    }

    tx.commit(error);
    return report;
}

self_quiz_report memory_intelligence_store::run_self_quiz(
        const memory_scope & scope, int64_t now_unix, size_t max_items,
        const std::function<std::string(const std::string &)> & answer,
        const std::function<std::vector<float>(const std::string &)> & embed, std::string * error) {
    std::function<self_quiz_answer(const self_quiz_request &)> legacy;
    if (answer) legacy = [&answer](const self_quiz_request & request) {
        self_quiz_answer result;
        result.available = true;
        result.answer = answer(request.question);
        return result;
    };
    return run_self_quiz_impl(scope, now_unix, max_items, legacy, embed, true, error);
}

self_quiz_report memory_intelligence_store::run_self_quiz_verified(
        const memory_scope & scope, int64_t now_unix, size_t max_items,
        const std::function<self_quiz_answer(const self_quiz_request &)> & answer,
        const std::function<std::vector<float>(const std::string &)> & embed, std::string * error) {
    return run_self_quiz_impl(scope, now_unix, max_items, answer, embed, false, error);
}

self_quiz_report memory_intelligence_store::run_self_quiz_impl(
        const memory_scope & scope, int64_t now_unix, size_t max_items,
        const std::function<self_quiz_answer(const self_quiz_request &)> & answer,
        const std::function<std::vector<float>(const std::string &)> & embed,
        bool legacy_diagnostics, std::string * error) {
    self_quiz_report report;
    if (error) error->clear();
    if (!validate_scope(scope, error)) return report;
    if (now_unix <= 0) { set_error(error, "now_unix must be > 0"); return report; }
    if (max_items == 0) return report;
    max_items = std::min<size_t>(64, max_items);
    struct quiz_row {
        bool present = false;
        int64_t id = 0, attempts = 0, correct = 0, updated = 0;
        std::string question, expected, last_answer, sha256;
        double score = 0.0;
    };
    struct snapshot { memory_fact fact; quiz_row quiz; std::string fact_state; };
    const auto fact_state = [](const memory_fact & f) {
        return json::array({f.id, f.scope.profile_id, f.scope.conversation_id, f.scope.branch_id,
            to_string(f.kind), f.subject, f.predicate, f.object_value, f.confidence, f.source_id,
            f.learned_at, f.valid_from, f.valid_to, f.superseded_by, f.is_trauma, f.salience,
            f.access_count, f.last_accessed_at, f.active_projection, to_string(f.provenance),
            f.caveat, f.quality, f.conflict_reason, f.sha256}).dump();
    };
    const auto quiz_state = [](const quiz_row & q) {
        return q.present ? json::array({q.id, q.question, q.expected, q.attempts, q.correct,
                q.last_answer, q.score, q.updated, q.sha256}).dump() : std::string("absent");
    };
    const auto quiz_hash = [&](int64_t fact_id, const quiz_row & q) {
        std::string bytes = "quiz_v1|";
        for (const auto & value : {scope.profile_id, scope.conversation_id, scope.branch_id,
                std::to_string(fact_id), q.question, q.expected, std::to_string(q.attempts),
                std::to_string(q.correct), q.last_answer}) append_len_field(bytes, value);
        char score[64];
        std::snprintf(score, sizeof(score), "%.6f", q.score);
        append_len_field(bytes, score);
        append_len_field(bytes, std::to_string(q.updated));
        return sha256_str(bytes);
    };
    const auto read_quiz = [&](sqlite3 * db, int64_t fact_id, quiz_row & q) {
        q = {};
        sqlite_stmt select;
        if (!select.prepare(db, "SELECT id,question,expected,attempts,correct,last_answer,last_score,updated_at,sha256 "
                "FROM self_quiz_items WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND fact_id=?4;", error)) return false;
        bind_scope(select.get(), 1, scope);
        sqlite3_bind_int64(select.get(), 4, fact_id);
        const int rc = sqlite3_step(select.get());
        if (rc == SQLITE_DONE) return true;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(db)); return false; }
        q.present = true;
        q.id = sqlite3_column_int64(select.get(), 0);
        q.question = col_text(select.get(), 1); q.expected = col_text(select.get(), 2);
        q.attempts = sqlite3_column_int64(select.get(), 3); q.correct = sqlite3_column_int64(select.get(), 4);
        q.last_answer = col_text(select.get(), 5); q.score = sqlite3_column_double(select.get(), 6);
        q.updated = sqlite3_column_int64(select.get(), 7); q.sha256 = col_text(select.get(), 8);
        if (sqlite3_column_type(select.get(), 3) != SQLITE_INTEGER || sqlite3_column_type(select.get(), 4) != SQLITE_INTEGER ||
                sqlite3_column_type(select.get(), 7) != SQLITE_INTEGER || q.id <= 0 || q.attempts < 0 ||
                q.correct < 0 || q.correct > q.attempts || q.updated < 0 || !std::isfinite(q.score) ||
                q.score < 0 || q.score > 1 || quiz_hash(fact_id, q) != q.sha256) {
            set_error(error, "tamper detected in self_quiz_items fact_id=" + std::to_string(fact_id));
            return false;
        }
        return true;
    };
    const char * fact_columns = "SELECT id,profile_id,conversation_id,branch_id,kind,subject,predicate,object_value,"
        "confidence,source_id,valid_from,valid_to,superseded_by,is_trauma,salience,access_count,last_accessed_at,"
        "active_projection,sha256,learned_at,provenance,caveat,quality,conflict_reason FROM facts ";
    std::vector<snapshot> work;
    std::string database;
    sqlite3 * original_db = nullptr;
    try {
        // No prepared statement, transaction or store lock survives this block.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pimpl_->db) { set_error(error, "store is not open"); return report; }
            original_db = pimpl_->db;
            const char * name = sqlite3_db_filename(original_db, "main");
            database = name ? name : "";
            sqlite_stmt select;
            const std::string sql = std::string(fact_columns) + "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_to=0 AND active_projection=1 ORDER BY quality ASC,id ASC LIMIT ?4;";
            if (!select.prepare(original_db, sql.c_str(), error)) return report;
            bind_scope(select.get(), 1, scope);
            sqlite3_bind_int64(select.get(), 4, int64_t(max_items));
            for (;;) {
                const int rc = sqlite3_step(select.get());
                if (rc == SQLITE_DONE) break;
                if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(original_db)); return report; }
                ++report.items;
                snapshot item;
                if (!read_fact_row(select.get(), item.fact, error) || !std::isfinite(item.fact.quality) ||
                        item.fact.quality < 0 || item.fact.quality > 1 || !read_quiz(original_db, item.fact.id, item.quiz)) {
                    ++report.corrupt;
                    if (!error || error->empty()) set_error(error, "invalid self-quiz fact quality");
                    return report;
                }
                item.fact_state = fact_state(item.fact);
                work.push_back(std::move(item));
            }
        }
        std::map<std::string, std::vector<float>> vectors;
        for (const auto & item : work) {
            const auto & f = item.fact;
            self_quiz_outcome outcome;
            outcome.fact_id = f.id; outcome.fact_sha256 = f.sha256; outcome.source_id = f.source_id;
            const auto unavailable = [&](const std::string & reason) {
                ++report.unavailable; outcome.state = "unavailable"; outcome.reason = reason;
                report.outcomes.push_back(outcome);
            };
            const std::string question = "What is " + f.subject + " " + f.predicate + "?";
            if (item.quiz.present && (item.quiz.question != question || item.quiz.expected != f.object_value || item.quiz.updated > now_unix)) {
                ++report.stale; outcome.state = "stale"; outcome.reason = "quiz criterion or timestamp differs";
                report.outcomes.push_back(outcome); continue;
            }
            if (!answer || (legacy_diagnostics && !f.caveat.empty())) {
                unavailable(legacy_diagnostics && !f.caveat.empty() ? "legacy answer cannot verify a caveat" : "answer backend unavailable");
                continue;
            }
            self_quiz_answer response;
            ++report.attempted;
            try { response = answer({f, question}); }
            catch (...) { unavailable("answer backend threw"); continue; }
            if (!response.available || !response.failure_reason.empty() || trim_ascii(response.answer).empty() ||
                    response.answer.size() > 65536 || response.caveat.size() > 65536) {
                unavailable(response.failure_reason.empty() ? "answer backend unavailable, empty or oversized" : response.failure_reason);
                continue;
            }
            const auto hex64 = [](const std::string & value) {
                return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
            };
            const auto evidence_contains = [](const std::string & bytes, const std::string & value) {
                if (value.empty()) return true;
                const auto word = [](unsigned char c) { return std::isalnum(c) || c >= 128 || c == '_' || c == '-' ||
                    c == '/' || c == '\\' || c == '@' || c == ':' || c == '+' || c == '%'; };
                size_t at = 0;
                while ((at = bytes.find(value, at)) != std::string::npos) {
                    const size_t end = at + value.size();
                    const bool left = at > 0 && (word(static_cast<unsigned char>(bytes[at-1])) ||
                        ((bytes[at-1] == '.' || bytes[at-1] == ',') && at > 1 && word(static_cast<unsigned char>(bytes[at-2]))));
                    const bool right = end < bytes.size() && (word(static_cast<unsigned char>(bytes[end])) ||
                        ((bytes[end] == '.' || bytes[end] == ',') && end+1 < bytes.size() && word(static_cast<unsigned char>(bytes[end+1]))));
                    if (!left && !right) return true;
                    ++at;
                }
                return false;
            };
            if (!legacy_diagnostics && (!response.evidence_verified || f.source_id.empty() || response.source_id != f.source_id ||
                    response.evidence.empty() || response.evidence.size() > 1024*1024 || !hex64(response.evidence_sha256) ||
                    !hex64(response.source_sha256) || sha256_str(response.evidence) != response.evidence_sha256 ||
                    !evidence_contains(response.evidence, f.object_value) || !evidence_contains(response.evidence, f.caveat))) {
                unavailable("archive evidence does not verify the exact fact and caveat"); continue;
            }
            outcome.verified_evidence = !legacy_diagnostics;
            outcome.evidence_sha256 = legacy_diagnostics ? "" : response.evidence_sha256;
            outcome.source_sha256 = legacy_diagnostics ? "" : response.source_sha256;
            double score = trim_ascii(response.answer) == trim_ascii(f.object_value) &&
                    trim_ascii(response.caveat) == trim_ascii(f.caveat) ? 1.0 : 0.0;
            bool semantic = false;
            if (!legacy_diagnostics && response.allow_semantic && f.caveat.empty() && trim_ascii(response.caveat).empty() &&
                    f.kind == fact_kind::fact && score == 0.0) {
                // Semantic scoring is explicit and conservative: identifiers,
                // quantities and qualifiers must never be rescued by cosine.
                const auto prose = [](const std::string & text, size_t minimum_words) {
                    static const std::unordered_set<std::string> exact_words = {"not","no","never","only","unless","except","without","until","if",
                        "zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve","thirteen",
                        "fourteen","fifteen","sixteen","seventeen","eighteen","nineteen","twenty","thirty","forty","fifty","sixty",
                        "seventy","eighty","ninety","hundred","thousand","million","billion","trillion","first","second","third",
                        "fourth","fifth","sixth","seventh","eighth","ninth","tenth","half","quarter","twice","double","triple","percent",
                        "may","might","could","should","must","always","when","while","true","false",
                        "id","identifier","serial","code","version","address","port","pin","path","hash","checksum","number","limit",
                        "amount","date","time","name","key","token","password","passphrase","secret","url","uri","endpoint"};
                    std::istringstream input(text);
                    std::string word; size_t count = 0;
                    while (input >> word) {
                        ++count;
                        if (exact_words.count(to_lower_ascii(word))) return false;
                        if (word.size() > 1 && std::all_of(word.begin(), word.end(), [](unsigned char c) { return c >= 'A' && c <= 'Z'; })) return false;
                        for (unsigned char c : word) if (!std::isalpha(c)) return false;
                    }
                    return count >= minimum_words;
                };
                semantic = prose(f.object_value,4) && prose(response.answer,4) && prose(f.predicate,0);
                if (semantic) {
                    if (!embed) { unavailable("semantic backend unavailable"); continue; }
                    const auto vector_for = [&](const std::string & text) -> const std::vector<float> & {
                        const auto found = vectors.find(text);
                        if (found != vectors.end()) return found->second;
                        return vectors.emplace(text, embed(text)).first->second;
                    };
                    try {
                        const auto & a = vector_for(response.answer); const auto & b = vector_for(f.object_value);
                        const auto valid = [](const std::vector<float> & value) {
                            return !value.empty() && value.size() <= 65536 && std::all_of(value.begin(), value.end(),
                                [](float x) { return std::isfinite(x); }) && std::any_of(value.begin(), value.end(), [](float x) { return x != 0; });
                        };
                        if (!valid(a) || !valid(b) || a.size() != b.size()) { unavailable("semantic backend returned invalid vectors"); continue; }
                        score = std::clamp(cosine_similarity(a,b), 0.0, 1.0);
                        if (!std::isfinite(score)) { unavailable("semantic backend returned invalid similarity"); continue; }
                    } catch (...) { unavailable("semantic backend threw"); continue; }
                }
            }
            const bool passed = score >= 0.75;
            // Re-enter the store only after retrieval, generation and embedding.
            std::lock_guard<std::mutex> lock(mutex_);
            const char * current_name = pimpl_->db ? sqlite3_db_filename(pimpl_->db, "main") : nullptr;
            if (!pimpl_->db || pimpl_->db != original_db || database != (current_name ? current_name : "")) {
                ++report.stale; outcome.state = "stale"; outcome.reason = "store changed during quiz";
                report.outcomes.push_back(outcome); continue;
            }
            sqlite_tx tx(pimpl_->db);
            if (!tx.begin(error)) return report;
            memory_fact current;
            sqlite_stmt select;
            const std::string sql = std::string(fact_columns) + "WHERE id=?1 AND profile_id=?2 AND conversation_id=?3 AND branch_id=?4;";
            if (!select.prepare(pimpl_->db, sql.c_str(), error)) return report;
            sqlite3_bind_int64(select.get(), 1, f.id); bind_scope(select.get(), 2, scope);
            const int rc = sqlite3_step(select.get());
            if (rc != SQLITE_ROW && rc != SQLITE_DONE) { set_error(error, sqlite3_errmsg(pimpl_->db)); return report; }
            quiz_row current_quiz;
            if ((rc == SQLITE_ROW && !read_fact_row(select.get(), current, error)) || !read_quiz(pimpl_->db, f.id, current_quiz)) {
                ++report.corrupt; outcome.state = "corrupt"; outcome.reason = error ? *error : "corrupt quiz state";
                report.outcomes.push_back(outcome); return report;
            }
            if (rc != SQLITE_ROW || fact_state(current) != item.fact_state || quiz_state(current_quiz) != quiz_state(item.quiz)) {
                ++report.stale; outcome.state = "stale"; outcome.reason = "fact or quiz row changed during callback";
                report.outcomes.push_back(outcome); continue;
            }
            if (current_quiz.attempts == std::numeric_limits<int64_t>::max()) {
                ++report.corrupt; set_error(error, "self-quiz attempt counter overflow"); return report;
            }
            quiz_row next = current_quiz;
            next.question = question; next.expected = f.object_value; next.updated = now_unix;
            ++next.attempts; if (passed) ++next.correct; next.score = score;
            next.last_answer = json{{"schema","self_quiz_answer_v2"},{"answer",response.answer},{"caveat",response.caveat},
                {"verified_evidence",!legacy_diagnostics},{"fact_sha256",f.sha256},{"source_id",f.source_id},
                {"source_sha256",outcome.source_sha256},{"evidence_sha256",outcome.evidence_sha256},
                {"grading",semantic ? "semantic_free_text" : "exact"}}.dump();
            next.sha256 = quiz_hash(f.id, next);
            sqlite_stmt update_quiz;
            const char * write_sql = current_quiz.present
                ? "UPDATE self_quiz_items SET question=?5,expected=?6,attempts=?7,correct=?8,last_answer=?9,last_score=?10,updated_at=?11,sha256=?12 "
                  "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND fact_id=?4 AND sha256=?13;"
                : "INSERT INTO self_quiz_items(profile_id,conversation_id,branch_id,fact_id,question,expected,attempts,correct,last_answer,last_score,updated_at,sha256) "
                  "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12);";
            if (!update_quiz.prepare(pimpl_->db, write_sql, error)) return report;
            bind_scope(update_quiz.get(), 1, scope); sqlite3_bind_int64(update_quiz.get(), 4, f.id);
            bind_text(update_quiz.get(), 5, next.question); bind_text(update_quiz.get(), 6, next.expected);
            sqlite3_bind_int64(update_quiz.get(), 7, next.attempts); sqlite3_bind_int64(update_quiz.get(), 8, next.correct);
            bind_text(update_quiz.get(), 9, next.last_answer); sqlite3_bind_double(update_quiz.get(), 10, next.score);
            sqlite3_bind_int64(update_quiz.get(), 11, next.updated); bind_text(update_quiz.get(), 12, next.sha256);
            if (current_quiz.present) bind_text(update_quiz.get(), 13, current_quiz.sha256);
            if (sqlite3_step(update_quiz.get()) != SQLITE_DONE || sqlite3_changes(pimpl_->db) != 1) {
                set_error(error, sqlite3_errmsg(pimpl_->db)); return report;
            }
            if (!legacy_diagnostics) {
                auto updated = current;
                updated.quality = std::clamp(0.7 * current.quality + 0.3 * (passed ? 1.0 : 0.0), 0.0, 1.0);
                updated.sha256 = compute_fact_hash(updated);
                sqlite_stmt update_fact;
                if (!update_fact.prepare(pimpl_->db, "UPDATE facts SET quality=?1,sha256=?2 WHERE id=?3 AND sha256=?4;", error)) return report;
                sqlite3_bind_double(update_fact.get(), 1, updated.quality); bind_text(update_fact.get(), 2, updated.sha256);
                sqlite3_bind_int64(update_fact.get(), 3, f.id); bind_text(update_fact.get(), 4, current.sha256);
                if (sqlite3_step(update_fact.get()) != SQLITE_DONE || sqlite3_changes(pimpl_->db) != 1) {
                    set_error(error, sqlite3_errmsg(pimpl_->db)); return report;
                }
            }
            if (!tx.commit(error)) return report;
            ++report.asked; if (passed) ++report.correct; else ++report.failed;
            if (legacy_diagnostics) ++report.unverified; else ++report.quality_updates;
            report.pass_rate = double(report.correct) / double(report.asked);
            outcome.state = legacy_diagnostics ? (passed ? "legacy_correct" : "legacy_incorrect") : (passed ? "correct" : "incorrect");
            outcome.score = score; outcome.quality_updated = !legacy_diagnostics;
            report.outcomes.push_back(std::move(outcome));
        }
    } catch (const std::exception & ex) { set_error(error, ex.what()); }
    catch (...) { set_error(error, "self-quiz failed"); }
    return report;
}

std::vector<experience_record> memory_intelligence_store::retrieve_experience(
        const memory_scope & scope,
        const std::string & task,
        size_t max_items,
        const std::function<std::vector<float>(const std::string &)> & embed,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    std::vector<experience_record> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    if (max_items == 0) return out;

    std::map<std::pair<std::string, std::string>, experience_record> pool;
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT pattern_key, detail, is_trauma, created_at FROM episodic_hits "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "ORDER BY id DESC LIMIT 512;", error)) {
            return out;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return out; }
            experience_record rec;
            rec.pattern_key = col_text(sel.get(), 0);
            rec.detail = col_text(sel.get(), 1);
            rec.is_trauma = sqlite3_column_int(sel.get(), 2) != 0;
            rec.created_at = sqlite3_column_int64(sel.get(), 3);
            pool.emplace(std::make_pair(rec.pattern_key, rec.detail), std::move(rec));
        }
    }
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT subject, predicate, object_value, is_trauma, valid_from FROM facts "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_to=0 AND active_projection=1 "
                "AND subject IN ('unimem_pattern', 'trauma_guard') ORDER BY id DESC LIMIT 256;", error)) {
            return out;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return out; }
            experience_record rec;
            rec.pattern_key = col_text(sel.get(), 0) + ":" + col_text(sel.get(), 1);
            rec.detail = col_text(sel.get(), 2);
            rec.is_trauma = sqlite3_column_int(sel.get(), 3) != 0;
            rec.created_at = sqlite3_column_int64(sel.get(), 4);
            pool.emplace(std::make_pair(rec.pattern_key, rec.detail), std::move(rec));
        }
    }

    std::map<std::string, std::vector<float>> embed_cache;
    for (auto & kv : pool) {
        experience_record & rec = kv.second;
        const double relevance = task.empty()
                ? 0.5
                : semantic_similarity(task, rec.pattern_key + " " + rec.detail, embed, embed_cache);
        rec.score = relevance * (rec.is_trauma ? 1.25 : 1.0);
        out.push_back(rec);
    }
    std::sort(out.begin(), out.end(), [](const experience_record & a, const experience_record & b) {
        if (a.score != b.score) return a.score > b.score;
        return a.created_at > b.created_at;
    });
    if (out.size() > max_items) out.resize(max_items);
    return out;
}

size_t memory_intelligence_store::export_adapter_dataset(
        const memory_scope & scope,
        const std::string & out_path,
        int64_t now_unix,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;
    if (out_path.empty()) { set_error(error, "out_path must be non-empty"); return 0; }
    if (now_unix <= 0) { set_error(error, "now_unix must be > 0"); return 0; }

    std::vector<memory_fact> facts;
    {
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
                "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
                "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
                "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
                "AND valid_to=0 AND active_projection=1 AND (provenance <= 1 OR quality >= 0.5) ORDER BY id;",
                error)) {
            return 0;
        }
        bind_scope(sel.get(), 1, scope);
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return 0; }
            memory_fact f;
            if (!read_fact_row(sel.get(), f, error)) return 0;
            facts.push_back(std::move(f));
        }
    }

    std::string lines;
    for (const auto & f : facts) {
        std::string answer_text = f.object_value;
        if (!f.caveat.empty()) {
            answer_text += " (caveat: " + f.caveat + ")";
        }
        json example = {
            {"messages", json::array({
                json{{"role", "user"}, {"content", "What is " + f.subject + " " + f.predicate + "?"}},
                json{{"role", "assistant"}, {"content", answer_text}},
            })},
            {"metadata", json{
                {"fact_id", f.id},
                {"provenance", to_string(f.provenance)},
                {"source_id", f.source_id},
                {"quality", f.quality},
                {"valid_from", f.valid_from},
                {"learned_at", f.learned_at},
                {"fact_sha256", f.sha256},
            }},
        };
        lines += example.dump() + "\n";
    }
    if (!write_file_bytes(fs::path(out_path), lines)) {
        set_error(error, "could not write adapter dataset: " + out_path);
        return 0;
    }
    json manifest = {
        {"schema", "memory_adapter_dataset_v1"},
        {"profile_id", scope.profile_id},
        {"conversation_id", scope.conversation_id},
        {"branch_id", scope.branch_id},
        {"created_at", now_unix},
        {"examples", facts.size()},
        {"dataset_path", out_path},
        {"dataset_sha256", sha256_str(lines)},
    };
    if (!write_file_bytes(fs::path(out_path + ".manifest.json"), manifest.dump(2))) {
        set_error(error, "could not write adapter manifest");
        return 0;
    }
    return facts.size();
}

consolidation_plan memory_intelligence_store::plan_consolidation(
        const memory_scope & scope,
        const std::string & out_dir,
        int64_t now_unix,
        size_t min_promoted,
        double min_mean_quality,
        std::string * error) const {
    consolidation_plan plan;
    if (error) error->clear();
    if (out_dir.empty()) { set_error(error, "out_dir must be non-empty"); return plan; }
    if (now_unix <= 0) { set_error(error, "now_unix must be > 0"); return plan; }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return plan; }
        if (!validate_scope(scope, error)) return plan;
        {
            sqlite_stmt sel;
            if (!sel.prepare(pimpl_->db,
                    "SELECT COUNT(*) FROM episodic_hits WHERE profile_id=?1 AND conversation_id=?2 "
                    "AND branch_id=?3 AND consolidated=0;", error)) {
                return plan;
            }
            bind_scope(sel.get(), 1, scope);
            if (sqlite3_step(sel.get()) == SQLITE_ROW) {
                plan.episodic_open = static_cast<size_t>(sqlite3_column_int64(sel.get(), 0));
            }
        }
        sqlite_stmt sel;
        if (!sel.prepare(pimpl_->db,
                "SELECT pattern_key, promoted, quality FROM promotion_decisions "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 ORDER BY id DESC;",
                error)) {
            return plan;
        }
        bind_scope(sel.get(), 1, scope);
        std::unordered_set<std::string> seen;
        double quality_sum = 0.0;
        while (true) {
            const int rc = sqlite3_step(sel.get());
            if (rc == SQLITE_DONE) break;
            if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return plan; }
            const std::string key = col_text(sel.get(), 0);
            if (!seen.insert(key).second) continue; // newest decision per pattern wins
            if (sqlite3_column_int(sel.get(), 1) == 0) continue;
            ++plan.promoted_patterns;
            quality_sum += sqlite3_column_double(sel.get(), 2);
            plan.patterns.push_back(key);
        }
        plan.mean_quality = plan.promoted_patterns == 0
                ? 0.0 : quality_sum / static_cast<double>(plan.promoted_patterns);
    }

    plan.warranted = plan.promoted_patterns >= min_promoted &&
            plan.mean_quality >= min_mean_quality;
    if (!plan.warranted) {
        plan.handoff_state = "not_warranted";
        plan.reason = plan.promoted_patterns < min_promoted
                ? "no reliably promoted patterns in the episodic buffer"
                : "mean promotion quality is below the handoff threshold";
        return plan;
    }

    std::error_code ec;
    fs::create_directories(fs::path(out_dir), ec);
    if (ec) {
        set_error(error, "could not create out_dir: " + ec.message());
        plan.warranted = false;
        plan.handoff_state = "not_warranted";
        plan.reason = "out_dir is not writable";
        return plan;
    }
    plan.dataset_path = (fs::path(out_dir) /
            ("memory-consolidation-" + std::to_string(now_unix) + ".jsonl")).u8string();
    std::string export_error;
    const size_t examples = export_adapter_dataset(scope, plan.dataset_path, now_unix, &export_error);
    if (examples == 0) {
        set_error(error, export_error.empty() ? "no grounded examples to export" : export_error);
        plan.warranted = false;
        plan.handoff_state = "not_warranted";
        plan.reason = "the grounded dataset is empty";
        plan.dataset_path.clear();
        return plan;
    }
    std::string dataset_bytes;
    read_file_bytes(fs::path(plan.dataset_path), dataset_bytes);
    plan.manifest_path = plan.dataset_path + ".handoff.json";
    json manifest = {
        {"schema", "unimem_consolidation_handoff_v1"},
        {"profile_id", scope.profile_id},
        {"conversation_id", scope.conversation_id},
        {"branch_id", scope.branch_id},
        {"created_at", now_unix},
        {"state", "awaiting_trainer"},
        {"dataset_path", plan.dataset_path},
        {"dataset_sha256", sha256_str(dataset_bytes)},
        {"examples", examples},
        {"promoted_patterns", plan.promoted_patterns},
        {"mean_promotion_quality", plan.mean_quality},
        {"patterns", plan.patterns},
        {"adapter_name", "unimem-" + std::to_string(now_unix)},
        {"trainer_contract", {
            {"input", "dataset_path (ShareGPT-style JSONL)"},
            {"output", "one LoRA adapter file for the runtime's base model"},
            {"register", "POST /v1/runtime/dream {\"action\":\"register-adapter\", ...}"},
            {"trains_weights_here", false},
        }},
    };
    if (!write_file_bytes(fs::path(plan.manifest_path), manifest.dump(2))) {
        set_error(error, "could not write handoff manifest");
        plan.warranted = false;
        plan.handoff_state = "not_warranted";
        plan.reason = "handoff manifest is not writable";
        plan.dataset_path.clear();
        plan.manifest_path.clear();
        return plan;
    }
    plan.handoff_state = "awaiting_trainer";
    plan.reason = "promoted patterns passed the handoff policy";
    return plan;
}

int64_t memory_intelligence_store::register_trained_adapter(
        const memory_scope & scope,
        const std::string & adapter_name,
        const std::string & adapter_path,
        const std::string & dataset_sha256,
        int64_t now_unix,
        std::string * error) {
    if (error) error->clear();
    if (adapter_name.empty() || adapter_path.empty()) {
        set_error(error, "adapter_name and adapter_path must be non-empty");
        return 0;
    }
    if (now_unix <= 0) { set_error(error, "now_unix must be > 0"); return 0; }
    std::string adapter_bytes;
    if (!read_file_bytes(fs::path(adapter_path), adapter_bytes) || adapter_bytes.empty()) {
        set_error(error, "adapter file is missing or empty: " + adapter_path);
        return 0;
    }
    const std::string adapter_sha = sha256_str(adapter_bytes);

    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return 0;
    {
        sqlite_stmt upd;
        if (!upd.prepare(pimpl_->db,
                "UPDATE parametric_adapters SET active=0 "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3;", error)) {
            return 0;
        }
        bind_scope(upd.get(), 1, scope);
        if (sqlite3_step(upd.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
    }
    const std::string row_sha = sha256_str("adapter_v1|" + scope.profile_id + "|" +
            scope.conversation_id + "|" + scope.branch_id + "|" + adapter_name + "|" +
            adapter_path + "|" + dataset_sha256 + "|" + adapter_sha + "|" +
            std::to_string(now_unix));
    {
        sqlite_stmt ins;
        if (!ins.prepare(pimpl_->db,
                "INSERT INTO parametric_adapters(profile_id, conversation_id, branch_id, "
                "adapter_name, adapter_path, dataset_sha256, adapter_sha256, created_at, active, sha256) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9) "
                "ON CONFLICT(profile_id, conversation_id, branch_id, adapter_name) DO UPDATE SET "
                "adapter_path=excluded.adapter_path, dataset_sha256=excluded.dataset_sha256, "
                "adapter_sha256=excluded.adapter_sha256, created_at=excluded.created_at, "
                "active=1, sha256=excluded.sha256;", error)) {
            return 0;
        }
        bind_scope(ins.get(), 1, scope);
        bind_text(ins.get(), 4, adapter_name);
        bind_text(ins.get(), 5, adapter_path);
        bind_text(ins.get(), 6, dataset_sha256);
        bind_text(ins.get(), 7, adapter_sha);
        sqlite3_bind_int64(ins.get(), 8, now_unix);
        bind_text(ins.get(), 9, row_sha);
        if (sqlite3_step(ins.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return 0;
        }
    }
    if (!tx.commit(error)) return 0;

    sqlite_stmt sel;
    if (!sel.prepare(pimpl_->db,
            "SELECT id FROM parametric_adapters WHERE profile_id=?1 AND conversation_id=?2 "
            "AND branch_id=?3 AND adapter_name=?4;", nullptr)) {
        return 0;
    }
    bind_scope(sel.get(), 1, scope);
    bind_text(sel.get(), 4, adapter_name);
    return sqlite3_step(sel.get()) == SQLITE_ROW ? sqlite3_column_int64(sel.get(), 0) : 0;
}

std::vector<nlohmann::json> memory_intelligence_store::list_parametric_adapters(
        const memory_scope & scope,
        std::string * error) const {
    std::vector<nlohmann::json> out;
    std::lock_guard<std::mutex> lock(mutex_);
    if (error) error->clear();
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    sqlite_stmt sel;
    if (!sel.prepare(pimpl_->db,
            "SELECT id, adapter_name, adapter_path, dataset_sha256, adapter_sha256, created_at, active "
            "FROM parametric_adapters WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "ORDER BY active DESC, id DESC;", error)) {
        return out;
    }
    bind_scope(sel.get(), 1, scope);
    while (true) {
        const int rc = sqlite3_step(sel.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); return out; }
        out.push_back({
            {"id", sqlite3_column_int64(sel.get(), 0)},
            {"adapter_name", col_text(sel.get(), 1)},
            {"adapter_path", col_text(sel.get(), 2)},
            {"dataset_sha256", col_text(sel.get(), 3)},
            {"adapter_sha256", col_text(sel.get(), 4)},
            {"created_at", sqlite3_column_int64(sel.get(), 5)},
            {"active", sqlite3_column_int(sel.get(), 6) != 0},
        });
    }
    return out;
}

bool memory_intelligence_store::upsert_meta_plan_task(
        const meta_plan_task & task,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(task.scope, error)) return false;
    if (task.task_id.empty() || task.title.empty()) {
        set_error(error, "task_id and title must be non-empty");
        return false;
    }

    const std::string deps_json = json(task.dependencies).dump();
    const std::string hash = compute_plan_hash(task, deps_json);

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "INSERT INTO meta_plan_tasks(profile_id, conversation_id, branch_id, task_id, title, status, "
            "dependencies_json, priority, updated_at, sha256) VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) "
            "ON CONFLICT(profile_id, conversation_id, branch_id, task_id) DO UPDATE SET "
            "title=excluded.title, status=excluded.status, dependencies_json=excluded.dependencies_json, "
            "priority=excluded.priority, updated_at=excluded.updated_at, sha256=excluded.sha256;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, task.scope);
    bind_text(stmt.get(), 4, task.task_id);
    bind_text(stmt.get(), 5, task.title);
    bind_text(stmt.get(), 6, task.status);
    bind_text(stmt.get(), 7, deps_json);
    sqlite3_bind_int(stmt.get(), 8, task.priority);
    sqlite3_bind_int64(stmt.get(), 9, task.updated_at);
    bind_text(stmt.get(), 10, hash);
    if (sqlite3_step(stmt.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return true;
}

std::vector<meta_plan_task> memory_intelligence_store::get_meta_plan_tasks(
        const memory_scope & scope,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<meta_plan_task> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT task_id, title, status, dependencies_json, priority, updated_at, sha256 "
            "FROM meta_plan_tasks WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "ORDER BY priority DESC, task_id ASC;",
            error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        meta_plan_task t;
        t.scope = scope;
        t.task_id = col_text(stmt.get(), 0);
        t.title = col_text(stmt.get(), 1);
        t.status = col_text(stmt.get(), 2);
        const std::string deps_json = col_text(stmt.get(), 3);
        t.priority = sqlite3_column_int(stmt.get(), 4);
        t.updated_at = sqlite3_column_int64(stmt.get(), 5);
        t.sha256 = col_text(stmt.get(), 6);
        if (compute_plan_hash(t, deps_json) != t.sha256) {
            set_error(error, "tamper detected in meta_plan_tasks task_id=" + t.task_id);
            out.clear();
            return out;
        }
        try {
            const json arr = json::parse(deps_json);
            if (arr.is_array()) {
                for (const auto & item : arr) {
                    if (item.is_string()) {
                        t.dependencies.push_back(item.get<std::string>());
                    }
                }
            }
        } catch (...) {
            set_error(error, "corrupt dependencies_json in meta_plan_tasks");
            out.clear();
            return out;
        }
        out.push_back(std::move(t));
    }
    return out;
}

bool memory_intelligence_store::delete_meta_plan_task(
        const memory_scope & scope,
        const std::string & task_id,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "DELETE FROM meta_plan_tasks WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND task_id=?4;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, scope);
    bind_text(stmt.get(), 4, task_id);
    if (sqlite3_step(stmt.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return sqlite3_changes(pimpl_->db) > 0;
}

bool memory_intelligence_store::export_markdown_mirror(
        const memory_scope & scope,
        const std::string & out_dir,
        std::string * error,
        const std::function<bool()> & cancelled) const {
    std::string local_error;
    std::string * const error_out = error ? error : &local_error;
    error_out->clear();
    if (!validate_scope(scope, error_out)) return false;
    if (cancelled && cancelled()) { set_error(error_out, "mirror export cancelled; prior generation preserved"); return false; }

    std::error_code ec;
    const fs::path dir(out_dir);
    fs::create_directories(dir, ec);
    if (ec) {
        set_error(error, "failed to create mirror directory: " + ec.message());
        return false;
    }

    // One database transaction gives all artifacts the same source snapshot.
    // Read rows incrementally, including facts beyond the old 1000-row limit.
    std::unique_lock<std::mutex> lock(mutex_);
    if (!pimpl_->db) { set_error(error_out, "store is not open"); return false; }
    struct read_connection {
        sqlite3 * db = nullptr;
        ~read_connection() { if (db) sqlite3_close_v2(db); }
    } reader;
    sqlite3 * snapshot_db = pimpl_->db;
    const char * filename = sqlite3_db_filename(snapshot_db, "main");
    const std::string database_path = filename ? filename : "";
    if (!database_path.empty() && database_path != ":memory:") {
        if (sqlite3_open_v2(database_path.c_str(), &reader.db,
                            SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
            set_error(error_out, "cannot open read-only mirror snapshot"); return false;
        }
        sqlite3_busy_timeout(reader.db, 2500);
        snapshot_db = reader.db;
        // The private handle owns its lifetime independently of close/open on
        // the foreground store. Its deferred read transaction never reserves
        // the writer slot. In-memory stores retain the existing lock to copy.
        lock.unlock();
    }
    struct read_transaction {
        sqlite3 * db;
        bool active = false;
        ~read_transaction() { if (active) sqlite3_exec(db, "ROLLBACK", nullptr, nullptr, nullptr); }
    } snapshot{snapshot_db};
    if (!exec_sql(snapshot_db, "BEGIN", error_out)) return false;
    snapshot.active = true;
    core_memory_block core;
    bool core_exists = false;
    if (!load_core_block_unlocked(snapshot_db, scope, core, core_exists, error_out)) return false;
    try {
    server_memory_mirror::staging_workspace workspace(dir);
    const auto & staging = workspace.path();
    server_memory_mirror::streamed_artifact core_file(staging / "core_memory.md", cancelled);
    auto & core_md = core_file.stream;
    core_md << "# Core Memory (" << scope.profile_id << " / " << scope.conversation_id << " / " << scope.branch_id << ")\n\n";
    core_md << "- Budget: " << core.used_tokens << " / " << core.max_tokens << " tokens\n\n";
    for (const auto & kv : core.sections) core_md << "## " << kv.first << "\n\n" << kv.second << "\n\n";
    const auto core_sha = core_file.finish();
    server_memory_mirror::streamed_artifact timeline_file(staging / "timeline.md", cancelled);
    auto & timeline_md = timeline_file.stream;
    timeline_md << "# Memory Timeline (" << scope.profile_id << " / " << scope.conversation_id << " / " << scope.branch_id << ")\n\n";
    timeline_md << "## Facts and History\n\n";
    sqlite_stmt fact_rows;
    if (!fact_rows.prepare(snapshot_db,
            "SELECT id, profile_id, conversation_id, branch_id, kind, subject, predicate, object_value, "
            "confidence, source_id, valid_from, valid_to, superseded_by, is_trauma, salience, access_count, "
            "last_accessed_at, active_projection, sha256, learned_at, provenance, caveat, quality, conflict_reason "
            "FROM facts WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "ORDER BY valid_from DESC, id DESC;", error_out)) return false;
    bind_scope(fact_rows.get(), 1, scope);
    while (true) {
        server_memory_mirror::check_cancelled(cancelled);
        const int code = sqlite3_step(fact_rows.get());
        if (code == SQLITE_DONE) break;
        if (code != SQLITE_ROW) { set_error(error_out, sqlite3_errmsg(snapshot_db)); return false; }
        memory_fact fact;
        if (!read_fact_row(fact_rows.get(), fact, error_out)) return false;
        const auto & f = fact;
        timeline_md << "- [" << to_string(f.kind) << "] **" << f.subject << "** `" << f.predicate
                    << "` -> " << f.object_value << " (valid_from=" << f.valid_from
                    << ", valid_to=" << f.valid_to << ", confidence=" << f.confidence << ", sha256=" << f.sha256 << ")\n"
                    << "  - Source: " << f.source_id << "; provenance: " << to_string(f.provenance) << "\n"
                    << "  - Caveat: " << f.caveat << "\n";
    }
    timeline_md << "\n## MetaPlan Tasks\n\n";
    sqlite_stmt plan_rows;
    if (!plan_rows.prepare(snapshot_db,
            "SELECT task_id,title,status,dependencies_json,priority,updated_at,sha256 FROM meta_plan_tasks "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 ORDER BY priority DESC,task_id;", error_out)) return false;
    bind_scope(plan_rows.get(), 1, scope);
    while (true) {
        server_memory_mirror::check_cancelled(cancelled);
        const int code = sqlite3_step(plan_rows.get());
        if (code == SQLITE_DONE) break;
        if (code != SQLITE_ROW) { set_error(error_out, sqlite3_errmsg(snapshot_db)); return false; }
        meta_plan_task task;
        task.scope = scope;
        task.task_id = col_text(plan_rows.get(), 0); task.title = col_text(plan_rows.get(), 1);
        task.status = col_text(plan_rows.get(), 2); task.priority = sqlite3_column_int(plan_rows.get(), 4);
        task.updated_at = sqlite3_column_int64(plan_rows.get(), 5); task.sha256 = col_text(plan_rows.get(), 6);
        if (compute_plan_hash(task, col_text(plan_rows.get(), 3)) != task.sha256) {
            set_error(error_out, "tamper detected in mirrored plan"); return false;
        }
        timeline_md << "- [" << task.status << "] `" << task.task_id << "`: " << task.title << "\n";
    }
    if (!exec_sql(snapshot_db, "COMMIT", error_out)) return false;
    snapshot.active = false;
    if (lock.owns_lock()) lock.unlock();
    const std::vector<std::pair<std::string, std::string>> artifacts = {
        {"core_memory.md", core_sha}, {"timeline.md", timeline_file.finish()}
    };

    json entries = json::array();
    std::string prev_hash(64, '0');
    for (size_t i = 0; i < artifacts.size(); ++i) {
        const auto & name = artifacts[i].first;
        const std::string & c_sha = artifacts[i].second;
        const std::string chain_hash = sha256_str(prev_hash + ":" + name + ":" + c_sha);
        entries.push_back({
            {"index", i},
            {"artifact", name},
            {"content_sha256", c_sha},
            {"prev_hash", prev_hash},
            {"chain_hash", chain_hash}
        });
        prev_hash = chain_hash;
    }

    const json chain_doc = {
        {"version", 1},
        {"scope", {
            {"profile_id", scope.profile_id},
            {"conversation_id", scope.conversation_id},
            {"branch_id", scope.branch_id}
        }},
        {"entries", entries},
        {"merkle_root", prev_hash}
    };
    server_memory_mirror::publish_staged(dir, workspace, artifacts, chain_doc.dump(2), cancelled);
    }
    catch (const std::exception & ex) { set_error(error_out, ex.what()); return false; }
    return true;
}

std::string memory_intelligence_store::vault_redact_secrets(
        const memory_scope & scope,
        const std::string & text,
        std::vector<std::string> & handles_out,
        std::string * error) {
    handles_out.clear();
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return text; }
    if (!validate_scope(scope, error)) return text;

    const std::vector<secret_span> spans = find_secret_spans(text);
    if (spans.empty()) {
        return text;
    }

    std::string out;
    out.reserve(text.size());
    size_t cursor = 0;

    sqlite_tx tx(pimpl_->db);
    if (!tx.begin(error)) return text;

    for (const auto & sp : spans) {
        out.append(text, cursor, sp.start - cursor);
        const std::string secret = text.substr(sp.start, sp.end - sp.start);
        const std::string secret_sha = sha256_str(secret);
        const std::string handle = "<SECRET:" + secret_sha.substr(0, 16) + ">";

        std::string protected_hex;
        std::string method;
        protect_secret_bytes(secret, protected_hex, method);

        const std::string row_sha = sha256_str("vault|" + scope.profile_id + "|" + handle + "|" + protected_hex + "|" + method);
        sqlite_stmt ins;
        if (!ins.prepare(pimpl_->db,
                "INSERT INTO secret_vault(profile_id, conversation_id, branch_id, handle, protected_hex, method, created_at, sha256) "
                "VALUES(?1, ?2, ?3, ?4, ?5, ?6, 0, ?7) "
                "ON CONFLICT(profile_id, conversation_id, branch_id, handle) DO UPDATE SET "
                "protected_hex=excluded.protected_hex, method=excluded.method, sha256=excluded.sha256;",
                error)) {
            return text;
        }
        bind_scope(ins.get(), 1, scope);
        bind_text(ins.get(), 4, handle);
        bind_text(ins.get(), 5, protected_hex);
        bind_text(ins.get(), 6, method);
        bind_text(ins.get(), 7, row_sha);
        if (sqlite3_step(ins.get()) != SQLITE_DONE) {
            set_error(error, sqlite3_errmsg(pimpl_->db));
            return text;
        }

        out.append(handle);
        handles_out.push_back(handle);
        cursor = sp.end;
    }
    out.append(text, cursor, text.size() - cursor);
    if (!tx.commit(error)) return text;
    return out;
}

bool memory_intelligence_store::vault_resolve_secret(
        const memory_scope & scope,
        const std::string & handle,
        std::string & secret_out,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT protected_hex, method, sha256 FROM secret_vault "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND handle=?4;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, scope);
    bind_text(stmt.get(), 4, handle);
    if (sqlite3_step(stmt.get()) != SQLITE_ROW) {
        set_error(error, "secret handle not found: " + handle);
        return false;
    }
    const std::string protected_hex = col_text(stmt.get(), 0);
    const std::string method = col_text(stmt.get(), 1);
    const std::string row_sha = col_text(stmt.get(), 2);
    const std::string expected = sha256_str("vault|" + scope.profile_id + "|" + handle + "|" + protected_hex + "|" + method);
    if (row_sha != expected) {
        set_error(error, "tamper detected in secret_vault entry");
        return false;
    }
    if (!unprotect_secret_bytes(protected_hex, method, secret_out)) {
        set_error(error, "failed to unprotect secret from vault");
        return false;
    }
    return true;
}

bool memory_intelligence_store::mark_taint(
        const memory_scope & scope,
        const std::string & source_id,
        const std::string & taint_label,
        const std::string & origin,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;
    if (source_id.empty()) { set_error(error, "source_id must be non-empty"); return false; }

    const std::string row_sha = sha256_str("taint|" + scope.profile_id + "|" + source_id + "|" + taint_label + "|" + origin);
    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "INSERT INTO taint_records(profile_id, conversation_id, branch_id, source_id, taint_label, origin, confirmed, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, 0, ?7) "
            "ON CONFLICT(profile_id, conversation_id, branch_id, source_id) DO UPDATE SET "
            "taint_label=excluded.taint_label, origin=excluded.origin, confirmed=0, sha256=excluded.sha256;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, scope);
    bind_text(stmt.get(), 4, source_id);
    bind_text(stmt.get(), 5, taint_label);
    bind_text(stmt.get(), 6, origin);
    bind_text(stmt.get(), 7, row_sha);
    if (sqlite3_step(stmt.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return true;
}

bool memory_intelligence_store::confirm_tainted_source(
        const memory_scope & scope,
        const std::string & source_id,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return false; }
    if (!validate_scope(scope, error)) return false;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "UPDATE taint_records SET confirmed=1 "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND source_id=?4;",
            error)) {
        return false;
    }
    bind_scope(stmt.get(), 1, scope);
    bind_text(stmt.get(), 4, source_id);
    if (sqlite3_step(stmt.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return false;
    }
    return sqlite3_changes(pimpl_->db) > 0;
}

bool memory_intelligence_store::is_tainted_flow(
        const memory_scope & scope,
        const std::vector<std::string> & input_source_ids,
        const std::string & action_name,
        bool action_is_sensitive,
        std::string * reason_out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) return false;
    std::string err;
    if (!validate_scope(scope, &err)) return false;

    const std::string low_action = to_lower_ascii(action_name);
    const bool sensitive = action_is_sensitive ||
        low_action == "shell_exec" || low_action == "file_write" ||
        low_action == "delete_file" || low_action == "git_push" ||
        low_action == "http_post";

    if (!sensitive) {
        return false;
    }

    for (const auto & src : input_source_ids) {
        sqlite_stmt stmt;
        if (!stmt.prepare(pimpl_->db,
                "SELECT taint_label, origin, confirmed FROM taint_records "
                "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 AND source_id=?4;",
                &err)) {
            continue;
        }
        bind_scope(stmt.get(), 1, scope);
        bind_text(stmt.get(), 4, src);
        if (sqlite3_step(stmt.get()) == SQLITE_ROW) {
            const int confirmed = sqlite3_column_int(stmt.get(), 2);
            if (confirmed == 0) {
                if (reason_out != nullptr) {
                    *reason_out = "tainted input source '" + src + "' (" + col_text(stmt.get(), 0) +
                                  " from " + col_text(stmt.get(), 1) +
                                  ") requires explicit confirmation before sensitive action '" + action_name + "'";
                }
                return true;
            }
        }
    }
    return false;
}

std::vector<memory_intelligence_store::taint_record> memory_intelligence_store::list_tainted_sources(
        const memory_scope & scope, size_t limit, std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<taint_record> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;
    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT source_id, taint_label, origin, confirmed FROM taint_records "
            "WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 "
            "ORDER BY rowid DESC LIMIT ?4;", error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    sqlite3_bind_int64(stmt.get(), 4, static_cast<sqlite3_int64>(std::max<size_t>(1, limit)));
    while (sqlite3_step(stmt.get()) == SQLITE_ROW) {
        taint_record record;
        record.source_id   = col_text(stmt.get(), 0);
        record.taint_label = col_text(stmt.get(), 1);
        record.origin      = col_text(stmt.get(), 2);
        record.confirmed   = sqlite3_column_int(stmt.get(), 3) != 0;
        out.push_back(std::move(record));
    }
    return out;
}

bool memory_intelligence_store::vault_protect_bytes(
        const std::string & plaintext,
        std::string & protected_hex,
        std::string & method,
        std::string * error) const {
    if (!protect_secret_bytes(plaintext, protected_hex, method)) {
        set_error(error, "vault protection failed");
        return false;
    }
    return true;
}

bool memory_intelligence_store::vault_unprotect_bytes(
        const std::string & protected_hex,
        const std::string & method,
        std::string & plaintext,
        std::string * error) const {
    if (!unprotect_secret_bytes(protected_hex, method, plaintext)) {
        set_error(error, "vault unprotect failed");
        return false;
    }
    return true;
}

int64_t memory_intelligence_store::compile_standing_order(
        const memory_scope & scope,
        const std::string & user_constraint_text,
        std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return 0; }
    if (!validate_scope(scope, error)) return 0;

    const std::string trimmed = trim_ascii(user_constraint_text);
    if (trimmed.empty()) {
        set_error(error, "standing order constraint text must be non-empty");
        return 0;
    }

    const std::string low = to_lower_ascii(trimmed);
    standing_order order;
    order.scope = scope;
    order.raw_text = trimmed;
    order.case_sensitive = false;

    if (low.find("git push") != std::string::npos || low == "do not push" ||
        low == "don't push" || low == "never push" ||
        low.find("not push") != std::string::npos) {
        order.rule_type = "forbid_regex";
        order.target_tool = "*";
        order.pattern = R"((^|[^a-z0-9_])(git[\s_-]*push|push)([^a-z0-9_]|$))";
    } else if (low.find("delete") != std::string::npos || low.find("remove") != std::string::npos) {
        std::string target;
        const size_t del_pos = low.find("delete ");
        const size_t rem_pos = low.find("remove ");
        if (del_pos != std::string::npos) {
            target = trim_ascii(low.substr(del_pos + 7));
        } else if (rem_pos != std::string::npos) {
            target = trim_ascii(low.substr(rem_pos + 7));
        }
        order.rule_type = "forbid_regex";
        order.target_tool = "*";
        if (target == "weights" || target.find("weight") != std::string::npos) {
            order.pattern = R"((delete|remove|rm|unlink|del|remove-item).*?(weights|\.gguf|\.safetensors|\.bin))";
        } else if (!target.empty()) {
            // Escape regex special chars in literal target.
            std::string esc;
            for (char c : target) {
                if (std::strchr(R"(\.^$|()[]{}*+?)", c) != nullptr) {
                    esc.push_back('\\');
                }
                esc.push_back(c);
            }
            order.pattern = "(delete|remove|rm|unlink|del|remove-item).*?" + esc;
        } else {
            order.pattern = R"(\b(delete|remove|rm|unlink|remove-item)\b)";
        }
    } else {
        // Strip leading "never " / "do not " / "don't " / "forbid "
        std::string pat = low;
        for (const char * pfx : {"never ", "do not ", "don't ", "forbid "}) {
            const size_t len = std::strlen(pfx);
            if (pat.rfind(pfx, 0) == 0) {
                pat = trim_ascii(pat.substr(len));
                break;
            }
        }
        order.rule_type = "forbid_substring";
        order.target_tool = "*";
        order.pattern = pat;
    }

    order.sha256 = compute_order_hash(order);

    sqlite_stmt ins;
    if (!ins.prepare(pimpl_->db,
            "INSERT INTO standing_orders(profile_id, conversation_id, branch_id, raw_text, "
            "rule_type, target_tool, pattern, case_sensitive, sha256) "
            "VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9);",
            error)) {
        return 0;
    }
    bind_scope(ins.get(), 1, scope);
    bind_text(ins.get(), 4, order.raw_text);
    bind_text(ins.get(), 5, order.rule_type);
    bind_text(ins.get(), 6, order.target_tool);
    bind_text(ins.get(), 7, order.pattern);
    sqlite3_bind_int(ins.get(), 8, order.case_sensitive ? 1 : 0);
    bind_text(ins.get(), 9, order.sha256);

    if (sqlite3_step(ins.get()) != SQLITE_DONE) {
        set_error(error, sqlite3_errmsg(pimpl_->db));
        return 0;
    }
    return sqlite3_last_insert_rowid(pimpl_->db);
}

std::vector<standing_order> memory_intelligence_store::get_standing_orders(
        const memory_scope & scope,
        std::string * error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<standing_order> out;
    if (pimpl_->db == nullptr) { set_error(error, "store is not open"); return out; }
    if (!validate_scope(scope, error)) return out;

    sqlite_stmt stmt;
    if (!stmt.prepare(pimpl_->db,
            "SELECT id, raw_text, rule_type, target_tool, pattern, case_sensitive, sha256 "
            "FROM standing_orders WHERE profile_id=?1 AND conversation_id=?2 AND branch_id=?3 ORDER BY id ASC;",
            error)) {
        return out;
    }
    bind_scope(stmt.get(), 1, scope);
    while (true) {
        const int rc = sqlite3_step(stmt.get());
        if (rc == SQLITE_DONE) break;
        if (rc != SQLITE_ROW) { set_error(error, sqlite3_errmsg(pimpl_->db)); out.clear(); return out; }
        standing_order o;
        o.id = sqlite3_column_int64(stmt.get(), 0);
        o.scope = scope;
        o.raw_text = col_text(stmt.get(), 1);
        o.rule_type = col_text(stmt.get(), 2);
        o.target_tool = col_text(stmt.get(), 3);
        o.pattern = col_text(stmt.get(), 4);
        o.case_sensitive = sqlite3_column_int(stmt.get(), 5) != 0;
        o.sha256 = col_text(stmt.get(), 6);
        if (compute_order_hash(o) != o.sha256) {
            set_error(error, "tamper detected in standing_orders id=" + std::to_string(o.id));
            out.clear();
            return out;
        }
        out.push_back(std::move(o));
    }
    return out;
}

bool memory_intelligence_store::check_standing_orders(
        const memory_scope & scope,
        const std::string & tool_name,
        const json & args_json,
        std::string * violation_reason) const {
    std::string err;
    const auto orders = get_standing_orders(scope, &err);
    if (!err.empty()) {
        if (violation_reason != nullptr) {
            *violation_reason = "standing order store verification failed: " + err;
        }
        return false;
    }

    const std::string combined = tool_name + " " + args_json.dump();
    const std::string combined_low = to_lower_ascii(combined);
    const std::string tool_low = to_lower_ascii(tool_name);

    for (const auto & o : orders) {
        if (o.target_tool != "*" && to_lower_ascii(o.target_tool) != tool_low) {
            continue;
        }
        const std::string & haystack = o.case_sensitive ? combined : combined_low;
        bool matched = false;
        if (o.rule_type == "forbid_tool") {
            matched = true;
        } else if (o.rule_type == "forbid_substring") {
            const std::string pat = o.case_sensitive ? o.pattern : to_lower_ascii(o.pattern);
            matched = !pat.empty() && haystack.find(pat) != std::string::npos;
        } else if (o.rule_type == "forbid_regex") {
            try {
                const auto flags = o.case_sensitive ? std::regex::ECMAScript : (std::regex::ECMAScript | std::regex::icase);
                const std::regex re(o.pattern, flags);
                matched = std::regex_search(haystack, re);
            } catch (...) {
                matched = haystack.find(o.pattern) != std::string::npos;
            }
        }
        if (matched) {
            if (violation_reason != nullptr) {
                *violation_reason = "blocked by standing order #" + std::to_string(o.id) +
                                    " ('" + o.raw_text + "')";
            }
            return false;
        }
    }
    return true;
}

} // namespace server_memory_intel
