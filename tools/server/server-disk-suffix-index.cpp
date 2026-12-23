#include "server-disk-suffix-index.h"

#include "llama-storage-workspace.h"
#include "sqlite3.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <vector>
#if defined(_WIN32)
#    define NOMINMAX
#    include <windows.h>
#endif

namespace server_disk_suffix_index {
namespace {
constexpr uint64_t I64_MAX_U       = uint64_t(std::numeric_limits<int64_t>::max());
constexpr uint64_t FILE_MAX        = llama_storage::maximum_file_offset;
constexpr uint64_t SQLITE_PAGE_MAX = 4294967294ull;
constexpr uint32_t VERSION = 1, HEADER = 256;
constexpr uint64_t SRC_REC = 312, STATE_REC = 48, SLOT_REC = 16, NO_INDEX = UINT64_MAX;
constexpr int32_t  SEP = -1;

bool add64(uint64_t a, uint64_t b, uint64_t & o) {
    if (b > UINT64_MAX - a) {
        return false;
    }
    o = a + b;
    return true;
}

bool mul64(uint64_t a, uint64_t b, uint64_t & o) {
    if (a && b > UINT64_MAX / a) {
        return false;
    }
    o = a * b;
    return true;
}

bool hex64(const std::string & s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::array<unsigned char, 32> parse_hash(const std::string & s) {
    if (!hex64(s)) {
        throw std::invalid_argument("suffix-index SHA-256 is invalid");
    }
    auto n = [](char c) {
        return static_cast<unsigned char>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    std::array<unsigned char, 32> r{};
    for (size_t i = 0; i < 32; i++) {
        r[i] = static_cast<unsigned char>((n(s[2 * i]) << 4) | n(s[2 * i + 1]));
    }
    return r;
}

void p16(unsigned char * p, uint16_t v) {
    p[0] = static_cast<unsigned char>(v);
    p[1] = static_cast<unsigned char>(v >> 8);
}

void p32(unsigned char * p, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        p[i] = static_cast<unsigned char>(v >> (8 * i));
    }
}

void p64(unsigned char * p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = static_cast<unsigned char>(v >> (8 * i));
    }
}

uint16_t g16(const unsigned char * p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

uint32_t g32(const unsigned char * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        v |= uint32_t(p[i]) << (8 * i);
    }
    return v;
}

uint64_t g64(const unsigned char * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= uint64_t(p[i]) << (8 * i);
    }
    return v;
}

uint64_t token_hash(uint32_t t) {
    uint64_t x = uint64_t(t) + 0x9e3779b97f4a7c15ull;
    x          = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x          = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

llama_storage::workspace_ticket reserve_workspace(uint64_t n) {
    if (n < 64 * 1024) {
        throw std::invalid_argument("suffix-index resident budget must be at least 64 KiB");
    }
    auto t = llama_storage::shared_workspace().try_acquire(n);
    if (!t) {
        throw llama_storage::workspace_busy_error("suffix-index workspace admission unavailable");
    }
    return t;
}

uint64_t sqlite_cache_limit(uint64_t resident_budget) {
    // Leave at least half of the workspace ticket for cache metadata and
    // non-cache builder state.
    return std::max<uint64_t>(4096, resident_budget / 2);
}

uint64_t sqlite_cache_kib(uint64_t resident_budget) {
    // Configure only a quarter of the ticket in nominal pages; page-cache
    // metadata is accounted separately by SQLITE_DBSTATUS_CACHE_USED.
    return std::max<uint64_t>(16, resident_budget / 4096);
}

struct pinned_directory {
#if defined(_WIN32)
    struct handle {
        HANDLE value = INVALID_HANDLE_VALUE;

        ~handle() {
            if (value != INVALID_HANDLE_VALUE && value) {
                CloseHandle(value);
            }
        }
    };

    std::vector<std::unique_ptr<handle>> ancestors;
    std::wstring                         final_path;
#endif

    explicit pinned_directory(const std::filesystem::path & input) {
#if defined(_WIN32)
        auto native_input = input;
        native_input.make_preferred();
        std::vector<wchar_t> full(32768);
        const DWORD          n = GetFullPathNameW(native_input.c_str(), DWORD(full.size()), full.data(), nullptr);
        if (!n || n >= full.size()) {
            throw std::runtime_error("suffix-index cannot resolve scratch directory");
        }
        std::wstring path(full.data(), n);
        if (path.size() >= 7 && path.compare(0, 4, L"\\\\?\\") == 0 && path[5] == L':') {
            path.erase(0, 4);
        }
        std::replace(path.begin(), path.end(), L'/', L'\\');
        while (path.size() > 3 && path.back() == L'\\' && path[path.size() - 2] != L'}') {
            path.pop_back();
        }
        size_t root_length = path.size() >= 3 && path[1] == L':' && path[2] == L'\\' ? 3 : 0;
        if (!root_length && path.size() > 12 &&
            CompareStringOrdinal(path.data(), 11, L"\\\\?\\Volume{", 11, TRUE) == CSTR_EQUAL) {
            const auto close = path.find(L"}\\");
            if (close != std::wstring::npos) {
                root_length = close + 2;
            }
        }
        if (!root_length || root_length > path.size()) {
            throw std::runtime_error("suffix-index requires an absolute local scratch directory");
        }
        for (size_t end = root_length;;) {
            const auto component        = path.substr(0, end);
            const auto native_component = root_length == 3 ? L"\\\\?\\" + component : component;
            auto       pin              = std::make_unique<handle>();
            pin->value =
                CreateFileW(native_component.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            FILE_ATTRIBUTE_TAG_INFO tag = {};
            if (pin->value == INVALID_HANDLE_VALUE ||
                !GetFileInformationByHandleEx(pin->value, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                !(tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                throw std::runtime_error("suffix-index scratch ancestor unavailable or reparse point");
            }
            ancestors.push_back(std::move(pin));
            if (end == path.size()) {
                break;
            }
            const auto next = path.find(L'\\', end + (end == root_length ? 0 : 1));
            end             = next == std::wstring::npos ? path.size() : next;
        }
        const DWORD count = GetFinalPathNameByHandleW(ancestors.back()->value, full.data(), DWORD(full.size()),
                                                      FILE_NAME_NORMALIZED | VOLUME_NAME_GUID);
        if (!count || count >= full.size()) {
            throw std::runtime_error("suffix-index cannot pin scratch directory identity");
        }
        final_path.assign(full.data(), count);
        if (final_path.back() != L'\\') {
            final_path += L'\\';
        }
#else
        // Non-Windows builds retain create_owned_dir's symlink checks, but do
        // not yet hold POSIX directory descriptors against concurrent rename.
        (void) input;
#endif
    }
};

struct scratch_location {
    std::filesystem::path             path;
    std::unique_ptr<pinned_directory> pin;
};

scratch_location create_owned_dir(std::filesystem::path p) {
    p               = std::filesystem::absolute(p).lexically_normal();
    auto parent_pin = std::make_unique<pinned_directory>(p.parent_path());
    for (auto cur = p; !cur.empty();) {
        std::error_code ec;
        if (std::filesystem::exists(cur, ec) && !ec) {
            if (std::filesystem::is_symlink(std::filesystem::symlink_status(cur, ec))) {
                throw std::runtime_error("suffix-index scratch path contains a symlink");
            }
#if defined(_WIN32)
            DWORD attrs = GetFileAttributesW(cur.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) {
                throw std::runtime_error("suffix-index scratch path contains a reparse point");
            }
#endif
        }
        auto parent = cur.parent_path();
        if (parent == cur) {
            break;
        }
        cur = std::move(parent);
    }
    if (!std::filesystem::create_directory(p)) {
        throw std::runtime_error("suffix-index scratch directory must be new");
    }
    auto child_pin = std::make_unique<pinned_directory>(p);
#if defined(_WIN32)
    std::wstring expected = parent_pin->final_path + p.filename().wstring();
    if (expected.back() != L'\\') {
        expected += L'\\';
    }
    if (CompareStringOrdinal(expected.c_str(), -1, child_pin->final_path.c_str(), -1, TRUE) != CSTR_EQUAL) {
        throw std::runtime_error("suffix-index scratch directory escaped pinned parent");
    }
#endif
    return { std::move(p), std::move(child_pin) };
}

struct db {
    sqlite3 * p           = nullptr;
    uint64_t  cache_limit = 0, cache_peak = 0;

    explicit db(const std::filesystem::path & path, uint64_t admitted_cache_limit) : cache_limit(admitted_cache_limit) {
        auto s  = path.u8string();
        int  rc = sqlite3_open_v2(
            s.c_str(), &p, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_EXCLUSIVE | SQLITE_OPEN_FULLMUTEX,
            nullptr);
        if (rc != SQLITE_OK) {
            std::string e = p ? sqlite3_errmsg(p) : "allocation failed";
            if (p) {
                sqlite3_close(p);
            }
            p = nullptr;
            throw std::runtime_error("suffix-index scratch create failed: " + e);
        }
        sqlite3_busy_timeout(p, 5000);
        sqlite3_limit(p, SQLITE_LIMIT_LENGTH, std::numeric_limits<int>::max());
    }

    ~db() {
        if (p) {
            sqlite3_close(p);
        }
    }

    db(const db &)             = delete;
    db & operator=(const db &) = delete;

    void check_cache() {
        int current = 0, high = 0;
        if (sqlite3_db_status(p, SQLITE_DBSTATUS_CACHE_USED, &current, &high, 0) != SQLITE_OK || current < 0) {
            throw std::runtime_error("suffix-index cannot measure SQLite page cache");
        }
        cache_peak = std::max(cache_peak, uint64_t(current));
        if (uint64_t(current) > cache_limit) {
            throw std::runtime_error("suffix-index SQLite page cache exceeded admitted budget");
        }
    }

    void exec(const std::string & s) {
        char * m  = nullptr;
        int    rc = sqlite3_exec(p, s.c_str(), nullptr, nullptr, &m);
        if (rc != SQLITE_OK) {
            std::string e = m ? m : sqlite3_errmsg(p);
            sqlite3_free(m);
            throw std::runtime_error("suffix-index scratch SQL: " + e);
        }
        check_cache();
    }
};

struct stmt {
    sqlite3 *      p     = nullptr;
    sqlite3_stmt * s     = nullptr;
    db *           owner = nullptr;

    stmt(db & d, const char * q) : p(d.p), owner(&d) {
        if (sqlite3_prepare_v2(p, q, -1, &s, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("suffix-index prepare: ") + sqlite3_errmsg(p));
        }
        owner->check_cache();
    }

    ~stmt() {
        if (s) {
            sqlite3_finalize(s);
        }
    }

    stmt(const stmt &)             = delete;
    stmt & operator=(const stmt &) = delete;

    void reset() {
        if (sqlite3_reset(s) != SQLITE_OK || sqlite3_clear_bindings(s) != SQLITE_OK) {
            throw std::runtime_error(std::string("suffix-index reset: ") + sqlite3_errmsg(p));
        }
        owner->check_cache();
    }

    void bi(int n, int64_t v) {
        if (sqlite3_bind_int64(s, n, v) != SQLITE_OK) {
            throw std::runtime_error(std::string("suffix-index bind: ") + sqlite3_errmsg(p));
        }
    }

    void bt(int n, const std::string & v) {
        if (sqlite3_bind_text(s, n, v.data(), int(v.size()), SQLITE_TRANSIENT) != SQLITE_OK) {
            throw std::runtime_error(std::string("suffix-index bind text: ") + sqlite3_errmsg(p));
        }
    }

    int step() {
        int rc = sqlite3_step(s);
        if (rc != SQLITE_ROW && rc != SQLITE_DONE) {
            throw std::runtime_error(std::string("suffix-index step: ") + sqlite3_errmsg(p));
        }
        owner->check_cache();
        return rc;
    }

    void done() {
        if (step() != SQLITE_DONE) {
            throw std::runtime_error("suffix-index statement returned rows");
        }
        reset();
    }
};

int64_t geti(sqlite3_stmt * s, int c, const char * name) {
    if (sqlite3_column_type(s, c) != SQLITE_INTEGER) {
        throw std::runtime_error(std::string("suffix-index malformed ") + name);
    }
    return sqlite3_column_int64(s, c);
}

std::string gets(sqlite3_stmt * s, int c, size_t max, const char * name) {
    if (sqlite3_column_type(s, c) != SQLITE_TEXT) {
        throw std::runtime_error(std::string("suffix-index malformed ") + name);
    }
    int          n = sqlite3_column_bytes(s, c);
    const auto * p = sqlite3_column_text(s, c);
    if (n < 0 || size_t(n) > max || (!p && n)) {
        throw std::runtime_error(std::string("suffix-index invalid ") + name);
    }
    std::string v(reinterpret_cast<const char *>(p), size_t(n));
    if (v.find('\0') != std::string::npos) {
        throw std::runtime_error(std::string("suffix-index NUL in ") + name);
    }
    return v;
}

void write_bytes(llama_storage::write_sink & w, const void * p, size_t n) {
    if (n) {
        w.append(p, n);
    }
}
}  // namespace

struct builder::impl {
    llama_storage::workspace_ticket ticket;
    scratch_location                owned;
    std::filesystem::path           scratch;
    db                              sql;
    std::string                     scope;
    std::array<unsigned char, 32>   scope_bytes{};
    uint32_t                        vocab;
    uint64_t                        ram_budget, disk_budget;
    uint64_t source_count = 0, staged_tokens = 0, selected_tokens = 0, state_count = 1, transition_edges = 0,
             transition_slots         = 0;
    bool                  open_source = false, finished = false, failed = false;
    uint64_t              current_source = 0, current_count = 0, last_state = 0;
    std::function<bool()> cancelled;
    std::unique_ptr<stmt> add_source, update_source, add_token;
#if defined(_WIN32)
    std::unique_ptr<pinned_directory::handle> scratch_file_pin;
    FILE_ID_INFO scratch_file_id{};
#endif

    impl(std::filesystem::path dir, std::string scope_hash, uint32_t nv, uint64_t ram, uint64_t disk) :
        ticket(reserve_workspace(ram)),
        owned(create_owned_dir(std::move(dir))),
        scratch(owned.path),
        sql(scratch / "sam-build.sqlite", sqlite_cache_limit(ram)),
        scope(std::move(scope_hash)),
        scope_bytes(parse_hash(scope)),
        vocab(nv),
        ram_budget(ram),
        disk_budget(std::min(disk, FILE_MAX)) {
        if (!hex64(scope) || !vocab || vocab > uint32_t(INT32_MAX)) {
            throw std::invalid_argument("suffix-index scope or vocabulary is invalid");
        }
        if (disk_budget < 4096) {
            throw std::invalid_argument("suffix-index disk budget is too small");
        }
#if defined(_WIN32)
        scratch_file_pin = std::make_unique<pinned_directory::handle>();
        scratch_file_pin->value = CreateFileW((scratch / "sam-build.sqlite").c_str(), FILE_READ_ATTRIBUTES,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        FILE_ATTRIBUTE_TAG_INFO scratch_tag{};
        if (scratch_file_pin->value == INVALID_HANDLE_VALUE ||
                !GetFileInformationByHandleEx(scratch_file_pin->value, FileIdInfo, &scratch_file_id, sizeof(scratch_file_id)) ||
                !GetFileInformationByHandleEx(scratch_file_pin->value, FileAttributeTagInfo, &scratch_tag, sizeof(scratch_tag)) ||
                (scratch_tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            throw std::runtime_error("suffix-index cannot pin owned scratch file identity");
        }
#endif
        const uint64_t pages = std::max<uint64_t>(1, std::min(SQLITE_PAGE_MAX, disk_budget / 4096));
        sql.exec("PRAGMA page_size=4096");
        sql.exec("PRAGMA cache_size=-" + std::to_string(sqlite_cache_kib(ram)));
        sql.exec("PRAGMA temp_store=FILE");
        sql.exec("PRAGMA mmap_size=0");
        sql.exec("PRAGMA journal_mode=OFF");
        sql.exec("PRAGMA synchronous=OFF");
        sql.exec("PRAGMA cache_spill=ON");
        sql.exec("PRAGMA max_page_count=" + std::to_string(pages));
        sql.exec(
            "CREATE TABLE sources(source_index INTEGER PRIMARY KEY,source_key TEXT NOT NULL UNIQUE,payload_sha256 TEXT "
            "NOT NULL,selected_channel INTEGER NOT NULL,token_offset INTEGER NOT NULL,token_count INTEGER NOT NULL)");
        sql.exec(
            "CREATE TABLE staged_tokens(source_index INTEGER NOT NULL,local_offset INTEGER NOT NULL,token INTEGER NOT "
            "NULL,channel_mask INTEGER NOT NULL,PRIMARY KEY(source_index,local_offset)) WITHOUT ROWID");
        sql.exec(
            "CREATE TABLE states(id INTEGER PRIMARY KEY,len INTEGER NOT NULL,link INTEGER NOT NULL,best_source INTEGER "
            "NOT NULL,best_end INTEGER NOT NULL,transition_offset INTEGER NOT NULL DEFAULT 0,transition_capacity "
            "INTEGER NOT NULL DEFAULT 0)");
        sql.exec(
            "CREATE TABLE state_order(len INTEGER NOT NULL,id INTEGER NOT NULL,PRIMARY KEY(len,id)) WITHOUT ROWID");
        sql.exec(
            "CREATE TABLE transitions(state INTEGER NOT NULL,token INTEGER NOT NULL,target INTEGER NOT NULL,PRIMARY "
            "KEY(state,token)) WITHOUT ROWID");
        sql.exec("CREATE TABLE final_slots(slot INTEGER PRIMARY KEY,token INTEGER NOT NULL,target INTEGER NOT NULL)");
        const char * plans[] = { "EXPLAIN QUERY PLAN SELECT source_index FROM sources ORDER BY source_index",
                                 "EXPLAIN QUERY PLAN SELECT local_offset,token FROM staged_tokens WHERE "
                                 "source_index=?1 AND (channel_mask & ?2)!=0 ORDER BY local_offset",
                                 "EXPLAIN QUERY PLAN SELECT id FROM state_order ORDER BY len DESC,id DESC",
                                 "EXPLAIN QUERY PLAN SELECT id FROM states ORDER BY id",
                                 "EXPLAIN QUERY PLAN SELECT state,token,target FROM transitions ORDER BY state,token",
                                 "EXPLAIN QUERY PLAN SELECT slot,token,target FROM final_slots ORDER BY slot" };
        for (const char * q : plans) {
            stmt plan(sql, q);
            while (plan.step() == SQLITE_ROW) {
                const auto * d = sqlite3_column_text(plan.s, 3);
                if (d && std::string(reinterpret_cast<const char *>(d)).find("TEMP B-TREE") != std::string::npos) {
                    throw std::runtime_error("suffix-index scratch query requires an unbounded temporary sort");
                }
            }
        }
        sql.exec("INSERT INTO states VALUES(0,0,-1,-1,-1,0,0)");
        sql.exec("INSERT INTO state_order VALUES(0,0)");
        add_source = std::make_unique<stmt>(
            sql,
            "INSERT INTO sources(source_index,source_key,payload_sha256,selected_channel,token_offset,token_count) "
            "VALUES(?1,?2,?3,0,0,0)");
        update_source = std::make_unique<stmt>(
            sql, "UPDATE sources SET selected_channel=?2,token_offset=?3,token_count=?4 WHERE source_index=?1");
        add_token = std::make_unique<stmt>(
            sql, "INSERT INTO staged_tokens(source_index,local_offset,token,channel_mask) VALUES(?1,?2,?3,?4)");
        sql.exec("BEGIN");
    }

    void check_cancel() {
        if (cancelled && cancelled()) {
            throw std::runtime_error("suffix-index build cancelled");
        }
    }

    void ensure() const {
        if (failed) {
            throw std::runtime_error("suffix-index builder is poisoned");
        }
        if (finished) {
            throw std::runtime_error("suffix-index builder is finished");
        }
    }

    void make_state(uint64_t id, uint64_t len, int64_t link, int64_t source, int64_t end) {
        if (id > I64_MAX_U || len > I64_MAX_U) {
            throw std::overflow_error("suffix-index state exceeds SQLite range");
        }
        stmt a(sql, "INSERT INTO states VALUES(?1,?2,?3,?4,?5,0,0)");
        a.bi(1, id);
        a.bi(2, len);
        a.bi(3, link);
        a.bi(4, source);
        a.bi(5, end);
        a.done();
        stmt b(sql, "INSERT INTO state_order VALUES(?1,?2)");
        b.bi(1, len);
        b.bi(2, id);
        b.done();
    }

    int64_t state(uint64_t id, int col) {
        stmt q(sql,
               "SELECT len,link,best_source,best_end,transition_offset,transition_capacity FROM states WHERE id=?1");
        q.bi(1, id);
        if (q.step() != SQLITE_ROW) {
            throw std::runtime_error("suffix-index state missing");
        }
        return geti(q.s, col, "state field");
    }

    bool edge(uint64_t s, int32_t t, uint64_t & target) {
        stmt q(sql, "SELECT target FROM transitions WHERE state=?1 AND token=?2");
        q.bi(1, s);
        q.bi(2, t);
        if (q.step() == SQLITE_DONE) {
            return false;
        }
        auto v = geti(q.s, 0, "transition target");
        if (v < 0) {
            throw std::runtime_error("suffix-index negative transition target");
        }
        target = uint64_t(v);
        return true;
    }

    void insert_edge(uint64_t s, int32_t t, uint64_t d) {
        stmt q(sql, "INSERT INTO transitions VALUES(?1,?2,?3)");
        q.bi(1, s);
        q.bi(2, t);
        q.bi(3, d);
        q.done();
        ++transition_edges;
    }

    void update_edge(uint64_t s, int32_t t, uint64_t d) {
        stmt q(sql, "UPDATE transitions SET target=?3 WHERE state=?1 AND token=?2");
        q.bi(1, s);
        q.bi(2, t);
        q.bi(3, d);
        q.done();
    }

    void set_link(uint64_t id, int64_t link) {
        stmt q(sql, "UPDATE states SET link=?2 WHERE id=?1");
        q.bi(1, id);
        q.bi(2, link);
        q.done();
    }

    void extend(int32_t token, int64_t src, int64_t end, bool eligible) {
        check_cancel();
        if (state_count >= I64_MAX_U) {
            throw std::overflow_error("suffix-index state count overflow");
        }
        uint64_t cur     = state_count++;
        int64_t  lastlen = state(last_state, 0);
        if (lastlen < 0 || uint64_t(lastlen) >= I64_MAX_U) {
            throw std::overflow_error("suffix-index state length overflow");
        }
        make_state(cur, uint64_t(lastlen) + 1, -1, eligible ? src : -1, eligible ? end : -1);
        int64_t  p          = int64_t(last_state);
        uint64_t q          = 0;
        uint64_t link_steps = 0;
        while (p >= 0) {
            if ((++link_steps & 255) == 0) {
                check_cancel();
            }
            if (edge(uint64_t(p), token, q)) {
                break;
            }
            insert_edge(uint64_t(p), token, cur);
            p = state(uint64_t(p), 1);
        }
        if (p < 0) {
            set_link(cur, 0);
        } else {
            uint64_t plen = uint64_t(state(uint64_t(p), 0)), qlen = uint64_t(state(q, 0));
            if (plen + 1 == qlen) {
                set_link(cur, int64_t(q));
            } else {
                if (state_count >= I64_MAX_U) {
                    throw std::overflow_error("suffix-index clone count overflow");
                }
                uint64_t clone = state_count++;
                int64_t  qlink = state(q, 1);
                make_state(clone, plen + 1, qlink, -1, -1);
                stmt copy(sql,
                          "INSERT INTO transitions(state,token,target) SELECT ?1,token,target FROM transitions WHERE "
                          "state=?2");
                copy.bi(1, clone);
                copy.bi(2, q);
                copy.done();
                stmt update(sql, "UPDATE transitions SET target=?3 WHERE state=?1 AND token=?2");
                while (p >= 0) {
                    if ((++link_steps & 255) == 0) {
                        check_cancel();
                    }
                    uint64_t to = 0;
                    if (!edge(uint64_t(p), token, to) || to != q) {
                        break;
                    }
                    update.bi(1, p);
                    update.bi(2, token);
                    update.bi(3, clone);
                    update.done();
                    p = state(uint64_t(p), 1);
                }
                set_link(q, int64_t(clone));
                set_link(cur, int64_t(clone));
            }
        }
        last_state = cur;
    }

    void       build_automaton();
    void       propagate_best();
    void       assign_tables();
    void       populate_tables();
    descriptor write_index(llama_storage::write_sink &);
};

builder::builder(std::filesystem::path p, std::string s, uint32_t v, uint64_t r, uint64_t d) :
    pimpl(std::make_unique<impl>(std::move(p), std::move(s), v, r, d)) {}

builder::~builder()                               = default;
builder::builder(builder &&) noexcept             = default;
builder & builder::operator=(builder &&) noexcept = default;

void builder::set_cancel(std::function<bool()> f) {
    if (!pimpl) {
        throw std::runtime_error("suffix-index builder moved from");
    }
    pimpl->cancelled = std::move(f);
}

void builder::begin_source(const std::string & key, const std::string & hash) {
    if (!pimpl) {
        throw std::runtime_error("suffix-index builder moved from");
    }
    try {
        pimpl->ensure();
        if (pimpl->open_source) {
            throw std::runtime_error("suffix-index source already open");
        }
        if (key.empty() || key.size() > 256 || key.find('\0') != std::string::npos) {
            throw std::invalid_argument("suffix-index source key must be 1..256 bytes without NUL");
        }
        parse_hash(hash);
        if (pimpl->source_count >= I64_MAX_U) {
            throw std::overflow_error("suffix-index source count overflow");
        }
        pimpl->add_source->bi(1, pimpl->source_count);
        pimpl->add_source->bt(2, key);
        pimpl->add_source->bt(3, hash);
        pimpl->add_source->done();
        pimpl->current_source = pimpl->source_count++;
        pimpl->current_count  = 0;
        pimpl->open_source    = true;
    } catch (...) {
        pimpl->failed = true;
        throw;
    }
}

void builder::append_tokens(const llama_token * tokens, size_t count, uint8_t mask) {
    if (!pimpl) {
        throw std::runtime_error("suffix-index builder moved from");
    }
    try {
        pimpl->ensure();
        if (!pimpl->open_source) {
            throw std::runtime_error("suffix-index append requires open source");
        }
        if (count && !tokens) {
            throw std::invalid_argument("suffix-index null token chunk");
        }
        if (!mask || (mask & ~uint8_t(7))) {
            throw std::invalid_argument("suffix-index invalid channel mask");
        }
        if (count > I64_MAX_U - pimpl->current_count || count > I64_MAX_U - pimpl->staged_tokens) {
            throw std::overflow_error("suffix-index token count overflow");
        }
        for (size_t i = 0; i < count; i++) {
            if ((i & 4095) == 0) {
                pimpl->check_cancel();
            }
            int64_t t = int64_t(tokens[i]);
            if (t < 0 || uint64_t(t) >= pimpl->vocab) {
                throw std::invalid_argument("suffix-index token outside vocabulary");
            }
            pimpl->add_token->bi(1, pimpl->current_source);
            pimpl->add_token->bi(2, pimpl->current_count);
            pimpl->add_token->bi(3, t);
            pimpl->add_token->bi(4, mask);
            pimpl->add_token->done();
            ++pimpl->current_count;
            ++pimpl->staged_tokens;
        }
    } catch (...) {
        pimpl->failed = true;
        throw;
    }
}

void builder::end_source(uint8_t selected) {
    if (!pimpl) {
        throw std::runtime_error("suffix-index builder moved from");
    }
    try {
        pimpl->ensure();
        if (!pimpl->open_source) {
            throw std::runtime_error("suffix-index no open source");
        }
        if (selected != 1 && selected != 2 && selected != 4) {
            throw std::invalid_argument("suffix-index selected channel must be 1, 2 or 4");
        }
        stmt q(pimpl->sql, "SELECT COUNT(*) FROM staged_tokens WHERE source_index=?1 AND (channel_mask & ?2)!=0");
        q.bi(1, pimpl->current_source);
        q.bi(2, selected);
        if (q.step() != SQLITE_ROW) {
            throw std::runtime_error("suffix-index channel count failed");
        }
        int64_t count = geti(q.s, 0, "selected token count");
        pimpl->update_source->bi(1, pimpl->current_source);
        pimpl->update_source->bi(2, selected);
        pimpl->update_source->bi(3, 0);
        pimpl->update_source->bi(4, count);
        pimpl->update_source->done();
        pimpl->open_source = false;
    } catch (...) {
        pimpl->failed = true;
        throw;
    }
}

namespace {
void require_cancelled(const std::function<bool()> & cancelled) {
    if (cancelled && cancelled()) {
        throw std::runtime_error("suffix-index build cancelled");
    }
}
}  // namespace

void builder::impl::build_automaton() {
    sql.exec("COMMIT");
    sql.exec("BEGIN");
    stmt     src(sql, "SELECT source_index,selected_channel,token_count FROM sources ORDER BY source_index");
    stmt     toks(sql,
                  "SELECT local_offset,token FROM staged_tokens WHERE source_index=?1 AND (channel_mask & ?2)!=0 ORDER BY "
                      "local_offset");
    uint64_t global = 0;
    bool     have   = false;
    uint64_t work   = 0;
    while (src.step() == SQLITE_ROW) {
        check_cancel();
        int64_t si = geti(src.s, 0, "source index"), ch = geti(src.s, 1, "selected channel"),
                expected = geti(src.s, 2, "source token count");
        if (si < 0 || (ch != 1 && ch != 2 && ch != 4) || expected < 0) {
            throw std::runtime_error("suffix-index source metadata malformed");
        }
        uint64_t count = uint64_t(expected);
        if (count && have) {
            extend(SEP, -1, -1, false);
        }
        uint64_t selected    = 0;
        int64_t  pending     = -1;
        uint64_t pending_end = 0;
        toks.reset();
        toks.bi(1, si);
        toks.bi(2, ch);
        while (toks.step() == SQLITE_ROW) {
            if ((++work & 4095) == 0) {
                check_cancel();
            }
            int64_t original = geti(toks.s, 0, "source token offset"), tok = geti(toks.s, 1, "source token");
            if (original < 0 || tok < 0 || uint64_t(tok) >= vocab || tok > INT32_MAX) {
                throw std::runtime_error("suffix-index staged token invalid");
            }
            if (pending >= 0) {
                extend(int32_t(pending), si, int64_t(pending_end), true);
            }
            pending     = tok;
            pending_end = selected++;
        }
        if (pending >= 0) {
            extend(int32_t(pending), si, int64_t(pending_end), false);
        }
        if (selected != count) {
            throw std::runtime_error("suffix-index selected token count mismatch");
        }
        stmt offs(sql, "UPDATE sources SET token_offset=?2 WHERE source_index=?1");
        offs.bi(1, si);
        offs.bi(2, int64_t(global));
        offs.done();
        if (!add64(global, count, global) || global > I64_MAX_U) {
            throw std::overflow_error("suffix-index token total overflow");
        }
        have |= count != 0;
    }
    selected_tokens = global;
    propagate_best();
    assign_tables();
    populate_tables();
    sql.exec("COMMIT");
    sql.exec("BEGIN");
}

void builder::impl::propagate_best() {
    stmt     ordered(sql, "SELECT id FROM state_order ORDER BY len DESC,id DESC");
    uint64_t n = 0;
    while (ordered.step() == SQLITE_ROW) {
        if ((++n & 4095) == 0) {
            check_cancel();
        }
        int64_t id   = geti(ordered.s, 0, "ordered state");
        int64_t link = state(uint64_t(id), 1);
        if (link < 0) {
            continue;
        }
        int64_t src = state(uint64_t(id), 2), end = state(uint64_t(id), 3);
        if (src < 0) {
            continue;
        }
        int64_t oldsrc = state(uint64_t(link), 2), oldend = state(uint64_t(link), 3);
        if (oldsrc < 0 || src < oldsrc || (src == oldsrc && end > oldend)) {
            stmt u(sql, "UPDATE states SET best_source=?2,best_end=?3 WHERE id=?1");
            u.bi(1, link);
            u.bi(2, src);
            u.bi(3, end);
            u.done();
        }
    }
}

void builder::impl::assign_tables() {
    stmt     ids(sql, "SELECT id FROM states ORDER BY id");
    uint64_t offset = 0, seen = 0;
    while (ids.step() == SQLITE_ROW) {
        if ((++seen & 4095) == 0) {
            check_cancel();
        }
        int64_t id = geti(ids.s, 0, "state id");
        stmt    deg(sql, "SELECT COUNT(*) FROM transitions WHERE state=?1");
        deg.bi(1, id);
        if (deg.step() != SQLITE_ROW) {
            throw std::runtime_error("suffix-index state degree query failed");
        }
        int64_t di = geti(deg.s, 0, "state degree");
        if (di < 0) {
            throw std::runtime_error("suffix-index negative degree");
        }
        uint64_t cap = 0;
        if (di) {
            uint64_t need;
            if (!mul64(uint64_t(di), 2, need)) {
                throw std::overflow_error("suffix-index transition table size overflow");
            }
            cap = 2;
            while (cap < need) {
                if (cap > (uint64_t(1) << 62)) {
                    throw std::overflow_error("suffix-index transition table overflow");
                }
                cap <<= 1;
            }
        }
        if (offset > I64_MAX_U || cap > I64_MAX_U) {
            throw std::overflow_error("suffix-index transition table exceeds SQLite range");
        }
        stmt save(sql, "UPDATE states SET transition_offset=?2,transition_capacity=?3 WHERE id=?1");
        save.bi(1, id);
        save.bi(2, int64_t(offset));
        save.bi(3, int64_t(cap));
        save.done();
        if (!add64(offset, cap, offset) || offset > I64_MAX_U) {
            throw std::overflow_error("suffix-index transition slot count overflow");
        }
    }
    transition_slots = offset;
}

void builder::impl::populate_tables() {
    stmt     edges(sql, "SELECT state,token,target FROM transitions ORDER BY state,token");
    uint64_t current = NO_INDEX, offset = 0, cap = 0, n = 0;
    while (edges.step() == SQLITE_ROW) {
        if ((++n & 4095) == 0) {
            check_cancel();
        }
        int64_t si = geti(edges.s, 0, "edge state"), ti = geti(edges.s, 1, "edge token"),
                di = geti(edges.s, 2, "edge target");
        if (si < 0 || ti < -1 || ti >= int64_t(vocab) || di < 0) {
            throw std::runtime_error("suffix-index edge malformed");
        }
        if (ti == SEP) {
            continue;
        }
        uint64_t state_id = uint64_t(si);
        if (state_id != current) {
            current   = state_id;
            int64_t o = state(current, 4), c = state(current, 5);
            if (o < 0 || c <= 0) {
                throw std::runtime_error("suffix-index edge has no table");
            }
            offset = uint64_t(o);
            cap    = uint64_t(c);
            if (cap & (cap - 1)) {
                throw std::runtime_error("suffix-index hash table capacity invalid");
            }
        }
        uint64_t slot   = token_hash(uint32_t(ti)) & (cap - 1);
        bool     placed = false;
        for (uint64_t probe = 0; probe < cap; probe++) {
            uint64_t abs = offset + slot;
            if (abs > I64_MAX_U) {
                throw std::overflow_error("suffix-index slot offset overflow");
            }
            stmt get(sql, "SELECT token FROM final_slots WHERE slot=?1");
            get.bi(1, int64_t(abs));
            if (get.step() == SQLITE_DONE) {
                stmt put(sql, "INSERT INTO final_slots(slot,token,target) VALUES(?1,?2,?3)");
                put.bi(1, int64_t(abs));
                put.bi(2, ti);
                put.bi(3, di);
                put.done();
                placed = true;
                break;
            }
            int64_t old = geti(get.s, 0, "hash slot token");
            if (old == ti) {
                throw std::runtime_error("suffix-index duplicate transition edge");
            }
            slot = (slot + 1) & (cap - 1);
        }
        if (!placed) {
            throw std::runtime_error("suffix-index per-state transition table full");
        }
    }
}

descriptor builder::impl::write_index(llama_storage::write_sink & out) {
    auto count = [&](const char * query) -> uint64_t {
        stmt q(sql, query);
        if (q.step() != SQLITE_ROW) {
            throw std::runtime_error("suffix-index count query failed");
        }
        int64_t v = geti(q.s, 0, "count");
        if (v < 0) {
            throw std::runtime_error("suffix-index negative count");
        }
        return uint64_t(v);
    };
    uint64_t sources = count("SELECT COUNT(*) FROM sources"), tokens = selected_tokens,
             states = count("SELECT COUNT(*) FROM states"), slots = transition_slots;
    uint64_t sb, tb, stb, slb, toff, stateoff, slotoff, total;
    if (!mul64(sources, SRC_REC, sb) || !mul64(tokens, 4, tb) || !mul64(states, STATE_REC, stb) ||
        !mul64(slots, SLOT_REC, slb) || !add64(HEADER, sb, toff) || !add64(toff, tb, stateoff) ||
        !add64(stateoff, stb, slotoff) || !add64(slotoff, slb, total) || total > FILE_MAX || total > disk_budget) {
        throw std::overflow_error("suffix-index logical output exceeds budget or format");
    }
    std::array<unsigned char, HEADER> h{};
    std::memcpy(h.data(), "LLSAM001", 8);
    p32(h.data() + 8, VERSION);
    p32(h.data() + 12, HEADER);
    p32(h.data() + 16, vocab);
    p32(h.data() + 20, 0);
    p64(h.data() + 24, sources);
    p64(h.data() + 32, tokens);
    p64(h.data() + 40, states);
    p64(h.data() + 48, slots);
    p64(h.data() + 56, HEADER);
    p64(h.data() + 64, toff);
    p64(h.data() + 72, stateoff);
    p64(h.data() + 80, slotoff);
    p64(h.data() + 88, total);
    p32(h.data() + 96, uint32_t(SRC_REC));
    p32(h.data() + 100, 4);
    p32(h.data() + 104, uint32_t(STATE_REC));
    p32(h.data() + 108, uint32_t(SLOT_REC));
    std::memcpy(h.data() + 128, scope_bytes.data(), 32);
    out.append(h.data(), h.size());
    check_cancel();
    stmt                               src(sql,
                                           "SELECT source_index,source_key,payload_sha256,selected_channel,token_offset,token_count FROM sources "
                                                                         "ORDER BY source_index");
    std::array<unsigned char, SRC_REC> sr{};
    uint64_t                           src_seen = 0;
    while (src.step() == SQLITE_ROW) {
        if ((src_seen & 255) == 0) {
            check_cancel();
        }
        int64_t si = geti(src.s, 0, "source index"), ch = geti(src.s, 3, "source channel"),
                off = geti(src.s, 4, "source token offset"), cnt = geti(src.s, 5, "source token count");
        std::string key = gets(src.s, 1, 256, "source key"), hash = gets(src.s, 2, 64, "source hash");
        auto        hb = parse_hash(hash);
        if (si < 0 || uint64_t(si) != src_seen || key.empty() || (ch != 1 && ch != 2 && ch != 4) || off < 0 || cnt < 0) {
            throw std::runtime_error("suffix-index source record invalid");
        }
        sr.fill(0);
        p16(sr.data(), uint16_t(key.size()));
        p64(sr.data() + 8, uint64_t(off));
        p64(sr.data() + 16, uint64_t(cnt));
        std::memcpy(sr.data() + 24, hb.data(), 32);
        std::memcpy(sr.data() + 56, key.data(), key.size());
        out.append(sr.data(), sr.size());
        ++src_seen;
    }
    if (src_seen != sources) {
        throw std::runtime_error("suffix-index source count changed");
    }
    stmt src_tokens(sql, "SELECT source_index,selected_channel,token_count FROM sources ORDER BY source_index");
    stmt ts(sql,
            "SELECT token FROM staged_tokens WHERE source_index=?1 AND (channel_mask & ?2)!=0 ORDER BY local_offset");
    std::array<unsigned char, 4096> tbuff{};
    size_t                          used    = 0;
    uint64_t                        emitted = 0;
    while (src_tokens.step() == SQLITE_ROW) {
        check_cancel();
        int64_t si = geti(src_tokens.s, 0, "token source"), ch = geti(src_tokens.s, 1, "token channel"),
                expect = geti(src_tokens.s, 2, "token count");
        ts.reset();
        ts.bi(1, si);
        ts.bi(2, ch);
        int64_t local = 0;
        while (ts.step() == SQLITE_ROW) {
            if ((emitted & 8191) == 0) {
                check_cancel();
            }
            int64_t t = geti(ts.s, 0, "source token");
            if (t < 0 || uint64_t(t) >= vocab) {
                throw std::runtime_error("suffix-index token outside vocabulary");
            }
            p32(tbuff.data() + used, uint32_t(t));
            used += 4;
            ++emitted;
            ++local;
            if (used == tbuff.size()) {
                out.append(tbuff.data(), used);
                used = 0;
            }
        }
        if (local != expect) {
            throw std::runtime_error("suffix-index token count changed");
        }
    }
    if (used) {
        out.append(tbuff.data(), used);
    }
    if (emitted != tokens) {
        throw std::runtime_error("suffix-index total token count mismatch");
    }
    stmt statesq(
        sql, "SELECT id,len,link,best_source,best_end,transition_offset,transition_capacity FROM states ORDER BY id");
    std::array<unsigned char, STATE_REC> st{};
    uint64_t                             state_seen = 0;
    while (statesq.step() == SQLITE_ROW) {
        if ((state_seen & 4095) == 0) {
            check_cancel();
        }
        int64_t id = geti(statesq.s, 0, "state id"), len = geti(statesq.s, 1, "state length"),
                link = geti(statesq.s, 2, "state link"), bs = geti(statesq.s, 3, "best source"),
                be = geti(statesq.s, 4, "best end"), off = geti(statesq.s, 5, "table offset"),
                cap = geti(statesq.s, 6, "table capacity");
        if (id < 0 || uint64_t(id) != state_seen || len < 0 || link < -1 || (link >= 0 && uint64_t(link) >= states) ||
            bs < -1 || (bs >= 0 && uint64_t(bs) >= sources) || be < -1 || off < 0 || cap < 0) {
            throw std::runtime_error("suffix-index state malformed");
        }
        st.fill(0);
        p64(st.data(), uint64_t(len));
        p64(st.data() + 8, link < 0 ? NO_INDEX : uint64_t(link));
        p64(st.data() + 16, bs < 0 ? NO_INDEX : uint64_t(bs));
        p64(st.data() + 24, be < 0 ? NO_INDEX : uint64_t(be));
        p64(st.data() + 32, uint64_t(off));
        p64(st.data() + 40, uint64_t(cap));
        out.append(st.data(), st.size());
        ++state_seen;
    }
    if (state_seen != states) {
        throw std::runtime_error("suffix-index state count mismatch");
    }
    stmt                                sq(sql, "SELECT slot,token,target FROM final_slots ORDER BY slot");
    int                                 step = sq.step();
    std::array<unsigned char, SLOT_REC> slot{};
    for (uint64_t i = 0; i < slots; i++) {
        if ((i & 8191) == 0) {
            check_cancel();
        }
        slot.fill(0);
        p32(slot.data(), UINT32_MAX);
        p64(slot.data() + 8, NO_INDEX);
        if (step == SQLITE_ROW) {
            int64_t actual = geti(sq.s, 0, "slot index");
            if (actual < 0 || uint64_t(actual) < i) {
                throw std::runtime_error("suffix-index slot order invalid");
            }
            if (uint64_t(actual) == i) {
                int64_t t = geti(sq.s, 1, "slot token"), target = geti(sq.s, 2, "slot target");
                if (t < 0 || uint64_t(t) >= vocab || target < 0 || uint64_t(target) >= states) {
                    throw std::runtime_error("suffix-index occupied slot malformed");
                }
                p32(slot.data(), uint32_t(t));
                p64(slot.data() + 8, uint64_t(target));
                step = sq.step();
            }
        }
        out.append(slot.data(), slot.size());
    }
    if (step != SQLITE_DONE) {
        throw std::runtime_error("suffix-index slot table extends past declared size");
    }
    descriptor d;
    d.scope_sha256     = scope;
    d.n_vocab          = vocab;
    d.source_count     = sources;
    d.token_count      = tokens;
    d.state_count      = states;
    d.transition_slots = slots;
    d.logical_bytes    = total;
    return d;
}

descriptor builder::finish(llama_storage::write_sink & out) {
    if (!pimpl) {
        throw std::runtime_error("suffix-index builder moved from");
    }
    try {
        pimpl->ensure();
        if (pimpl->open_source) {
            throw std::runtime_error("suffix-index has unclosed source");
        }
        pimpl->check_cancel();
        pimpl->build_automaton();
        descriptor d = pimpl->write_index(out);
        pimpl->sql.exec("COMMIT");
        pimpl->finished = true;
        return d;
    } catch (...) {
        pimpl->failed = true;
        throw;
    }
}

uint64_t builder::resident_budget_bytes() const noexcept {
    return pimpl ? pimpl->ticket.bytes() : 0;
}

uint64_t builder::sqlite_cache_used_bytes() const noexcept {
    return pimpl ? pimpl->sql.cache_peak : 0;
}

uint64_t builder::scratch_file_bytes() const noexcept {
    if (!pimpl) {
        return 0;
    }
    try {
        return std::filesystem::file_size(pimpl->scratch / "sam-build.sqlite");
    } catch (...) {
        return 0;
    }
}

bool builder::close_and_discard_scratch(std::string & error) noexcept {
    error.clear();
    if (!pimpl) return true;
    try {
#if defined(_WIN32)
        auto pins = std::move(pimpl->owned.pin);
        auto file_pin = std::move(pimpl->scratch_file_pin);
        const auto path = pimpl->scratch;
        const auto expected_file = pimpl->scratch_file_id;
        FILE_ID_INFO expected_directory{};
        if (!pins || pins->ancestors.empty() || !file_pin ||
                !GetFileInformationByHandleEx(pins->ancestors.back()->value, FileIdInfo,
                        &expected_directory, sizeof(expected_directory))) {
            throw std::runtime_error("suffix-index scratch cleanup identity unavailable");
        }
        // Statements, SQLite, and its workspace close before deletion. Parent
        // directory pins and the original file identity remain held throughout.
        pimpl.reset();
        auto dispose_exact = [](const std::filesystem::path & target, const FILE_ID_INFO & expected, bool directory) {
            pinned_directory::handle handle;
            handle.value = CreateFileW(target.c_str(), DELETE | FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_OPEN_REPARSE_POINT | (directory ? FILE_FLAG_BACKUP_SEMANTICS : 0), nullptr);
            FILE_ID_INFO actual{};
            FILE_ATTRIBUTE_TAG_INFO tag{};
            if (handle.value == INVALID_HANDLE_VALUE ||
                    !GetFileInformationByHandleEx(handle.value, FileIdInfo, &actual, sizeof(actual)) ||
                    !GetFileInformationByHandleEx(handle.value, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                    (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
                    bool(tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != directory ||
                    actual.VolumeSerialNumber != expected.VolumeSerialNumber ||
                    std::memcmp(&actual.FileId, &expected.FileId, sizeof(actual.FileId))) {
                throw std::runtime_error("suffix-index scratch cleanup identity changed");
            }
            FILE_DISPOSITION_INFO disposition{TRUE};
            if (!SetFileInformationByHandle(handle.value, FileDispositionInfo, &disposition, sizeof(disposition))) {
                throw std::runtime_error("suffix-index exact scratch removal refused (possibly nonempty directory)");
            }
        };
        dispose_exact(path / "sam-build.sqlite", expected_file, false);
        file_pin.reset();
        // Release only the leaf pin. Its parent/ancestor chain remains pinned;
        // a raced replacement is rejected by the captured directory file ID.
        pins->ancestors.pop_back();
        dispose_exact(path, expected_directory, true);
        return true;
#else
        throw std::runtime_error("suffix-index descriptor-safe scratch cleanup is not implemented on this platform");
#endif
    } catch (const std::exception & e) {
        pimpl.reset();
        try { error = e.what(); } catch (...) {}
    } catch (...) {
        pimpl.reset();
        try { error = "suffix-index exact scratch cleanup failed"; } catch (...) {}
    }
    return false;
}

struct index::impl {
    struct cache_page {
        bool                            valid  = false;
        uint64_t                        number = 0, age = 0;
        std::array<unsigned char, 4096> bytes{};
        size_t                          valid_bytes = 0;
    };

    std::shared_ptr<llama_storage::verified_reader> reader;
    llama_storage::workspace_ticket                 ticket;
    std::vector<cache_page>                         pages;
    mutable std::mutex                              mutex;
    uint64_t resident_budget = 0, source_count = 0, token_count = 0, state_count = 0, slots = 0, logical = 0;
    uint64_t source_off = 0, token_off = 0, state_off = 0, slot_off = 0, cache_age = 0;
    mutable std::atomic<uint64_t> reads{ 0 }, hits{ 0 }, misses{ 0 };
    mutable bool                  poisoned = false;
    uint32_t                      vocab    = 0;

    impl(std::shared_ptr<llama_storage::verified_reader> r, uint64_t budget) :
        reader(std::move(r)),
        ticket(reserve_workspace(budget)),
        resident_budget(budget) {
        size_t cache_bytes = size_t(std::min<uint64_t>(256 * 1024, std::max<uint64_t>(4096, budget / 4)));
        pages.resize(std::max<size_t>(1, cache_bytes / 4096));
    }

    void read(uint64_t off, void * dst, size_t n) const {
        auto * out = static_cast<unsigned char *>(dst);
        if (off > logical || uint64_t(n) > logical - off) {
            throw std::runtime_error("suffix-index read is outside logical bounds");
        }
        while (n) {
            uint64_t     pn    = off / 4096;
            size_t       in    = size_t(off % 4096);
            cache_page * found = nullptr;
            for (auto & pg : const_cast<std::vector<cache_page> &>(pages)) {
                if (pg.valid && pg.number == pn) {
                    found = &pg;
                    break;
                }
            }
            if (found) {
                ++const_cast<impl *>(this)->hits;
                found->age = ++const_cast<impl *>(this)->cache_age;
            } else {
                ++const_cast<impl *>(this)->misses;
                auto & list = const_cast<std::vector<cache_page> &>(pages);
                found       = &list.front();
                for (auto & pg : list) {
                    if (!pg.valid || pg.age < found->age) {
                        found = &pg;
                    }
                }
                found->valid       = false;
                found->valid_bytes = 0;
                uint64_t start     = pn * 4096;
                size_t   bytes     = size_t(std::min<uint64_t>(4096, logical - start));
                ++const_cast<impl *>(this)->reads;
                try {
                    reader->read_at(start, found->bytes.data(), bytes);
                } catch (const llama_storage::workspace_busy_error &) {
                    // Optional drafting yields to mandatory cache I/O; the
                    // unfilled page stays invalid, but the index is not corrupt.
                    throw;
                } catch (...) {
                    const_cast<impl *>(this)->poisoned = true;
                    throw;
                }
                found->valid_bytes = bytes;
                found->number      = pn;
                found->age         = ++const_cast<impl *>(this)->cache_age;
                found->valid       = true;
            }
            if (in >= found->valid_bytes) {
                const_cast<impl *>(this)->poisoned = true;
                throw std::runtime_error("suffix-index cached page is truncated");
            }
            size_t take = std::min(n, found->valid_bytes - in);
            std::memcpy(out, found->bytes.data() + in, take);
            off += take;
            out += take;
            n -= take;
        }
    }

    void state_record(uint64_t   id,
                      uint64_t & len,
                      uint64_t & link,
                      uint64_t & best_src,
                      uint64_t & best_end,
                      uint64_t & off,
                      uint64_t & cap) const {
        if (id >= state_count) {
            throw std::runtime_error("suffix-index state ID is out of bounds");
        }
        unsigned char b[STATE_REC];
        uint64_t      at = state_off + id * STATE_REC;
        read(at, b, sizeof(b));
        len      = g64(b);
        link     = g64(b + 8);
        best_src = g64(b + 16);
        best_end = g64(b + 24);
        off      = g64(b + 32);
        cap      = g64(b + 40);
        uint64_t maxlen;
        if (!add64(token_count, source_count, maxlen) || len > maxlen) {
            throw std::runtime_error("suffix-index state length is invalid");
        }
        if (id == 0) {
            if (len || link != NO_INDEX) {
                throw std::runtime_error("suffix-index root state is invalid");
            }
        } else if (link >= state_count) {
            throw std::runtime_error("suffix-index suffix link is invalid");
        }
        if (best_src != NO_INDEX && best_src >= source_count) {
            throw std::runtime_error("suffix-index state source is invalid");
        }
        if (best_src == NO_INDEX && best_end != NO_INDEX) {
            throw std::runtime_error("suffix-index best-end sentinel mismatch");
        }
        if (best_src != NO_INDEX && best_end == NO_INDEX) {
            throw std::runtime_error("suffix-index best-source sentinel mismatch");
        }
        if (off > slots || cap > slots - off || (cap && (cap & (cap - 1)))) {
            throw std::runtime_error("suffix-index transition table bounds are invalid");
        }
    }

    bool transition(uint64_t state, uint32_t tok, uint64_t & target) const {
        uint64_t len, link, bs, be, off, cap;
        state_record(state, len, link, bs, be, off, cap);
        if (!cap) {
            return false;
        }
        uint64_t local = token_hash(tok) & (cap - 1);
        for (uint64_t i = 0; i < cap; i++) {
            unsigned char b[SLOT_REC];
            read(slot_off + (off + local) * SLOT_REC, b, sizeof(b));
            uint32_t found    = g32(b);
            uint32_t reserved = g32(b + 4);
            uint64_t to       = g64(b + 8);
            if (reserved) {
                throw std::runtime_error("suffix-index transition reserved field is nonzero");
            }
            if (found == UINT32_MAX) {
                if (to != NO_INDEX) {
                    throw std::runtime_error("suffix-index empty transition target is invalid");
                }
                return false;
            }
            if (found >= vocab || to >= state_count) {
                throw std::runtime_error("suffix-index transition record is corrupt");
            }
            if (found == tok) {
                target = to;
                return true;
            }
            local = (local + 1) & (cap - 1);
        }
        throw std::runtime_error("suffix-index transition table has no empty slot");
    }

    struct source_record {
        std::string key, hash;
        uint64_t    offset = 0, count = 0;
    };

    source_record source(uint64_t id) const {
        if (id >= source_count) {
            throw std::runtime_error("suffix-index source index is invalid");
        }
        unsigned char b[SRC_REC];
        read(source_off + id * SRC_REC, b, sizeof(b));
        uint16_t n = g16(b);
        if (!n || n > 256) {
            throw std::runtime_error("suffix-index source key length is invalid");
        }
        for (int i = 2; i < 8; i++) {
            if (b[i]) {
                throw std::runtime_error("suffix-index source reserved bytes are nonzero");
            }
        }
        auto off = g64(b + 8), count = g64(b + 16);
        if (off > token_count || count > token_count - off) {
            throw std::runtime_error("suffix-index source token bounds are invalid");
        }
        static const char h[] = "0123456789abcdef";
        std::string       hash;
        hash.resize(64);
        for (size_t i = 0; i < 32; i++) {
            hash[2 * i]     = h[b[24 + i] >> 4];
            hash[2 * i + 1] = h[b[24 + i] & 15];
        }
        std::string key(reinterpret_cast<char *>(b + 56), n);
        if (key.find('\0') != std::string::npos) {
            throw std::runtime_error("suffix-index source key contains NUL");
        }
        for (size_t i = n; i < 256; i++) {
            if (b[56 + i]) {
                throw std::runtime_error("suffix-index source key padding is nonzero");
            }
        }
        return { std::move(key), std::move(hash), off, count };
    }
};

index::index(std::unique_ptr<impl> s) : pimpl(std::move(s)) {}

index::~index()                             = default;
index::index(index &&) noexcept             = default;
index & index::operator=(index &&) noexcept = default;

std::unique_ptr<index> index::open(std::shared_ptr<llama_storage::verified_reader> reader,
                                   const std::string &                             scope,
                                   uint32_t                                        vocab,
                                   uint64_t                                        budget,
                                   std::string &                                   error) {
    error.clear();
    try {
        if (!reader) {
            throw std::invalid_argument("suffix-index reader is null");
        }
        if (reader->provenance() != llama_storage::stream_provenance::expected_root) {
            throw std::runtime_error("suffix-index requires an externally expected-root reader");
        }
        auto expected_scope = parse_hash(scope);
        if (!vocab || vocab > uint32_t(INT32_MAX)) {
            throw std::invalid_argument("suffix-index vocabulary is invalid");
        }
        if (reader->logical_size() < HEADER) {
            throw std::runtime_error("suffix-index header is truncated");
        }
        auto p     = std::make_unique<impl>(std::move(reader), budget);
        p->logical = p->reader->logical_size();
        unsigned char h[HEADER];
        p->reader->read_at(0, h, sizeof(h));
        if (std::memcmp(h, "LLSAM001", 8) || g32(h + 8) != VERSION || g32(h + 12) != HEADER || g32(h + 16) != vocab ||
            g32(h + 20) != 0) {
            throw std::runtime_error("suffix-index header magic/version/vocabulary is invalid");
        }
        for (size_t i = 112; i < 128; i++) {
            if (h[i]) {
                throw std::runtime_error("suffix-index header reserved bytes are nonzero");
            }
        }
        for (size_t i = 160; i < HEADER; i++) {
            if (h[i]) {
                throw std::runtime_error("suffix-index header reserved bytes are nonzero");
            }
        }
        if (std::memcmp(h + 128, expected_scope.data(), 32)) {
            throw std::runtime_error("suffix-index scope identity mismatch");
        }
        p->vocab        = vocab;
        p->source_count = g64(h + 24);
        p->token_count  = g64(h + 32);
        p->state_count  = g64(h + 40);
        p->slots        = g64(h + 48);
        p->source_off   = g64(h + 56);
        p->token_off    = g64(h + 64);
        p->state_off    = g64(h + 72);
        p->slot_off     = g64(h + 80);
        uint64_t total  = g64(h + 88);
        if (g32(h + 96) != SRC_REC || g32(h + 100) != 4 || g32(h + 104) != STATE_REC || g32(h + 108) != SLOT_REC ||
            p->source_off != HEADER || !p->state_count || total != p->logical) {
            throw std::runtime_error("suffix-index header layout is invalid");
        }
        uint64_t sb, tb, stb, slb, token_off, state_off, slot_off, computed;
        if (!mul64(p->source_count, SRC_REC, sb) || !mul64(p->token_count, 4, tb) ||
            !mul64(p->state_count, STATE_REC, stb) || !mul64(p->slots, SLOT_REC, slb) ||
            !add64(HEADER, sb, token_off) || !add64(token_off, tb, state_off) || !add64(state_off, stb, slot_off) ||
            !add64(slot_off, slb, computed) || token_off != p->token_off || state_off != p->state_off ||
            slot_off != p->slot_off || computed != total || computed > FILE_MAX) {
            throw std::runtime_error("suffix-index section offsets overflow or disagree");
        }
        if (p->reader->descriptor().logical_bytes != p->logical) {
            throw std::runtime_error("suffix-index storage descriptor length mismatch");
        }
        return std::unique_ptr<index>(new index(std::move(p)));
    } catch (const llama_storage::workspace_busy_error &) {
        error.clear();
        throw;
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    } catch (...) {
        error = "suffix-index open failed";
        return {};
    }
}

bool index::draft(const llama_tokens & prompt, size_t max_tokens, match & out, std::string & error) const {
    out = {};
    error.clear();
    if (!pimpl) {
        error = "suffix-index is moved from";
        return false;
    }
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    try {
        if (pimpl->poisoned) {
            throw std::runtime_error("suffix-index reader is poisoned after an integrity failure");
        }
        if (!max_tokens || prompt.empty()) {
            return false;
        }
        if (max_tokens > pimpl->resident_budget / (2 * sizeof(llama_token))) {
            throw std::runtime_error("suffix-index requested draft exceeds resident budget");
        }
        // No eligible source suffix can exceed the entire indexed corpus.
        // Validate every supplied token, but avoid walking old query tokens
        // that cannot affect the final suffix. This is a corpus-derived exact
        // bound, not a configurable history/disk cap or approximate matcher.
        if (std::any_of(prompt.begin(), prompt.end(), [&](llama_token token) {
                return token < 0 || uint64_t(token) >= pimpl->vocab;
            })) {
            throw std::invalid_argument("suffix-index query token outside vocabulary");
        }
        const size_t tail_size = static_cast<size_t>(std::min<uint64_t>(prompt.size(), pimpl->token_count));
        uint64_t state = 0, matched = 0;
        for (auto it = prompt.end() - tail_size; it != prompt.end(); ++it) {
            const llama_token token = *it;
            uint64_t target    = 0;
            bool     found     = false;
            uint64_t fallbacks = 0;
            while (true) {
                if (pimpl->transition(state, uint32_t(token), target)) {
                    found = true;
                    break;
                }
                if (state == 0) {
                    break;
                }
                if (++fallbacks > pimpl->state_count) {
                    throw std::runtime_error("suffix-index suffix-link walk exceeded state count");
                }
                uint64_t child_len, link, best_source, best_end, table_offset, table_cap;
                pimpl->state_record(state, child_len, link, best_source, best_end, table_offset, table_cap);
                if (link == NO_INDEX) {
                    throw std::runtime_error("suffix-index suffix-link chain is invalid");
                }
                uint64_t parent_len, parent_link, parent_source, parent_end, parent_offset, parent_cap;
                pimpl->state_record(link, parent_len, parent_link, parent_source, parent_end, parent_offset,
                                    parent_cap);
                if (parent_len >= child_len) {
                    throw std::runtime_error("suffix-index suffix-link length is not decreasing");
                }
                state   = link;
                matched = std::min(matched, parent_len);
            }
            if (found) {
                state = target;
                ++matched;
            } else {
                state   = 0;
                matched = 0;
            }
        }
        uint64_t fallbacks = 0;
        while (matched) {
            if (++fallbacks > pimpl->state_count) {
                throw std::runtime_error("suffix-index candidate walk exceeded state count");
            }
            uint64_t len, link, best_source, best_end, table_offset, table_cap;
            pimpl->state_record(state, len, link, best_source, best_end, table_offset, table_cap);
            if (matched > len) {
                throw std::runtime_error("suffix-index match length exceeds state");
            }
            if (best_source != NO_INDEX) {
                auto src = pimpl->source(best_source);
                if (best_end >= src.count || best_end == NO_INDEX) {
                    throw std::runtime_error("suffix-index eligible endpoint exceeds source");
                }
                const uint64_t continuation = best_end + 1;
                if (continuation >= src.count || matched > continuation) {
                    throw std::runtime_error("suffix-index candidate does not have an eligible continuation");
                }
                const uint64_t count = std::min<uint64_t>(max_tokens, src.count - continuation);
                if (!count || count > SIZE_MAX / sizeof(llama_token)) {
                    throw std::runtime_error("suffix-index continuation length is invalid");
                }
                out.continuation.resize(size_t(count));
                uint64_t global_token, byte_offset;
                if (!add64(src.offset, continuation, global_token) || !mul64(global_token, 4, byte_offset) ||
                    !add64(pimpl->token_off, byte_offset, byte_offset)) {
                    throw std::runtime_error("suffix-index continuation byte offset overflow");
                }
                std::array<unsigned char, 4096> buffer{};
                uint64_t                        copied = 0;
                while (copied < count) {
                    const size_t take = size_t(std::min<uint64_t>(count - copied, buffer.size() / 4));
                    pimpl->read(byte_offset + copied * 4, buffer.data(), take * 4);
                    for (size_t i = 0; i < take; ++i) {
                        const uint32_t value = g32(buffer.data() + i * 4);
                        if (value >= pimpl->vocab || value > uint32_t(INT32_MAX)) {
                            throw std::runtime_error("suffix-index continuation token is corrupt");
                        }
                        out.continuation[size_t(copied) + i] = llama_token(value);
                    }
                    copied += take;
                }
                out.source_key          = std::move(src.key);
                out.payload_sha256      = std::move(src.hash);
                out.source_index        = best_source;
                out.continuation_offset = continuation;
                out.matched_tokens      = matched;
                return true;
            }
            if (link == NO_INDEX || state == 0) {
                break;
            }
            uint64_t parent_len, parent_link, parent_source, parent_end, parent_offset, parent_cap;
            pimpl->state_record(link, parent_len, parent_link, parent_source, parent_end, parent_offset, parent_cap);
            if (parent_len >= len) {
                throw std::runtime_error("suffix-index suffix-link length is not decreasing");
            }
            state   = link;
            matched = std::min(matched, parent_len);
        }
        return false;
    } catch (const llama_storage::workspace_busy_error &) {
        out = {};
        error.clear();
        throw;
    } catch (const std::exception & e) {
        out   = {};
        error = e.what();
        return false;
    } catch (...) {
        out   = {};
        error = "suffix-index query failed";
        return false;
    }
}

uint64_t index::source_count() const noexcept {
    return pimpl ? pimpl->source_count : 0;
}

uint64_t index::token_count() const noexcept {
    return pimpl ? pimpl->token_count : 0;
}

uint64_t index::state_count() const noexcept {
    return pimpl ? pimpl->state_count : 0;
}

uint64_t index::transition_slots() const noexcept {
    return pimpl ? pimpl->slots : 0;
}

uint64_t index::resident_budget_bytes() const noexcept {
    return pimpl ? pimpl->ticket.bytes() : 0;
}

uint64_t index::reader_read_calls() const noexcept {
    return pimpl ? pimpl->reads.load() : 0;
}

uint64_t index::cache_hits() const noexcept {
    return pimpl ? pimpl->hits.load() : 0;
}

uint64_t index::cache_misses() const noexcept {
    return pimpl ? pimpl->misses.load() : 0;
}

uint64_t index::reader_cache_bytes() const noexcept {
    return pimpl ? uint64_t(pimpl->pages.size()) * 4096 : 0;
}
}  // namespace server_disk_suffix_index
