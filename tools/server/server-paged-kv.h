#pragma once
// 1111 Paged KV across VRAM, RAM and SSD - first pure-math slice.
//
// Related source: tools/server/server-checkpoint-registry.{h,cpp} already has
// a residency_tier{vram, ram, ssd, evicted} with value-ordered per-tier byte
// placement, and src/llama-mmap.cpp aligns mmap ranges to OS pages. This slice
// is the KV page table itself: fixed-size pages mapped to the three tiers with
// per-tier capacity, fastest-first allocation with downward spill, a
// deterministic batchable migration planner (promote recent, demote cold),
// pinning and accounting. Pure bookkeeping - it never touches storage or the
// GPU.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace server_paged_kv {

constexpr size_t kTiers = 3;

enum class tier : uint8_t { vram = 0, ram = 1, ssd = 2, none = 3 };

const char * tier_name(tier value);

struct config {
    size_t page_size = 4096;                                 // bytes per page
    std::array<size_t, kTiers> capacity_pages = { 0, 0, 0 }; // vram, ram, ssd
};

struct page_entry {
    bool allocated = false;
    bool pinned = false;
    tier level = tier::none;
    uint64_t last_access = 0;
    int64_t sequence = -1; // owning sequence, -1 = unassigned
};

// One registered sequence. Shared or pinned sequences are never eviction
// victims; the active sequence is protected as well.
struct sequence_entry {
    int64_t id = -1;
    uint64_t last_use = 0; // LRU tick
    bool pinned = false;
    bool shared = false;
};

struct stats {
    std::array<size_t, kTiers> used_pages{};
    std::array<size_t, kTiers> free_pages{};
    std::array<uint64_t, kTiers> used_bytes{};
    std::array<uint64_t, kTiers> free_bytes{};
    uint64_t accesses = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t allocations = 0;
    uint64_t releases = 0;
    uint64_t promotions = 0;
    uint64_t demotions = 0;
    uint64_t failed_allocations = 0;
    uint64_t refused_migrations = 0;
    uint64_t admissions = 0;
    uint64_t evictions = 0;
};

struct page_table {
    config cfg;
    std::vector<page_entry> pages;
    std::vector<sequence_entry> sequences; // registered sequences
    int64_t active_sequence = -1;           // protected from eviction (-1 = none)
    uint64_t tick = 0;
    stats counters; // cumulative events; tier occupancy is recomputed
};

// Validates the configuration (a positive page size, no byte overflow, a
// bounded page count) and sizes the table.
bool init(page_table & table, const config & cfg, std::string * error = nullptr);

// Allocates a page in the fastest tier with room (VRAM -> RAM -> SSD). Reports
// false, counts a failed allocation and sets the error when every tier is full.
bool allocate_page(page_table & table, size_t & page_id, std::string * error = nullptr);

// Frees a page; a pinned page is refused.
bool release_page(page_table & table, size_t page_id, std::string * error = nullptr);

bool pin_page(page_table & table, size_t page_id, bool pinned, std::string * error = nullptr);

// Counts a hit (mapped) or a miss (not mapped) and refreshes the page's
// last-access tick on a hit.
bool access_page(page_table & table, size_t page_id, std::string * error = nullptr);

struct migration {
    size_t page = 0;
    tier from = tier::none;
    tier to = tier::none;
};

struct migration_plan {
    std::vector<migration> moves; // deterministic order
    std::vector<size_t> skipped;   // pinned or capacity-blocked pages
    size_t promoted = 0;
    size_t demoted = 0;
};

// Promote the most recently accessed pages one tier up (SSD -> RAM -> VRAM)
// while the target tier has room; at most max_batch moves.
migration_plan plan_promotions(const page_table & table, size_t max_batch);

// Demote the least recently used pages one tier down (VRAM -> RAM -> SSD); at
// most max_batch moves. Coldest first, so the plan cascades naturally.
migration_plan plan_demotions(const page_table & table, size_t max_batch);

// Applies a plan; moves whose target tier filled up since planning are refused
// and counted. Returns the number of applied moves.
size_t apply_migrations(page_table & table, const migration_plan & plan, std::string * error = nullptr);

// ---- payload movement ----
// The page table decides where a page should live; this store moves the bytes.
// A page owns one opaque payload - the serialized KV state of its sequence,
// produced by the caller with the existing llama state APIs (this store never
// invents a serialization). Per tier:
//   vram - a caller-provided device arena reached through `device`; one page
//          occupies [page_id * page_size, (page_id + 1) * page_size)
//   ram  - a host byte buffer owned by the store
//   ssd  - one file per page in `ssd_dir`, written atomically (tmp + rename)
// A move is always one hop (vram<->ram, ram<->ssd); moving farther chains hops.
// A move either completes at the destination or leaves the payload at the
// source (fail closed).
struct payload_io {
    // Device arena for the VRAM tier: store=true writes `host` to the device at
    // the page's offset, store=false reads the page back into `host`.
    std::function<bool(size_t page_id, uint8_t * host, size_t bytes, bool store)> device;
    std::string ssd_dir;
};

struct payload_store {
    std::set<size_t>                      vram; // pages whose payload is in the device arena
    std::map<size_t, std::vector<uint8_t>> ram; // page -> bytes (RAM tier)
    std::map<size_t, std::string>          ssd; // page -> file path (SSD tier)
    std::map<size_t, size_t>               payload_bytes; // page -> payload size
    uint64_t attached    = 0;
    uint64_t moved_down  = 0;
    uint64_t moved_up    = 0;
    uint64_t dropped     = 0; // payload released with its page
    uint64_t failed_moves = 0;
};

// Attaches a payload to an allocated page. The bytes live at the page's
// current tier: RAM/SSD keep a copy, VRAM goes through payload_io::device.
bool attach_payload(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, const uint8_t * bytes, size_t size, std::string * error = nullptr);

// True when the page owns a payload reachable at its current tier.
bool payload_resident(const page_table & table, const payload_store & store, size_t page_id);

// Reads the payload of a page from its current tier into out. The payload is
// not moved.
bool read_payload(const page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, std::vector<uint8_t> & out, std::string * error = nullptr);

// Moves a page's payload one hop (vram<->ram or ram<->ssd) and updates the
// page's tier only after the bytes arrived. A page without a payload moves as
// pure bookkeeping.
bool move_payload(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, tier to, std::string * error = nullptr);

// Releases a page and drops its payload from the tier it lives in.
bool release_page_with_payload(page_table & table, payload_store & store, size_t page_id,
        std::string * error = nullptr);

// apply_migrations for pages that own payloads: every move moves the bytes
// first; a failed payload move refuses that migration (the table is unchanged
// for it). Returns the number of applied moves.
size_t apply_migrations_with_payload(page_table & table, payload_store & store, const payload_io & io,
        const migration_plan & plan, std::string * error = nullptr);

// ---- read-through payload reader ----
// The page table knows where a page lives; this reader serves its payload from
// that tier, accounts every read per tier, refreshes the page's LRU tick and
// can promote the page one tier up on access (read-through) when the target
// tier has room. A refused promotion never fails the read.
struct reader_stats {
    uint64_t reads = 0;
    uint64_t bytes = 0;
    std::array<uint64_t, kTiers> reads_per_tier{};
    std::array<uint64_t, kTiers> bytes_per_tier{};
    uint64_t promoted_on_read = 0;
    uint64_t refused_promotions = 0;
    uint64_t failed_reads = 0;
};

bool read_payload_through(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, std::vector<uint8_t> & out, reader_stats & stats,
        bool promote_on_read = false, std::string * error = nullptr);

// Occupancy is recomputed from the page table; event counters come from the
// table's cumulative stats.
stats accounting(const page_table & table);

// ---- sequence-aware admission / eviction ----
// Pages belong to sequences; admission of a new sequence plans evictions of the
// least-recently-used sequences (never the active sequence, never pinned or
// shared pages) and apply re-checks capacity before touching anything.

bool register_sequence(page_table & table, int64_t id, bool pinned, bool shared,
        std::string * error = nullptr);
bool touch_sequence(page_table & table, int64_t id, std::string * error = nullptr);
bool set_active_sequence(page_table & table, int64_t id, std::string * error = nullptr);
bool assign_page(page_table & table, size_t page_id, int64_t sequence, std::string * error = nullptr);

struct admission_plan {
    int64_t sequence = -1;
    size_t required_pages = 0;
    size_t free_pages = 0;
    size_t evictable_pages = 0;
    bool admitted = false;
    size_t shortfall_pages = 0; // reported when not admitted
    std::vector<size_t> evict_pages;          // in eviction order
    std::vector<int64_t> evicted_sequences;   // parallel to evict_pages
};

// Plans the admission of `required_pages` for `sequence`: pages of the LRU
// sequences are chosen first (ascending page ids inside a sequence) until the
// requirement is met.
bool plan_admission(const page_table & table, int64_t sequence, size_t required_pages,
        admission_plan & out, std::string * error = nullptr);

// Applies a plan atomically: verifies every planned page is still evictable and
// that capacity suffices (stale plans are refused without any side effect),
// evicts, then allocates the required pages for the sequence.
bool apply_admission(page_table & table, admission_plan & plan, std::string * error = nullptr);

} // namespace server_paged_kv
