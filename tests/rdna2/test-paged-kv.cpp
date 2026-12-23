// 1111 Paged KV across VRAM, RAM and SSD first pure-math slice: page table,
// fastest-first allocation, migration planner, pinning and accounting.
// No model, no GPU, no I/O.
#include "server-paged-kv.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_paged_kv;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static size_t count_allocated(const page_table & table) {
    size_t n = 0;
    for (const auto & page : table.pages) if (page.allocated) ++n;
    return n;
}

static bool same_moves(const migration_plan & a, const migration_plan & b) {
    if (a.moves.size() != b.moves.size()) return false;
    for (size_t i = 0; i < a.moves.size(); ++i) {
        if (a.moves[i].page != b.moves[i].page || a.moves[i].from != b.moves[i].from ||
                a.moves[i].to != b.moves[i].to) return false;
    }
    return true;
}

int main() {
    try {
        std::string error;
        config cfg;
        cfg.page_size = 256;
        cfg.capacity_pages = { 4, 8, 16 };

        // ---- allocation spills in tier order ----
        page_table table;
        CHECK(init(table, cfg, &error));
        size_t id = 0;
        for (int i = 0; i < 5; ++i) CHECK(allocate_page(table, id, &error));
        CHECK(table.pages[0].level == tier::vram && table.pages[3].level == tier::vram);
        CHECK(table.pages[4].level == tier::ram); // spilled down
        size_t allocated = 5;
        while (allocated < 28) {
            CHECK(allocate_page(table, id, &error));
            ++allocated;
        }
        CHECK(table.pages[27].level == tier::ssd);
        stats acc = accounting(table);
        CHECK(acc.used_pages[0] == 4 && acc.used_pages[1] == 8 && acc.used_pages[2] == 16);
        CHECK(acc.free_pages[0] == 0 && acc.free_pages[1] == 0 && acc.free_pages[2] == 0);
        CHECK(acc.used_bytes[0] == 4 * 256 && acc.used_bytes[1] == 8 * 256);
        CHECK(acc.free_bytes[2] == 0);

        // ---- exhaustion is reported, not silently dropped ----
        CHECK(!allocate_page(table, id, &error));
        CHECK(!error.empty());
        acc = accounting(table);
        CHECK(acc.failed_allocations == 1);
        CHECK(acc.allocations == 28);
        CHECK(count_allocated(table) == 28);

        // ---- a released fast-tier slot is reused first ----
        CHECK(release_page(table, 2, &error));
        CHECK(allocate_page(table, id, &error));
        CHECK(id == 2 && table.pages[2].level == tier::vram);
        acc = accounting(table);
        CHECK(acc.releases == 1 && acc.allocations == 29);

        // ---- hits and misses ----
        page_table small;
        config small_cfg;
        small_cfg.page_size = 512;
        small_cfg.capacity_pages = { 2, 2, 2 };
        CHECK(init(small, small_cfg, &error));
        CHECK(allocate_page(small, id, &error));
        CHECK(allocate_page(small, id, &error));
        CHECK(access_page(small, 0, &error));
        CHECK(release_page(small, 1, &error));
        CHECK(!access_page(small, 1, &error)); // valid id, unmapped -> miss
        acc = accounting(small);
        CHECK(acc.hits == 1 && acc.misses == 1 && acc.accesses == 2);
        CHECK(!access_page(small, 99, &error)); // out of range is not a miss
        CHECK(accounting(small).misses == 1);

        // ---- promotion of a recently accessed page ----
        page_table promote;
        CHECK(init(promote, cfg, &error));
        for (int i = 0; i < 14; ++i) CHECK(allocate_page(promote, id, &error)); // vram+ram full, 2 in ssd
        CHECK(promote.pages[12].level == tier::ssd && promote.pages[13].level == tier::ssd);
        CHECK(access_page(promote, 12, &error));
        CHECK(access_page(promote, 13, &error)); // most recent
        CHECK(release_page(promote, 4, &error)); // one RAM slot frees up
        const migration_plan up = plan_promotions(promote, 1);
        CHECK(up.moves.size() == 1);
        CHECK(up.moves[0].page == 13 && up.moves[0].from == tier::ssd && up.moves[0].to == tier::ram);
        CHECK(up.promoted == 1 && up.demoted == 0);
        CHECK(same_moves(up, plan_promotions(promote, 1))); // deterministic
        CHECK(apply_migrations(promote, up, &error) == 1);
        CHECK(promote.pages[13].level == tier::ram);
        acc = accounting(promote);
        CHECK(acc.promotions == 1 && acc.demotions == 0);

        // ---- demotion under pressure: pinning and batching ----
        page_table demote;
        CHECK(init(demote, cfg, &error));
        for (int i = 0; i < 8; ++i) CHECK(allocate_page(demote, id, &error)); // 4 vram + 4 ram
        for (size_t i = 0; i < 8; ++i) CHECK(access_page(demote, i, &error));
        CHECK(pin_page(demote, 0, true, &error));
        CHECK(pin_page(demote, 1, true, &error));
        const migration_plan batched = plan_demotions(demote, 2);
        CHECK(batched.moves.size() <= 2);
        CHECK(batched.demoted == batched.moves.size());
        bool pinned_never_moved = true;
        for (const auto & move : batched.moves) pinned_never_moved = pinned_never_moved && move.page != 0 && move.page != 1;
        CHECK(pinned_never_moved);
        const migration_plan big = plan_demotions(demote, 100);
        bool pinned_skipped = std::find(big.skipped.begin(), big.skipped.end(), 0) != big.skipped.end() &&
                std::find(big.skipped.begin(), big.skipped.end(), 1) != big.skipped.end();
        CHECK(pinned_skipped);
        bool no_pinned_move = true;
        for (const auto & move : big.moves) no_pinned_move = no_pinned_move && move.page != 0 && move.page != 1;
        CHECK(no_pinned_move);
        // Coldest first: pages 0..7 were accessed in order, so 0 is coldest but pinned.
        CHECK(!big.moves.empty() && big.moves[0].page == 2);
        // Applying stays within every tier's capacity.
        CHECK(apply_migrations(demote, big, &error) == big.moves.size());
        acc = accounting(demote);
        bool within_capacity = true;
        for (size_t t = 0; t < kTiers; ++t) within_capacity = within_capacity && acc.used_pages[t] <= demote.cfg.capacity_pages[t];
        CHECK(within_capacity);
        CHECK(acc.demotions == big.demoted);

        // ---- a stale plan is refused at apply time ----
        page_table stale;
        CHECK(init(stale, cfg, &error));
        for (int i = 0; i < 12; ++i) CHECK(allocate_page(stale, id, &error)); // vram + ram full
        CHECK(release_page(stale, 4, &error)); // ram has one slot
        const migration_plan stale_plan = plan_demotions(stale, 1);
        CHECK(stale_plan.moves.size() == 1 && stale_plan.moves[0].to == tier::ram);
        CHECK(allocate_page(stale, id, &error)); // refills the RAM slot
        CHECK(apply_migrations(stale, stale_plan, &error) == 0);
        CHECK(accounting(stale).refused_migrations == 1);
        CHECK(stale.pages[stale_plan.moves[0].page].level == tier::vram);

        // ---- accounting stays consistent after a mixed sequence ----
        page_table mixed;
        CHECK(init(mixed, cfg, &error));
        for (int i = 0; i < 20; ++i) CHECK(allocate_page(mixed, id, &error));
        for (size_t i = 0; i < 10; ++i) CHECK(access_page(mixed, i, &error));
        CHECK(pin_page(mixed, 5, true, &error));
        CHECK(release_page(mixed, 6, &error));
        CHECK(release_page(mixed, 7, &error));
        size_t applied = 0;
        applied += apply_migrations(mixed, plan_demotions(mixed, 4), &error);
        applied += apply_migrations(mixed, plan_promotions(mixed, 4), &error);
        acc = accounting(mixed);
        bool tiers_consistent = true;
        for (size_t t = 0; t < kTiers; ++t) {
            tiers_consistent = tiers_consistent &&
                    acc.used_pages[t] + acc.free_pages[t] == mixed.cfg.capacity_pages[t] &&
                    acc.used_bytes[t] == uint64_t(acc.used_pages[t]) * mixed.cfg.page_size &&
                    acc.free_bytes[t] == uint64_t(acc.free_pages[t]) * mixed.cfg.page_size;
        }
        CHECK(tiers_consistent);
        CHECK(acc.used_pages[0] + acc.used_pages[1] + acc.used_pages[2] == count_allocated(mixed));
        CHECK(acc.accesses == acc.hits + acc.misses);
        CHECK(acc.promotions + acc.demotions == applied);
        bool entries_consistent = true;
        for (const auto & page : mixed.pages) {
            entries_consistent = entries_consistent &&
                    (page.allocated ? (page.level != tier::none) : (page.level == tier::none));
        }
        CHECK(entries_consistent);
        CHECK(accounting(mixed).used_pages == acc.used_pages); // deterministic recompute

        // ---- edge cases ----
        // Zero pages.
        page_table none;
        config none_cfg;
        none_cfg.page_size = 128;
        CHECK(init(none, none_cfg, &error));
        CHECK(!allocate_page(none, id, &error));
        CHECK(accounting(none).failed_allocations == 1);
        CHECK(accounting(none).used_pages[0] == 0 && accounting(none).free_pages[0] == 0);
        CHECK(plan_promotions(none, 4).moves.empty() && plan_demotions(none, 4).moves.empty());
        // Zero capacity for the fastest tier: allocation starts at RAM.
        page_table no_vram;
        config no_vram_cfg;
        no_vram_cfg.page_size = 128;
        no_vram_cfg.capacity_pages = { 0, 2, 2 };
        CHECK(init(no_vram, no_vram_cfg, &error));
        CHECK(allocate_page(no_vram, id, &error));
        CHECK(no_vram.pages[id].level == tier::ram);
        CHECK(plan_promotions(no_vram, 4).moves.empty()); // nowhere to promote to
        // All pages pinned: nothing demotes.
        page_table pinned_table;
        config pinned_cfg;
        pinned_cfg.page_size = 128;
        pinned_cfg.capacity_pages = { 2, 2, 0 };
        CHECK(init(pinned_table, pinned_cfg, &error));
        for (int i = 0; i < 4; ++i) CHECK(allocate_page(pinned_table, id, &error));
        for (size_t i = 0; i < 4; ++i) CHECK(pin_page(pinned_table, i, true, &error));
        const migration_plan pinned_plan = plan_demotions(pinned_table, 10);
        CHECK(pinned_plan.moves.empty() && pinned_plan.skipped.size() == 4);

        // ---- invalid configurations and operations are refused ----
        page_table refused;
        config bad_cfg;
        bad_cfg.page_size = 0;
        CHECK(!init(refused, bad_cfg, &error));
        error.clear();
        bad_cfg.page_size = 128;
        bad_cfg.capacity_pages = { (1u << 25), 0, 0 };
        CHECK(!init(refused, bad_cfg, &error));
        CHECK(!error.empty());
        CHECK(!release_page(mixed, 99999, &error));
        CHECK(!pin_page(mixed, 99999, true, &error));
        CHECK(pin_page(mixed, 5, false, &error)); // unpin
        CHECK(pin_page(mixed, 5, true, &error));  // re-pin
        CHECK(!release_page(mixed, 5, &error));   // pinned release is refused
        page_table fresh;
        CHECK(init(fresh, cfg, &error));
        CHECK(!release_page(fresh, 0, &error)); // never allocated
        CHECK(!pin_page(fresh, 0, true, &error));
        CHECK(!access_page(fresh, 0, &error));  // valid but unmapped -> miss
        CHECK(accounting(fresh).misses == 1);

        // ---- sequence-aware admission and eviction ----
        {
            page_table seq_table;
            config seq_cfg;
            seq_cfg.page_size = 128;
            seq_cfg.capacity_pages = { 2, 2, 2 }; // 6 pages
            CHECK(init(seq_table, seq_cfg, &error));
            CHECK(register_sequence(seq_table, 10, false, false, &error));
            CHECK(register_sequence(seq_table, 11, false, false, &error));
            CHECK(register_sequence(seq_table, 12, false, false, &error));
            CHECK(register_sequence(seq_table, 13, false, false, &error));
            CHECK(set_active_sequence(seq_table, 12, &error));
            CHECK(!register_sequence(seq_table, 13, false, false, &error)); // duplicate
            CHECK(!touch_sequence(seq_table, 99, &error));                   // unknown
            CHECK(!set_active_sequence(seq_table, 99, &error));
            size_t ids[6];
            for (int i = 0; i < 6; ++i) CHECK(allocate_page(seq_table, ids[i], &error));
            CHECK(assign_page(seq_table, ids[0], 10, &error));
            CHECK(assign_page(seq_table, ids[1], 10, &error));
            CHECK(assign_page(seq_table, ids[2], 11, &error));
            CHECK(assign_page(seq_table, ids[3], 11, &error));
            CHECK(assign_page(seq_table, ids[4], 12, &error));
            CHECK(assign_page(seq_table, ids[5], 12, &error));
            CHECK(!assign_page(seq_table, ids[0], 11, &error)); // belongs to 10
            // LRU order: 10 oldest, then 11, then 12 (the active one).
            CHECK(touch_sequence(seq_table, 10, &error));
            CHECK(touch_sequence(seq_table, 11, &error));
            CHECK(touch_sequence(seq_table, 12, &error));
            admission_plan admission;
            CHECK(plan_admission(seq_table, 13, 3, admission, &error));
            CHECK(admission.admitted);
            CHECK(admission.free_pages == 0);
            CHECK(admission.evict_pages.size() == 3);
            CHECK(admission.evicted_sequences[0] == 10 && admission.evicted_sequences[1] == 10 &&
                    admission.evicted_sequences[2] == 11);
            CHECK(admission.evict_pages[0] == ids[0] && admission.evict_pages[1] == ids[1]);
            bool active_protected = true;
            for (const int64_t evicted : admission.evicted_sequences) active_protected = active_protected && evicted != 12;
            CHECK(active_protected);
            // Determinism.
            admission_plan admission_again;
            CHECK(plan_admission(seq_table, 13, 3, admission_again, &error));
            CHECK(admission_again.evict_pages == admission.evict_pages);
            CHECK(admission_again.evicted_sequences == admission.evicted_sequences);
            // Apply: evicts 3, allocates 3 for the new sequence.
            CHECK(apply_admission(seq_table, admission, &error));
            stats seq_stats = accounting(seq_table);
            CHECK(seq_stats.evictions == 3 && seq_stats.admissions == 1);
            bool accounting_ok = true;
            for (size_t t = 0; t < kTiers; ++t) {
                accounting_ok = accounting_ok &&
                        seq_stats.used_pages[t] + seq_stats.free_pages[t] == seq_table.cfg.capacity_pages[t];
            }
            CHECK(accounting_ok);
            size_t allocated_now = 0;
            for (const auto & page : seq_table.pages) if (page.allocated) ++allocated_now;
            CHECK(allocated_now == 6);
            CHECK(seq_table.pages[ids[4]].sequence == 12 && seq_table.pages[ids[5]].sequence == 12);
            // Accessing a page touches its sequence, so 10 is no longer LRU.
            CHECK(access_page(seq_table, ids[4], &error));
            CHECK(touch_sequence(seq_table, 12, &error));
        }

        // ---- pins and shortfall ----
        {
            page_table pinned_table;
            config pinned_cfg;
            pinned_cfg.page_size = 128;
            pinned_cfg.capacity_pages = { 2, 2, 2 };
            CHECK(init(pinned_table, pinned_cfg, &error));
            CHECK(register_sequence(pinned_table, 20, false, false, &error));
            CHECK(register_sequence(pinned_table, 21, true, false, &error)); // pinned sequence
            CHECK(register_sequence(pinned_table, 22, false, false, &error));
            CHECK(register_sequence(pinned_table, 23, false, false, &error));
            CHECK(set_active_sequence(pinned_table, 22, &error));
            size_t pinned_ids[6];
            for (int i = 0; i < 6; ++i) CHECK(allocate_page(pinned_table, pinned_ids[i], &error));
            for (int i = 0; i < 2; ++i) CHECK(assign_page(pinned_table, pinned_ids[i], 20, &error));
            for (int i = 2; i < 4; ++i) CHECK(assign_page(pinned_table, pinned_ids[i], 21, &error));
            for (int i = 4; i < 6; ++i) CHECK(assign_page(pinned_table, pinned_ids[i], 22, &error));
            CHECK(touch_sequence(pinned_table, 20, &error));
            CHECK(touch_sequence(pinned_table, 21, &error));
            admission_plan pinned_plan;
            CHECK(plan_admission(pinned_table, 23, 3, pinned_plan, &error));
            // Only sequence 20 is evictable: 2 pages, one short.
            CHECK(!pinned_plan.admitted);
            CHECK(pinned_plan.evictable_pages == 2);
            CHECK(pinned_plan.shortfall_pages == 1);
            CHECK(pinned_plan.evict_pages.size() == 2 && pinned_plan.evicted_sequences[0] == 20);
            // A page-level pin has the same effect on one page of 21.
            pinned_table.pages[pinned_ids[2]].pinned = true;
            CHECK(plan_admission(pinned_table, 23, 1, pinned_plan, &error));
            CHECK(pinned_plan.admitted);
            pinned_table.pages[pinned_ids[2]].pinned = false;
            // A large requirement reports the full shortfall.
            CHECK(plan_admission(pinned_table, 23, 10, pinned_plan, &error));
            CHECK(!pinned_plan.admitted && pinned_plan.shortfall_pages == 8);
            // A stale plan is refused at apply time without side effects.
            CHECK(plan_admission(pinned_table, 23, 1, pinned_plan, &error));
            CHECK(pinned_plan.admitted);
            CHECK(set_active_sequence(pinned_table, 20, &error)); // the victim becomes active
            const stats before = accounting(pinned_table);
            CHECK(!apply_admission(pinned_table, pinned_plan, &error));
            const stats after = accounting(pinned_table);
            CHECK(before.evictions == after.evictions && before.used_pages == after.used_pages);
            // A refused (not admitted) plan cannot be applied either.
            admission_plan refused_plan;
            CHECK(plan_admission(pinned_table, 23, 10, refused_plan, &error));
            CHECK(!apply_admission(pinned_table, refused_plan, &error));
        }

        // ---- payload movement: bytes really cross tiers ----
        {
            page_table tier_table;
            config tier_cfg;
            tier_cfg.page_size = 64;
            tier_cfg.capacity_pages = { 2, 2, 2 };
            CHECK(init(tier_table, tier_cfg, &error));
            const std::string ssd_dir = "tmp-paged-kv-payload";
            std::filesystem::remove_all(ssd_dir);
            std::vector<uint8_t> device(tier_cfg.page_size * 6, 0);
            payload_io io;
            io.ssd_dir = ssd_dir;
            io.device = [&device, &tier_cfg](size_t page_id, uint8_t * host, size_t bytes, bool store) {
                if ((page_id + 1) * tier_cfg.page_size > device.size() || bytes > tier_cfg.page_size) return false;
                uint8_t * slot = device.data() + page_id * tier_cfg.page_size;
                if (store) std::memcpy(slot, host, bytes);
                else std::memcpy(host, slot, bytes);
                return true;
            };
            payload_store store;
            size_t a = 0, b = 0, c = 0;
            CHECK(allocate_page(tier_table, a, &error));
            CHECK(allocate_page(tier_table, b, &error));
            CHECK(tier_table.pages[a].level == tier::vram);
            std::vector<uint8_t> bytes_a(48), bytes_b(48);
            for (size_t i = 0; i < bytes_a.size(); ++i) { bytes_a[i] = uint8_t(i * 3 + 1); bytes_b[i] = uint8_t(255 - i); }
            CHECK(attach_payload(tier_table, store, io, a, bytes_a.data(), bytes_a.size(), &error));
            CHECK(payload_resident(tier_table, store, a));
            CHECK(std::equal(bytes_a.begin(), bytes_a.end(), device.begin() + a * tier_cfg.page_size));
            CHECK(!attach_payload(tier_table, store, io, a, bytes_a.data(), bytes_a.size(), &error)); // twice
            std::vector<uint8_t> big(tier_cfg.page_size + 1, 0);
            CHECK(!attach_payload(tier_table, store, io, b, big.data(), big.size(), &error)); // too large
            CHECK(attach_payload(tier_table, store, io, b, bytes_b.data(), bytes_b.size(), &error));

            // One hop down: the bytes leave VRAM and appear in RAM.
            CHECK(move_payload(tier_table, store, io, a, tier::ram, &error));
            CHECK(tier_table.pages[a].level == tier::ram);
            CHECK(store.vram.count(a) == 0 && store.ram.count(a) == 1);
            CHECK(store.ram.at(a) == bytes_a);
            // Two hops are refused (the caller chains them).
            CHECK(!move_payload(tier_table, store, io, b, tier::ssd, &error));
            CHECK(move_payload(tier_table, store, io, a, tier::ssd, &error));
            CHECK(tier_table.pages[a].level == tier::ssd);
            CHECK(store.ram.empty() && store.ssd.count(a) == 1);
            CHECK(std::filesystem::exists(store.ssd.at(a)));
            std::vector<uint8_t> file_bytes;
            {
                std::ifstream in(store.ssd.at(a), std::ios::binary);
                file_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            }
            CHECK(file_bytes == bytes_a);

            // Promote back: SSD -> RAM consumes the file, RAM -> VRAM writes
            // the device arena again.
            CHECK(move_payload(tier_table, store, io, a, tier::ram, &error));
            CHECK(store.ssd.count(a) == 0 && !std::filesystem::exists(ssd_dir + "\\page-" + std::to_string(a) + ".bin"));
            CHECK(move_payload(tier_table, store, io, a, tier::vram, &error));
            std::vector<uint8_t> back;
            CHECK(read_payload(tier_table, store, io, a, back, &error));
            CHECK(back == bytes_a);
            CHECK(std::equal(bytes_a.begin(), bytes_a.end(), device.begin() + a * tier_cfg.page_size));

            // A full target tier keeps the payload at its source.
            CHECK(move_payload(tier_table, store, io, a, tier::ram, &error));
            CHECK(move_payload(tier_table, store, io, b, tier::ram, &error)); // RAM is now full
            CHECK(allocate_page(tier_table, c, &error));
            std::vector<uint8_t> bytes_c(40, 0x5A);
            CHECK(attach_payload(tier_table, store, io, c, bytes_c.data(), bytes_c.size(), &error));
            CHECK(!move_payload(tier_table, store, io, c, tier::ram, &error));
            CHECK(tier_table.pages[c].level == tier::vram && store.vram.count(c) == 1);

            // A missing SSD file fails closed: the tier entry is kept.
            CHECK(move_payload(tier_table, store, io, a, tier::ssd, &error));
            std::filesystem::remove(store.ssd.at(a));
            CHECK(!move_payload(tier_table, store, io, a, tier::ram, &error));
            CHECK(tier_table.pages[a].level == tier::ssd && store.ssd.count(a) == 1);
            CHECK(store.failed_moves >= 1);

            // The planner drives the movement: a demotion plan applied with
            // payloads moves the bytes of exactly the planned pages.
            CHECK(move_payload(tier_table, store, io, b, tier::vram, &error)); // free a RAM slot
            const migration_plan payload_plan = plan_demotions(tier_table, 1);
            CHECK(!payload_plan.moves.empty());
            const size_t target = payload_plan.moves[0].page;
            const tier before = tier_table.pages[target].level;
            CHECK(apply_migrations_with_payload(tier_table, store, io, payload_plan, &error) == 1);
            CHECK(tier_table.pages[target].level != before);

            // Releasing a page drops its payload from its tier.
            const uint64_t dropped_before = store.dropped;
            CHECK(release_page_with_payload(tier_table, store, c, &error));
            CHECK(store.dropped == dropped_before + 1 && store.vram.count(c) == 0);
            std::filesystem::remove_all(ssd_dir);
        }

        // ---- read-through reader: serve from the tier, account, promote ----
        {
            page_table rtable;
            config rcfg;
            rcfg.page_size = 64;
            rcfg.capacity_pages = { 1, 1, 2 };
            CHECK(init(rtable, rcfg, &error));
            const std::string rdir = "tmp-paged-kv-reader";
            std::filesystem::remove_all(rdir);
            std::vector<uint8_t> rdevice(rcfg.page_size * 4, 0);
            payload_io rio;
            rio.ssd_dir = rdir;
            rio.device = [&rdevice, &rcfg](size_t page_id, uint8_t * host, size_t bytes, bool store) {
                if ((page_id + 1) * rcfg.page_size > rdevice.size() || bytes > rcfg.page_size) return false;
                uint8_t * slot = rdevice.data() + page_id * rcfg.page_size;
                if (store) std::memcpy(slot, host, bytes);
                else std::memcpy(host, slot, bytes);
                return true;
            };
            payload_store rstore;
            reader_stats rstats;
            size_t p0 = 0, p1 = 0;
            CHECK(allocate_page(rtable, p0, &error)); // vram (one slot)
            CHECK(allocate_page(rtable, p1, &error)); // ram (one slot)
            std::vector<uint8_t> b0(40, 0x11), b1(40, 0x22);
            CHECK(attach_payload(rtable, rstore, rio, p0, b0.data(), b0.size(), &error));
            CHECK(attach_payload(rtable, rstore, rio, p1, b1.data(), b1.size(), &error));
            std::vector<uint8_t> out;
            // A read is served from the page's own tier and accounted there.
            CHECK(read_payload_through(rtable, rstore, rio, p0, out, rstats, false, &error));
            CHECK(out == b0 && rstats.reads == 1 && rstats.reads_per_tier[0] == 1 && rstats.bytes == 40);
            CHECK(read_payload_through(rtable, rstore, rio, p1, out, rstats, false, &error));
            CHECK(out == b1 && rstats.reads_per_tier[1] == 1 && rstats.bytes_per_tier[1] == 40);
            // Demote p1 to SSD: the read comes from SSD and promotes it back.
            CHECK(move_payload(rtable, rstore, rio, p1, tier::ssd, &error));
            CHECK(read_payload_through(rtable, rstore, rio, p1, out, rstats, true, &error));
            CHECK(out == b1 && rstats.reads_per_tier[2] == 1 && rstats.promoted_on_read == 1);
            CHECK(rtable.pages[p1].level == tier::ram);
            // A full target tier refuses the promotion but still serves the read.
            CHECK(move_payload(rtable, rstore, rio, p1, tier::ssd, &error));
            CHECK(move_payload(rtable, rstore, rio, p0, tier::ram, &error)); // RAM is now full
            CHECK(read_payload_through(rtable, rstore, rio, p1, out, rstats, true, &error));
            CHECK(out == b1 && rstats.refused_promotions == 1 && rtable.pages[p1].level == tier::ssd);
            // An unallocated page is refused and counted.
            CHECK(!read_payload_through(rtable, rstore, rio, 999, out, rstats, false, &error));
            CHECK(rstats.failed_reads == 1);
            std::filesystem::remove_all(rdir);
        }

        std::printf("PASS paged_kv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL paged_kv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
