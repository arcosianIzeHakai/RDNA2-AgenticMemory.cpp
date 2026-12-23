#include "server-paged-kv.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

namespace server_paged_kv {

namespace {

constexpr size_t kMaxPages = 1u << 24;

int tier_index(tier value) { return int(value); }

size_t used_in_tier(const page_table & table, tier value) {
    size_t used = 0;
    for (const auto & page : table.pages) {
        if (page.allocated && page.level == value) ++used;
    }
    return used;
}

size_t capacity_of(const page_table & table, tier value) {
    return table.cfg.capacity_pages[size_t(tier_index(value))];
}

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

} // namespace

const char * tier_name(tier value) {
    switch (value) {
        case tier::vram: return "vram";
        case tier::ram:  return "ram";
        case tier::ssd:  return "ssd";
        default:         return "none";
    }
}

bool init(page_table & table, const config & cfg, std::string * error) {
    table = {};
    if (cfg.page_size == 0) return fail(error, "page size must be positive");
    uint64_t total_bytes = 0;
    size_t total_pages = 0;
    for (size_t t = 0; t < kTiers; ++t) {
        const uint64_t bytes = uint64_t(cfg.capacity_pages[t]) * uint64_t(cfg.page_size);
        if (cfg.capacity_pages[t] != 0 && bytes / cfg.page_size != cfg.capacity_pages[t]) {
            return fail(error, "tier capacity overflows");
        }
        if (total_bytes + bytes < total_bytes) return fail(error, "total capacity overflows");
        total_bytes += bytes;
        if (total_pages + cfg.capacity_pages[t] < total_pages) return fail(error, "page count overflows");
        total_pages += cfg.capacity_pages[t];
        if (total_pages > kMaxPages) return fail(error, "too many pages");
    }
    table.cfg = cfg;
    table.pages.assign(total_pages, page_entry{});
    return true;
}

bool allocate_page(page_table & table, size_t & page_id, std::string * error) {
    page_id = std::numeric_limits<size_t>::max();
    if (table.pages.empty()) {
        ++table.counters.failed_allocations;
        return fail(error, "no pages configured");
    }
    tier target = tier::none;
    for (size_t t = 0; t < kTiers; ++t) {
        if (used_in_tier(table, tier(t)) < table.cfg.capacity_pages[t]) {
            target = tier(t); // fastest tier with room
            break;
        }
    }
    if (target == tier::none) {
        ++table.counters.failed_allocations;
        return fail(error, "all tiers are full");
    }
    for (size_t i = 0; i < table.pages.size(); ++i) {
        if (!table.pages[i].allocated) {
            table.pages[i].allocated = true;
            table.pages[i].pinned = false;
            table.pages[i].level = target;
            table.pages[i].last_access = ++table.tick;
            ++table.counters.allocations;
            page_id = i;
            return true;
        }
    }
    ++table.counters.failed_allocations;
    return fail(error, "no free page slot");
}

bool release_page(page_table & table, size_t page_id, std::string * error) {
    if (page_id >= table.pages.size()) return fail(error, "page id out of range");
    page_entry & page = table.pages[page_id];
    if (!page.allocated) return fail(error, "page is not allocated");
    if (page.pinned) return fail(error, "page is pinned");
    page = {};
    ++table.counters.releases;
    return true;
}

bool pin_page(page_table & table, size_t page_id, bool pinned, std::string * error) {
    if (page_id >= table.pages.size()) return fail(error, "page id out of range");
    if (!table.pages[page_id].allocated) return fail(error, "page is not allocated");
    table.pages[page_id].pinned = pinned;
    return true;
}

bool access_page(page_table & table, size_t page_id, std::string * error) {
    if (page_id >= table.pages.size()) return fail(error, "page id out of range");
    page_entry & page = table.pages[page_id];
    if (!page.allocated) {
        ++table.counters.misses;
        return fail(error, "page is not mapped");
    }
    ++table.counters.hits;
    page.last_access = ++table.tick;
    if (page.sequence >= 0) {
        for (auto & sequence : table.sequences) {
            if (sequence.id == page.sequence) {
                sequence.last_use = ++table.tick;
                break;
            }
        }
    }
    return true;
}

migration_plan plan_promotions(const page_table & table, size_t max_batch) {
    migration_plan plan;
    if (max_batch == 0) return plan;
    std::array<size_t, kTiers> room{};
    for (size_t t = 0; t < kTiers; ++t) {
        room[t] = table.cfg.capacity_pages[t] - used_in_tier(table, tier(t));
    }
    std::vector<std::pair<uint64_t, size_t>> candidates;
    for (size_t i = 0; i < table.pages.size(); ++i) {
        if (table.pages[i].allocated && table.pages[i].level != tier::vram) {
            candidates.emplace_back(table.pages[i].last_access, i);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first > b.first; // most recently accessed first
        return a.second < b.second;
    });
    for (const auto & candidate : candidates) {
        if (plan.moves.size() >= max_batch) break;
        const page_entry & page = table.pages[candidate.second];
        const int from = tier_index(page.level);
        const int to = from - 1;
        if (room[size_t(to)] == 0) {
            plan.skipped.push_back(candidate.second);
            continue;
        }
        plan.moves.push_back({ candidate.second, page.level, tier(to) });
        --room[size_t(to)];
        ++room[size_t(from)];
        ++plan.promoted;
    }
    return plan;
}

migration_plan plan_demotions(const page_table & table, size_t max_batch) {
    migration_plan plan;
    if (max_batch == 0) return plan;
    std::array<size_t, kTiers> room{};
    for (size_t t = 0; t < kTiers; ++t) {
        room[t] = table.cfg.capacity_pages[t] - used_in_tier(table, tier(t));
    }
    std::vector<std::pair<uint64_t, size_t>> candidates;
    for (size_t i = 0; i < table.pages.size(); ++i) {
        if (table.pages[i].allocated && table.pages[i].level != tier::ssd) {
            candidates.emplace_back(table.pages[i].last_access, i);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first < b.first; // coldest first
        return a.second < b.second;
    });
    for (const auto & candidate : candidates) {
        if (plan.moves.size() >= max_batch) break;
        const page_entry & page = table.pages[candidate.second];
        if (page.pinned) {
            plan.skipped.push_back(candidate.second);
            continue;
        }
        const int from = tier_index(page.level);
        const int to = from + 1;
        if (room[size_t(to)] == 0) {
            plan.skipped.push_back(candidate.second);
            continue;
        }
        plan.moves.push_back({ candidate.second, page.level, tier(to) });
        --room[size_t(to)];
        ++room[size_t(from)];
        ++plan.demoted;
    }
    return plan;
}

size_t apply_migrations(page_table & table, const migration_plan & plan, std::string * error) {
    size_t applied = 0;
    for (const auto & move : plan.moves) {
        if (move.page >= table.pages.size()) {
            ++table.counters.refused_migrations;
            continue;
        }
        page_entry & page = table.pages[move.page];
        if (!page.allocated || page.level != move.from || move.to == tier::none) {
            ++table.counters.refused_migrations;
            continue;
        }
        if (used_in_tier(table, move.to) >= capacity_of(table, move.to)) {
            ++table.counters.refused_migrations;
            continue;
        }
        const int from = tier_index(move.from);
        const int to = tier_index(move.to);
        page.level = move.to;
        if (to < from) ++table.counters.promotions;
        else ++table.counters.demotions;
        ++applied;
    }
    (void) error;
    return applied;
}

stats accounting(const page_table & table) {
    stats out = table.counters;
    out.accesses = out.hits + out.misses;
    for (size_t t = 0; t < kTiers; ++t) {
        out.used_pages[t] = used_in_tier(table, tier(t));
        out.free_pages[t] = table.cfg.capacity_pages[t] - out.used_pages[t];
        out.used_bytes[t] = uint64_t(out.used_pages[t]) * uint64_t(table.cfg.page_size);
        out.free_bytes[t] = uint64_t(out.free_pages[t]) * uint64_t(table.cfg.page_size);
    }
    return out;
}

// ---- sequence-aware admission / eviction ----

namespace {

sequence_entry * find_sequence(page_table & table, int64_t id) {
    for (auto & sequence : table.sequences) {
        if (sequence.id == id) return &sequence;
    }
    return nullptr;
}

const sequence_entry * find_sequence(const page_table & table, int64_t id) {
    for (const auto & sequence : table.sequences) {
        if (sequence.id == id) return &sequence;
    }
    return nullptr;
}

size_t free_page_count(const page_table & table) {
    size_t free = 0;
    for (const auto & page : table.pages) {
        if (!page.allocated) ++free;
    }
    return free;
}

// A page may be evicted only when it belongs to a registered sequence that is
// neither active, pinned nor shared, and the page itself is not pinned.
bool evictable(const page_table & table, const page_entry & page) {
    if (!page.allocated || page.pinned || page.sequence < 0) return false;
    if (page.sequence == table.active_sequence) return false;
    const sequence_entry * sequence = find_sequence(table, page.sequence);
    return sequence != nullptr && !sequence->pinned && !sequence->shared;
}

} // namespace

bool register_sequence(page_table & table, int64_t id, bool pinned, bool shared,
        std::string * error) {
    if (id < 0) return fail(error, "sequence id must be >= 0");
    if (find_sequence(table, id) != nullptr) return fail(error, "sequence already registered");
    sequence_entry sequence;
    sequence.id = id;
    sequence.last_use = ++table.tick;
    sequence.pinned = pinned;
    sequence.shared = shared;
    table.sequences.push_back(sequence);
    return true;
}

bool touch_sequence(page_table & table, int64_t id, std::string * error) {
    sequence_entry * sequence = find_sequence(table, id);
    if (sequence == nullptr) return fail(error, "unknown sequence");
    sequence->last_use = ++table.tick;
    return true;
}

bool set_active_sequence(page_table & table, int64_t id, std::string * error) {
    if (id != -1 && find_sequence(table, id) == nullptr) return fail(error, "unknown sequence");
    table.active_sequence = id;
    return true;
}

bool assign_page(page_table & table, size_t page_id, int64_t sequence, std::string * error) {
    if (page_id >= table.pages.size()) return fail(error, "page id out of range");
    page_entry & page = table.pages[page_id];
    if (!page.allocated) return fail(error, "page is not allocated");
    if (find_sequence(table, sequence) == nullptr) return fail(error, "unknown sequence");
    if (page.sequence != -1 && page.sequence != sequence) {
        return fail(error, "page belongs to another sequence");
    }
    page.sequence = sequence;
    return true;
}

bool plan_admission(const page_table & table, int64_t sequence, size_t required_pages,
        admission_plan & out, std::string * error) {
    out = {};
    if (find_sequence(table, sequence) == nullptr) return fail(error, "unknown sequence");
    out.sequence = sequence;
    out.required_pages = required_pages;
    out.free_pages = free_page_count(table);
    size_t available = out.free_pages;

    // Eviction order: least-recently-used sequences first, then ascending page
    // ids inside a sequence.
    std::vector<const sequence_entry *> candidates;
    for (const auto & entry : table.sequences) {
        if (entry.id != table.active_sequence && !entry.pinned && !entry.shared) {
            candidates.push_back(&entry);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const sequence_entry * a, const sequence_entry * b) {
        if (a->last_use != b->last_use) return a->last_use < b->last_use;
        return a->id < b->id;
    });
    for (const sequence_entry * candidate : candidates) {
        if (available >= required_pages) break;
        for (size_t page_id = 0; page_id < table.pages.size(); ++page_id) {
            if (available >= required_pages) break;
            const page_entry & page = table.pages[page_id];
            if (page.sequence != candidate->id || !evictable(table, page)) continue;
            out.evict_pages.push_back(page_id);
            out.evicted_sequences.push_back(candidate->id);
            ++available;
        }
    }
    out.evictable_pages = out.evict_pages.size();
    out.admitted = available >= required_pages;
    out.shortfall_pages = out.admitted ? 0 : required_pages - available;
    return true;
}

bool apply_admission(page_table & table, admission_plan & plan, std::string * error) {
    if (!plan.admitted) return fail(error, "plan was not admitted");
    if (find_sequence(table, plan.sequence) == nullptr) return fail(error, "unknown sequence");
    // Dry run: every planned page must still be evictable and capacity must
    // suffice before anything is touched.
    for (size_t i = 0; i < plan.evict_pages.size(); ++i) {
        const size_t page_id = plan.evict_pages[i];
        if (page_id >= table.pages.size()) return fail(error, "stale plan: page out of range");
        const page_entry & page = table.pages[page_id];
        if (page.sequence != plan.evicted_sequences[i] || !evictable(table, page)) {
            return fail(error, "stale plan: page no longer evictable");
        }
    }
    if (free_page_count(table) + plan.evict_pages.size() < plan.required_pages) {
        return fail(error, "stale plan: not enough capacity");
    }
    for (const size_t page_id : plan.evict_pages) {
        table.pages[page_id] = {};
        ++table.counters.evictions;
    }
    for (size_t i = 0; i < plan.required_pages; ++i) {
        size_t page_id = 0;
        if (!allocate_page(table, page_id, error)) return false;
        table.pages[page_id].sequence = plan.sequence;
    }
    ++table.counters.admissions;
    return true;
}

// ---- payload movement ----

namespace {

std::string payload_path(const payload_io & io, size_t page_id) {
    return (std::filesystem::path(io.ssd_dir) / ("page-" + std::to_string(page_id) + ".bin")).u8string();
}

bool write_payload_file(const std::string & path, const std::vector<uint8_t> & bytes, std::string * error) {
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return fail(error, "cannot open the SSD payload file");
        out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        out.flush();
        if (!out) {
            out.close();
            std::filesystem::remove(tmp, ec);
            return fail(error, "cannot write the SSD payload file");
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return fail(error, "cannot commit the SSD payload file");
    }
    return true;
}

bool read_payload_file(const std::string & path, std::vector<uint8_t> & out, std::string * error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(error, "missing SSD payload file");
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (in.bad()) return fail(error, "cannot read the SSD payload file");
    return true;
}

} // namespace

bool payload_resident(const page_table & table, const payload_store & store, size_t page_id) {
    if (page_id >= table.pages.size() || !table.pages[page_id].allocated) return false;
    switch (table.pages[page_id].level) {
        case tier::vram: return store.vram.count(page_id) != 0;
        case tier::ram:  return store.ram.count(page_id) != 0;
        case tier::ssd:  return store.ssd.count(page_id) != 0;
        default:         return false;
    }
}

bool attach_payload(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, const uint8_t * bytes, size_t size, std::string * error) {
    if (page_id >= table.pages.size() || !table.pages[page_id].allocated) {
        return fail(error, "page is not allocated");
    }
    if (bytes == nullptr || size == 0) return fail(error, "empty payload");
    if (size > table.cfg.page_size) return fail(error, "payload exceeds the page size");
    if (payload_resident(table, store, page_id)) return fail(error, "page already owns a payload");
    switch (table.pages[page_id].level) {
        case tier::vram: {
            if (!io.device) return fail(error, "the VRAM tier needs a device transfer");
            std::vector<uint8_t> staging(bytes, bytes + size);
            if (!io.device(page_id, staging.data(), size, true)) return fail(error, "device write failed");
            store.vram.insert(page_id);
        } break;
        case tier::ram:
            store.ram[page_id] = std::vector<uint8_t>(bytes, bytes + size);
            break;
        case tier::ssd: {
            const std::string path = payload_path(io, page_id);
            if (!write_payload_file(path, std::vector<uint8_t>(bytes, bytes + size), error)) return false;
            store.ssd[page_id] = path;
        } break;
        default:
            return fail(error, "page has no tier");
    }
    store.payload_bytes[page_id] = size;
    ++store.attached;
    return true;
}

bool read_payload(const page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, std::vector<uint8_t> & out, std::string * error) {
    if (!payload_resident(table, store, page_id)) return fail(error, "page has no payload at its tier");
    const size_t size = store.payload_bytes.at(page_id);
    switch (table.pages[page_id].level) {
        case tier::vram: {
            if (!io.device) return fail(error, "the VRAM tier needs a device transfer");
            out.resize(size);
            if (!io.device(page_id, out.data(), size, false)) return fail(error, "device read failed");
        } break;
        case tier::ram:
            out = store.ram.at(page_id);
            break;
        case tier::ssd:
            if (!read_payload_file(store.ssd.at(page_id), out, error)) return false;
            if (out.size() != size) return fail(error, "SSD payload size mismatch");
            break;
        default:
            return fail(error, "page has no tier");
    }
    return true;
}

bool move_payload(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, tier to, std::string * error) {
    if (page_id >= table.pages.size() || !table.pages[page_id].allocated) {
        return fail(error, "page is not allocated");
    }
    page_entry & page = table.pages[page_id];
    const tier from = page.level;
    if (to == from) return fail(error, "page is already at that tier");
    const bool adjacent =
            (from == tier::vram && to == tier::ram) || (from == tier::ram && to == tier::vram) ||
            (from == tier::ram && to == tier::ssd) || (from == tier::ssd && to == tier::ram);
    if (!adjacent) return fail(error, "movement is one tier hop at a time");
    if (used_in_tier(table, to) >= capacity_of(table, to)) return fail(error, "target tier is full");

    if (!payload_resident(table, store, page_id)) {
        page.level = to; // pure bookkeeping page
        return true;
    }

    const size_t size = store.payload_bytes.at(page_id);
    if (from == tier::vram && to == tier::ram) {
        std::vector<uint8_t> staging(size);
        if (!io.device || !io.device(page_id, staging.data(), size, false)) {
            ++store.failed_moves;
            return fail(error, "device read failed");
        }
        store.ram[page_id] = std::move(staging);
        store.vram.erase(page_id);
        ++store.moved_down;
    } else if (from == tier::ram && to == tier::vram) {
        if (!io.device || !io.device(page_id, store.ram.at(page_id).data(), size, true)) {
            ++store.failed_moves;
            return fail(error, "device write failed");
        }
        store.ram.erase(page_id);
        store.vram.insert(page_id);
        ++store.moved_up;
    } else if (from == tier::ram && to == tier::ssd) {
        const std::string path = payload_path(io, page_id);
        if (!write_payload_file(path, store.ram.at(page_id), error)) {
            ++store.failed_moves;
            return false;
        }
        store.ssd[page_id] = path;
        store.ram.erase(page_id);
        ++store.moved_down;
    } else { // ssd -> ram
        std::vector<uint8_t> bytes;
        if (!read_payload_file(store.ssd.at(page_id), bytes, error)) {
            ++store.failed_moves;
            return false;
        }
        if (bytes.size() != size) {
            ++store.failed_moves;
            return fail(error, "SSD payload size mismatch");
        }
        store.ram[page_id] = std::move(bytes);
        std::error_code ec;
        std::filesystem::remove(store.ssd.at(page_id), ec);
        store.ssd.erase(page_id);
        ++store.moved_up;
    }
    page.level = to;
    return true;
}

bool release_page_with_payload(page_table & table, payload_store & store, size_t page_id,
        std::string * error) {
    if (page_id >= table.pages.size()) return fail(error, "page id out of range");
    if (!table.pages[page_id].allocated) return fail(error, "page is not allocated");
    if (table.pages[page_id].pinned) return fail(error, "page is pinned");
    if (payload_resident(table, store, page_id)) {
        switch (table.pages[page_id].level) {
            case tier::vram: store.vram.erase(page_id); break;
            case tier::ram:  store.ram.erase(page_id); break;
            case tier::ssd: {
                std::error_code ec;
                std::filesystem::remove(store.ssd.at(page_id), ec);
                store.ssd.erase(page_id);
            } break;
            default: break;
        }
        store.payload_bytes.erase(page_id);
        ++store.dropped;
    }
    return release_page(table, page_id, error);
}

size_t apply_migrations_with_payload(page_table & table, payload_store & store, const payload_io & io,
        const migration_plan & plan, std::string * error) {
    size_t applied = 0;
    for (const auto & move : plan.moves) {
        if (move.page >= table.pages.size() || move.to == tier::none) {
            ++table.counters.refused_migrations;
            continue;
        }
        const page_entry & page = table.pages[move.page];
        if (!page.allocated || page.level != move.from) {
            ++table.counters.refused_migrations;
            continue;
        }
        if (used_in_tier(table, move.to) >= capacity_of(table, move.to)) {
            ++table.counters.refused_migrations;
            continue;
        }
        std::string local;
        if (!move_payload(table, store, io, move.page, move.to, &local)) {
            ++table.counters.refused_migrations;
            if (error && error->empty()) *error = local;
            continue;
        }
        if (tier_index(move.to) < tier_index(move.from)) ++table.counters.promotions;
        else ++table.counters.demotions;
        ++applied;
    }
    return applied;
}

bool read_payload_through(page_table & table, payload_store & store, const payload_io & io,
        size_t page_id, std::vector<uint8_t> & out, reader_stats & stats,
        bool promote_on_read, std::string * error) {
    if (page_id >= table.pages.size() || !table.pages[page_id].allocated) {
        ++stats.failed_reads;
        return fail(error, "page is not allocated");
    }
    const tier level = table.pages[page_id].level;
    if (!read_payload(table, store, io, page_id, out, error)) {
        ++stats.failed_reads;
        return false;
    }
    ++stats.reads;
    stats.bytes += out.size();
    ++stats.reads_per_tier[size_t(tier_index(level))];
    stats.bytes_per_tier[size_t(tier_index(level))] += out.size();
    access_page(table, page_id, nullptr); // LRU refresh
    if (promote_on_read && level != tier::vram) {
        const tier to = tier(size_t(tier_index(level)) - 1);
        if (move_payload(table, store, io, page_id, to, nullptr)) {
            ++stats.promoted_on_read;
        } else {
            ++stats.refused_promotions;
        }
    }
    return true;
}

} // namespace server_paged_kv
