#include "server-kv-tier.h"

#include <algorithm>
#include <chrono>

namespace server_kv_tier {

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

size_t tier_used(const server_paged_kv::page_table & table, server_paged_kv::tier level) {
    size_t used = 0;
    for (const auto & page : table.pages) {
        if (page.allocated && page.level == level) ++used;
    }
    return used;
}

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

} // namespace

bool manager::init(const config & cfg, std::string * error) {
    cfg_ = cfg;
    sequences_.clear();
    store_ = {};
    stats_ = {};
    io_.ssd_dir = cfg.ssd_dir;
    io_.device = nullptr; // the live cache is the VRAM tier in this bridge
    if (!cfg_.enabled) {
        return true; // default off: every operation below refuses
    }
    if (cfg_.page_size == 0) return fail(error, "page size must be positive");
    if (cfg_.capacity_pages[0] == 0) return fail(error, "the VRAM tier needs capacity for live sequences");
    if (cfg_.capacity_pages[1] + cfg_.capacity_pages[2] == 0) return fail(error, "no RAM or SSD tier to move to");
    if (cfg_.capacity_pages[2] > 0 && cfg_.ssd_dir.empty()) return fail(error, "the SSD tier needs a directory");
    server_paged_kv::config table_cfg;
    table_cfg.page_size = cfg_.page_size;
    table_cfg.capacity_pages = cfg_.capacity_pages;
    return server_paged_kv::init(table_, table_cfg, error);
}

bool manager::attach(llama_context * ctx, int64_t seq_id, std::string * error) {
    if (!cfg_.enabled) return fail(error, "KV tier movement is disabled");
    if (ctx == nullptr) return fail(error, "no context");
    if (find(seq_id) != nullptr) return fail(error, "sequence already attached");
    bool registered = false;
    for (const auto & sequence : table_.sequences) {
        registered = registered || sequence.id == seq_id;
    }
    if (!registered && !server_paged_kv::register_sequence(table_, seq_id, false, false, error)) return false;
    size_t page = 0;
    if (!server_paged_kv::allocate_page(table_, page, error)) return false;
    if (table_.pages[page].level != server_paged_kv::tier::vram) {
        server_paged_kv::release_page(table_, page, nullptr);
        return fail(error, "the VRAM tier is full");
    }
    if (!server_paged_kv::assign_page(table_, page, seq_id, error)) return false;
    server_paged_kv::touch_sequence(table_, seq_id, nullptr);
    sequence_entry entry;
    entry.id = seq_id;
    entry.page = page;
    entry.last_used_ms = now_ms();
    sequences_[seq_id] = entry;
    return true;
}

bool manager::set_active(int64_t seq_id, std::string * error) {
    if (!cfg_.enabled) return fail(error, "KV tier movement is disabled");
    if (find(seq_id) == nullptr) return fail(error, "unknown sequence");
    return server_paged_kv::set_active_sequence(table_, seq_id, error);
}

bool manager::detach(int64_t seq_id, std::string * error) {
    if (!cfg_.enabled) return fail(error, "KV tier movement is disabled");
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) return fail(error, "unknown sequence");
    if (table_.active_sequence == seq_id) table_.active_sequence = -1;
    if (!server_paged_kv::release_page_with_payload(table_, store_, it->second.page, error)) return false;
    sequences_.erase(it);
    return true;
}

bool manager::demote(llama_context * ctx, int64_t seq_id, std::string * error) {
    if (!cfg_.enabled) return fail(error, "KV tier movement is disabled");
    sequence_entry * entry = find(seq_id);
    if (entry == nullptr) return fail(error, "unknown sequence");
    if (table_.active_sequence == seq_id) return fail(error, "the active sequence is never demoted");
    server_paged_kv::page_entry & page = table_.pages[entry->page];
    if (page.level == server_paged_kv::tier::ssd) return fail(error, "sequence is already on SSD");
    if (page.pinned) return fail(error, "page is pinned");

    llama_memory_t mem = llama_get_memory(ctx);

    if (page.level == server_paged_kv::tier::vram) {
        if (!llama_memory_state_seq_can_save(mem, seq_id)) return fail(error, "the memory cannot save this sequence");
        const size_t size = llama_state_seq_get_size(ctx, seq_id);
        if (size == 0) return fail(error, "empty sequence state");
        std::vector<uint8_t> payload(size);
        const size_t written = llama_state_seq_get_data(ctx, payload.data(), payload.size(), seq_id);
        if (written == 0) return fail(error, "could not serialize the sequence state");
        payload.resize(written);
        if (tier_used(table_, server_paged_kv::tier::ram) >= cfg_.capacity_pages[1]) {
            return fail(error, "the RAM tier is full");
        }
        store_.ram[entry->page] = std::move(payload);
        store_.payload_bytes[entry->page] = store_.ram[entry->page].size();
        ++store_.attached;
        page.level = server_paged_kv::tier::ram;
        if (!llama_memory_seq_rm(mem, seq_id, -1, -1)) {
            // fail closed: put the payload back and keep the cells
            store_.payload_bytes.erase(entry->page);
            store_.ram.erase(entry->page);
            --store_.attached;
            page.level = server_paged_kv::tier::vram;
            return fail(error, "could not free the sequence cells");
        }
    } else { // ram -> ssd: the payload is written to its checkpoint file
        std::string local;
        if (!server_paged_kv::move_payload(table_, store_, io_, entry->page, server_paged_kv::tier::ssd, &local)) {
            ++stats_.failed;
            return fail(error, local.empty() ? "payload move to SSD failed" : local.c_str());
        }
    }
    ++entry->demotions;
    ++stats_.demotions;
    entry->last_used_ms = now_ms();
    server_paged_kv::touch_sequence(table_, seq_id, nullptr);
    return true;
}

bool manager::promote(llama_context * ctx, int64_t seq_id, std::string * error) {
    if (!cfg_.enabled) return fail(error, "KV tier movement is disabled");
    sequence_entry * entry = find(seq_id);
    if (entry == nullptr) return fail(error, "unknown sequence");
    server_paged_kv::page_entry & page = table_.pages[entry->page];
    if (page.level == server_paged_kv::tier::vram) return fail(error, "sequence is already resident");

    if (page.level == server_paged_kv::tier::ssd) {
        std::string local;
        if (!server_paged_kv::move_payload(table_, store_, io_, entry->page, server_paged_kv::tier::ram, &local)) {
            ++stats_.failed;
            return fail(error, local.empty() ? "payload move from SSD failed" : local.c_str());
        }
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_state_seq_can_restore(mem, seq_id)) return fail(error, "the memory cannot restore this sequence");
    const auto payload = store_.ram.find(entry->page);
    if (payload == store_.ram.end()) return fail(error, "no RAM payload to restore");
    const int64_t t0 = now_us();
    const size_t read = llama_state_seq_set_data(ctx, payload->second.data(), payload->second.size(), seq_id);
    if (read == 0) return fail(error, "could not restore the sequence state");
    stats_.restore_us += now_us() - t0;
    store_.payload_bytes.erase(entry->page);
    store_.ram.erase(payload);
    page.level = server_paged_kv::tier::vram;
    ++entry->restores;
    ++stats_.promotions;
    ++stats_.restores;
    entry->last_used_ms = now_ms();
    server_paged_kv::set_active_sequence(table_, seq_id, nullptr);
    server_paged_kv::touch_sequence(table_, seq_id, nullptr);
    return true;
}

size_t manager::rebalance(llama_context * ctx, size_t max_batch, bool fifo, std::string * error) {
    if (!cfg_.enabled) {
        fail(error, "KV tier movement is disabled");
        return 0;
    }
    struct candidate {
        int64_t seq = -1;
        size_t page = 0;
        uint64_t order = 0;
    };
    std::vector<candidate> candidates;
    for (const auto & [seq_id, entry] : sequences_) {
        const server_paged_kv::page_entry & page = table_.pages[entry.page];
        if (seq_id == table_.active_sequence || page.pinned) continue;
        if (page.level != server_paged_kv::tier::vram && page.level != server_paged_kv::tier::ram) continue;
        uint64_t order = uint64_t(entry.page); // FIFO: insertion order
        if (!fifo) {
            // Value-ranked residency: the sequence's own use tick, oldest first.
            order = UINT64_MAX;
            for (const auto & sequence : table_.sequences) {
                if (sequence.id == seq_id) order = sequence.last_use;
            }
        }
        candidates.push_back({ seq_id, entry.page, order });
    }
    std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
        if (a.order != b.order) return a.order < b.order;
        return a.page < b.page;
    });
    size_t applied = 0;
    for (const auto & candidate : candidates) {
        if (applied >= max_batch) break;
        std::string local;
        if (demote(ctx, candidate.seq, &local)) {
            ++applied;
        } else if (error && error->empty()) {
            *error = local;
        }
    }
    return applied;
}

server_paged_kv::tier manager::tier_of(int64_t seq_id) const {
    const sequence_entry * entry = find(seq_id);
    if (entry == nullptr) return server_paged_kv::tier::none;
    return table_.pages[entry->page].level;
}

sequence_entry * manager::find(int64_t seq_id) {
    auto it = sequences_.find(seq_id);
    return it == sequences_.end() ? nullptr : &it->second;
}

const sequence_entry * manager::find(int64_t seq_id) const {
    auto it = sequences_.find(seq_id);
    return it == sequences_.end() ? nullptr : &it->second;
}

} // namespace server_kv_tier
