#pragma once
// 1124 ActiveKV: real KV payload movement across the live cache (VRAM), host
// memory (RAM) and SSD checkpoint files.
//
// server-paged-kv decides placement and moves bytes; this manager is the
// bridge to a real llama context. A sequence's payload is the existing llama
// sequence state (llama_state_seq_get_data), so no new KV serialization is
// introduced. At the VRAM tier the payload is the live cache itself:
// demotion serializes the sequence, stores the bytes at the next tier and
// frees the cache cells; promotion reads them back and restores them into the
// cache. The SSD file holds exactly the same payload bytes.
//
// Default-off and fail-closed: with `enabled` false nothing runs; on any error
// the sequence is left resident in the cache.

#include "server-paged-kv.h"

#include "llama.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace server_kv_tier {

struct config {
    bool enabled = false; // existing default-off switch of the 1124 movement
    size_t page_size = 1024 * 1024;
    std::array<size_t, server_paged_kv::kTiers> capacity_pages = { 0, 0, 0 };
    std::string ssd_dir;
};

struct sequence_entry {
    int64_t  id = -1;
    size_t   page = 0;
    uint64_t demotions = 0;
    uint64_t restores = 0;
    int64_t  last_used_ms = 0;
};

struct stats {
    uint64_t demotions = 0;
    uint64_t promotions = 0;
    uint64_t failed = 0;
    uint64_t restores = 0;
    int64_t  restore_us = 0;
};

class manager {
public:
    bool init(const config & cfg, std::string * error = nullptr);
    bool enabled() const { return cfg_.enabled; }
    const config & get_config() const { return cfg_; }
    const stats & get_stats() const { return stats_; }
    const server_paged_kv::page_table & get_table() const { return table_; }
    const server_paged_kv::payload_store & get_store() const { return store_; }

    // Registers a sequence whose KV state is live in the cache (VRAM tier).
    // The most recently attached sequence is the active one: it is never
    // demoted.
    bool attach(llama_context * ctx, int64_t seq_id, std::string * error = nullptr);

    bool detach(int64_t seq_id, std::string * error = nullptr);

    // Marks the sequence currently running: it is never demoted.
    bool set_active(int64_t seq_id, std::string * error = nullptr);

    // Serializes the sequence, moves its payload one tier down and frees the
    // cache cells. Refused for the active sequence.
    bool demote(llama_context * ctx, int64_t seq_id, std::string * error = nullptr);

    // Moves the payload one tier up and restores it into the cache.
    bool promote(llama_context * ctx, int64_t seq_id, std::string * error = nullptr);

    // Demotion policy under pressure: demotes up to max_batch resident
    // non-active sequences, in insertion order for FIFO or least-recently-used
    // first for the value-ranked residency policy. Returns the number demoted.
    size_t rebalance(llama_context * ctx, size_t max_batch, bool fifo, std::string * error = nullptr);

    server_paged_kv::tier tier_of(int64_t seq_id) const;

private:
    sequence_entry * find(int64_t seq_id);
    const sequence_entry * find(int64_t seq_id) const;

    config cfg_;
    server_paged_kv::page_table table_;
    server_paged_kv::payload_store store_;
    server_paged_kv::payload_io io_;
    std::map<int64_t, sequence_entry> sequences_;
    stats stats_;
};

} // namespace server_kv_tier
