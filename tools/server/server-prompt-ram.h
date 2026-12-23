#pragma once
// 125 - dynamic RAM budget of the prompt cache (`-cram auto`).
//
// The budget is the slice of host memory the prompt cache may keep in RAM. It
// is recomputed from live memory samples so it follows the model and the rest
// of Windows through a session instead of a fixed launch guess: it shrinks
// immediately when free RAM approaches the reserve (demoting the LRU entries
// to the SSD tier through the existing fail-closed spill path) and grows one
// step at a time only after sustained headroom.

#include <algorithm>
#include <cstdint>

struct llama_context;

namespace server_prompt_ram {

// One memory observation.
struct sample {
    uint64_t free_ram_bytes     = 0; // system-wide available physical RAM
    uint64_t process_ws_bytes   = 0; // this process's working set (reported)
    uint64_t kv_projected_bytes = 0; // KV footprint the model may still need
};

struct policy {
    // Documented reserve: room for Windows and the runtime's own transient
    // allocations, plus whatever KV the model may still grow into. The media /
    // prompt caches never plan into it.
    uint64_t windows_margin_bytes   = 1536ull*1024*1024;
    uint64_t floor_bytes            = 64ull*1024*1024;
    uint64_t cap_bytes              = 0; // 0 = no cap; an explicit -cram value caps the auto budget
    uint64_t grow_step_bytes        = 64ull*1024*1024;
    uint32_t grow_after_samples     = 8;    // sustained headroom samples before growing
    uint32_t min_sample_interval_ms = 2000; // live sampler throttle
};

// Reserve the policy protects: Windows margin + projected KV growth.
inline uint64_t reserve_bytes(const sample & s, const policy & p) {
    return p.windows_margin_bytes + s.kv_projected_bytes;
}

// The budget a single sample justifies: half of what is free after the
// reserve, clamped to [floor, cap]. The explicit cap wins over the floor.
inline uint64_t target_bytes(const sample & s, const policy & p) {
    const uint64_t reserve = reserve_bytes(s, p);
    const uint64_t usable  = s.free_ram_bytes > reserve ? s.free_ram_bytes - reserve : 0;
    uint64_t res = usable / 2;
    if (res < p.floor_bytes) res = p.floor_bytes;
    if (p.cap_bytes > 0 && res > p.cap_bytes) res = p.cap_bytes;
    return res;
}

struct decision {
    uint64_t     budget_bytes = 0;
    bool         shrank = false;
    bool         grew   = false;
    const char * reason = "hold";
};

struct state {
    uint64_t budget_bytes     = 0;
    uint32_t headroom_samples = 0;
};

// Shrink immediately when the target drops; grow one step at a time only after
// grow_after_samples consecutive samples with 25% headroom.
inline decision update(state & st, const sample & s, const policy & p) {
    const uint64_t target = target_bytes(s, p);
    decision d;

    if (st.budget_bytes == 0) {
        st.budget_bytes = target;
        d.grew   = true;
        d.reason = "initial";
    } else if (target < st.budget_bytes) {
        st.budget_bytes     = target;
        st.headroom_samples = 0;
        d.shrank = true;
        d.reason = "shrink";
    } else if (target >= st.budget_bytes + st.budget_bytes/4) {
        if (++st.headroom_samples >= p.grow_after_samples) {
            st.budget_bytes = std::min(target, st.budget_bytes + p.grow_step_bytes);
            st.headroom_samples = 0;
            d.grew   = true;
            d.reason = "grow";
        } else {
            d.reason = "grow-wait";
        }
    } else {
        st.headroom_samples = 0;
        d.reason = "hold";
    }

    d.budget_bytes = st.budget_bytes;
    return d;
}

// The live sampler: available physical RAM (GlobalMemoryStatusEx), this
// process's working set and the model's KV footprint from the context. A null
// context leaves the KV projection at zero (non-Windows builds report zero
// system memory).
sample sample_system(llama_context * ctx);

} // namespace server_prompt_ram
