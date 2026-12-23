#pragma once
// Read-only checks of a just-published text snapshot's live token envelope.
// The caller must establish durable publication and matching snapshot identity.
#include "server-auto-ssd.h"
#include "server-checkpoint-storage.h"
#include <random>

namespace server_idle_ssd_edit_check {
constexpr size_t max_tokens = 65536;
constexpr size_t max_probes = 3;
constexpr size_t max_checkpoints = 4096;
enum class status { checked, unavailable, cancelled, mismatch };
struct observation {
    size_t edit = 0, lexical = 0, expected = 0, planned = 0;
};
struct result {
    status outcome = status::unavailable;
    size_t examined_tokens = 0, count = 0;
    std::array<observation, max_probes> probes{};
};

// The bounded prefix is a copy, so neither the live tokens nor KV are changed.
// checkpoint_state contains metadata for the full saved snapshot. Null selects
// the dense path. No file handles, model contexts or storage locks are acquired.
inline result check(const server_tokens & saved, size_t saved_count,
        const server_checkpoint_storage::manifest * checkpoint_state, int32_t alignment,
        size_t retained_limit, uint64_t seed, const std::vector<size_t> & pinned = {},
        const std::function<bool()> & should_yield = {}) {
    result out;
    const auto cancelled = [&]() { return should_yield && should_yield(); };
    if (cancelled()) { out.outcome=status::cancelled; return out; }
    if (saved_count < 3 || saved_count > saved.size() || alignment < 1 || alignment > 128 ||
            (checkpoint_state && (checkpoint_state->prompt_tokens != saved_count ||
                checkpoint_state->entries.size() > max_checkpoints || pinned.size() > max_checkpoints))) return out;
    const size_t n = std::min(saved_count, max_tokens);
    const auto & raw = saved.get_tokens_with_media();
    if (std::any_of(raw.begin(), raw.begin()+n, [](llama_token token) { return token < 0; })) return out;
    llama_tokens prefix(raw.begin(), raw.begin()+n);
    server_tokens baseline(prefix, false);
    out.examined_tokens=n;
    std::mt19937_64 random(seed);
    for (size_t i=0; i<max_probes; ++i) {
        if (cancelled()) { out.outcome=status::cancelled; return out; }
        const size_t edit=1+size_t(random() % (n-1));
        llama_tokens changed=prefix;
        changed[edit]=changed[edit] == 0 ? 1 : 0;
        server_tokens requested(changed, false);
        observation probe;
        probe.edit=edit;
        probe.lexical=baseline.get_common_prefix(requested);
        if (checkpoint_state) {
            std::vector<size_t> pinned_indices;
            for (size_t count : pinned) {
                if (count >= saved_count || count > edit) continue;
                const auto it=std::find_if(checkpoint_state->entries.begin(),checkpoint_state->entries.end(),
                    [count](const auto & entry) { return entry.n_tokens > 0 && size_t(entry.n_tokens)==count; });
                if (it==checkpoint_state->entries.end()) return out;
                pinned_indices.push_back(size_t(it-checkpoint_state->entries.begin()));
            }
            std::vector<size_t> retained;
            if (!server_frozen_checkpoint_policy::retain_indices(
                    checkpoint_state->entries.size(), pinned_indices, retained_limit, retained)) return out;
            for (size_t index : retained) {
                const auto & entry=checkpoint_state->entries[index];
                if (entry.n_tokens>0 && size_t(entry.n_tokens)<=edit && entry.n_tokens%alignment==0 &&
                        entry.pos_max<=requested.pos_next(edit)) {
                    probe.expected=std::max(probe.expected,size_t(entry.n_tokens));
                }
            }
            probe.planned=server_checkpoint_storage::plan_reuse(
                    *checkpoint_state,baseline,requested,alignment,retained_limit,pinned).restorable_tokens;
        } else {
            probe.expected=edit-size_t(edit%size_t(alignment));
            probe.planned=server_auto_ssd::safe_lcp_keep(probe.lexical,n,alignment,true);
        }
        out.probes[out.count++]=probe;
        if (probe.lexical!=edit || probe.planned!=probe.expected) {
            out.outcome=status::mismatch;
            return out;
        }
    }
    out.outcome=status::checked;
    return out;
}
} // namespace server_idle_ssd_edit_check
