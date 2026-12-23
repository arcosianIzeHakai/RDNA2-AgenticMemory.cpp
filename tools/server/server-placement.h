#pragma once
// 1233 Weights on the GPU, KV elsewhere - first pure-math slice.
//
// Related source: cparams.offload_kqv (src/llama-cparams.h, include/llama.h)
// decides whether the KV cache follows the layers onto the GPU, and
// common/vram-preflight.cpp already estimates the weight/KV placement split
// (the KV of a layer follows that layer's device unless --no-kv-offload). This
// slice is the pure placement planner plus interconnect accounting: weights on
// the GPU, K/V in a chosen off-GPU tier, capacity validation on both budgets,
// and per-token / per-prefill transfer bytes with a bandwidth model.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_placement {

constexpr size_t kTiers = 4;

enum class tier : uint8_t { gpu = 0, host = 1, ssd = 2, none = 3 };

const char * tier_name(tier value);

struct layout {
    size_t layers = 0;
    std::vector<uint64_t> weight_bytes; // per layer
    std::vector<uint64_t> kv_bytes;     // per layer, K+V for one token
};

struct config {
    uint64_t gpu_capacity_bytes = 0;
    uint64_t host_capacity_bytes = 0;
    uint64_t ssd_capacity_bytes = 0;
    tier kv_tier = tier::host;    // where the KV cache lives (gpu/host/ssd)
    bool allow_ssd_spill = true;  // spill KV to SSD when the chosen tier is full
    double bandwidth_gbps = 0.0;  // interconnect bandwidth in GB/s (1e9 bytes/s)
};

struct plan {
    std::vector<tier> weight_tier; // per layer (gpu, or host when the GPU is full)
    std::vector<tier> kv_tier;     // per layer (host/ssd, or none when nothing fits)
    std::array<uint64_t, kTiers> weight_used{};
    std::array<uint64_t, kTiers> kv_used{};
    std::array<uint64_t, kTiers> capacity{};
    size_t weight_layers_on_gpu = 0;
    size_t weight_layers_overflow = 0; // weights that did not fit the GPU budget
    uint64_t weight_overflow_bytes = 0;
    size_t kv_layers_overflow = 0;     // KV rows that fit no tier
    uint64_t kv_overflow_bytes = 0;
    size_t layers_overflowing = 0;     // layers with any part unplaced
    bool fits = true;                 // both budgets satisfied
};

// Places weights on the GPU in layer order (overflowing layers are reported,
// never silently dropped) and KV in the configured tier, spilling whole layers
// to SSD when the tier is full and spilling is allowed. Deterministic.
bool make_plan(const layout & model, const config & cfg, plan & out, std::string * error = nullptr);

struct forward_accounting {
    uint64_t kv_per_token_offgpu = 0; // K+V bytes per token over the interconnect
    uint64_t decode_read_bytes = 0;   // one token step reads the whole off-GPU cache
    uint64_t decode_write_bytes = 0;  // and writes the new token's K/V
    uint64_t prefill_read_bytes = 0;  // B queries over the context (incl. the batch itself)
    uint64_t prefill_write_bytes = 0;
    uint64_t total_bytes = 0;
    double decode_time_ms = 0.0;
    double prefill_time_ms = 0.0;
};

// Transfer accounting for one forward pass: a decode step at `context_tokens`
// and a prefill of `batch_tokens` on top of it. Only KV that lives off the GPU
// crosses the interconnect; bandwidth is GB/s (1e9 bytes/s) and must be > 0.
bool forward_transfer(const plan & p, const layout & model, size_t context_tokens,
        size_t batch_tokens, double bandwidth_gbps, forward_accounting & out,
        std::string * error = nullptr);

// ---------------------------------------------------------------------------
// Backend wiring: the real device inventory and the KV placement decision.
// ---------------------------------------------------------------------------

// Memory actually reported by the loaded backend registry.
struct inventory {
    bool gpu_present = false;
    std::string gpu_name;
    uint64_t gpu_free = 0;
    uint64_t gpu_total = 0;
    uint64_t host_free = 0;
    uint64_t host_total = 0;
};

// Queries the registered backends (the registry must be loaded, e.g.
// ggml_backend_load_all() in shared builds). Returns false when no GPU device
// is registered, so CPU-only hosts skip instead of failing.
bool query_inventory(inventory & out);

enum class kv_location : uint8_t { gpu = 0, host = 1, ssd = 2, none = 3 };

const char * kv_location_name(kv_location value);

struct kv_choice {
    kv_location location = kv_location::none;
    bool fits = false;        // the KV cache found a tier
    uint64_t kv_on_gpu = 0;    // KV bytes that stay next to the weights
    uint64_t kv_off_gpu = 0;   // KV bytes that cross the interconnect
    uint64_t gpu_headroom = 0; // GPU capacity left after weights and on-GPU KV
};

// The byte-level decision the server preflight consumes: weights are pinned on
// the GPU, the KV cache prefers the GPU, then host memory, then an SSD spill
// (when allowed). `fits` only describes the KV - the caller still checks the
// weights against the GPU capacity.
kv_choice choose_kv_location(uint64_t weight_bytes, uint64_t kv_bytes,
        uint64_t gpu_capacity, uint64_t host_capacity, uint64_t ssd_capacity,
        bool allow_ssd_spill);

} // namespace server_placement
