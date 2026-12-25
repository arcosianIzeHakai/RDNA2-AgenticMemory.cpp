#pragma once

#include <cstdint>

struct common_params;

// Pre-flight VRAM estimate for the server startup path.
//
// Reads only GGUF metadata (no weights are allocated) and the free device
// memory reported by the backend, then decides whether the configured model
// set can plausibly fit on the devices it will be offloaded to. The estimate
// is deliberately conservative in the accept direction: it refuses only when
// the estimate clearly exceeds free VRAM, because a false rejection is worse
// than letting the allocator try.
//
// Returns false only when the configuration should be refused. When it
// returns false a single "vram preflight: ..." line was already logged.
//
// Disabled by --no-vram-preflight (env LLAMA_ARG_VRAM_PREFLIGHT / the
// LLAMA_ARG_NO_VRAM_PREFLIGHT negative form) or by GGML_RDNA2_VRAM_PREFLIGHT=0.
bool common_vram_preflight(const common_params & params);

// The same estimate, exposed so the server can make a placement decision
// (1233: weights on the GPU, KV elsewhere) before the preflight refuses.
struct common_vram_estimate {
    bool valid = false;
    bool has_gpu = false;
    uint64_t weights = 0;
    uint64_t kv = 0;
    uint64_t compute = 0;
    uint64_t overhead = 0;
    // Windows WDDM shared-memory spill predicted for a loaded configuration.
    // Backed by host memory rather than free dedicated VRAM; reported
    // separately so the preflight total matches observed adapter footprint.
    uint64_t shared_spill = 0;
    uint64_t gpu_free = 0;
    uint64_t gpu_total = 0;
    uint64_t host_free = 0;
    uint64_t host_total = 0;
};

// Metadata and backend memory only. Returns false when the estimate cannot be
// built (no GPU device, unreadable metadata, or no free device memory).
bool common_vram_estimate_fill(const common_params & params, common_vram_estimate & out);
