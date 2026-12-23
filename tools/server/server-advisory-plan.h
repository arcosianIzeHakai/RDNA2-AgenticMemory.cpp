#pragma once

#include "server-memory-archive.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace server_advisory_plan {

struct measurement {
    std::string source_id;
    std::string volume_profile;
    std::optional<double> prefill_ms;
    std::optional<double> decode_ms;
    std::optional<uint64_t> kv_bytes;
    std::optional<uint64_t> offload_bytes;
    std::optional<double> volume_read_ms;
};

// A prior real runtime observation for a dense model preset. Comparisons are
// accepted only inside the same hardware/model/quant/context scope and retain
// the exact archived event as their evidence. This planner ranks observations;
// it never edits the loaded or saved preset.
struct preset_observation {
    std::string source_id;
    std::string hardware_fingerprint;
    std::string model_identity;
    std::string quantization;
    uint64_t context_tokens = 0;
    std::string effective_config_sha256;
    std::optional<uint32_t> gpu_layers;
    std::optional<double> prefill_tokens_per_second;
    std::optional<double> decode_tokens_per_second;
    uint64_t prompt_tokens_processed = 0;
    uint64_t generated_tokens = 0;
    uint64_t cached_tokens = 0;
};

struct input {
    std::string hardware_fingerprint;
    std::string model_identity;
    std::string quantization;
    uint64_t context_tokens = 0;
    std::string effective_config_sha256;
    std::vector<measurement> measured_profiles;
    std::vector<preset_observation> preset_observations;
};

struct advisory {
    std::string scope_key;
    std::string source_key;
    server_memory_archive::json payload;
};

// Pure, evidence-conditioned evaluator. It does not alter or recommend edits
// to presets. Missing measurements are represented as "not_recorded".
advisory build(const input & measured);

// Persist an advisory only when every referenced measurement source is
// archive-verified in this profile/conversation/branch.
bool persist(
        server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const std::string & branch_id,
        const advisory & item,
        std::string & source_id,
        std::string & error);

} // namespace server_advisory_plan
