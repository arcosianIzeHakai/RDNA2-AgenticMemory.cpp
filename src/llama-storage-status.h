#pragma once
// Fixed native telemetry: no JSON, heap, wall-clock timestamps or cache IDs.
#include "llama-storage-stream.h"
#include <array>
#include <mutex>

namespace llama_storage {
constexpr size_t stream_status_capacity = 8;
enum class stream_transfer_stage : uint32_t {
    none = 0,
    payload_finished = 1,       // durable payload; NOT manifest publication
    fully_verified = 2,        // every leaf checked; NOT logical KV commit
    manifest_published = 3,    // caller explicitly published its pointer
    failed_or_cancelled = 4,
};
struct stream_transfer_record {
    uint64_t sequence = 0;
    stream_metrics metrics{};
    llama_storage_direction direction = LLAMA_STORAGE_READ;
    stream_transfer_stage stage = stream_transfer_stage::none;
    bool succeeded = false;
    std::array<char,256> reason{};
};
struct stream_transfer_history {
    // Oldest to newest, first count entries; unused entries are value-initialized.
    std::array<stream_transfer_record,stream_status_capacity> records{};
    uint64_t latest_sequence = 0;
    uint32_t count = 0;
    bool available = false;
};
// The engine reserves this small permanent static baseline once in the shared
// pool's initial reserved/peak count. This is NOT a per-transfer reservation.
constexpr uint64_t stream_status_baseline_bytes = sizeof(stream_transfer_history)+sizeof(std::mutex)+32;

// Return false only if the telemetry mutex/counter is unavailable; this must
// never turn a completed payload/publication into an operation failure.
LLAMA_API bool record_stream_transfer(const stream_metrics &,llama_storage_direction,
        bool succeeded,stream_transfer_stage,const char *reason=nullptr) noexcept;
LLAMA_API stream_transfer_history snapshot_stream_transfers() noexcept;
}
