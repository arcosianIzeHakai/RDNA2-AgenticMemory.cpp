#pragma once
#include "llama-memory-restore.h"
#include "llama-storage-workspace.h"
#include <chrono>
#include <stdexcept>
#include <string>

// Scope-local reservations: declare before the temporary containers they cover
// so release happens after those containers (and all synchronous borrowers).
// Used by size-only serializers too, inside their existing exception boundary.
inline llama_storage::workspace_ticket llama_export_workspace(const llama_restore_metadata_size &size) {
    if (!size.bytes) { return {}; }
    // Export metadata shares the one process-wide I/O budget with SSD state
    // saves and restores. Drain a transient holder instead of failing the
    // checkpoint outright; without contention the reservation is immediate.
    llama_storage::workspace_wait_scope wait(std::chrono::milliseconds(5000));
    auto result=llama_storage::shared_workspace().try_acquire(size.bytes);
    if (!result) {
        const auto stats=llama_storage::shared_workspace().snapshot();
        throw std::runtime_error("snapshot export metadata exceeds shared workspace (requested "+
                std::to_string(size.bytes)+" bytes, reserved "+std::to_string(stats.reserved_bytes)+
                " of "+std::to_string(stats.limit_bytes)+")");
    }
    return result;
}
