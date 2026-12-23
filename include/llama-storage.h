#ifndef LLAMA_STORAGE_H
#define LLAMA_STORAGE_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Schema5 forces recalibration with per-mode read finalists and buffered-aware
// median tie-breaking. The persisted profile structure remains unchanged.
#define LLAMA_STORAGE_PROFILE_SCHEMA 5u

enum llama_storage_status {
    LLAMA_STORAGE_READY = 0,
    LLAMA_STORAGE_CACHED = 1,
    LLAMA_STORAGE_FALLBACK = 2,
    LLAMA_STORAGE_CANCELLED = 3,
    LLAMA_STORAGE_INVALID_ARGUMENT = 4,
};

enum llama_storage_mode {
    LLAMA_STORAGE_BUFFERED = 0,
    LLAMA_STORAGE_UNBUFFERED = 1,
};

enum llama_storage_direction {
    LLAMA_STORAGE_READ = 0,
    LLAMA_STORAGE_WRITE = 1,
};

typedef bool (*llama_storage_abort_callback)(void * user_data);

struct llama_storage_tuning {
    uint32_t mode;
    uint32_t block_bytes;
    uint32_t queue_depth;
    uint32_t reserved;
    double bytes_per_second;
    double mean_io_ms;
    double completed_bytes_per_second;
    double final_flush_ms;
};

// Plain fixed-size C data; zero measured rates mean conservative, unmeasured fallback.
// Rates describe this small sequential calibration, not sustained device ceilings.
struct llama_storage_profile {
    uint32_t schema;
    uint32_t status;
    char volume_id[256];
    char filesystem[64];
    char host_id[256];
    uint64_t capacity_bytes;
    uint64_t free_bytes;
    uint64_t host_memory_bytes;
    uint64_t calibrated_unix_seconds;
    uint32_t logical_sector_bytes;
    uint32_t physical_sector_bytes;
    uint32_t alignment_bytes;
    uint32_t drive_type;
    uint32_t bus_type;
    uint32_t device_number;
    uint32_t device_partition;
    uint32_t candidates_completed;
    uint64_t calibration_bytes;
    uint64_t workspace_bytes;
    double calibration_ms;
    struct llama_storage_tuning read;
    struct llama_storage_tuning write;
    uint64_t last_transfer_bytes;
    double last_transfer_ms;
    uint32_t last_transfer_direction;
    uint32_t last_transfer_succeeded;
    uint32_t recalibration_pending;
    uint32_t reserved;
    uint64_t profile_revision;
    uint32_t cancelled_inflight_requests;
    uint32_t drained_inflight_requests;
    double unbuffered_read_reference_bps;
    double buffered_read_observed_bps;
    uint32_t buffered_read_cache_sensitive;
    char reason[256];
};

// cache_directory is the existing stable shared cache ROOT on that volume, not
// a per-model subdirectory. All model/archive callers share that root so the
// volume-keyed profile is reused across process restarts. Standalone callers
// outside that namespace may use their own existing directory (local fallback).
// No implicit parent/root search and no other paths are used for scratch/profile
// writes. At most 32 MiB aggregate calibration workspace and an 8 second scheduling budget;
// cancellation drains outstanding OS I/O before releasing its buffers.
// No cache is disabled by fallback, cancellation, admission refusal or errors.
// Valid cached profiles are returned before consulting the abort callback.
// Concurrent/reentrant calibration returns explicit fallback, never blocks on a callback.
LLAMA_API enum llama_storage_status llama_storage_profile_get(
        const char * cache_directory, bool force_recalibrate,
        llama_storage_abort_callback abort_callback, void * abort_data,
        struct llama_storage_profile * out);

// Marks an existing profile stale without deleting any file. Next get recalibrates.
LLAMA_API enum llama_storage_status llama_storage_profile_invalidate(const char * cache_directory);

// Optional observation hook for later pipeline callers; does no payload I/O.
// Three successful >=8 MiB transfers below half the measured rate mark it stale.
LLAMA_API enum llama_storage_status llama_storage_report_transfer(
        const char * cache_directory, enum llama_storage_direction direction,
        uint64_t bytes, double elapsed_ms, bool succeeded);

#ifdef __cplusplus
}
#endif
#endif
