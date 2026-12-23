#pragma once

#include "server-memory-archive.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

// Request-scoped RAM admission metadata for compaction lifecycle receipts.
// This is separate from process-global/latest storage status.
class server_compaction_admission {
public:
    static constexpr size_t MAX_REQUESTS = 128;
    static constexpr size_t MAX_REFUSALS_PER_REQUEST = 32;
    static constexpr size_t MAX_TEXT_BYTES = 256;

    struct key {
        std::string profile_id;
        std::string conversation_id;
        std::string branch_id;
        std::string request_operation_id;
        std::string receipt_key;

        bool operator==(const key & other) const {
            return profile_id == other.profile_id && conversation_id == other.conversation_id &&
                    branch_id == other.branch_id && request_operation_id == other.request_operation_id &&
                    receipt_key == other.receipt_key;
        }
    };

    struct refusal {
        std::string stage;
        std::string reason;
        std::string candidate;
        int64_t available_memory_bytes = -1;
        int64_t required_memory_bytes = -1;
        int64_t available_workspace_bytes = -1;
        int64_t required_workspace_bytes = -1;
        int64_t payload_bytes = -1;
        int64_t observed_us = 0;
    };

    using persist_callback = std::function<bool(
            const key &, uint64_t sequence, const server_memory_archive::json & payload,
            const std::string & dedupe_key, std::string & source_id, std::string & error)>;

    // The refusal is retained in memory even if persistence fails, allowing
    // the matching status to report the refusal and its archive-write error.
    // A false return never changes the caller's admission decision.
    bool record(const key & request, const refusal & event, const persist_callback & persist,
            std::string & error);

    // Merge only records for this exact identity, request and receipt key.
    bool merge(const key & request, server_memory_archive::json & receipt,
            std::string & error) const;
    void retire(const key & request);
    // A retired registry must not erase durable refusal data on retry, nor
    // allow a stable receipt key to conceal changed completion metrics.
    static bool reuse_persisted_receipt(const key &, const server_memory_archive::json & candidate,
            const server_memory_archive::json & persisted, server_memory_archive::json & output,
            std::string & error);

    static std::string dedupe_key(const key & request, uint64_t sequence);
    size_t request_count() const;

private:
    struct recorded_refusal {
        uint64_t sequence = 0;
        server_memory_archive::json payload;
        bool persisted = false;
        std::string source_id;
        std::string persistence_error;
    };
    struct request_entry {
        key identity;
        std::vector<recorded_refusal> events;
        size_t pending_writes = 0;
        bool retiring = false;
    };

    mutable std::mutex mutex_;
    std::vector<request_entry> requests_;

    static bool valid_key(const key & request);
    static bool valid_refusal(const refusal & event);
};
