#pragma once

#include "server-idle-work.h"
#include "server-memory-archive.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Builds deterministic working-state snapshots from verified archived
// originals. This helper owns only bounded derived state; it never changes a
// prompt, projection, archive record, or live model state.
class server_precompaction {
public:
    using json = server_memory_archive::json;
    using identity = server_memory_archive::identity;
    using current_check = std::function<bool(const server_idle_work_key &,
            const server_idle_archive_snapshot &)>;

    static constexpr size_t MAX_SOURCE_BYTES = 2 * 1024 * 1024;
    static constexpr size_t MAX_SOURCE_IDS = 8192;
    static constexpr size_t MAX_RETAINED_STATE_BYTES = 512 * 1024;
    static constexpr size_t MAX_CACHE_ENTRIES = 64;

    server_idle_work_request make_request(
            server_memory_archive::archive & archive,
            identity id,
            std::string branch_id,
            std::string prefix_hash,
            std::vector<std::string> source_ids,
            current_check is_current,
            uint64_t prefix_revision = 0);

    // Uses the longest verified exact cached prefix, then reads and applies
    // only the remaining archived originals. On failure `state` is unchanged.
    bool build_state(
            server_memory_archive::archive & archive,
            const identity & id,
            const std::string & branch_id,
            const std::string & prefix_hash,
            const std::vector<std::string> & source_ids,
            json & state,
            std::string & error,
            const std::string & trusted_parent_branch = {},
            size_t * reused_source_count = nullptr,
            server_memory_archive::frozen_summary_prepare_status * status = nullptr);

    size_t retained_state_bytes() const;
    size_t retained_state_count() const;
    void clear();

private:
    struct cache_entry {
        identity id;
        std::string branch_id;
        std::string prefix_hash;
        std::string source_prefix_hash;
        size_t source_count = 0;
        size_t bytes = 0;
        uint64_t use_order = 0;
        json state;
    };

    mutable std::mutex mutex_;
    std::vector<cache_entry> cache_;
    size_t retained_bytes_ = 0;
    uint64_t use_order_ = 0;

    static bool valid_inputs(const identity & id, const std::string & branch_id,
            const std::string & prefix_hash, const std::vector<std::string> & source_ids);
    static bool active_branch_matches(server_memory_archive::archive & archive,
            const identity & id, const std::string & branch_id, std::string & error);
    server_memory_archive::archive_json_read_status load_original(server_memory_archive::archive & archive, const identity & id,
            const std::string & branch_id, const std::string & source_id, json & original,
            std::string & error) const;
    static json apply_original(const json & previous_state, const json & original,
            const std::string & source_id, const std::string & frontier_hash, size_t count);
    void publish_prefix(const identity & id, const std::string & branch_id,
            const std::string & prefix_hash, const std::string & source_hash,
            size_t count, const json & state);
    bool find_longest_prefix(const identity & id, const std::string & branch_id,
            const std::string & prefix_hash, const std::vector<std::string> & source_ids,
            const std::string & trusted_parent_branch, size_t & count, json & state);
};
