#pragma once
// 1204 - active scrub lifecycle for resident weights and idle snapshots.
//
// BitRotScrubber verifies one buffer or one chunk manifest. This registry is
// the lifecycle around it: named regions belong to a generation, are verified
// round-robin in bounded idle steps, are marked corrupted on a checksum
// mismatch, and are dropped when their generation retires. A retired region
// can never be scrubbed again, so a freed snapshot or unloaded weight is not
// read through a stale pointer.
//
// The caller owns the memory and must keep it alive while its region exists;
// retire_generation() (or drop_region) is the release side of the contract.

#include "server-speculative-extensions.h"

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_weight_scrubber {

enum class region_kind {
    resident_weight,
    idle_snapshot,
};

const char * kind_name(region_kind kind);

struct region_view {
    uint64_t     id = 0;
    std::string  name;
    region_kind  kind = region_kind::resident_weight;
    uint64_t     generation = 0;
    uint64_t     bytes = 0;
    std::string  expected_sha256;
    bool         corrupted = false;
    uint64_t     checks = 0;
    uint64_t     failures = 0;
    int64_t      last_checked_unix_ms = 0;

    nlohmann::json to_json() const;
};

struct scrub_report {
    uint64_t                 generation = 0;
    size_t                   regions_checked = 0;
    size_t                   corrupted = 0;
    uint64_t                 bytes_verified = 0;
    std::vector<std::string> corrupted_regions;

    nlohmann::json to_json() const;
};

class scrubber {
public:
    static constexpr size_t MAX_REGIONS    = 64;
    static constexpr size_t MAX_NAME_BYTES = 128;

    uint64_t begin_generation();
    uint64_t current_generation() const;

    // Registers one region and returns its id (0 = rejected: null data, empty
    // buffer, oversized name, or a full registry). Registration hashes the
    // buffer once; later scrubs compare against that reference.
    uint64_t register_region(const std::string & name, region_kind kind,
            const void * data, size_t len);
    bool drop_region(uint64_t id);
    // Drops every region of one generation. Returns how many were dropped.
    size_t retire_generation(uint64_t generation);

    // Bounded round-robin verification: at most max_regions regions per call.
    scrub_report scrub(size_t max_regions = 4);
    // Idle-maintenance entry point. A busy server scrubs nothing.
    scrub_report scrub_idle(bool idle, size_t max_regions = 4);

    std::vector<region_view> regions() const;
    nlohmann::json status() const;

private:
    struct region {
        uint64_t     id = 0;
        std::string  name;
        region_kind  kind = region_kind::resident_weight;
        uint64_t     generation = 0;
        const void * data = nullptr;
        size_t       len = 0;
        std::string  expected_sha256;
        bool         corrupted = false;
        uint64_t     checks = 0;
        uint64_t     failures = 0;
        int64_t      last_checked_unix_ms = 0;
    };

    mutable std::mutex      mu_;
    std::map<uint64_t, region> regions_;
    uint64_t                next_id_ = 1;
    uint64_t                generation_ = 1;
    uint64_t                cursor_ = 0;
    uint64_t                total_checks_ = 0;
    uint64_t                total_corrupted_ = 0;
};

} // namespace server_weight_scrubber
