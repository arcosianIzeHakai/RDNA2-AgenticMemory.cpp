#pragma once
#include <cstdint>
#include <string>

struct SDCondition;
struct ConditionerParams;

namespace rdna2_store {
    // Configure only on the synchronous generation thread. Empty directory disables SSD caching.
    void configure(const std::string& directory, const std::string& identity, uint64_t allocation_limit);
    void clear();
    bool lookup(const ConditionerParams& params, SDCondition& condition);
    void save(const ConditionerParams& params, const SDCondition& condition);
    struct Counters { uint64_t hits, misses, writes, errors, memory_hits, memory_misses; };
    Counters counters();
    std::string last_error();
void memory_hit();
void memory_miss();
}
