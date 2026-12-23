#pragma once
// 1220 Per-shape kernel autotuner - first slice.
//
// A bounded table of measured timings keyed by (shape, kernel variant). The
// choice per shape needs enough samples for every contender and must beat the
// current choice by a margin, so a single noisy measurement never flaps the
// dispatch. This slice is the decision core; hooking it to the ggml dispatch
// is a later slice.

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

namespace server_shape_autotune {

struct config {
    size_t max_entries       = 256; // bounded (shape, variant) records
    size_t min_samples       = 3;   // per variant before it can be chosen
    double min_improvement   = 0.05; // 5% margin over the current choice
    size_t max_variants      = 16;  // per shape
};

// Every method is internally locked: decode threads record and select
// concurrently. The lock is per table, not per shape; a decision is one short
// map pass, so contention stays bounded.
class table {
public:
    explicit table(config cfg = {});

    table(const table &) = delete;
    table & operator=(const table &) = delete;

    // One timing in microseconds. Negative or non-finite values are refused.
    void record(const std::string & shape, int variant, double us);

    // Best variant for a shape, or -1 when it cannot be decided yet. Ties and
    // sub-margin improvements keep the currently chosen variant, and the
    // decision is remembered for the next call (hysteresis).
    int best(const std::string & shape);

    double mean_us(const std::string & shape, int variant) const;
    size_t samples(const std::string & shape, int variant) const;
    size_t entries() const;
    void reset();

private:
    struct timing {
        size_t samples = 0;
        double total_us = 0.0;
    };
    struct shape_entry {
        std::map<int, timing> variants;
        int chosen = -1;
    };
    config cfg_;
    mutable std::mutex mutex_;
    std::map<std::string, shape_entry> shapes_;
};

// Installs the process-wide table as the ggml shape-autotune hook when
// LLAMA_SHAPE_AUTOTUNE is set to a non-zero value (default off: no hook is
// installed and the backends keep their static dispatch). Returns the table, or
// nullptr when disabled.
table * install_hook_from_env();

} // namespace server_shape_autotune
