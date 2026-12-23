#pragma once
// 1192 TT-Distill first slice - preallocated ring buffer with O(1) algebraic
// context swapping.
//
// Every context slot lives in one preallocated storage buffer. Switching
// between logical contexts swaps two indices in a permutation table: no
// allocation, no copy, and the bytes of each context stay where they were.
// That is the data-structure half of "context switching without graph rebuilds
// or reallocation"; wiring it to a llama memory/context is a later slice.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace server_distill {

class context_ring {
public:
    context_ring(size_t slots, size_t bytes_per_slot);

    size_t slots() const { return index_.size(); }
    size_t bytes_per_slot() const { return bytes_; }

    // Stable address of a logical slot's storage.
    uint8_t * slot(size_t logical);
    const uint8_t * slot(size_t logical) const;

    // O(1): exchanges the backing storage of two logical slots.
    void swap(size_t a, size_t b);
    uint64_t swaps() const { return swaps_; }

    // Physical slot currently backing a logical slot (for receipts).
    size_t physical(size_t logical) const { return index_.at(logical); }

    std::vector<uint8_t> read(size_t logical, size_t bytes) const;
    void write(size_t logical, const void * data, size_t bytes);

private:
    std::vector<uint8_t> storage_;
    std::vector<size_t> index_; // logical -> physical
    size_t bytes_;
    uint64_t swaps_ = 0;
};

} // namespace server_distill
