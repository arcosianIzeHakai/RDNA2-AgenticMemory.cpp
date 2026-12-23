#pragma once
#include <cstddef>
#include <limits>

// Conservative temporary-metadata accounting for the pinned standard-library
// containers. Includes node/link/allocation padding; never includes KV tensors.
// Saturation makes an oversized estimate fail the reader's bounded reservation.
struct llama_restore_metadata_size {
    size_t bytes = 0;
    void add(size_t count, size_t unit = 1) noexcept {
        const size_t limit = std::numeric_limits<size_t>::max();
        if (unit && count > (limit - bytes)/unit) { bytes = limit; }
        else { bytes += count*unit; }
    }
    template<class T> void vector(const T & value) noexcept {
        add(value.capacity(), sizeof(typename T::value_type));
    }
    void nodes(size_t count) noexcept { add(count, 128); }
    // KV/recurrent tree keys are <=16 bytes: 64 covers node links/alignment
    // and heap allocation padding for the pinned MSVC and libstdc++ layouts.
    void tree_nodes(size_t count) noexcept { add(count, 64); }
};


template<class IO, class Vector>
inline void llama_restore_reserve_vector(IO & io, Vector & value, size_t count) {
    if (count <= value.capacity()) { return; }
    llama_restore_metadata_size size;
    size.add(count, sizeof(typename Vector::value_type)); size.add(32);
    io.reserve_metadata(size.bytes);
    value.reserve(count);
}

template<class IO, class Vector>
inline void llama_restore_grow_vector(IO & io, Vector & value) {
    if (value.size() < value.capacity()) { return; }
    const size_t limit = std::numeric_limits<size_t>::max();
    const size_t next = value.capacity() > limit/2 ? limit : (value.capacity() ? value.capacity()*2 : 8);
    llama_restore_reserve_vector(io, value, next);
}
