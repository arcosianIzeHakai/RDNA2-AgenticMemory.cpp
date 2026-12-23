#include "server-distill-ring.h"

#include <cstring>
#include <stdexcept>

namespace server_distill {

context_ring::context_ring(size_t slots, size_t bytes_per_slot) : bytes_(bytes_per_slot) {
    if (slots == 0 || bytes_per_slot == 0) {
        throw std::invalid_argument("context ring needs slots and bytes per slot");
    }
    if (slots > (1u << 20) || bytes_per_slot > (1ull << 32)) {
        throw std::invalid_argument("context ring is out of bounds");
    }
    storage_.assign(slots * bytes_per_slot, 0);
    index_.resize(slots);
    for (size_t i = 0; i < slots; ++i) index_[i] = i;
}

uint8_t * context_ring::slot(size_t logical) {
    if (logical >= index_.size()) throw std::out_of_range("logical slot");
    return storage_.data() + index_[logical] * bytes_;
}

const uint8_t * context_ring::slot(size_t logical) const {
    if (logical >= index_.size()) throw std::out_of_range("logical slot");
    return storage_.data() + index_[logical] * bytes_;
}

void context_ring::swap(size_t a, size_t b) {
    if (a >= index_.size() || b >= index_.size()) throw std::out_of_range("logical slot");
    std::swap(index_[a], index_[b]);
    ++swaps_;
}

std::vector<uint8_t> context_ring::read(size_t logical, size_t bytes) const {
    if (bytes > bytes_) throw std::out_of_range("context read");
    const uint8_t * source = slot(logical);
    return std::vector<uint8_t>(source, source + bytes);
}

void context_ring::write(size_t logical, const void * data, size_t bytes) {
    if (bytes > bytes_) throw std::out_of_range("context write");
    std::memcpy(slot(logical), data, bytes);
}

} // namespace server_distill
