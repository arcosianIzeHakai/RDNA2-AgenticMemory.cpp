#pragma once

#include "server-memory-archive.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace server_memory_archive::detail {

// Retain only the requested range and adjacent UTF-8 boundary bytes. Count
// the complete decoded stream, but keep the result private until verification.
class bounded_text_range {
    uint64_t requested_;
    uint64_t width_;
    uint64_t capture_begin_;
    uint64_t capture_end_;
    uint64_t total_ = 0;
    std::string bytes_;

    static uint64_t add_saturated(uint64_t a, uint64_t b) {
        return a > std::numeric_limits<uint64_t>::max() - b
                ? std::numeric_limits<uint64_t>::max() : a + b;
    }
    unsigned char at(uint64_t offset) const {
        if (offset < capture_begin_ || offset - capture_begin_ >= bytes_.size())
            throw std::runtime_error("memory archive range boundary is unavailable");
        return static_cast<unsigned char>(bytes_[static_cast<size_t>(offset - capture_begin_)]);
    }

public:
    static uint64_t capacity_bound(uint64_t offset, size_t max_bytes, uint64_t raw_upper_bound) {
        const uint64_t begin = offset > 3 ? offset - 3 : 0;
        const uint64_t end = std::min(raw_upper_bound,
                add_saturated(add_saturated(offset, std::max<uint64_t>(1,max_bytes)),4));
        return end > begin ? end - begin : 0;
    }
    bounded_text_range(uint64_t offset, size_t max_bytes, uint64_t raw_upper_bound)
        : requested_(offset), width_(std::max<uint64_t>(1, max_bytes)),
          capture_begin_(offset > 3 ? offset - 3 : 0),
          capture_end_(std::min(raw_upper_bound, add_saturated(add_saturated(offset, width_), 4))) {
        bytes_.reserve(static_cast<size_t>(capacity_bound(offset,max_bytes,raw_upper_bound)));
    }

    bool consume(std::string_view text) {
        if (text.size() > std::numeric_limits<uint64_t>::max() - total_)
            throw std::runtime_error("memory archive extracted text length overflow");
        const uint64_t previous = total_;
        total_ += text.size();
        const uint64_t begin = std::max(previous, capture_begin_);
        const uint64_t end = std::min(total_, capture_end_);
        if (begin < end) bytes_.append(text.data() + static_cast<size_t>(begin - previous),
                static_cast<size_t>(end - begin));
        return true;
    }

    text_range finish() {
        const uint64_t requested = std::min(requested_, total_);
        if (requested == total_) return {{}, total_, total_, total_};
        uint64_t begin = requested;
        while (begin && (at(begin) & 0xc0) == 0x80) --begin;
        uint64_t end = begin + std::min(width_, total_ - begin);
        while (end < total_ && (at(end) & 0xc0) == 0x80) ++end;
        if (begin < capture_begin_ || end > capture_end_)
            throw std::runtime_error("memory archive range extent is unavailable");
        bytes_.erase(0,static_cast<size_t>(begin-capture_begin_));
        bytes_.resize(static_cast<size_t>(end-begin));
        return {std::move(bytes_),begin,end,total_};
    }
    uint64_t total_bytes() const noexcept { return total_; }
    size_t retained_bytes() const noexcept { return bytes_.size(); }
    size_t capacity_bytes() const noexcept { return bytes_.capacity(); }
};

} // namespace server_memory_archive::detail
