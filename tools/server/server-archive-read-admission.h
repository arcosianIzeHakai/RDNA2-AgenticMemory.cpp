#pragma once

#include <chrono>
#include <string>
#include <string_view>
#include <thread>

namespace server_archive_read_admission {

inline constexpr std::string_view busy_message = "memory archive storage temporarily unavailable";

inline bool is_busy(const std::string & error) {
    return error.compare(0, busy_message.size(), busy_message) == 0;
}

// Each lookup owns its tickets and releases them before returning busy. The
// next attempt starts with no partial reader reservation. The request's
// cancellation callback controls how long it is useful to keep waiting.
template <typename Lookup, typename ShouldStop>
bool read(Lookup && lookup, ShouldStop && should_stop, std::string & error) {
    while (!should_stop()) {
        error.clear();
        const bool found = lookup();
        if (found || !is_busy(error)) {
            return found;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    error = "memory archive read cancelled";
    return false;
}

} // namespace server_archive_read_admission
