// 1179 tool-output shaper: bounded view, exact handle, range paging. No model.
#include "server-tool-output-shaper.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_tool_output_shaper;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string repeated(size_t size, char seed) {
    std::string out(size, seed);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<char>('a' + (i * 7 + seed) % 26);
    return out;
}

int main() {
    try {
        clear();
        limits bounds;
        bounds.view_bytes = 4096;
        bounds.page_bytes = 4096;
        bounds.spool_bytes = 1024 * 1024;

        // Small outputs are one complete page.
        const auto small = shape("hello shaper", bounds);
        CHECK(small.at("has_more") == false);
        CHECK(small.at("text") == "hello shaper");
        CHECK(small.at("total_bytes") == 12);
        CHECK(small.at("next_offset") == 12);

        // A large output is a bounded view with a handle, not a dead marker.
        const std::string full = repeated(20000, 3);
        const auto first = shape(full, bounds);
        const std::string handle = first.at("source_id").get<std::string>();
        CHECK(handle.rfind("toolout-", 0) == 0 && handle.size() == 8 + 64);
        CHECK(first.at("view_bytes").get<size_t>() <= bounds.view_bytes);
        CHECK(first.at("has_more") == true);
        CHECK(first.at("total_bytes") == full.size());
        // The same output reuses one content-addressed entry.
        CHECK(shape(full, bounds).at("source_id") == handle);

        // Paging reassembles the exact original, byte for byte.
        std::string reassembled = first.at("text").get<std::string>();
        uint64_t offset = first.at("next_offset").get<uint64_t>();
        while (offset < full.size()) {
            const auto next = page(handle, offset, bounds.page_bytes, bounds);
            CHECK(!next.contains("error"));
            CHECK(next.at("view_offset") == offset);
            reassembled += next.at("text").get<std::string>();
            offset = next.at("next_offset").get<uint64_t>();
            if (!next.at("has_more").get<bool>()) break;
        }
        CHECK(reassembled == full);

        // Requests are clamped to the page limit, never trusted.
        const auto clamped = page(handle, 0, 1024 * 1024, bounds);
        CHECK(clamped.at("view_bytes").get<size_t>() <= bounds.page_bytes);

        // Out-of-range offsets and unknown/evicted handles are explicit errors.
        CHECK(page(handle, full.size() + 1, 16, bounds).contains("error"));
        CHECK(page("toolout-unknown", 0, 16, bounds).at("evicted") == true);

        // UTF-8 is never split: a multi-byte code point at the cut is dropped.
        const std::string unicode = std::string(4095, 'x') + "\xe2\x9c\x93" + "tail";
        const auto utf8_first = shape(unicode, bounds);
        const auto utf8_text = utf8_first.at("text").get<std::string>();
        for (size_t i = 0; i < utf8_text.size(); ++i) {
            if (static_cast<unsigned char>(utf8_text[i]) >= 0x80) {
                // The 3-byte check mark is either fully present or absent.
                CHECK(i + 2 < utf8_text.size() + 3);
            }
        }
        CHECK(utf8_text == std::string(4095, 'x'));

        // The spool is bounded: the oldest handle is evicted explicitly.
        limits tiny = bounds;
        tiny.spool_bytes = full.size() + 10;
        const auto kept = shape(full, tiny);
        const auto newer = shape(repeated(18000, 9), tiny);
        CHECK(!newer.at("source_id").get<std::string>().empty());
        const auto evicted = page(kept.at("source_id").get<std::string>(), 0, 16, tiny);
        CHECK(evicted.contains("error") && evicted.at("evicted") == true);

        clear();
        std::cout << "PASS tool_output_shaper checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL tool_output_shaper checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
