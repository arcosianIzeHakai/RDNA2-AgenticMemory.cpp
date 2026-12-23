// 1192 TT-Distill first slice: preallocated ring with O(1) context swapping.
// No model, no GPU.
#include "server-distill-ring.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_distill;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        context_ring ring(4, 4096);
        CHECK(ring.slots() == 4);
        CHECK(ring.bytes_per_slot() == 4096);

        // Distinct contents per logical slot.
        for (size_t s = 0; s < 4; ++s) {
            std::vector<uint8_t> pattern(4096, uint8_t(s + 1));
            ring.write(s, pattern.data(), pattern.size());
        }
        const uint8_t * address0 = ring.slot(0);
        const uint8_t * address2 = ring.slot(2);
        CHECK(ring.physical(0) == 0 && ring.physical(2) == 2);

        // O(1) swap: only the permutation table moves; storage addresses are
        // the same buffers, now reached through the other logical slot.
        ring.swap(0, 2);
        CHECK(ring.swaps() == 1);
        CHECK(ring.physical(0) == 2 && ring.physical(2) == 0);
        CHECK(ring.slot(0) == address2);
        CHECK(ring.slot(2) == address0);
        CHECK(ring.read(0, 1)[0] == 3); // logical 0 now holds the old slot 2 content
        CHECK(ring.read(2, 1)[0] == 1);

        // The storage buffer itself never reallocates across swaps: a second
        // swap of the same pair restores the original mapping exactly.
        ring.swap(0, 2);
        CHECK(ring.physical(0) == 0 && ring.physical(2) == 2);
        CHECK(ring.slot(0) == address0 && ring.slot(2) == address2);
        CHECK(ring.read(0, 1)[0] == 1);

        // Round trip and bounds.
        const std::vector<uint8_t> payload = { 9, 8, 7, 6 };
        ring.write(1, payload.data(), payload.size());
        CHECK(ring.read(1, payload.size()) == payload);
        bool threw = false;
        try { ring.write(4, payload.data(), 1); } catch (const std::out_of_range &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { ring.swap(0, 9); } catch (const std::out_of_range &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { ring.read(0, 4097); } catch (const std::out_of_range &) { threw = true; }
        CHECK(threw);

        std::printf("PASS distill_ring checks=%u slots=4 bytes=4096 swaps=%llu no_GPU=true\n",
                checks, (unsigned long long) ring.swaps());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL distill_ring checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
