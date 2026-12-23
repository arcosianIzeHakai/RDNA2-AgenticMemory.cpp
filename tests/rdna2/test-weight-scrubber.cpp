// 1204 - weight scrubber lifecycle: generations, bounded round-robin scrubs,
// corruption marking and retirement of stale regions. CPU-only, no model.
#include "server-weight-scrubber.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("weight scrubber assertion failed"); } } while (0)

int main() {
    try {
        server_weight_scrubber::scrubber scrubber;

        // Resident weights and an idle snapshot in two generations.
        std::vector<uint8_t> weights(4096, 7);
        std::vector<uint8_t> snapshot(2048, 9);
        const uint64_t gen1 = scrubber.begin_generation();
        const uint64_t weight_id = scrubber.register_region("blk.0.attn_q.weight",
                server_weight_scrubber::region_kind::resident_weight, weights.data(), weights.size());
        CHECK(weight_id != 0);
        const uint64_t gen2 = scrubber.begin_generation();
        CHECK(gen2 > gen1);
        CHECK(scrubber.current_generation() == gen2);
        const uint64_t snapshot_id = scrubber.register_region("idle-snapshot-42",
                server_weight_scrubber::region_kind::idle_snapshot, snapshot.data(), snapshot.size());
        CHECK(snapshot_id != 0);
        CHECK(scrubber.regions().size() == 2);

        // A healthy scrub verifies both, round-robin and bounded.
        auto first = scrubber.scrub(1);
        CHECK(first.regions_checked == 1 && first.corrupted == 0);
        CHECK(first.bytes_verified == 4096); // the older region is visited first
        auto second = scrubber.scrub(1);
        CHECK(second.regions_checked == 1 && second.bytes_verified == 2048);
        auto third = scrubber.scrub(2);
        CHECK(third.regions_checked == 2); // wrapped around
        CHECK(third.corrupted == 0);

        // Bit rot in the snapshot: the next scrub of it marks it corrupted and
        // keeps it registered for the consumer to evict.
        snapshot[100] ^= 0xFF;
        server_weight_scrubber::scrub_report bad;
        for (int i = 0; i < 4 && bad.corrupted == 0; ++i) bad = scrubber.scrub(1);
        CHECK(bad.corrupted == 1);
        CHECK(bad.corrupted_regions.size() == 1 && bad.corrupted_regions[0] == "idle-snapshot-42");
        const auto status = scrubber.status();
        CHECK(status.at("corrupted_regions").get<size_t>() == 1);
        CHECK(status.at("regions").get<size_t>() == 2);

        // Retiring the idle generation drops its region; the corrupted region
        // is never scrubbed through a stale pointer again.
        CHECK(scrubber.retire_generation(gen2) == 1);
        CHECK(scrubber.regions().size() == 1);
        for (int i = 0; i < 4; ++i) CHECK(scrubber.scrub(1).corrupted == 0);
        CHECK(!scrubber.drop_region(snapshot_id)); // stale id is refused
        CHECK(scrubber.drop_region(weight_id));
        CHECK(scrubber.regions().empty());

        // Idle gating: a busy server scrubs nothing.
        std::vector<uint8_t> idle(64, 1);
        scrubber.register_region("idle", server_weight_scrubber::region_kind::idle_snapshot, idle.data(), idle.size());
        CHECK(scrubber.scrub_idle(false, 4).regions_checked == 0);
        CHECK(scrubber.scrub_idle(true, 4).regions_checked == 1);
        scrubber.retire_generation(scrubber.current_generation());

        // Rejections: null/empty data, empty or oversized names, full registry.
        CHECK(scrubber.register_region("x", server_weight_scrubber::region_kind::resident_weight, nullptr, 8) == 0);
        CHECK(scrubber.register_region("x", server_weight_scrubber::region_kind::resident_weight, weights.data(), 0) == 0);
        CHECK(scrubber.register_region("", server_weight_scrubber::region_kind::resident_weight, weights.data(), 8) == 0);
        CHECK(scrubber.register_region(std::string(server_weight_scrubber::scrubber::MAX_NAME_BYTES + 1, 'n'),
                server_weight_scrubber::region_kind::resident_weight, weights.data(), 8) == 0);
        for (size_t i = 0; i < server_weight_scrubber::scrubber::MAX_REGIONS; ++i) {
            CHECK(scrubber.register_region("r" + std::to_string(i),
                    server_weight_scrubber::region_kind::resident_weight, weights.data(), 8) != 0);
        }
        CHECK(scrubber.register_region("overflow",
                server_weight_scrubber::region_kind::resident_weight, weights.data(), 8) == 0);
        CHECK(scrubber.retire_generation(scrubber.current_generation()) ==
                server_weight_scrubber::scrubber::MAX_REGIONS);

        std::printf("PASS weight_scrubber checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL weight_scrubber checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
