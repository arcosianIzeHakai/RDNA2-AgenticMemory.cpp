#include "../../tools/server/server-frozen-checkpoint-policy.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error("frozen checkpoint policy check failed"); } } while (0)

static void test_required_limit_survives_optional_zero() {
    CHECK(server_frozen_checkpoint_policy::effective_limit(0, false) == 0);
    CHECK(server_frozen_checkpoint_policy::effective_limit(-1, false) == 0);
    CHECK(server_frozen_checkpoint_policy::effective_limit(0, true) == 32);
    CHECK(server_frozen_checkpoint_policy::effective_limit(12, true) == 32);
    CHECK(server_frozen_checkpoint_policy::effective_limit(48, true) == 48);
}

static void test_frozen_layer_cap_requests_merge_before_overflow() {
    using server_frozen_checkpoint_policy::MAX_FROZEN_LAYERS;
    CHECK(MAX_FROZEN_LAYERS == 16);
    CHECK(!server_frozen_checkpoint_policy::must_merge_before_append(0));
    CHECK(!server_frozen_checkpoint_policy::must_merge_before_append(MAX_FROZEN_LAYERS - 1));
    CHECK(server_frozen_checkpoint_policy::must_merge_before_append(MAX_FROZEN_LAYERS));
    CHECK(server_frozen_checkpoint_policy::must_merge_before_append(MAX_FROZEN_LAYERS + 1));
}

static void test_diagnostic_full_merge_preserves_default_and_archived_order() {
    using server_frozen_checkpoint_policy::should_merge_layers;
    CHECK(!should_merge_layers(0, 0, 100, 10000, true)); // first layer has nothing to merge
    CHECK(!should_merge_layers(2, 1, 1, 10000, false));  // unchanged default remains layered
    CHECK(should_merge_layers(2, 1, 1, 10000, true));    // diagnostic opt-in forces merge
    CHECK(!should_merge_layers(2, 2499, 0, 10000, false)); // below the existing 25% threshold
    CHECK(should_merge_layers(2, 2499, 1, 10000, false));   // exactly at the existing threshold

    const auto ids = server_frozen_checkpoint_policy::ordered_unique_sources(
            {"evt-a", "evt-b", "evt-a"}, {"evt-c", "evt-b", "evt-d"});
    CHECK(ids == std::vector<std::string>({"evt-a", "evt-b", "evt-c", "evt-d"}));
}

static void test_layer_anchor_uses_later_existing_aligned_seam() {
    size_t boundary = 999;
    CHECK(!server_frozen_checkpoint_policy::find_aligned_native_boundary({96, 108}, 101, 32, 256, boundary));
    CHECK(boundary == 0); // Do not round the earlier seam backward over the layer.
    CHECK(server_frozen_checkpoint_policy::find_aligned_native_boundary({96, 108, 128, 192}, 101, 32, 256, boundary));
    CHECK(boundary == 128);
    CHECK(!server_frozen_checkpoint_policy::find_aligned_native_boundary({96, 128}, 101, 32, 128, boundary));
    CHECK(boundary == 0); // Prompt-end is not a native message seam.
    CHECK(!server_frozen_checkpoint_policy::find_aligned_native_boundary({128, 96}, 90, 32, 256, boundary));
    CHECK(boundary == 0);
}

static void test_pinned_anchors_survive_fifo_pressure() {
    std::vector<size_t> kept;
    CHECK(server_frozen_checkpoint_policy::retain_indices(40, {2, 4, 6}, 32, kept));
    CHECK(kept.size() == 32);
    CHECK(kept.front() == 2);
    CHECK(kept[1] == 4);
    CHECK(kept[2] == 6);
    CHECK(kept.back() == 39);
    for (size_t i = 1; i < kept.size(); ++i) CHECK(kept[i - 1] < kept[i]);
}

static void test_required_anchor_overflow_fails_closed() {
    std::vector<size_t> kept = {99};
    CHECK(!server_frozen_checkpoint_policy::retain_indices(40, {1, 2, 3}, 2, kept));
    CHECK(kept.empty());
    CHECK(!server_frozen_checkpoint_policy::retain_indices(4, {1, 4}, 4, kept));
    CHECK(!server_frozen_checkpoint_policy::retain_indices(4, {1, 1}, 4, kept));
    CHECK(server_frozen_checkpoint_policy::retain_indices(4, {}, 0, kept));
    CHECK(kept.empty());
}

int main() {
    try {
        test_required_limit_survives_optional_zero();
        test_frozen_layer_cap_requests_merge_before_overflow();
        test_diagnostic_full_merge_preserves_default_and_archived_order();
        test_layer_anchor_uses_later_existing_aligned_seam();
        test_pinned_anchors_survive_fifo_pressure();
        test_required_anchor_overflow_fails_closed();
        std::printf("frozen checkpoint policy: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "frozen checkpoint policy test failed: %s\n", error.what());
        return 1;
    }
}
