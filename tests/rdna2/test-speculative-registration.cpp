// 1228 registration slice: the bitplane speculative type is selectable by name
// (the same map --spec-type and --draft-bitplane use) and the existing type ids
// stay stable. No model, no GPU.
#include "speculative.h"
#include "common.h"

#include <cstdio>
#include <stdexcept>
#include <string>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        const auto types = common_speculative_types_from_names({"bitplane"});
        CHECK(types.size() == 1);
        CHECK(types[0] == COMMON_SPECULATIVE_TYPE_BITPLANE);
        CHECK(common_speculative_type_to_str(types[0]) == "bitplane");

        // Existing ids are unchanged; the new type is appended.
        CHECK(COMMON_SPECULATIVE_TYPE_SSSD == 16);
        CHECK(COMMON_SPECULATIVE_TYPE_KNAPSPEC == 18);
        CHECK(COMMON_SPECULATIVE_TYPE_BITPLANE == 20);
        CHECK(COMMON_SPECULATIVE_TYPE_COUNT == 21);

        // The params struct carries the bitplane knobs with usable defaults.
        common_params_speculative params;
        CHECK(params.bitplane.n_max > 0);
        CHECK(params.bitplane.top_k > 0);

        // An unknown type is refused (empty result or an exception).
        bool refused = false;
        try {
            refused = common_speculative_types_from_names({"not-a-type"}).empty();
        } catch (const std::exception &) {
            refused = true;
        }
        CHECK(refused);

        std::printf("PASS speculative_registration checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL speculative_registration checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
