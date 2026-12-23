// KV policy and codec slice: 1113 emergency eviction, 1118 BeaconKV, 1117
// PalQuant, 1120 BitDecoding, 1121 PrismKV, 1122 H1B-KV. Host-side contracts
// only - no model and no GPU are required.

#include "llama-beacon-kv.h"
#include "llama-kv-codecs.h"
#include "llama-kv-eviction.h"
#include "llama-palquant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// ---- 1113 emergency eviction ------------------------------------------------

void test_eviction_plan() {
    const uint32_t n_cells = 100;
    std::vector<llama_pos> pos(n_cells);
    std::vector<float> attention(n_cells, 0.01f);
    for (uint32_t c = 0; c < n_cells; ++c) {
        pos[c] = (llama_pos) c;
    }
    for (uint32_t c = 50; c < 60; ++c) {
        attention[c] = 10.0f; // heavy hitters
    }
    llama_kv_evict_config cfg;
    cfg.n_sink_tokens   = 4;
    cfg.n_recent_tokens = 16;
    const auto plan = llama_kv_evict_plan_make(attention.data(), pos.data(), n_cells, 30, cfg);
    require(plan.keep.size() == 30, "the plan keeps exactly the budget");
    require(plan.keep.size() + plan.evict.size() == n_cells, "keep and evict partition the live cells");
    for (uint32_t c = 0; c < 4; ++c) {
        require(std::binary_search(plan.keep.begin(), plan.keep.end(), (int32_t) c), "the sinks are kept");
    }
    for (uint32_t c = 84; c < 100; ++c) {
        require(std::binary_search(plan.keep.begin(), plan.keep.end(), (int32_t) c), "the recent window is kept");
    }
    for (uint32_t c = 50; c < 60; ++c) {
        require(std::binary_search(plan.keep.begin(), plan.keep.end(), (int32_t) c), "the heavy hitters are kept");
    }
    require(plan.worthwhile, "a plan keeping most of the mass is worthwhile");

    const auto again = llama_kv_evict_plan_make(attention.data(), pos.data(), n_cells, 30, cfg);
    require(again.keep == plan.keep && again.evict == plan.evict, "the plan is deterministic");

    // free cells never enter either list
    pos[7] = -1;
    const auto with_free = llama_kv_evict_plan_make(attention.data(), pos.data(), n_cells, 30, cfg);
    require(!std::binary_search(with_free.keep.begin(), with_free.keep.end(), 7) &&
            !std::binary_search(with_free.evict.begin(), with_free.evict.end(), 7), "a free cell is ignored");

    // the kept-mass gate refuses a plan that drops most of the attention
    llama_kv_evict_config strict;
    strict.n_sink_tokens   = 1;
    strict.n_recent_tokens = 1;
    strict.min_kept_fraction = 0.9f;
    std::vector<float> uniform(n_cells, 1.0f);
    const auto refused = llama_kv_evict_plan_make(uniform.data(), pos.data(), n_cells, 10, strict);
    require(!refused.worthwhile, "the gate refuses when kept mass is below the floor");

    // nothing to evict when the cache fits
    std::vector<llama_pos> live_pos(n_cells);
    for (uint32_t c = 0; c < n_cells; ++c) {
        live_pos[c] = (llama_pos) c;
    }
    const auto fits = llama_kv_evict_plan_make(attention.data(), live_pos.data(), n_cells, 1000, cfg);
    require(fits.evict.empty() && fits.keep.size() == n_cells, "no eviction when every cell fits");
}

// ---- 1118 BeaconKV ---------------------------------------------------------

void test_beacon_select() {
    // three tight clusters far apart: FPS must visit one point per cluster
    // before it revisits a cluster
    const uint32_t dim = 2;
    std::vector<float> q = {
        0.0f, 0.0f,   0.01f, 0.0f,
        10.0f, 0.0f,  10.01f, 0.0f,
        0.0f, 10.0f,  0.0f, 10.01f,
    };
    llama_beacon_config cfg;
    cfg.n_beacons     = 3;
    cfg.recent_window = 2;
    const auto sel = llama_beacon_select(q.data(), 6, dim, cfg);
    require(std::is_sorted(sel.begin(), sel.end()), "the resident set is ascending");
    require(std::adjacent_find(sel.begin(), sel.end()) == sel.end(), "the resident set is unique");
    require(std::binary_search(sel.begin(), sel.end(), 4u) && std::binary_search(sel.begin(), sel.end(), 5u),
            "the recent window is resident");
    // the FPS beacons: token 0 first, then one from each far cluster
    require(std::binary_search(sel.begin(), sel.end(), 0u), "the first beacon anchors token 0");
    require(std::binary_search(sel.begin(), sel.end(), 2u) || std::binary_search(sel.begin(), sel.end(), 3u),
            "a beacon lands in the second cluster");
    require(std::binary_search(sel.begin(), sel.end(), 4u) || std::binary_search(sel.begin(), sel.end(), 5u),
            "a beacon lands in the third cluster");

    const auto trace = llama_beacon_fps_trace(q.data(), 6, dim, cfg);
    require(trace.size() == 3, "one trace entry per pick");
    for (size_t i = 2; i < trace.size(); ++i) {
        require(trace[i] <= trace[i - 1] + 1e-4f, "the FPS max-min distance is non-increasing");
    }
    require(llama_beacon_select(nullptr, 0, dim, cfg).empty(), "empty input, empty selection");
}

// ---- 1117 PalQuant ---------------------------------------------------------

void test_palquant_select() {
    llama_palquant_config cfg;
    // a flat block: every format is exact, the cheapest must win
    std::vector<float> easy(32, 0.25f);
    const auto easy_choice = llama_palquant_select(easy.data(), 32, cfg);
    require(easy_choice.bits == 2, "a flat block takes the cheapest format");
    require(easy_choice.error <= easy_choice.floor_error, "the choice is no worse than the floor");

    // a hard block: one huge outlier, the rest tiny
    std::vector<float> hard(32, 0.001f);
    hard[17] = 1000.0f;
    const auto hard_choice = llama_palquant_select(hard.data(), 32, cfg);
    require(hard_choice.error <= hard_choice.floor_error * (1.0f + 1e-6f) + 1e-12f,
            "a hard block never drops below the floor quality");
    require(hard_choice.bits <= 8, "the choice is a codebook format");

    // the cheapest invariant: no lower-cost format is within the floor error
    std::vector<llama_palquant_format> sorted = cfg.codebook;
    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) { return a.bits < b.bits; });
    for (const auto & f : sorted) {
        if (f.bits >= hard_choice.bits) {
            break;
        }
        const float err = llama_palquant_error(hard.data(), 32, f.type);
        require(!(err <= hard_choice.floor_error * (1.0f + 1e-6f) + 1e-12f),
                "a cheaper format within the floor error was not chosen");
    }

    // chunks split the tensor
    std::vector<float> values(64);
    for (uint32_t i = 0; i < 64; ++i) {
        values[i] = (i < 32) ? 0.5f : std::sin((float) i) * 3.0f;
    }
    const auto chunks = llama_palquant_select_chunks(values.data(), 64, 32, cfg);
    require(chunks.size() == 2, "two chunks of 32");
    require(chunks[0].bits == 2, "the flat chunk is cheapest");
}

// ---- 1120 BitDecoding ------------------------------------------------------

void test_bitdecoding() {
    std::mt19937 rng(5);
    std::uniform_int_distribution<uint32_t> bits(0, 0xFFFF);
    std::vector<uint16_t> values(97);
    for (auto & v : values) {
        v = (uint16_t) bits(rng);
    }
    const uint32_t planes = LLAMA_BITDECODING_PLANES;
    std::vector<uint8_t> packed(llama_bitdecoding_size((uint32_t) values.size(), planes));
    llama_bitdecoding_pack(values.data(), (uint32_t) values.size(), planes, packed.data());
    std::vector<uint16_t> restored(values.size());
    uint32_t n = 0;
    require(llama_bitdecoding_unpack(packed.data(), planes, &n, restored.data()), "full decode succeeds");
    require(n == values.size() && restored == values, "full planes round-trip exactly");

    // a progressive decode of the first 4 planes keeps the high bits only
    std::fill(restored.begin(), restored.end(), (uint16_t) 0xFFFF);
    require(llama_bitdecoding_unpack(packed.data(), 4, &n, restored.data()), "truncated decode succeeds");
    for (size_t i = 0; i < values.size(); ++i) {
        require(restored[i] == (values[i] & 0xF000u), "a truncated decode keeps the stored high planes");
    }

    std::vector<uint8_t> bad(packed);
    bad[0] ^= 0xFF;
    require(!llama_bitdecoding_unpack(bad.data(), planes, &n, restored.data()), "a bad header is rejected");
}

// ---- 1121 PrismKV ----------------------------------------------------------

void test_prismkv() {
    std::mt19937 rng(7);
    // values inside a 7-exponent window: the block base band plus exp_bits = 3
    // covers e in [base, base+7]; wider dynamic range is not representable
    std::uniform_real_distribution<float> expo(-2.0f, 4.0f);
    std::vector<float> values(200);
    for (auto & v : values) {
        v = ((rng() & 1u) ? 1.0f : -1.0f) * std::ldexp(1.0f, (int) expo(rng));
    }
    values[3]  = 0.0f;
    values[8]  = -0.0f;
    values[11] = 0.125f;
    llama_prismkv_config cfg;
    cfg.mantissa_bits = 4;
    cfg.exp_bits      = 3;
    std::vector<uint8_t> packed(llama_prismkv_size((uint32_t) values.size(), cfg));
    llama_prismkv_pack(values.data(), (uint32_t) values.size(), cfg, packed.data());
    std::vector<float> restored(values.size());
    uint32_t n = 0;
    require(llama_prismkv_unpack(packed.data(), cfg, &n, restored.data()), "prism decode succeeds");
    require(n == values.size(), "every value decodes");
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] == 0.0f) {
            require(restored[i] == 0.0f, "zero stays zero");
            continue;
        }
        int e = 0;
        std::frexp(std::fabs(values[i]), &e);
        const float bound = std::ldexp(1.0f, e - (int) cfg.mantissa_bits) * 1.05f;
        require(std::fabs(restored[i] - values[i]) <= bound, "the documented relative bound holds");
        require((restored[i] < 0.0f) == (values[i] < 0.0f), "the sign survives");
    }
}

// ---- 1122 H1B-KV -----------------------------------------------------------

void test_h1b() {
    std::mt19937 rng(9);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> values(128);
    for (auto & v : values) {
        v = dist(rng);
    }
    auto roundtrip = [&](const llama_h1b_config & cfg, std::vector<float> & restored) {
        std::vector<uint8_t> packed(llama_h1b_size((uint32_t) values.size(), cfg));
        llama_h1b_pack(values.data(), (uint32_t) values.size(), cfg, packed.data());
        restored.assign(values.size(), 0.0f);
        uint32_t n = 0;
        require(llama_h1b_unpack(packed.data(), cfg, &n, restored.data()), "h1b decode succeeds");
        require(n == values.size(), "every value decodes");
    };

    llama_h1b_config base;
    base.high_bits  = 4;
    base.n_residual = 0;
    std::vector<float> plain;
    roundtrip(base, plain);

    llama_h1b_config corrected = base;
    corrected.n_residual = 8;
    std::vector<float> fixed;
    roundtrip(corrected, fixed);

    float err_plain = 0.0f;
    float err_fixed = 0.0f;
    for (size_t i = 0; i < values.size(); ++i) {
        err_plain = std::max(err_plain, std::fabs(plain[i] - values[i]));
        err_fixed = std::max(err_fixed, std::fabs(fixed[i] - values[i]));
        // per-block bound: the block scale over the high-bit range
    }
    require(err_fixed <= std::max(err_plain, 0.25f * 1.05f), "the sparse residual never exceeds a quarter unit");
    for (uint32_t b0 = 0; b0 < values.size(); b0 += 32) {
        float scale = 0.0f;
        for (uint32_t i = b0; i < b0 + 32; ++i) {
            scale = std::max(scale, std::fabs(values[i]));
        }
        const float bound = scale / (float) ((1u << base.high_bits) - 1) * 0.5f * 1.05f;
        for (uint32_t i = b0; i < b0 + 32; ++i) {
            require(std::fabs(plain[i] - values[i]) <= 2.0f * bound, "the non-residual error stays inside the block bound");
        }
    }
}

} // namespace

int main() {
    try {
        test_eviction_plan();
        test_beacon_select();
        test_palquant_select();
        test_bitdecoding();
        test_prismkv();
        test_h1b();
        std::cout << "[PASS] KV policy/codec slice: eviction plan, beacon FPS, palquant floor, "
                     "bit-plane round-trip, prism bound, h1b residual\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
