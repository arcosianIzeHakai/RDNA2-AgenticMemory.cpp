// 1233 Weights on the GPU, KV elsewhere: placement planner, interconnect
// accounting, the KV placement decision and the real device inventory.
#include "server-placement.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_placement;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static layout make_model(size_t layers, uint64_t weight, uint64_t kv) {
    layout model;
    model.layers = layers;
    model.weight_bytes.assign(layers, weight);
    model.kv_bytes.assign(layers, kv);
    return model;
}

int main() {
    try {
        std::string error;
        const layout model = make_model(8, 1000, 100); // 8000 weight, 800 KV

        // ---- a fitting plan ----
        config cfg;
        cfg.gpu_capacity_bytes = 8000;
        cfg.host_capacity_bytes = 800;
        cfg.bandwidth_gbps = 50.0;
        plan fitting;
        CHECK(make_plan(model, cfg, fitting, &error));
        CHECK(fitting.fits);
        CHECK(fitting.weight_layers_on_gpu == 8 && fitting.weight_layers_overflow == 0);
        CHECK(fitting.kv_layers_overflow == 0 && fitting.layers_overflowing == 0);
        CHECK(fitting.weight_used[0] == 8000 && fitting.kv_used[1] == 800);
        CHECK(fitting.weight_overflow_bytes == 0 && fitting.kv_overflow_bytes == 0);
        bool all_gpu_weights = true;
        for (const tier t : fitting.weight_tier) all_gpu_weights = all_gpu_weights && t == tier::gpu;
        CHECK(all_gpu_weights);
        bool all_host_kv = true;
        for (const tier t : fitting.kv_tier) all_host_kv = all_host_kv && t == tier::host;
        CHECK(all_host_kv);

        // ---- an overflowing plan is reported, not silently truncated ----
        config weight_cfg = cfg;
        weight_cfg.gpu_capacity_bytes = 4000;
        plan weight_over;
        CHECK(make_plan(model, weight_cfg, weight_over, &error));
        CHECK(!weight_over.fits);
        CHECK(weight_over.weight_layers_on_gpu == 4 && weight_over.weight_layers_overflow == 4);
        CHECK(weight_over.weight_overflow_bytes == 4000);
        CHECK(weight_over.weight_tier[3] == tier::gpu && weight_over.weight_tier[4] == tier::host);
        CHECK(weight_over.kv_layers_overflow == 0);

        config kv_cfg = cfg;
        kv_cfg.host_capacity_bytes = 500;
        kv_cfg.ssd_capacity_bytes = 0;
        plan kv_over;
        CHECK(make_plan(model, kv_cfg, kv_over, &error));
        CHECK(!kv_over.fits);
        CHECK(kv_over.kv_used[1] == 500 && kv_over.kv_used[3] == 300);
        CHECK(kv_over.kv_layers_overflow == 3);
        CHECK(kv_over.kv_overflow_bytes == 300);
        CHECK(kv_over.layers_overflowing == 3);

        // ---- SSD spill when the chosen tier is full ----
        config spill_cfg = cfg;
        spill_cfg.host_capacity_bytes = 500;
        spill_cfg.ssd_capacity_bytes = 1000;
        plan spilled;
        CHECK(make_plan(model, spill_cfg, spilled, &error));
        CHECK(spilled.fits);
        CHECK(spilled.kv_used[1] == 500 && spilled.kv_used[2] == 300);
        CHECK(spilled.kv_layers_overflow == 0);
        config no_spill = spill_cfg;
        no_spill.allow_ssd_spill = false;
        plan not_spilled;
        CHECK(make_plan(model, no_spill, not_spilled, &error));
        CHECK(!not_spilled.fits && not_spilled.kv_overflow_bytes == 300);

        // ---- transfer accounting: KV on host moves bytes, all-GPU moves none ----
        forward_accounting offgpu;
        CHECK(forward_transfer(fitting, model, 4096, 512, 50.0, offgpu, &error));
        CHECK(offgpu.kv_per_token_offgpu == 800);
        CHECK(offgpu.decode_read_bytes == 4096ull * 800);
        CHECK(offgpu.decode_write_bytes == 800);
        CHECK(offgpu.prefill_read_bytes == (512ull * 4096 + 512ull * 511 / 2) * 800);
        CHECK(offgpu.prefill_write_bytes == 512ull * 800);
        CHECK(offgpu.total_bytes == offgpu.decode_read_bytes + offgpu.decode_write_bytes +
                offgpu.prefill_read_bytes + offgpu.prefill_write_bytes);
        CHECK(offgpu.decode_time_ms > 0.0 && offgpu.prefill_time_ms > 0.0);
        // The all-GPU baseline goes through the same path and moves nothing.
        config all_cfg = cfg;
        all_cfg.kv_tier = tier::gpu;
        all_cfg.gpu_capacity_bytes = 1ull << 30;
        plan all_gpu;
        CHECK(make_plan(model, all_cfg, all_gpu, &error));
        forward_accounting baseline;
        CHECK(forward_transfer(all_gpu, model, 4096, 512, 50.0, baseline, &error));
        CHECK(baseline.kv_per_token_offgpu == 0);
        CHECK(baseline.total_bytes == 0 && baseline.decode_time_ms == 0.0 &&
                baseline.prefill_time_ms == 0.0);
        CHECK(offgpu.total_bytes > baseline.total_bytes);

        // ---- bandwidth scales the time, never the bytes ----
        forward_accounting slow, fast;
        CHECK(forward_transfer(fitting, model, 4096, 512, 10.0, slow, &error));
        CHECK(forward_transfer(fitting, model, 4096, 512, 100.0, fast, &error));
        CHECK(slow.total_bytes == fast.total_bytes && slow.total_bytes == offgpu.total_bytes);
        CHECK(std::abs(slow.decode_time_ms - 10.0 * fast.decode_time_ms) < 1e-9);
        CHECK(std::abs(slow.prefill_time_ms - 10.0 * fast.prefill_time_ms) < 1e-9);

        // ---- determinism ----
        plan fitting_again;
        CHECK(make_plan(model, cfg, fitting_again, &error));
        CHECK(fitting_again.weight_tier == fitting.weight_tier);
        CHECK(fitting_again.kv_tier == fitting.kv_tier);
        CHECK(fitting_again.weight_used == fitting.weight_used);
        CHECK(fitting_again.kv_used == fitting.kv_used);
        forward_accounting offgpu_again;
        CHECK(forward_transfer(fitting, model, 4096, 512, 50.0, offgpu_again, &error));
        CHECK(offgpu_again.total_bytes == offgpu.total_bytes);
        CHECK(offgpu_again.decode_time_ms == offgpu.decode_time_ms);

        // ---- edge cases ----
        // Zero layers: an empty model fits and moves nothing.
        layout empty_model;
        plan empty_plan;
        CHECK(make_plan(empty_model, cfg, empty_plan, &error));
        CHECK(empty_plan.fits && empty_plan.weight_tier.empty() && empty_plan.kv_tier.empty());
        forward_accounting empty_acc;
        CHECK(forward_transfer(empty_plan, empty_model, 4096, 512, 50.0, empty_acc, &error));
        CHECK(empty_acc.total_bytes == 0 && empty_acc.kv_per_token_offgpu == 0);
        // Zero bytes per layer.
        const layout zero_model = make_model(4, 0, 0);
        plan zero_plan;
        CHECK(make_plan(zero_model, cfg, zero_plan, &error));
        CHECK(zero_plan.fits && zero_plan.weight_used[0] == 0 && zero_plan.kv_used[1] == 0);
        forward_accounting zero_acc;
        CHECK(forward_transfer(zero_plan, zero_model, 4096, 512, 50.0, zero_acc, &error));
        CHECK(zero_acc.total_bytes == 0);
        // Zero / invalid bandwidth is refused.
        forward_accounting refused;
        CHECK(!forward_transfer(fitting, model, 4096, 512, 0.0, refused, &error));
        CHECK(!error.empty());
        CHECK(!forward_transfer(fitting, model, 4096, 512, -5.0, refused, &error));
        CHECK(!forward_transfer(fitting, model, 4096, 512, std::nan(""), refused, &error));
        // A plan that does not match the model is refused.
        plan short_plan;
        CHECK(make_plan(make_model(4, 1000, 100), cfg, short_plan, &error));
        CHECK(!forward_transfer(short_plan, model, 4096, 512, 50.0, refused, &error));
        // Invalid placement inputs are refused.
        config bad_cfg = cfg;
        bad_cfg.kv_tier = tier::none;
        CHECK(!make_plan(model, bad_cfg, fitting_again, &error));
        layout bad_model = model;
        bad_model.weight_bytes.pop_back();
        CHECK(!make_plan(bad_model, cfg, fitting_again, &error));

        // ---- backend wiring: the KV placement decision ----
        {
            // KV fits next to the weights on the GPU.
            kv_choice c = choose_kv_location(8000, 800, 10000, 0, 0, false);
            CHECK(c.location == kv_location::gpu && c.fits);
            CHECK(c.kv_on_gpu == 800 && c.kv_off_gpu == 0 && c.gpu_headroom == 1200);
            // Exact fit leaves no headroom.
            c = choose_kv_location(8000, 2000, 10000, 0, 0, false);
            CHECK(c.location == kv_location::gpu && c.gpu_headroom == 0 && c.fits);
            // No room next to the weights: host memory takes the KV.
            c = choose_kv_location(8000, 3000, 10000, 4096, 0, false);
            CHECK(c.location == kv_location::host && c.fits);
            CHECK(c.kv_on_gpu == 0 && c.kv_off_gpu == 3000 && c.gpu_headroom == 2000);
            // Host too small: the SSD spill is used only when allowed.
            c = choose_kv_location(8000, 3000, 10000, 1000, 4096, false);
            CHECK(c.location == kv_location::none && !c.fits);
            c = choose_kv_location(8000, 3000, 10000, 1000, 4096, true);
            CHECK(c.location == kv_location::ssd && c.fits && c.kv_off_gpu == 3000);
            // Weights alone overflow the GPU: no headroom, host may still hold the KV.
            c = choose_kv_location(12000, 3000, 10000, 4096, 0, false);
            CHECK(c.gpu_headroom == 0 && c.location == kv_location::host && c.fits);
            // Zero KV trivially stays on the GPU.
            c = choose_kv_location(8000, 0, 10000, 0, 0, false);
            CHECK(c.location == kv_location::gpu && c.fits && c.gpu_headroom == 2000);
            CHECK(std::string(kv_location_name(kv_location::gpu)) == "gpu");
            CHECK(std::string(kv_location_name(kv_location::host)) == "host");
            CHECK(std::string(kv_location_name(kv_location::ssd)) == "ssd");
            CHECK(std::string(kv_location_name(kv_location::none)) == "none");
        }

        // ---- backend wiring: the real device inventory (skips without a GPU) ----
        {
            ggml_backend_load_all();
            inventory inv;
            if (!query_inventory(inv)) {
                std::printf("SKIP placement inventory: no GPU backend registered\n");
            } else {
                CHECK(inv.gpu_present && !inv.gpu_name.empty());
                CHECK(inv.gpu_total > 0 && inv.gpu_free > 0 && inv.gpu_free <= inv.gpu_total);
                CHECK(inv.host_total > 0 && inv.host_free > 0);
                // Decide against the real device: a quarter of free VRAM for
                // the weights and a quarter for KV fits; half plus one byte of
                // KV cannot stay next to half of the weights.
                const uint64_t weight = inv.gpu_free / 4;
                const kv_choice fits = choose_kv_location(weight, inv.gpu_free / 4, inv.gpu_free, inv.host_free, 0, false);
                CHECK(fits.location == kv_location::gpu && fits.fits);
                const uint64_t big_kv = inv.gpu_free / 2 + 1;
                const kv_choice over = choose_kv_location(inv.gpu_free / 2, big_kv, inv.gpu_free, inv.host_free, 0, false);
                CHECK(over.location != kv_location::gpu);
                if (inv.host_free >= big_kv) {
                    CHECK(over.location == kv_location::host && over.fits);
                } else {
                    CHECK(over.location == kv_location::none && !over.fits);
                }
                std::printf("inventory: %s total=%llu MiB free=%llu MiB host_free=%llu MiB\n",
                        inv.gpu_name.c_str(), (unsigned long long) (inv.gpu_total >> 20),
                        (unsigned long long) (inv.gpu_free >> 20), (unsigned long long) (inv.host_free >> 20));
            }
        }

        std::printf("PASS placement checks=%u\n", checks);
        return 0;    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL placement checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
