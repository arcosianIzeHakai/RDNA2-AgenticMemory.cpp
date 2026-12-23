#include "server-placement.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace server_placement {

namespace {

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

size_t tier_slot(tier value) { return size_t(value); }

} // namespace

const char * tier_name(tier value) {
    switch (value) {
        case tier::gpu:  return "gpu";
        case tier::host: return "host";
        case tier::ssd:  return "ssd";
        default:         return "none";
    }
}

bool make_plan(const layout & model, const config & cfg, plan & out, std::string * error) {
    out = {};
    out.capacity = { cfg.gpu_capacity_bytes, cfg.host_capacity_bytes, cfg.ssd_capacity_bytes, 0 };
    if (model.layers == 0) {
        out.fits = true; // an empty model fits trivially
        return true;
    }
    if (model.weight_bytes.size() != model.layers || model.kv_bytes.size() != model.layers) {
        return fail(error, "one weight and KV size per layer is required");
    }
    if (cfg.kv_tier == tier::none) return fail(error, "KV tier must be gpu, host or ssd");

    out.weight_tier.assign(model.layers, tier::gpu);
    out.kv_tier.assign(model.layers, tier::none);

    // Weights on the GPU in layer order; layers that do not fit are reported.
    uint64_t gpu_used = 0;
    for (size_t i = 0; i < model.layers; ++i) {
        const uint64_t bytes = model.weight_bytes[i];
        if (gpu_used + bytes <= cfg.gpu_capacity_bytes) {
            gpu_used += bytes;
            out.weight_used[tier_slot(tier::gpu)] += bytes;
            ++out.weight_layers_on_gpu;
        } else {
            out.weight_tier[i] = tier::host;
            out.weight_used[tier_slot(tier::host)] += bytes;
            out.weight_overflow_bytes += bytes;
            ++out.weight_layers_overflow;
        }
    }

    // KV in the configured tier, spilling whole layers to SSD when allowed.
    uint64_t host_used = 0;
    uint64_t ssd_used = 0;
    for (size_t i = 0; i < model.layers; ++i) {
        const uint64_t bytes = model.kv_bytes[i];
        tier target = tier::none;
        if (cfg.kv_tier == tier::gpu) {
            if (out.kv_used[tier_slot(tier::gpu)] + bytes <= cfg.gpu_capacity_bytes) {
                target = tier::gpu;
            }
        } else if (cfg.kv_tier == tier::host) {
            if (host_used + bytes <= cfg.host_capacity_bytes) {
                target = tier::host;
                host_used += bytes;
            } else if (cfg.allow_ssd_spill && ssd_used + bytes <= cfg.ssd_capacity_bytes) {
                target = tier::ssd;
                ssd_used += bytes;
            }
        } else { // ssd
            if (ssd_used + bytes <= cfg.ssd_capacity_bytes) {
                target = tier::ssd;
                ssd_used += bytes;
            }
        }
        out.kv_tier[i] = target;
        out.kv_used[tier_slot(target)] += bytes;
        if (target == tier::none) {
            out.kv_overflow_bytes += bytes;
            ++out.kv_layers_overflow;
        }
    }

    out.layers_overflowing = 0;
    for (size_t i = 0; i < model.layers; ++i) {
        if (out.weight_tier[i] != tier::gpu || out.kv_tier[i] == tier::none) ++out.layers_overflowing;
    }
    out.fits = out.weight_overflow_bytes == 0 && out.kv_overflow_bytes == 0;
    return true;
}

bool forward_transfer(const plan & p, const layout & model, size_t context_tokens,
        size_t batch_tokens, double bandwidth_gbps, forward_accounting & out,
        std::string * error) {
    out = {};
    if (!std::isfinite(bandwidth_gbps) || bandwidth_gbps <= 0.0) {
        return fail(error, "bandwidth must be finite and > 0 GB/s");
    }
    if (p.kv_tier.size() != model.layers || model.kv_bytes.size() != model.layers) {
        return fail(error, "plan does not match the model");
    }
    for (size_t i = 0; i < model.layers; ++i) {
        if (p.kv_tier[i] != tier::gpu) out.kv_per_token_offgpu += model.kv_bytes[i];
    }
    out.decode_read_bytes = uint64_t(context_tokens) * out.kv_per_token_offgpu;
    out.decode_write_bytes = out.kv_per_token_offgpu;
    const uint64_t batch = uint64_t(batch_tokens);
    const uint64_t batch_pairs = batch > 0 ? batch * (batch - 1) / 2 : 0;
    out.prefill_read_bytes =
            (batch * uint64_t(context_tokens) + batch_pairs) * out.kv_per_token_offgpu;
    out.prefill_write_bytes = batch * out.kv_per_token_offgpu;
    out.total_bytes = out.decode_read_bytes + out.decode_write_bytes +
            out.prefill_read_bytes + out.prefill_write_bytes;
    const double bytes_per_ms = bandwidth_gbps * 1e9 / 1000.0;
    out.decode_time_ms = double(out.decode_read_bytes + out.decode_write_bytes) / bytes_per_ms;
    out.prefill_time_ms = double(out.prefill_read_bytes + out.prefill_write_bytes) / bytes_per_ms;
    return true;
}

bool query_inventory(inventory & out) {
    out = {};
    // A discrete GPU wins over an integrated one, matching the model loader.
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu == nullptr) {
        gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (gpu != nullptr) {
        out.gpu_present = true;
        out.gpu_name = ggml_backend_dev_description(gpu);
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(gpu, &free_bytes, &total_bytes);
        out.gpu_free = free_bytes;
        out.gpu_total = total_bytes;
    }
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(cpu, &free_bytes, &total_bytes);
        out.host_free = free_bytes;
        out.host_total = total_bytes;
    }
    return out.gpu_present;
}

const char * kv_location_name(kv_location value) {
    switch (value) {
        case kv_location::gpu:  return "gpu";
        case kv_location::host: return "host";
        case kv_location::ssd:  return "ssd";
        default:                return "none";
    }
}

kv_choice choose_kv_location(uint64_t weight_bytes, uint64_t kv_bytes,
        uint64_t gpu_capacity, uint64_t host_capacity, uint64_t ssd_capacity,
        bool allow_ssd_spill) {
    kv_choice out;
    out.gpu_headroom = weight_bytes <= gpu_capacity ? gpu_capacity - weight_bytes : 0;
    if (kv_bytes == 0) {
        // Nothing to place: the KV trivially stays on the GPU.
        out.location = kv_location::gpu;
        out.fits = true;
        return out;
    }
    if (kv_bytes <= out.gpu_headroom) {
        out.location = kv_location::gpu;
        out.kv_on_gpu = kv_bytes;
        out.gpu_headroom -= kv_bytes;
        out.fits = true;
    } else if (kv_bytes <= host_capacity) {
        out.location = kv_location::host;
        out.kv_off_gpu = kv_bytes;
        out.fits = true;
    } else if (allow_ssd_spill && kv_bytes <= ssd_capacity) {
        out.location = kv_location::ssd;
        out.kv_off_gpu = kv_bytes;
        out.fits = true;
    }
    return out;
}

} // namespace server_placement
