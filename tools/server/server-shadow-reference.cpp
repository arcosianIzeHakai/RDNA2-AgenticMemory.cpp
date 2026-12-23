#include "server-shadow-reference.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <cmath>
#ifdef LLAMA_SHADOW_REFERENCE_TEST
#include <cstdlib>
#endif
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace server_shadow_reference {
namespace {

constexpr size_t max_dimension = 65536;
constexpr size_t sample_rows = 16;
constexpr size_t accelerator_reserve = size_t(64) << 20;

ggml_backend_dev_t device_of(const ggml_tensor & weight) {
    return weight.buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(weight.buffer)) : nullptr;
}

bool supported_projection(const ggml_tensor & weight) {
    return weight.type == GGML_TYPE_Q8_0 && weight.buffer && weight.data &&
        ggml_is_matrix(&weight) && ggml_is_contiguous(&weight) && weight.view_src == nullptr &&
        weight.op == GGML_OP_NONE && weight.ne[0] > 0 && weight.ne[1] > 0 &&
        weight.ne[0] <= max_dimension && weight.ne[1] <= max_dimension;
}

bool available_on_rocm(const ggml_tensor * weight) {
    if (!weight || !supported_projection(*weight) || ggml_backend_buffer_is_host(weight->buffer)) {
        return false;
    }
    const auto device = device_of(*weight);
    return device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        std::strncmp(ggml_backend_dev_name(device), "ROCm", 4) == 0;
}

std::array<const ggml_tensor *, 5> layer_projections(const llama_layer & layer) {
    return {layer.wq, layer.wqkv, layer.wo, layer.ffn_up, layer.ffn_down};
}

result compare_once(const ggml_tensor & weight, uint32_t seed,
        const std::function<bool()> & should_yield) {
    if (!supported_projection(weight)) return {};
    auto device = device_of(weight);
    if (!device && ggml_backend_buffer_is_host(weight.buffer)) {
        device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!device) return {outcome::unavailable, "resident buffer has no device"};
    const size_t width = size_t(weight.ne[0]);
    const size_t height = size_t(weight.ne[1]);
    const size_t count = std::min(height, sample_rows);
    const size_t first = seed % (height - count + 1);
    if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(device, &free, &total);
        if (free < accelerator_reserve) return {outcome::unavailable, "insufficient device headroom"};
    }
    if (should_yield()) return {outcome::unavailable, "foreground work ready"};

    // The weight allocation continues to belong to the model. The backend,
    // graph and outputs below are isolated from its inference graph and KV.
    ggml_tensor weights = weight;
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    if (!backend) return {outcome::unavailable, "canary backend initialization failed"};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_ctx(ggml_init({
                2 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}), ggml_free);
    if (!graph_ctx) return {outcome::unavailable, "canary graph allocation failed"};
    auto * input = ggml_new_tensor_2d(graph_ctx.get(), GGML_TYPE_F32, weight.ne[0], 1);
    auto * output = ggml_mul_mat(graph_ctx.get(), &weights, input);
    if (!ggml_backend_supports_op(backend.get(), output)) {
        return {outcome::unavailable, "backend does not support the projection"};
    }
    auto * graph = ggml_new_graph_custom(graph_ctx.get(), 8, false);
    ggml_build_forward_expand(graph, output);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(graph_ctx.get(), backend.get()), ggml_backend_buffer_free);
    if (!buffer) return {outcome::unavailable, "canary tensor allocation failed"};

    // Every 32-wide block contains 127/128. All input values are exactly
    // representable if the decode kernel quantizes the activation to Q8_1.
    std::vector<float> activation(width);
    for (size_t i = 0; i < width; ++i) {
        seed = 1664525u * seed + 1013904223u;
        const int magnitude = i % 32 == 0 ? 127 : int((seed >> 16) & 127);
        activation[i] = float(seed & 1 ? magnitude : -magnitude) / 128.0f;
    }
    if (should_yield()) return {outcome::unavailable, "foreground work ready"};
    ggml_backend_tensor_set(input, activation.data(), 0, width * sizeof(float));
    if (ggml_backend_graph_compute(backend.get(), graph) != GGML_STATUS_SUCCESS) {
        return {outcome::unavailable, "canary graph execution failed"};
    }

    std::vector<float> observed(count), dequantized(width);
    std::vector<unsigned char> packed(weight.nb[1]);
    ggml_backend_tensor_get(output, observed.data(), first * sizeof(float), count * sizeof(float));
#ifdef LLAMA_SHADOW_REFERENCE_TEST
    // Exercise the live verification and request gate without altering model
    // weights or the primary KV. This seam is absent from shipping builds.
    const char * fault = std::getenv("LLAMA_SHADOW_REFERENCE_TEST_FAULT");
    static bool transient_injected = false;
    if (fault && (std::strcmp(fault, "persistent") == 0 ||
                 (std::strcmp(fault, "transient") == 0 && !transient_injected))) {
        transient_injected = true;
        observed.front() += 1.0f;
    }
#endif
    const auto to_float = ggml_get_type_traits(weight.type)->to_float;
    result report{outcome::matched, "scalar reference matched", first, count};
    for (size_t row = 0; row < count; ++row) {
        if (should_yield()) return {outcome::unavailable, "foreground work ready"};
        ggml_backend_tensor_get(&weights, packed.data(), (first + row) * weight.nb[1], packed.size());
        to_float(packed.data(), dequantized.data(), int64_t(width));
        double expected = 0, sum_abs = 0;
        for (size_t i = 0; i < width; ++i) {
            const double term = double(dequantized[i]) * activation[i];
            expected += term;
            sum_abs += std::abs(term);
        }
        const double error = std::abs(expected - observed[row]);
        const double tolerance = 2e-4 + 32 * std::numeric_limits<float>::epsilon() * sum_abs;
        if (std::isfinite(error)) report.max_abs_error = std::max(report.max_abs_error, error);
        if (!std::isfinite(error) || error > tolerance) {
            report.status = outcome::mismatch;
            report.detail = std::isfinite(error) ? "optimized projection diverged from scalar reference" :
                    "projection or scalar reference produced a non-finite value";
            return report;
        }
    }
    return report;
}

} // namespace

result compare_projection(const ggml_tensor & weight, uint32_t seed,
        const std::function<bool()> & should_yield) {
    const auto first = compare_once(weight, seed, should_yield);
    if (first.status != outcome::mismatch) return first;

    // Recreate the scratch graph and inputs before quarantining the worker.
    // A check interrupted by foreground work never establishes divergence.
    auto repeated = compare_once(weight, seed, should_yield);
    if (repeated.status == outcome::matched) {
        repeated.status = outcome::unavailable;
        repeated.detail = "first mismatch was not reproduced";
    }
    return repeated;
}

bool supported(const llama_model & model) {
    for (const auto & layer : model.layers) {
        const auto projections = layer_projections(layer);
        if (std::any_of(projections.begin(), projections.end(), available_on_rocm)) return true;
    }
    return false;
}

result run(const llama_model & model, size_t & next_layer,
        const std::function<bool()> & should_yield) {
    const size_t layers = model.layers.size();
    for (size_t i = 0; i < layers; ++i) {
        const size_t index = next_layer++ % layers;
        const auto & layer = model.layers[index];
        for (const auto * projection : layer_projections(layer)) {
            if (available_on_rocm(projection)) {
                return compare_projection(*projection, uint32_t(next_layer * 97u), should_yield);
            }
        }
    }
    return {};
}

} // namespace server_shadow_reference
