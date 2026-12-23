#include "../../tools/server/server-shadow-reference.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

} // namespace

int main(int argc, char ** argv) {
    if (argc > 2) ggml_backend_load_all_from_path(argv[2]);
    const auto device = argc > 1 ? ggml_backend_dev_by_name(argv[1]) :
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    require(device != nullptr, "fixture device unavailable");
    if (argc > 3) {
        require(std::strstr(ggml_backend_dev_description(device), argv[3]) != nullptr,
                "fixture device description mismatch");
    }
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    require(bool(backend), "fixture backend unavailable");

    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    require(bool(ctx), "fixture context allocation failed");
    constexpr int64_t width = 1024, height = 256;
    auto * weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, width, height);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    require(bool(buffer), "fixture buffer allocation failed");
    std::vector<float> values(width * height);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int((i * 1103515245u) >> 18 & 255u) - 128) / 4096;
    }
    std::vector<unsigned char> packed(ggml_nbytes(weight));
    require(ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), packed.data(), 0, height, width, nullptr) ==
            packed.size(), "fixture quantization failed");
    ggml_backend_tensor_set(weight, packed.data(), 0, packed.size());

    const auto proceed = [] { return false; };
    constexpr uint32_t seed = 57;
    const auto normal = server_shadow_reference::compare_projection(*weight, seed, proceed);
    std::printf("device=%s description=%s rows=%zu max_abs_error=%.9g status=%s\n", ggml_backend_dev_name(device),
            ggml_backend_dev_description(device), normal.rows, normal.max_abs_error, normal.detail);
    require(normal.status == server_shadow_reference::outcome::matched, "finite reference mismatch");
    const auto canceled = server_shadow_reference::compare_projection(*weight, seed, [] { return true; });
    require(canceled.status == server_shadow_reference::outcome::unavailable, "foreground cancellation ignored");

    const uint16_t invalid_scale = 0x7e00; // IEEE binary16 NaN in a sampled fixture row.
    ggml_backend_tensor_set(weight, &invalid_scale, normal.first_row * weight->nb[1], sizeof(invalid_scale));
    const auto corrupt = server_shadow_reference::compare_projection(*weight, seed, proceed);
    require(corrupt.status == server_shadow_reference::outcome::mismatch, "invalid weight escaped canary");
    std::printf("invalid_weight_detected=1 foreground_cancellation=1\n");
    return 0;
}
