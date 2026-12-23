#pragma once
// 1117 PalQuant device dispatch. The row codec is implemented by the backend
// (ggml-cuda/palette.cu on ROCm) and reached through the backend registry proc
// address, so the cache never depends on a particular GPU backend. Host bodies
// keep using the pure host codec in llama-kv-palette.h; a device body without a
// palette implementation fails closed (the row stays plain / encoded rows are
// not touched).

#include "ggml-backend.h"
#include "llama-kv-palette.h"

#include <cstddef>
#include <cstdint>

namespace server_kv_palette {

// Body layout of a cache row handed to a backend row codec. F16 rows are 2
// bytes per value; Q8_0 rows are 34-byte blocks (f16 scale + 32 int8) per 32
// values. A codec that gets an unsupported body must decline (return false).
enum row_body : uint32_t {
    row_body_f16  = 0,
    row_body_q8_0 = 1,
};

using store_rows_fn  = bool (*)(void *, size_t, size_t, size_t, uint32_t, uint32_t, const uint32_t *, size_t);
using decode_rows_fn = bool (*)(void *, size_t, size_t, size_t, uint32_t);

struct device_dispatch {
    store_rows_fn  store  = nullptr;
    decode_rows_fn decode = nullptr;
    bool usable() const { return store != nullptr || decode != nullptr; }
};

inline device_dispatch resolve_device(ggml_backend_buffer_t buffer) {
    device_dispatch out;
    if (buffer == nullptr || ggml_backend_buffer_is_host(buffer)) {
        return out;
    }
    ggml_backend_dev_t device = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    ggml_backend_reg_t reg = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    if (reg == nullptr) {
        return out;
    }
    out.store  = reinterpret_cast<store_rows_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_palette_store_rows"));
    out.decode = reinterpret_cast<decode_rows_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_palette_decode_rows"));
    return out;
}

} // namespace server_kv_palette
