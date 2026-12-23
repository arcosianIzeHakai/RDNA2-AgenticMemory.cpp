#pragma once
// 1117 PalQuant device rows: the palette block store/decode on the backend.
// Dispatch is through the backend registry proc address
// ("ggml_backend_palette_store_rows" / "ggml_backend_palette_decode_rows"), so
// the cache code does not depend on any particular GPU backend.
#include <cstddef>
#include <cstdint>

// Body layout of a row: F16 values, or Q8_0 blocks (f16 scale + 32 int8 per
// 32 values). A Q8_0 decode rebuilds valid Q8_0 blocks, never F16 bytes.
#define GGML_PALETTE_BODY_F16  0u
#define GGML_PALETTE_BODY_Q8_0 1u

// Decode every valid palette block in `data` back to plain rows of `body` in
// place. Rows without a valid self-describing header are left untouched.
bool ggml_cuda_palette_decode_rows(void * data, size_t row_bytes, size_t n_values, size_t n_rows,
        uint32_t body);

// Encode the listed rows of `data` (plain `body` rows) as one palette block
// each.
bool ggml_cuda_palette_store_rows(void * data, size_t row_bytes, size_t n_values, size_t n_rows,
        uint32_t palette_size, uint32_t body, const uint32_t * rows, size_t n_rows_list);
