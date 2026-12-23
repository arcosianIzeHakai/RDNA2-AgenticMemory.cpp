// 1117 PalQuant device rows. The on-device block layout is exactly the host
// layout in src/llama-kv-palette.h: magic "PKV1", palette_size, n_values,
// FNV-1a checksum, f32 palette and LSB-first bit-packed indices. The store
// kernel reproduces the host's deterministic quantile + Lloyd encoding so the
// device and host codecs agree bit for bit on the same input.
#include "palette.cuh"
#include "common.cuh"

#if defined(GGML_USE_HIP)
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif

#define PALETTE_MAGIC       0x31564B50u
#define PALETTE_HEADER_BYTES 12
#define PALETTE_MAX_VALUES  1024
#define PALETTE_Q8_0_VALUES 32
#define PALETTE_Q8_0_BYTES  34

static __device__ __forceinline__ uint16_t palette_half_bits(float value) {
    const __half h = __float2half(value);
    uint16_t bits = 0;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static __device__ __forceinline__ float palette_half_value(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

// Rounded fp64 arithmetic shared by the exact encoder. The HIP math header
// only declares the float overloads of __fadd_rn/__fmul_rn/__fsub_rn/__fdiv_rn
// (only __fma_rn has a double overload), so calling them with doubles would
// silently round through float. Plain fp64 operators are exact on the device,
// and contract(off) keeps a multiply from being fused into a following add,
// preserving the two roundings the host codec performs.
#if defined(GGML_USE_HIP)
#define PALETTE_FP_CONTRACT_OFF _Pragma("clang fp contract(off)")
#else
#define PALETTE_FP_CONTRACT_OFF
#endif

static __device__ __forceinline__ double palette_add(double a, double b) {
#if defined(GGML_USE_HIP)
    PALETTE_FP_CONTRACT_OFF
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

static __device__ __forceinline__ double palette_sub(double a, double b) {
#if defined(GGML_USE_HIP)
    PALETTE_FP_CONTRACT_OFF
    return a - b;
#else
    return __fsub_rn(a, b);
#endif
}

static __device__ __forceinline__ double palette_mul(double a, double b) {
#if defined(GGML_USE_HIP)
    PALETTE_FP_CONTRACT_OFF
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

static __device__ __forceinline__ double palette_div(double a, double b) {
#if defined(GGML_USE_HIP)
    PALETTE_FP_CONTRACT_OFF
    return a / b;
#else
    return __fdiv_rn(a, b);
#endif
}

// Same bounded-work guard as exact_centroid_work_supported() in the host
// codec: the device store takes the exact branch exactly when the host does.
static __host__ __device__ __forceinline__ bool palette_exact_supported(uint32_t n, uint32_t k) {
    return k > 0 && n > 0 && k <= n &&
            uint64_t(k) * uint64_t(n) <= 8192ull &&
            uint64_t(k) * uint64_t(n) * uint64_t(n) <= (4ull << 20);
}

// SSE of the sorted segment [i, j) from the double prefix sums, rounded exactly
// like the host codec (mul, div, sub; no contraction).
static __device__ __forceinline__ double palette_cost(const double * prefix, const double * prefix_sq,
        uint32_t i, uint32_t j) {
    const double count = double(j - i);
    const double sum = palette_sub(prefix[j], prefix[i]);
    const double sum_sq = palette_sub(prefix_sq[j], prefix_sq[i]);
    const double scaled = palette_div(palette_mul(sum, sum), count);
    return palette_sub(sum_sq, scaled);
}

static __device__ __forceinline__ uint32_t palette_index_bits(uint32_t palette_size) {
    uint32_t bits = 1;
    while ((1u << bits) < palette_size) {
        ++bits;
    }
    return bits;
}

static __device__ __forceinline__ uint32_t palette_checksum(uint16_t palette_size, uint16_t n_values,
        const uint8_t * palette) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < sizeof(palette_size); ++i) {
        hash ^= reinterpret_cast<const uint8_t *>(&palette_size)[i];
        hash *= 16777619u;
    }
    for (size_t i = 0; i < sizeof(n_values); ++i) {
        hash ^= reinterpret_cast<const uint8_t *>(&n_values)[i];
        hash *= 16777619u;
    }
    for (size_t i = 0; i < size_t(palette_size) * sizeof(float); ++i) {
        hash ^= palette[i];
        hash *= 16777619u;
    }
    return hash | 1u;
}

static __device__ __forceinline__ bool palette_read_meta(const uint8_t * row, size_t row_bytes,
        uint16_t & count_out, uint16_t & width_out) {
    if (row_bytes < PALETTE_HEADER_BYTES) {
        return false;
    }
    uint32_t magic = 0, checksum = 0;
    uint16_t count = 0, width = 0;
    for (size_t i = 0; i < 4; ++i) {
        magic    |= uint32_t(row[i])     << (8 * i);
        checksum |= uint32_t(row[8 + i]) << (8 * i);
    }
    for (size_t i = 0; i < 2; ++i) {
        count |= uint16_t(row[4 + i]) << (8 * i);
        width |= uint16_t(row[6 + i]) << (8 * i);
    }
    if (magic != PALETTE_MAGIC || count == 0 || count > 256 || width == 0) {
        return false;
    }
    const size_t need = PALETTE_HEADER_BYTES + size_t(count) * sizeof(float) +
            (size_t(width) * palette_index_bits(count) + 7) / 8;
    if (need > row_bytes || palette_checksum(count, width, row + PALETTE_HEADER_BYTES) != checksum) {
        return false;
    }
    count_out = count;
    width_out = width;
    return true;
}

// Read value `i` of a plain row of `body`: F16 (one u16 per value) or Q8_0
// (34-byte blocks of f16 scale + 32 int8).
static __device__ __forceinline__ float palette_row_value(const uint8_t * row, uint32_t i, uint32_t body) {
    if (body == GGML_PALETTE_BODY_Q8_0) {
        const uint8_t * block = row + size_t(i / PALETTE_Q8_0_VALUES) * PALETTE_Q8_0_BYTES;
        uint16_t scale_bits = 0;
        memcpy(&scale_bits, block, sizeof(scale_bits));
        const int8_t q = reinterpret_cast<const int8_t *>(block + 2)[i % PALETTE_Q8_0_VALUES];
        return palette_half_value(scale_bits) * float(q);
    }
    uint16_t bits = 0;
    memcpy(&bits, row + size_t(i) * sizeof(uint16_t), sizeof(bits));
    return palette_half_value(bits);
}

// One block per row. Values are decoded into shared memory first because the
// decoded values overwrite the very bytes the indices are read from. For an
// F16 body the decoded values are written back as F16; for a Q8_0 body every
// 32-value block is rebuilt as a valid Q8_0 block (f16 scale + int8).
static __global__ void palette_decode_kernel(uint8_t * data, size_t row_bytes, size_t n_rows, uint32_t body) {
    const size_t row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    extern __shared__ uint8_t shared[];
    uint8_t * base = data + row * row_bytes;
    uint16_t count = 0, width = 0;
    if (!palette_read_meta(base, row_bytes, count, width)) {
        return;
    }
    const uint8_t * palette = base + PALETTE_HEADER_BYTES;
    const uint8_t * indices = palette + size_t(count) * sizeof(float);
    const uint32_t bits = palette_index_bits(count);

    if (body == GGML_PALETTE_BODY_Q8_0) {
        float * decoded = reinterpret_cast<float *>(shared);
        bool valid = true;
        for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
            uint32_t index = 0;
            size_t bit = size_t(i) * bits;
            for (uint32_t b = 0; b < bits; ++b, ++bit) {
                if ((indices[bit / 8] >> (bit % 8)) & 1u) {
                    index |= 1u << b;
                }
            }
            if (index >= count) {
                valid = false;
                break;
            }
            float entry = 0.0f;
            const uint8_t * entry_bytes = palette + size_t(index) * sizeof(float);
            for (size_t c = 0; c < sizeof(float); ++c) {
                reinterpret_cast<uint8_t *>(&entry)[c] = entry_bytes[c];
            }
            decoded[i] = entry;
        }
        __syncthreads();
        if (!valid || width % PALETTE_Q8_0_VALUES != 0) {
            return;
        }
        const uint32_t n_blocks = width / PALETTE_Q8_0_VALUES;
        for (uint32_t block = threadIdx.x; block < n_blocks; block += blockDim.x) {
            const float * src = decoded + size_t(block) * PALETTE_Q8_0_VALUES;
            float amax = 0.0f;
            for (uint32_t i = 0; i < PALETTE_Q8_0_VALUES; ++i) {
                amax = fmaxf(amax, fabsf(src[i]));
            }
            const uint16_t scale_bits = palette_half_bits(amax / 127.0f);
            const float scale = palette_half_value(scale_bits);
            uint8_t * dst = base + size_t(block) * PALETTE_Q8_0_BYTES;
            memcpy(dst, &scale_bits, sizeof(scale_bits));
            int8_t * out = reinterpret_cast<int8_t *>(dst + 2);
            for (uint32_t i = 0; i < PALETTE_Q8_0_VALUES; ++i) {
                float q = 0.0f;
                if (scale > 0.0f) {
                    q = roundf(src[i] / scale);
                    q = fminf(127.0f, fmaxf(-127.0f, q));
                }
                out[i] = int8_t(q);
            }
        }
        return;
    }

    uint16_t * decoded = reinterpret_cast<uint16_t *>(shared);
    bool valid = true;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        uint32_t index = 0;
        size_t bit = size_t(i) * bits;
        for (uint32_t b = 0; b < bits; ++b, ++bit) {
            if ((indices[bit / 8] >> (bit % 8)) & 1u) {
                index |= 1u << b;
            }
        }
        if (index >= count) {
            valid = false;
            break;
        }
        float entry = 0.0f;
        const uint8_t * entry_bytes = palette + size_t(index) * sizeof(float);
        for (size_t c = 0; c < sizeof(float); ++c) {
            reinterpret_cast<uint8_t *>(&entry)[c] = entry_bytes[c];
        }
        decoded[i] = palette_half_bits(entry);
    }
    __syncthreads();
    if (!valid || size_t(width) * sizeof(uint16_t) > row_bytes) {
        return;
    }
    uint16_t * out = reinterpret_cast<uint16_t *>(base);
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        out[i] = decoded[i];
    }
}

// One block per listed row; thread 0 reproduces the host encoding (quantile
// initialization, unique sorted palette, fixed Lloyd iterations in double,
// strict nearest-index tie breaking) while the other threads load the row.
static __global__ void palette_store_rows_kernel(uint8_t * data, size_t row_bytes, size_t n_rows,
        uint32_t n_values, uint32_t palette_size, uint32_t body, const uint32_t * rows, size_t n_rows_list) {
    if (blockIdx.x >= n_rows_list) {
        return;
    }
    const uint32_t row = rows[blockIdx.x];
    if (row >= n_rows) {
        return;
    }
    extern __shared__ uint8_t shared_raw[];
    float  * values  = reinterpret_cast<float *>(shared_raw);
    float  * sorted  = values + n_values;
    float  * palette = sorted + n_values;
    double * sums    = reinterpret_cast<double *>(palette + 256);
    int    * counts  = reinterpret_cast<int *>(sums + 256);
    // exact 1-D k-means workspaces, used only in the guarded branch
    double   * prefix    = reinterpret_cast<double *>(counts + 256);
    double   * prefix_sq = prefix + (n_values + 1);
    double   * previous  = prefix_sq + (n_values + 1);
    double   * current   = previous + (n_values + 1);
    uint32_t * back      = reinterpret_cast<uint32_t *>(current + (n_values + 1));

    uint8_t * base = data + size_t(row) * row_bytes;
    for (uint32_t i = threadIdx.x; i < n_values; i += blockDim.x) {
        values[i] = palette_row_value(base, i, body);
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }

    for (uint32_t i = 0; i < n_values; ++i) {
        sorted[i] = values[i];
    }
    for (uint32_t i = 1; i < n_values; ++i) { // insertion sort, ascending
        const float key = sorted[i];
        uint32_t j = i;
        while (j > 0 && sorted[j - 1] > key) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = key;
    }
    uint32_t count = 0;
    const uint32_t effective_palette = palette_size > n_values ? uint32_t(n_values) : palette_size;
    const bool exact = palette_exact_supported(n_values, effective_palette);
    if (!exact) {
        for (uint32_t i = 0; i < effective_palette && count < 256; ++i) {
            const uint32_t at = effective_palette == 1 ? 0 : (i * (n_values - 1)) / (effective_palette - 1);
            palette[count++] = sorted[at];
        }
        for (uint32_t i = 1; i < count; ++i) { // sort + unique, keeping the first
            const float key = palette[i];
            uint32_t j = i;
            while (j > 0 && palette[j - 1] > key) {
                palette[j] = palette[j - 1];
                --j;
            }
            palette[j] = key;
        }
        uint32_t unique = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (unique == 0 || palette[i] != palette[unique - 1]) {
                palette[unique++] = palette[i];
            }
        }
        count = unique;
    } else {
        // Exact 1-D k-means: dp[c][j] over sorted contiguous segments is the
        // global optimum, with the host codec's tie rule (earliest split) and
        // rounding (explicit double operations, no contraction).
        prefix[0] = 0.0;
        prefix_sq[0] = 0.0;
        for (uint32_t i = 0; i < n_values; ++i) {
            const double value = double(sorted[i]);
            prefix[i + 1] = palette_add(prefix[i], value);
            prefix_sq[i + 1] = palette_add(prefix_sq[i], palette_mul(value, value));
        }
        for (uint32_t j = 1; j <= n_values; ++j) {
            previous[j] = palette_cost(prefix, prefix_sq, 0, j);
        }
        for (uint32_t c = 1; c < effective_palette; ++c) {
            for (uint32_t j = 0; j <= n_values; ++j) {
                current[j] = 1e300;
            }
            for (uint32_t j = c + 1; j <= n_values; ++j) {
                double best = 1e300;
                uint32_t best_i = c;
                for (uint32_t i = c; i < j; ++i) {
                    const double candidate = palette_add(previous[i], palette_cost(prefix, prefix_sq, i, j));
                    if (candidate < best) {
                        best = candidate;
                        best_i = i;
                    }
                }
                current[j] = best;
                back[c * (n_values + 1) + j] = best_i;
            }
            double * swap = previous;
            previous = current;
            current = swap;
        }
        uint32_t j = n_values;
        for (uint32_t c = effective_palette; c > 1; --c) {
            const uint32_t i = back[(c - 1) * (n_values + 1) + j];
            palette[count++] = float(palette_div(palette_sub(prefix[j], prefix[i]), double(j - i)));
            j = i;
        }
        palette[count++] = float(palette_div(prefix[j], double(j)));
        for (uint32_t i = 1; i < count; ++i) { // ascending, as the host sorts
            const float key = palette[i];
            uint32_t at = i;
            while (at > 0 && palette[at - 1] > key) {
                palette[at] = palette[at - 1];
                --at;
            }
            palette[at] = key;
        }
        uint32_t unique = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (unique == 0 || palette[i] != palette[unique - 1]) {
                palette[unique++] = palette[i];
            }
        }
        count = unique;
    }
    if (count == 0) {
        return;
    }

    for (int iteration = 0; iteration < 8 && !exact; ++iteration) {
        for (uint32_t c = 0; c < count; ++c) {
            sums[c] = 0.0;
            counts[c] = 0;
        }
        for (uint32_t i = 0; i < n_values; ++i) {
            uint32_t best = 0;
            float best_distance = fabsf(palette[0] - values[i]);
            for (uint32_t c = 1; c < count; ++c) {
                const float distance = fabsf(palette[c] - values[i]);
                if (distance < best_distance) {
                    best_distance = distance;
                    best = c;
                }
            }
            sums[best] += double(values[i]);
            ++counts[best];
        }
        bool moved = false;
        for (uint32_t c = 0; c < count; ++c) {
            if (counts[c] == 0) {
                continue;
            }
            const float next = float(sums[c] / double(counts[c]));
            if (next != palette[c]) {
                palette[c] = next;
                moved = true;
            }
        }
        for (uint32_t i = 1; i < count; ++i) {
            const float key = palette[i];
            uint32_t j = i;
            while (j > 0 && palette[j - 1] > key) {
                palette[j] = palette[j - 1];
                --j;
            }
            palette[j] = key;
        }
        if (!moved) {
            break;
        }
    }

    const size_t need = PALETTE_HEADER_BYTES + size_t(count) * sizeof(float) +
            (size_t(n_values) * palette_index_bits(count) + 7) / 8;
    if (need > row_bytes) {
        return;
    }
    for (size_t i = 0; i < need; ++i) {
        base[i] = 0;
    }
    const uint32_t magic = PALETTE_MAGIC;
    const uint16_t count16 = uint16_t(count), width16 = uint16_t(n_values);
    for (size_t i = 0; i < 4; ++i) {
        base[i] = uint8_t(magic >> (8 * i));
    }
    for (size_t i = 0; i < 2; ++i) {
        base[4 + i] = uint8_t(count16 >> (8 * i));
        base[6 + i] = uint8_t(width16 >> (8 * i));
    }
    uint8_t * palette_dst = base + PALETTE_HEADER_BYTES;
    for (uint32_t c = 0; c < count; ++c) {
        const uint8_t * entry = reinterpret_cast<const uint8_t *>(&palette[c]);
        for (size_t i = 0; i < sizeof(float); ++i) {
            palette_dst[size_t(c) * sizeof(float) + i] = entry[i];
        }
    }
    const uint32_t checksum = palette_checksum(count16, width16, palette_dst);
    for (size_t i = 0; i < 4; ++i) {
        base[8 + i] = uint8_t(checksum >> (8 * i));
    }
    uint8_t * index_dst = palette_dst + size_t(count) * sizeof(float);
    const uint32_t bits = palette_index_bits(count);
    size_t bit = 0;
    for (uint32_t i = 0; i < n_values; ++i, bit += bits) {
        uint32_t best = 0;
        float best_distance = fabsf(palette[0] - values[i]);
        for (uint32_t c = 1; c < count; ++c) {
            const float distance = fabsf(palette[c] - values[i]);
            if (distance < best_distance) {
                best_distance = distance;
                best = c;
            }
        }
        for (uint32_t b = 0; b < bits; ++b) {
            if ((best >> b) & 1u) {
                index_dst[(bit + b) / 8] |= uint8_t(1u << ((bit + b) % 8));
            }
        }
    }
}

bool ggml_cuda_palette_decode_rows(void * data, size_t row_bytes, size_t n_values, size_t n_rows, uint32_t body) {
    if (data == nullptr || row_bytes == 0 || n_values == 0 || n_values > 2048 || n_rows == 0 ||
            (body != GGML_PALETTE_BODY_F16 && body != GGML_PALETTE_BODY_Q8_0)) {
        return false;
    }
    if (body == GGML_PALETTE_BODY_Q8_0 &&
            (n_values % PALETTE_Q8_0_VALUES != 0 || n_values / PALETTE_Q8_0_VALUES * PALETTE_Q8_0_BYTES > row_bytes)) {
        return false;
    }
    const size_t shared_bytes = body == GGML_PALETTE_BODY_Q8_0 ? n_values * sizeof(float) : n_values * sizeof(uint16_t);
    const cudaStream_t stream = cudaStreamPerThread;
    palette_decode_kernel<<<unsigned(n_rows), 256, shared_bytes, stream>>>(
            reinterpret_cast<uint8_t *>(data), row_bytes, n_rows, body);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

bool ggml_cuda_palette_store_rows(void * data, size_t row_bytes, size_t n_values, size_t n_rows,
        uint32_t palette_size, uint32_t body, const uint32_t * rows, size_t n_rows_list) {
    if (data == nullptr || rows == nullptr || row_bytes == 0 || n_values == 0 || n_values > PALETTE_MAX_VALUES ||
            palette_size == 0 || palette_size > 256 || n_rows_list == 0 ||
            (body != GGML_PALETTE_BODY_F16 && body != GGML_PALETTE_BODY_Q8_0)) {
        return false;
    }
    if (body == GGML_PALETTE_BODY_Q8_0 &&
            (n_values % PALETTE_Q8_0_VALUES != 0 || n_values / PALETTE_Q8_0_VALUES * PALETTE_Q8_0_BYTES > row_bytes)) {
        return false;
    }
    const cudaStream_t stream = cudaStreamPerThread;
    uint32_t * device_rows = nullptr;
    CUDA_CHECK(cudaMalloc(&device_rows, n_rows_list * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpyAsync(device_rows, rows, n_rows_list * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    const size_t shared_bytes = (2 * n_values + 256) * sizeof(float) + 256 * sizeof(double) + 256 * sizeof(int) +
            (palette_exact_supported(uint32_t(n_values), uint32_t(palette_size > n_values ? n_values : palette_size))
                ? 4 * (n_values + 1) * sizeof(double) +
                  size_t(palette_size > n_values ? n_values : palette_size) * (n_values + 1) * sizeof(uint32_t)
                : 0);
    palette_store_rows_kernel<<<unsigned(n_rows_list), 128, shared_bytes, stream>>>(
            reinterpret_cast<uint8_t *>(data), row_bytes, n_rows, uint32_t(n_values), palette_size, body,
            device_rows, n_rows_list);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(device_rows));
    return true;
}
