// 1117 PalQuant (per-block KV format): format math and the row storage layout
// used by the KV cache integration.
// Built directly against ggml-base for the fp16 block values.
#include "../../src/llama-kv-palette.h"
#include "../../src/llama-kv-palette-device.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    using namespace server_kv_palette;
    try {
        // Empty inputs stay empty.
        CHECK(quantize(nullptr, 0, 4).palette.empty());
        CHECK(quantize(nullptr, 0, 4).indices.empty());
        CHECK(packed_bytes(0, 4) == 0);

        // A uniform ramp: the palette is sorted and reconstruction is bounded.
        std::vector<float> ramp(16);
        for (size_t i = 0; i < ramp.size(); ++i) ramp[i] = float(i);
        const auto four = quantize(ramp.data(), ramp.size(), 4);
        CHECK(four.palette.size() == 4);
        CHECK(std::is_sorted(four.palette.begin(), four.palette.end()));
        CHECK(four.indices.size() == ramp.size());
        for (const auto index : four.indices) CHECK(index < four.palette.size());
        CHECK(max_error(ramp.data(), four) <= 2.0);

        // More palette slots never increase the error.
        const auto two = quantize(ramp.data(), ramp.size(), 2);
        const auto eight = quantize(ramp.data(), ramp.size(), 8);
        CHECK(max_error(ramp.data(), two) >= max_error(ramp.data(), four));
        CHECK(max_error(ramp.data(), four) >= max_error(ramp.data(), eight));

        // Deterministic and canonical: the same input gives the same encoding.
        const auto again = quantize(ramp.data(), ramp.size(), 4);
        CHECK(again.palette == four.palette);
        CHECK(again.indices == four.indices);

        // A palette at least as large as the distinct values is lossless.
        const auto exact = quantize(ramp.data(), ramp.size(), 16);
        CHECK(max_error(ramp.data(), exact) == 0.0);

        // One centroid is the mean; the error is bounded by half the spread.
        const auto single = quantize(ramp.data(), ramp.size(), 1);
        CHECK(single.palette.size() == 1);
        CHECK(std::fabs(single.palette[0] - 7.5f) < 1e-4f);
        CHECK(max_error(ramp.data(), single) <= 7.5);

        // ---- exact 1-D k-means centroid path ----
        {
            // The work guard admits real KV rows and refuses oversized work.
            CHECK(exact_centroid_work_supported(128, 8));
            CHECK(exact_centroid_work_supported(128, 32));
            CHECK(!exact_centroid_work_supported(128, 128)); // k*n exceeds the guard
            CHECK(!exact_centroid_work_supported(1024, 8));  // k*n^2 exceeds the budget
            CHECK(!exact_centroid_work_supported(0, 8));

            // Independent oracle: brute-force every contiguous partition.
            const auto sse = [](const float * v, size_t lo, size_t hi) {
                double sum = 0.0, sum_sq = 0.0;
                for (size_t i = lo; i < hi; ++i) {
                    sum += double(v[i]);
                    sum_sq += double(v[i]) * double(v[i]);
                }
                const double count = double(hi - lo);
                return sum_sq - sum * sum / count;
            };
            const auto mse_of = [](const std::vector<float> & v, const palette_block & block) {
                double total = 0.0;
                for (size_t i = 0; i < v.size(); ++i) {
                    const double d = double(v[i]) - double(block.palette[block.indices[i]]);
                    total += d * d;
                }
                return total / double(v.size());
            };
            std::vector<float> clusters = { -9.7f, -9.1f, -8.8f, 0.2f, 0.3f, 0.35f, 0.4f, 9.9f, 10.4f };
            std::sort(clusters.begin(), clusters.end());
            const auto two_clusters = quantize(clusters.data(), clusters.size(), 2);
            double brute_two = 1e300;
            for (size_t j = 1; j < clusters.size(); ++j) {
                brute_two = std::min(brute_two, sse(clusters.data(), 0, j) +
                        sse(clusters.data(), j, clusters.size()));
            }
            CHECK(std::fabs(mse_of(clusters, two_clusters) - brute_two / double(clusters.size())) <= 1e-9);
            const auto three_clusters = quantize(clusters.data(), clusters.size(), 3);
            double brute_three = 1e300;
            for (size_t j = 1; j < clusters.size(); ++j) {
                for (size_t l = j + 1; l < clusters.size(); ++l) {
                    brute_three = std::min(brute_three, sse(clusters.data(), 0, j) +
                            sse(clusters.data(), j, l) + sse(clusters.data(), l, clusters.size()));
                }
            }
            CHECK(std::fabs(mse_of(clusters, three_clusters) - brute_three / double(clusters.size())) <= 1e-9);

            // Deterministic: the same row gives the same palette and indices.
            const auto repeat = quantize(clusters.data(), clusters.size(), 3);
            CHECK(repeat.palette == three_clusters.palette);
            CHECK(repeat.indices == three_clusters.indices);

            // The exact optimum is never worse than the legacy quantile + Lloyd
            // iteration and is strictly better on a skewed multi-cluster row.
            const auto legacy_lloyd = [](const std::vector<float> & v, size_t k) {
                std::vector<float> sorted(v);
                std::sort(sorted.begin(), sorted.end());
                std::vector<float> palette(k);
                for (size_t i = 0; i < k; ++i) palette[i] = sorted[(i * (sorted.size() - 1)) / (k - 1)];
                std::sort(palette.begin(), palette.end());
                palette.erase(std::unique(palette.begin(), palette.end()), palette.end());
                for (int iteration = 0; iteration < 8; ++iteration) {
                    std::vector<double> sums(palette.size(), 0.0);
                    std::vector<size_t> counts(palette.size(), 0);
                    for (float value : v) {
                        const size_t nearest = nearest_index(palette, value);
                        sums[nearest] += double(value);
                        ++counts[nearest];
                    }
                    bool moved = false;
                    for (size_t c = 0; c < palette.size(); ++c) {
                        if (counts[c] == 0) continue;
                        const float next = float(sums[c] / double(counts[c]));
                        if (next != palette[c]) { palette[c] = next; moved = true; }
                    }
                    std::sort(palette.begin(), palette.end());
                    if (!moved) break;
                }
                double total = 0.0;
                for (float value : v) {
                    const double d = double(value) - double(palette[nearest_index(palette, value)]);
                    total += d * d;
                }
                return total / double(v.size());
            };
            std::vector<float> skewed(128);
            uint32_t lcg = 12345u;
            for (size_t i = 0; i < skewed.size(); ++i) {
                lcg = lcg * 1664525u + 1013904223u;
                const float u = float(lcg >> 8) / float(1u << 24);
                skewed[i] = (u - 0.5f) * 40.0f * std::exp((u - 0.5f) * 6.0f);
            }
            for (const size_t k : { size_t(4), size_t(8), size_t(16), size_t(32) }) {
                const auto exact = quantize(skewed.data(), skewed.size(), k);
                const double exact_mse = mse_of(skewed, exact);
                const double lloyd_mse = legacy_lloyd(skewed, k);
                CHECK(exact_mse <= lloyd_mse + 1e-9);
            }
            CHECK(mse_of(skewed, quantize(skewed.data(), skewed.size(), 32)) <
                  0.9 * legacy_lloyd(skewed, 32));

            // Rows beyond the work guard still encode through the bounded
            // Lloyd fallback.
            std::vector<float> wide(8192);
            for (size_t i = 0; i < wide.size(); ++i) wide[i] = std::sin(float(i) * 0.01f);
            const auto fallback = quantize(wide.data(), wide.size(), 8);
            CHECK(!fallback.palette.empty() && fallback.indices.size() == wide.size());
        }

        // Dequantization reproduces the indexed palette values.
        std::vector<float> out(ramp.size());
        dequantize(four, out.data());
        for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == four.palette[four.indices[i]]);

        // Block values arrive as fp16 in the KV cache: quantize their exact
        // fp16 round trip and keep the same bound.
        std::vector<float> half(ramp.size());
        for (size_t i = 0; i < ramp.size(); ++i) {
            half[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ramp[i]));
        }
        const auto from_half = quantize(half.data(), half.size(), 4);
        CHECK(max_error(half.data(), from_half) <= 2.0);

        // Byte accounting: 32 values with a 4-entry palette cost 24 bytes
        // against 64 bytes for fp16, while a 16-entry palette does not pay off.
        CHECK(packed_bytes(32, 4) == 4 * sizeof(float) + 8);
        CHECK(packed_bytes(32, 4) < 32 * sizeof(ggml_fp16_t));
        CHECK(packed_bytes(32, 16) > 32 * sizeof(ggml_fp16_t));

        // A stored block is the header plus the packed payload.
        CHECK(block_bytes(32, 4) == block_header_bytes + packed_bytes(32, 4));
        CHECK(block_bytes(0, 4) == 0);
        CHECK(block_bytes(32, 0) == 0);

        // Row storage: one block per cache row, written over the row's bytes.
        const size_t n_row     = 128;
        const size_t row_bytes = n_row * sizeof(ggml_fp16_t);

        std::vector<float> wave(n_row);
        for (size_t i = 0; i < wave.size(); ++i) wave[i] = std::sin(float(i) * 0.25f) * 3.0f;

        std::vector<uint8_t> row(row_bytes, 0xAB);
        const size_t used = store_block(row.data(), row.size(), wave.data(), wave.size(), 8);
        CHECK(used == block_bytes(n_row, 8));
        CHECK(used < row_bytes);
        CHECK(is_block(row.data(), row.size()));

        block_meta meta;
        CHECK(read_block_meta(row.data(), row.size(), meta));
        CHECK(meta.palette_size == 8);
        CHECK(meta.n_values == n_row);

        std::vector<float> decoded(n_row, 0.0f);
        CHECK(load_block(row.data(), row.size(), decoded.data(), decoded.size()));
        double worst = 0.0;
        for (size_t i = 0; i < n_row; ++i) {
            worst = std::max(worst, std::fabs(double(wave[i]) - double(decoded[i])));
        }
        CHECK(worst <= max_error(wave.data(), quantize(wave.data(), wave.size(), 8)) + 1e-6);

        // The header is exactly at the start of the row: any other offset is
        // plain data.
        CHECK(!is_block(row.data() + 1, row.size() - 1));

        // A corrupted magic or palette fails validation instead of decoding
        // garbage.
        auto corrupt = row;
        corrupt[0] ^= 0xFF;
        CHECK(!is_block(corrupt.data(), corrupt.size()));
        CHECK(!load_block(corrupt.data(), corrupt.size(), decoded.data(), decoded.size()));

        corrupt = row;
        corrupt[block_header_bytes] ^= 0xFF;
        CHECK(!is_block(corrupt.data(), corrupt.size()));

        // Truncated payloads are refused.
        CHECK(!load_block(row.data(), block_header_bytes - 1, decoded.data(), decoded.size()));
        CHECK(!load_block(row.data(), block_header_bytes + 4, decoded.data(), decoded.size()));

        // An untouched F16 row is not a block.
        std::vector<uint8_t> plain(row_bytes, 0);
        CHECK(!is_block(plain.data(), plain.size()));

        // A palette that does not fit leaves the row untouched.
        CHECK(block_bytes(n_row, 64) > row_bytes);
        std::vector<uint8_t> untouched(row_bytes, 0x5A);
        CHECK(store_block(untouched.data(), untouched.size(), wave.data(), wave.size(), 64) == 0);
        CHECK(untouched[0] == 0x5A);

        // A constant row collapses to a one-entry palette and decodes exactly.
        std::vector<float> constant(n_row, 1.25f);
        CHECK(store_block(row.data(), row.size(), constant.data(), constant.size(), 4) > 0);
        CHECK(read_block_meta(row.data(), row.size(), meta));
        CHECK(meta.palette_size == 1);
        CHECK(load_block(row.data(), row.size(), decoded.data(), decoded.size()));
        for (size_t i = 0; i < n_row; ++i) CHECK(decoded[i] == 1.25f);

        // Real ggml row memory: an F16 tensor row is the storage target and the
        // neighbouring rows are not touched.
        ggml_init_params params = { 4*1024*1024, nullptr, false };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr);
        ggml_tensor * cache = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_row, 8, 1);
        CHECK(cache != nullptr);
        CHECK(cache->nb[1] == row_bytes);
        std::vector<float> values(n_row);
        for (size_t i = 0; i < values.size(); ++i) values[i] = float(i) / float(n_row) * 4.0f - 2.0f;
        uint8_t * target = static_cast<uint8_t *>(cache->data) + 3*cache->nb[1];
        CHECK(store_block(target, cache->nb[1], values.data(), values.size(), 8) > 0);
        CHECK(is_block(target, cache->nb[1]));
        CHECK(!is_block(static_cast<uint8_t *>(cache->data) + 2*cache->nb[1], cache->nb[1]));
        CHECK(load_block(target, cache->nb[1], decoded.data(), decoded.size()));
        for (size_t i = 0; i < n_row; ++i) CHECK(std::fabs(decoded[i] - values[i]) <= 0.5f);
        ggml_free(ctx);

        // ---- Q8_0 row bodies ----
        // A Q8_0 row is 34 bytes per 32 values (f16 scale + 32 int8). The
        // palette block must fit the row and a decode must rebuild valid Q8_0
        // blocks, never plain F16 bytes.
        {
            const size_t n_q8 = 128;
            const size_t q8_row_bytes = q8_0_row_bytes(n_q8);
            CHECK(q8_row_bytes == (n_q8 / 32) * 34);
            CHECK(q8_0_row_ok(1024));
            CHECK(!q8_0_row_ok(n_q8 - 1));
            CHECK(q8_0_row_bytes(n_q8 - 1) == 0);

            // Fit gate: 8 entries fit a 136-byte Q8_0 row, 16 do not; a width
            // that is not whole Q8_0 blocks is never supported.
            CHECK(row_body_supported(n_q8, 8, q8_row_bytes, true));
            CHECK(!row_body_supported(n_q8, 16, q8_row_bytes, true));
            CHECK(!row_body_supported(n_q8 - 1, 8, q8_row_bytes, true));
            CHECK(row_body_supported(n_q8, 8, n_q8 * sizeof(ggml_fp16_t), false));

            // The local half helpers agree with ggml over a value sweep.
            for (int i = -60; i <= 60; ++i) {
                const float value = std::ldexp(float(i) + 0.25f, i % 7) * 0.37f;
                CHECK(fp16_bits_to_fp32(fp32_to_fp16_bits(value)) ==
                      ggml_fp16_to_fp32(ggml_fp32_to_fp16(value)));
            }

            // A real ggml Q8_0 row: encode it as a palette block, decode it
            // back and rebuild a Q8_0 row.
            std::vector<float> original(n_q8);
            for (size_t i = 0; i < original.size(); ++i) original[i] = std::sin(float(i) * 0.31f) * 2.5f;
            std::vector<uint8_t> q8_row(q8_row_bytes, 0);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, original.data(), q8_row.data(), 0, 1, n_q8, nullptr);
            std::vector<float> q8_values(n_q8);
            q8_0_row_to_f32(q8_row.data(), q8_values.data(), n_q8);
            for (size_t b = 0; b < n_q8 / 32; ++b) {
                ggml_fp16_t scale_bits;
                std::memcpy(&scale_bits, q8_row.data() + b * 34, sizeof(scale_bits));
                const float scale = ggml_fp16_to_fp32(scale_bits);
                for (size_t i = 0; i < 32; ++i) {
                    const int8_t q = reinterpret_cast<const int8_t *>(q8_row.data() + b * 34)[2 + i];
                    CHECK(q8_values[b * 32 + i] == scale * float(q));
                }
            }

            const size_t used_q8 = store_block(q8_row.data(), q8_row.size(), q8_values.data(), q8_values.size(), 8);
            CHECK(used_q8 == block_bytes(n_q8, 8));
            CHECK(is_block(q8_row.data(), q8_row.size()));
            std::vector<float> decoded_q8(n_q8);
            CHECK(load_block(q8_row.data(), q8_row.size(), decoded_q8.data(), decoded_q8.size()));

            std::vector<uint8_t> rebuilt(q8_row_bytes, 0);
            f32_to_q8_0_row(decoded_q8.data(), rebuilt.data(), n_q8);
            float d_max = 0.0f;
            for (size_t b = 0; b < n_q8 / 32; ++b) {
                ggml_fp16_t scale_bits;
                std::memcpy(&scale_bits, rebuilt.data() + b * 34, sizeof(scale_bits));
                const float scale = ggml_fp16_to_fp32(scale_bits);
                CHECK(std::isfinite(scale) && scale >= 0.0f);
                d_max = std::max(d_max, scale);
            }
            std::vector<float> rebuilt_values(n_q8);
            q8_0_row_to_f32(rebuilt.data(), rebuilt_values.data(), n_q8);
            const double palette_error = max_error(q8_values.data(), quantize(q8_values.data(), q8_values.size(), 8));
            for (size_t i = 0; i < n_q8; ++i) {
                CHECK(std::fabs(double(rebuilt_values[i]) - double(q8_values[i])) <=
                      palette_error + 0.5625 * double(d_max) + 1e-6);
            }

            // An all-zero Q8_0 row rebuilds to zero scales and zero values.
            std::vector<float> zero(n_q8, 0.0f);
            std::vector<uint8_t> zero_row(q8_row_bytes, 0);
            f32_to_q8_0_row(zero.data(), zero_row.data(), n_q8);
            for (size_t b = 0; b < n_q8 / 32; ++b) {
                ggml_fp16_t scale_bits;
                std::memcpy(&scale_bits, zero_row.data() + b * 34, sizeof(scale_bits));
                CHECK(ggml_fp16_to_fp32(scale_bits) == 0.0f);
            }
        }

        // 1117 device dispatch: on a ROCm device the backend palette kernel
        // must reproduce the host codec (store byte for byte, decode within the
        // fp16 rounding bound). Skipped when no GPU backend is registered.
        {
            ggml_backend_load_all();
            ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (gpu == nullptr) {
                std::cout << "[SKIP] no GPU backend for the device palette check\n";
            } else {
                const size_t n_values = 128;
                const size_t n_gpu_rows = 8;
                const std::vector<uint32_t> rows = { 0, 1, 2, 3, 4, 5, 6, 7 };
                for (const size_t palette_size : { size_t(8), size_t(256) }) {
                    const size_t gpu_row_bytes = std::max(n_values * sizeof(ggml_fp16_t), block_bytes(n_values, palette_size));
                    ggml_init_params gparams = { ggml_tensor_overhead() * 2, nullptr, true };
                    ggml_context * gctx = ggml_init(gparams);
                    CHECK(gctx != nullptr);
                    ggml_tensor * tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_I8, int64_t(gpu_row_bytes * n_gpu_rows));
                    CHECK(tensor != nullptr);
                    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(gctx, ggml_backend_dev_buffer_type(gpu));
                    CHECK(buffer != nullptr);
                    CHECK(!ggml_backend_buffer_is_host(buffer));
                    const auto dispatch = server_kv_palette::resolve_device(buffer);
                    CHECK(dispatch.store != nullptr && dispatch.decode != nullptr);

                    std::vector<uint8_t> plain(gpu_row_bytes * n_gpu_rows, 0);
                    std::vector<float> floats(n_values);
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        for (size_t i = 0; i < n_values; ++i) {
                            floats[i] = std::sin(float(i * (r + 1)) * 0.17f) * 4.0f;
                            const ggml_fp16_t half = ggml_fp32_to_fp16(floats[i]);
                            std::memcpy(plain.data() + r * gpu_row_bytes + i * sizeof(half), &half, sizeof(half));
                        }
                    }
                    ggml_backend_tensor_set(tensor, plain.data(), 0, plain.size());
                    CHECK(dispatch.store(tensor->data, gpu_row_bytes, n_values, n_gpu_rows,
                            uint32_t(palette_size), server_kv_palette::row_body_f16, rows.data(), rows.size()));
                    std::vector<uint8_t> device_encoded(plain.size(), 0);
                    ggml_backend_tensor_get(tensor, device_encoded.data(), 0, device_encoded.size());
                    std::vector<uint8_t> host_encoded(plain.size(), 0);
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        for (size_t i = 0; i < n_values; ++i) {
                            ggml_fp16_t half = 0;
                            std::memcpy(&half, plain.data() + r * gpu_row_bytes + i * sizeof(half), sizeof(half));
                            floats[i] = ggml_fp16_to_fp32(half);
                        }
                        store_block(host_encoded.data() + r * gpu_row_bytes, gpu_row_bytes, floats.data(), n_values, palette_size);
                    }
                    const size_t block_bytes_written = block_bytes(n_values, palette_size);
                    size_t first_diff = device_encoded.size();
                    for (size_t r = 0; r < n_gpu_rows && first_diff == device_encoded.size(); ++r) {
                        for (size_t i = 0; i < block_bytes_written; ++i) {
                            if (device_encoded[r * gpu_row_bytes + i] != host_encoded[r * gpu_row_bytes + i]) {
                                first_diff = r * gpu_row_bytes + i;
                                break;
                            }
                        }
                    }
                    if (first_diff != device_encoded.size()) {
                        std::cout << "[DIFF] p=" << palette_size << " at=" << first_diff
                                  << " row=" << first_diff / gpu_row_bytes << " off=" << first_diff % gpu_row_bytes << "\n";
                        const size_t begin = first_diff - first_diff % 16;
                        for (size_t i = begin; i < begin + 32 && i < device_encoded.size(); ++i) {
                            std::cout << "[" << i << "] device=" << int(device_encoded[i]) << " host=" << int(host_encoded[i]) << "\n";
                        }
                    }
                    CHECK(first_diff == device_encoded.size()); // device store is the host codec
                    CHECK(dispatch.decode(tensor->data, gpu_row_bytes, n_values, n_gpu_rows, server_kv_palette::row_body_f16));
                    std::vector<uint8_t> device_decoded(plain.size(), 0);
                    ggml_backend_tensor_get(tensor, device_decoded.data(), 0, device_decoded.size());
                    size_t exact = 0, within_bound = 0;
                    double worst = 0.0;
                    bool reported = false;
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        std::vector<float> host_values(n_values);
                        CHECK(load_block(host_encoded.data() + r * gpu_row_bytes, gpu_row_bytes, host_values.data(), host_values.size()));
                        for (size_t i = 0; i < n_values; ++i) {
                            ggml_fp16_t device_half = 0;
                            std::memcpy(&device_half, device_decoded.data() + r * gpu_row_bytes + i * sizeof(device_half), sizeof(device_half));
                            const ggml_fp16_t host_half = ggml_fp32_to_fp16(host_values[i]);
                            const float host_value = ggml_fp16_to_fp32(host_half);
                            const double diff = std::fabs(double(ggml_fp16_to_fp32(device_half)) - double(host_value));
                            worst = std::max(worst, diff);
                            const double ulp = double(std::nextafter(std::fabs(host_value), INFINITY)) - double(std::fabs(host_value));
                            exact += device_half == host_half ? 1 : 0;
                            within_bound += diff <= ulp + 1e-6 ? 1 : 0;
                            if (!reported && diff > ulp + 1e-6) {
                                reported = true;
                                std::cout << "[DECODE-DIFF] r=" << r << " i=" << i << " device=" << ggml_fp16_to_fp32(device_half)
                                          << " host=" << host_value << " host_half=0x" << std::hex << host_half
                                          << " device_half=0x" << device_half << std::dec << "\n";
                            }
                        }
                    }
                    CHECK(within_bound == n_values * n_gpu_rows);
                    std::cout << "[MEASURED] device palette p=" << palette_size << " store_exact=true decode_exact="
                              << exact << "/" << (n_values * n_gpu_rows) << " within_one_fp16_ulp=" << within_bound
                              << " worst=" << worst << "\n";
                    ggml_backend_buffer_free(buffer);
                    ggml_free(gctx);
                }

                // Q8_0 body: the device store must reproduce the host codec and
                // the device decode must rebuild valid Q8_0 blocks within the
                // documented bound.
                {
                    const size_t n_values = 256;
                    const size_t palette_size = 16;
                    const size_t gpu_row_bytes = q8_0_row_bytes(n_values);
                    CHECK(row_body_supported(n_values, palette_size, gpu_row_bytes, true));
                    ggml_init_params gparams = { ggml_tensor_overhead() * 2, nullptr, true };
                    ggml_context * gctx = ggml_init(gparams);
                    CHECK(gctx != nullptr);
                    ggml_tensor * tensor = ggml_new_tensor_1d(gctx, GGML_TYPE_I8, int64_t(gpu_row_bytes * n_gpu_rows));
                    CHECK(tensor != nullptr);
                    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(gctx, ggml_backend_dev_buffer_type(gpu));
                    CHECK(buffer != nullptr);
                    CHECK(!ggml_backend_buffer_is_host(buffer));
                    const auto dispatch = server_kv_palette::resolve_device(buffer);
                    CHECK(dispatch.store != nullptr && dispatch.decode != nullptr);

                    std::vector<uint8_t> plain(gpu_row_bytes * n_gpu_rows, 0);
                    std::vector<float> floats(n_values);
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        for (size_t i = 0; i < n_values; ++i) {
                            floats[i] = std::sin(float(i * (r + 1)) * 0.23f) * 3.0f + std::cos(float(i) * 0.05f);
                        }
                        f32_to_q8_0_row(floats.data(), plain.data() + r * gpu_row_bytes, n_values);
                    }
                    ggml_backend_tensor_set(tensor, plain.data(), 0, plain.size());
                    CHECK(dispatch.store(tensor->data, gpu_row_bytes, n_values, n_gpu_rows,
                            uint32_t(palette_size), server_kv_palette::row_body_q8_0, rows.data(), rows.size()));
                    std::vector<uint8_t> device_encoded(plain.size(), 0);
                    ggml_backend_tensor_get(tensor, device_encoded.data(), 0, device_encoded.size());

                    std::vector<uint8_t> host_encoded(plain.size(), 0);
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        q8_0_row_to_f32(plain.data() + r * gpu_row_bytes, floats.data(), n_values);
                        store_block(host_encoded.data() + r * gpu_row_bytes, gpu_row_bytes, floats.data(), n_values, palette_size);
                    }
                    const size_t block_bytes_written = block_bytes(n_values, palette_size);
                    CHECK(block_bytes_written <= gpu_row_bytes);
                    size_t first_diff = device_encoded.size();
                    for (size_t r = 0; r < n_gpu_rows && first_diff == device_encoded.size(); ++r) {
                        for (size_t i = 0; i < block_bytes_written; ++i) {
                            if (device_encoded[r * gpu_row_bytes + i] != host_encoded[r * gpu_row_bytes + i]) {
                                first_diff = r * gpu_row_bytes + i;
                                break;
                            }
                        }
                    }
                    CHECK(first_diff == device_encoded.size()); // device Q8_0 store is the host codec

                    CHECK(dispatch.decode(tensor->data, gpu_row_bytes, n_values, n_gpu_rows,
                            server_kv_palette::row_body_q8_0));
                    std::vector<uint8_t> device_decoded(plain.size(), 0);
                    ggml_backend_tensor_get(tensor, device_decoded.data(), 0, device_decoded.size());
                    size_t exact = 0;
                    double worst = 0.0;
                    for (size_t r = 0; r < n_gpu_rows; ++r) {
                        std::vector<float> host_values(n_values);
                        CHECK(load_block(host_encoded.data() + r * gpu_row_bytes, gpu_row_bytes, host_values.data(), host_values.size()));
                        std::vector<uint8_t> host_rebuilt(gpu_row_bytes, 0);
                        f32_to_q8_0_row(host_values.data(), host_rebuilt.data(), n_values);
                        std::vector<float> device_values(n_values);
                        q8_0_row_to_f32(device_decoded.data() + r * gpu_row_bytes, device_values.data(), n_values);
                        std::vector<float> host_rebuilt_values(n_values);
                        q8_0_row_to_f32(host_rebuilt.data(), host_rebuilt_values.data(), n_values);
                        const double palette_error = max_error(host_values.data(),
                                quantize(host_values.data(), host_values.size(), palette_size));
                        for (size_t b = 0; b < n_values / 32; ++b) {
                            ggml_fp16_t scale_bits;
                            std::memcpy(&scale_bits, host_rebuilt.data() + b * 34, sizeof(scale_bits));
                            const double block_scale = double(ggml_fp16_to_fp32(scale_bits));
                            for (size_t i = b * 32; i < b * 32 + 32; ++i) {
                                const double diff = std::fabs(double(device_values[i]) - double(host_rebuilt_values[i]));
                                worst = std::max(worst, diff);
                                exact += device_decoded[r * gpu_row_bytes + b * 34 + 2 + i % 32] ==
                                         host_rebuilt[b * 34 + 2 + i % 32] ? 1 : 0;
                                CHECK(std::fabs(double(device_values[i]) - double(host_values[i])) <=
                                      palette_error + 0.5625 * block_scale + 1e-5);
                            }
                        }
                    }
                    std::cout << "[MEASURED] device palette q8_0 p=" << palette_size << " store_exact=true decode_int8_exact="
                              << exact << "/" << (n_values * n_gpu_rows) << " worst_value_diff=" << worst << "\n";
                    ggml_backend_buffer_free(buffer);
                    ggml_free(gctx);
                }
            }
        }

        std::cout << "PASS kv_palette checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL kv_palette checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}

