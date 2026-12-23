// 1121 PrismKV: triplet (z, x, y) polar codebook (first slice) plus the KV-cache
// consumer - prism block header, K/V row encode/decode and the softmax attention
// reference reader. No model, no GPU.
#include "server-prism-kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_prism;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double flat_mse(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double total = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = double(a[i]) - double(b[i]);
        total += diff * diff;
    }
    return total / double(a.size());
}

static std::vector<std::array<float, 3>> gather_triplets(const std::vector<float> & m, int rows, int head_dim) {
    std::vector<std::array<float, 3>> out;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < triplets_per_row(head_dim); ++g) {
            std::array<float, 3> t = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < 3; ++c) {
                const int d = 3 * g + c;
                if (d < head_dim) t[c] = m[size_t(r) * head_dim + d];
            }
            out.push_back(t);
        }
    }
    return out;
}

int main() {
    try {
        // Correlated triplets: z selects the ring radius, the angle is uniform,
        // so (x, y) are strongly coupled through z.
        std::mt19937 rng(13);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        std::normal_distribution<float> noise(0.0f, 0.01f);
        std::vector<std::array<float, 3>> triplets;
        for (int i = 0; i < 400; ++i) {
            const float z = uniform(rng);
            const float radius = 0.2f + 0.8f * (z + 1.0f) * 0.5f;
            const float angle = uniform(rng) * 3.14159265358979323846f;
            triplets.push_back({ z, radius * std::cos(angle) + noise(rng), radius * std::sin(angle) + noise(rng) });
        }

        config cfg;
        cfg.z_levels = 8;
        cfg.radius_levels = 4;
        cfg.angle_levels = 8; // 3 + 2 + 3 = 8 bits per triplet
        encoded encoded_set;
        std::string error;
        CHECK(encode(triplets, cfg, encoded_set, &error));
        CHECK(encoded_set.z.size() == triplets.size());
        CHECK(encoded_set.book.slice_radius.size() == 8);

        const auto reconstructed = decode(encoded_set);
        CHECK(reconstructed.size() == triplets.size());
        const double prism_error = mse(triplets, reconstructed);
        // The scalar baseline gets the same total budget: log2(6) * 3 = 7.75 bits.
        const double scalar_error = scalar_mse(triplets, 6);
        std::printf("PrismKV: polar MSE %.6f vs scalar MSE %.6f (8 vs 7.75 bits)\n",
                prism_error, scalar_error);
        CHECK(prism_error > 0.0);
        CHECK(prism_error < scalar_error); // the joint codebook must win

        // The z slice really selects the radius extent: slices with larger z
        // (larger ring) have a larger stored radius.
        CHECK(encoded_set.book.slice_radius.back() > encoded_set.book.slice_radius.front());

        // Invalid inputs are refused.
        CHECK(!encode({}, cfg, encoded_set, &error));
        config bad;
        bad.radius_levels = 1;
        CHECK(!encode(triplets, bad, encoded_set, &error));
        encoded empty;
        CHECK(decode(empty).empty());

        // ---- KV-cache consumer: prism block header, K/V rows, attention ----

        // Real-shaped K/V rows: correlated ring structure, full-circle angle.
        std::mt19937 rng2(29);
        auto make_rows = [&](int rows, int head_dim) {
            std::vector<float> out(size_t(rows) * size_t(head_dim));
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < triplets_per_row(head_dim); ++g) {
                    const float z = uniform(rng2);
                    const float radius = 0.2f + 0.8f * (z + 1.0f) * 0.5f;
                    const float angle = uniform(rng2) * 2.0f * 3.14159265358979323846f;
                    const float t[3] = { z, radius * std::cos(angle), radius * std::sin(angle) };
                    for (int c = 0; c < 3; ++c) {
                        const int d = 3 * g + c;
                        if (d < head_dim) out[size_t(r) * head_dim + d] = t[c];
                    }
                }
            }
            return out;
        };
        const int rows = 64;
        const int head_dim = 30; // 10 triplets per row
        const auto k_rows = make_rows(rows, head_dim);
        const auto v_rows = make_rows(rows, head_dim);
        const config block_cfg = kv_block_config();

        CHECK(triplets_per_row(30) == 10);
        CHECK(triplets_per_row(8) == 3);
        CHECK(triplets_per_row(0) == 0);

        prism_block block;
        std::string block_error;
        CHECK(encode_block(k_rows.data(), v_rows.data(), rows, head_dim, block_cfg, block, &block_error));

        // Per-block header metadata.
        CHECK(block.k.header.magic == kBlockMagic);
        CHECK(block.k.header.version == kBlockVersion);
        CHECK(block.k.header.rows == uint32_t(rows) && block.v.header.rows == uint32_t(rows));
        CHECK(block.k.header.head_dim == uint32_t(head_dim) && block.v.header.head_dim == uint32_t(head_dim));
        CHECK(block.k.header.z_center.size() == 8 && block.k.header.z_extent.size() == 8 &&
                block.k.header.slice_radius.size() == 8 && block.k.header.slice_radius_min.size() == 8);
        bool band_ordered = true;
        for (size_t s = 0; s < block.k.header.z_levels; ++s) {
            band_ordered = band_ordered &&
                    block.k.header.slice_radius_min[s] <= block.k.header.slice_radius[s];
        }
        CHECK(band_ordered);
        CHECK(block.k.header.slice_radius.back() > block.k.header.slice_radius.front());
        CHECK((block.k.header.flags & kBlockHasK) != 0 && (block.v.header.flags & kBlockHasV) != 0);
        CHECK(block.k.z.size() == size_t(rows) * size_t(triplets_per_row(head_dim)));

        // Decode back to dense rows with bounded error.
        std::vector<float> k_dec, v_dec;
        CHECK(decode_block(block, k_dec, v_dec, &block_error));
        CHECK(k_dec.size() == size_t(rows) * head_dim && v_dec.size() == size_t(rows) * head_dim);
        const double k_block_mse = flat_mse(k_rows, k_dec);
        const double v_block_mse = flat_mse(v_rows, v_dec);
        std::printf("PrismKV block: K MSE %.6f, V MSE %.6f (rows=%d head_dim=%d)\n",
                k_block_mse, v_block_mse, rows, head_dim);
        CHECK(k_block_mse > 0.0 && k_block_mse < 0.05);
        CHECK(v_block_mse > 0.0 && v_block_mse < 0.05);

        // The radius band is what makes the block win: zeroing the band lower
        // bound reproduces the CPU-1 max-only codec and must decode worse.
        prism_block no_band = block;
        std::fill(no_band.k.header.slice_radius_min.begin(), no_band.k.header.slice_radius_min.end(), 0.0f);
        std::fill(no_band.v.header.slice_radius_min.begin(), no_band.v.header.slice_radius_min.end(), 0.0f);
        std::vector<float> k_no_band, v_no_band;
        CHECK(decode_block(no_band, k_no_band, v_no_band, &block_error));
        CHECK(flat_mse(k_rows, k_no_band) > k_block_mse);
        CHECK(flat_mse(v_rows, v_no_band) > v_block_mse);

        // Same-budget comparison at 8 bits per triplet vs 6 scalar levels
        // (7.75 bits): the block codec must not lose to scalar on either plane.
        const double k_scalar_mse = scalar_mse(gather_triplets(k_rows, rows, head_dim), 6);
        const double v_scalar_mse = scalar_mse(gather_triplets(v_rows, rows, head_dim), 6);
        std::printf("PrismKV block: K scalar MSE %.6f, V scalar MSE %.6f (6 levels/coord)\n",
                k_scalar_mse, v_scalar_mse);
        CHECK(k_block_mse <= k_scalar_mse);
        CHECK(v_block_mse <= v_scalar_mse);

        // Determinism: the same rows encode to identical header fields and payloads.
        prism_block block_again;
        CHECK(encode_block(k_rows.data(), v_rows.data(), rows, head_dim, block_cfg, block_again, &block_error));
        CHECK(block_again.k.z == block.k.z && block_again.k.radius == block.k.radius &&
                block_again.k.angle == block.k.angle);
        CHECK(block_again.k.header.z_center == block.k.header.z_center &&
                block_again.k.header.z_extent == block.k.header.z_extent &&
                block_again.k.header.slice_radius == block.k.header.slice_radius &&
                block_again.k.header.slice_radius_min == block.k.header.slice_radius_min);
        std::vector<float> k_again, v_again;
        CHECK(decode_block(block_again, k_again, v_again, &block_error));
        CHECK(k_again == k_dec && v_again == v_dec);

        // head_dim not divisible by 3: the tail triplet is padded and dropped on decode.
        prism_block padded;
        CHECK(encode_block(k_rows.data(), v_rows.data(), 4, 8, block_cfg, padded, &block_error));
        std::vector<float> padded_k, padded_v;
        CHECK(decode_block(padded, padded_k, padded_v, &block_error));
        CHECK(padded_k.size() == 4u * 8u && padded_v.size() == 4u * 8u);

        // Attention reference reader: consumes the prism block directly.
        std::normal_distribution<float> query_noise(0.0f, 0.5f);
        const int n_queries = 5;
        std::vector<float> queries(size_t(n_queries) * head_dim);
        for (auto & q : queries) q = query_noise(rng2);
        std::vector<float> prism_attn, weights;
        CHECK(attention_reference(queries, n_queries, block, prism_attn, &weights, &block_error));
        CHECK(prism_attn.size() == queries.size());
        CHECK(weights.size() == size_t(n_queries) * rows);
        double max_weight_sum_error = 0.0;
        bool weights_in_range = true;
        for (int q = 0; q < n_queries; ++q) {
            double sum = 0.0;
            for (int r = 0; r < rows; ++r) {
                const float w = weights[size_t(q) * rows + r];
                sum += w;
                weights_in_range = weights_in_range && w >= 0.0f && w <= 1.0f;
            }
            max_weight_sum_error = std::max(max_weight_sum_error, std::abs(sum - 1.0));
        }
        CHECK(max_weight_sum_error < 1e-5);
        CHECK(weights_in_range);

        const auto dense_attn = attention_dense(queries, n_queries, k_rows, v_rows, rows, head_dim);
        CHECK(dense_attn.size() == prism_attn.size());
        double max_attn_error = 0.0;
        for (size_t i = 0; i < dense_attn.size(); ++i) {
            max_attn_error = std::max(max_attn_error, std::abs(double(prism_attn[i]) - double(dense_attn[i])));
        }
        std::printf("PrismKV attention: max |prism - dense| = %.6f\n", max_attn_error);
        CHECK(max_attn_error < 0.1);

        // The reader is exactly dense attention over the decoded rows - no
        // approximation of the softmax weighting creeps in.
        const auto decoded_attn = attention_dense(queries, n_queries, k_dec, v_dec, rows, head_dim);
        double max_self_error = 0.0;
        for (size_t i = 0; i < decoded_attn.size(); ++i) {
            max_self_error = std::max(max_self_error, std::abs(double(prism_attn[i]) - double(decoded_attn[i])));
        }
        CHECK(max_self_error < 1e-6);

        // A zero query must produce uniform softmax weights and the mean V row.
        std::vector<float> zero_query(size_t(head_dim), 0.0f);
        std::vector<float> uniform_attn, uniform_weights;
        CHECK(attention_reference(zero_query, 1, block, uniform_attn, &uniform_weights, &block_error));
        CHECK(uniform_weights.size() == size_t(rows));
        double max_uniform_dev = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            double mean = 0.0;
            for (int r = 0; r < rows; ++r) mean += v_dec[size_t(r) * head_dim + d];
            mean /= rows;
            max_uniform_dev = std::max(max_uniform_dev, std::abs(double(uniform_attn[size_t(d)]) - mean));
        }
        CHECK(max_uniform_dev < 1e-6);
        CHECK(std::abs(uniform_weights[0] - 1.0f / float(rows)) < 1e-6f);

        // Header validation and refusal.
        std::vector<float> refused_k, refused_v, refused_attn;
        prism_block bad_block = block;
        bad_block.k.header.magic = 0;
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));
        CHECK(!block_error.empty());
        CHECK(!attention_reference(queries, n_queries, bad_block, refused_attn, nullptr, &block_error));

        bad_block = block;
        bad_block.v.header.version = 99;
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.k.z.pop_back();
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.k.z[0] = 255;
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.k.header.z_levels = 4; // codebook still holds 8 entries
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.k.header.z_extent[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.k.header.slice_radius_min[0] = bad_block.k.header.slice_radius[0] + 1.0f;
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.v.header.slice_radius_min.pop_back();
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        bad_block = block;
        bad_block.v.header.rows = uint32_t(rows) + 1; // K/V metadata mismatch
        CHECK(!decode_block(bad_block, refused_k, refused_v, &block_error));

        prism_block empty_block;
        CHECK(!decode_block(empty_block, refused_k, refused_v, &block_error));

        prism_block unwritten;
        CHECK(!encode_block(nullptr, v_rows.data(), rows, head_dim, block_cfg, unwritten, &block_error));
        CHECK(!encode_block(k_rows.data(), v_rows.data(), 0, head_dim, block_cfg, unwritten, &block_error));
        CHECK(!encode_block(k_rows.data(), v_rows.data(), rows, 0, block_cfg, unwritten, &block_error));

        CHECK(!attention_reference(std::vector<float>(size_t(head_dim) - 1, 0.0f), 1, block,
                refused_attn, nullptr, &block_error));

        // ---- row framing: one prism plane block stored in a real cache row ----
        {
            const int row_dim = 128; // one F16 KV row is 256 bytes
            const size_t row_bytes = size_t(row_dim) * 2;
            const int row_z = block_cfg.z_levels;
            CHECK(row_block_bytes(row_dim, row_z) > 0);
            CHECK(row_block_bytes(row_dim, row_z) <= row_bytes);
            CHECK(row_block_bytes(0, row_z) == 0);
            CHECK(row_block_bytes(row_dim, 1) == 0);

            // Same correlated ring structure as the block rows, one row wide.
            std::mt19937 rng3(31);
            std::uniform_real_distribution<float> u3(-1.0f, 1.0f);
            std::vector<float> row_values(row_dim);
            for (int g = 0; g < triplets_per_row(row_dim); ++g) {
                const float z = u3(rng3);
                const float radius = 0.2f + 0.8f * (z + 1.0f) * 0.5f;
                const float angle = u3(rng3) * 3.14159265358979323846f;
                const float t[3] = { z, radius * std::cos(angle), radius * std::sin(angle) };
                for (int c = 0; c < 3; ++c) {
                    const int d = 3 * g + c;
                    if (d < row_dim) row_values[d] = t[c];
                }
            }

            plane row_plane;
            CHECK(encode_plane_block(row_values.data(), 1, row_dim, block_cfg, row_plane, &block_error));
            CHECK(row_plane.header.rows == 1);
            CHECK(row_plane.header.head_dim == uint32_t(row_dim));

            std::vector<uint8_t> cache_row(row_bytes, 0xA5);
            CHECK(store_plane_row(cache_row.data(), cache_row.size(), row_plane, &block_error));
            CHECK(is_plane_row(cache_row.data(), cache_row.size()));

            plane row_back;
            CHECK(load_plane_row(cache_row.data(), cache_row.size(), row_back, &block_error));
            CHECK(row_back.header.rows == 1);
            CHECK(row_back.header.head_dim == uint32_t(row_dim));

            std::vector<float> row_dec;
            CHECK(decode_plane_block(row_back, row_dec, &block_error));
            CHECK(row_dec.size() == size_t(row_dim));
            CHECK(flat_mse(row_values, row_dec) < 0.05);

            // The row is self-describing: it decodes after being moved as bytes.
            std::vector<uint8_t> moved(cache_row.begin(), cache_row.end());
            CHECK(load_plane_row(moved.data(), moved.size(), row_back, &block_error));

            // A plain row is not a prism block.
            std::vector<uint8_t> plain_row(row_bytes, 0);
            CHECK(!is_plane_row(plain_row.data(), plain_row.size()));

            // Corrupted magic / codebook byte, and a truncated row, are refused.
            auto bad_row = cache_row;
            bad_row[0] ^= 0xFF;
            CHECK(!is_plane_row(bad_row.data(), bad_row.size()));
            CHECK(!load_plane_row(bad_row.data(), bad_row.size(), row_back, &block_error));
            bad_row = cache_row;
            bad_row[28] ^= 0xFF; // first codebook byte (kRowFixed = 28)
            CHECK(!is_plane_row(bad_row.data(), bad_row.size()));
            CHECK(!load_plane_row(cache_row.data(), row_bytes / 2, row_back, &block_error));

            // A row that cannot hold the block is left untouched.
            std::vector<uint8_t> small_row(row_block_bytes(row_dim, row_z) - 1, 0x5A);
            CHECK(!store_plane_row(small_row.data(), small_row.size(), row_plane, &block_error));
            CHECK(small_row[0] == 0x5A);
        }

        std::printf("PASS prism_kv checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL prism_kv checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
