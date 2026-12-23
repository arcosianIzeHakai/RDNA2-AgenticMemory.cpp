// 1120 BitDecoding first pure-math slice: sign + magnitude plane-major KV
// block, progressive decode, partial-read accounting and reference attention
// over partially decoded rows. No model, no GPU.
#include "server-bitdecoding.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_bitdecoding;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double mse(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double total = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = double(a[i]) - double(b[i]);
        total += diff * diff;
    }
    return total / double(a.size());
}

static double mse_range(const std::vector<float> & a, const std::vector<float> & b, size_t from) {
    if (a.size() != b.size() || a.size() <= from) return 0.0;
    double total = 0.0;
    for (size_t i = from; i < a.size(); ++i) {
        const double diff = double(a[i]) - double(b[i]);
        total += diff * diff;
    }
    return total / double(a.size() - from);
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

int main() {
    try {
        // ---- f16 helpers ----
        bool idempotent = true;
        for (const float x : { 0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, 1e-7f, 0.1f, -2.25f }) {
            const uint16_t bits = f32_to_f16_bits(x);
            idempotent = idempotent && f32_to_f16_bits(f16_bits_to_f32(bits)) == bits;
        }
        CHECK(idempotent);
        CHECK(f16_bits_to_f32(f32_to_f16_bits(0.5f)) == 0.5f);
        CHECK(f16_bits_to_f32(f32_to_f16_bits(-2.25f)) == -2.25f);

        // ---- hardware-aware dispatch ----
        // The selected kernel is a runtime property and must be a known one.
        const std::string kernel = kernel_name();
        CHECK(kernel == "scalar" || kernel == "avx2");
        std::printf("bitdecoding kernel: %s\n", kernel.c_str());
        // Whichever kernel is active, every non-NaN f16 pattern survives a
        // decode/encode roundtrip bit-exactly.
        bool all_f16_patterns = true;
        for (uint32_t bits = 0; bits <= 0xFFFFu && all_f16_patterns; ++bits) {
            const uint16_t h = uint16_t(bits);
            if ((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu) != 0) continue; // NaN payloads
            all_f16_patterns = f32_to_f16_bits(f16_bits_to_f32(h)) == h;
        }
        CHECK(all_f16_patterns);
        // Midpoints between adjacent f16 values round to even, which is the
        // scalar reference rule the hardware path must reproduce.
        bool midpoint_ok = true;
        for (uint32_t h = 0; h < 0x7BFFu && midpoint_ok; ++h) {
            const float a = f16_bits_to_f32(uint16_t(h));
            const float b = f16_bits_to_f32(uint16_t(h + 1));
            const float mid = 0.5f * (a + b); // exact in f32
            const uint16_t expected = (h & 1u) ? uint16_t(h + 1) : uint16_t(h);
            midpoint_ok = f32_to_f16_bits(mid) == expected;
        }
        CHECK(midpoint_ok);

        // ---- full-plane roundtrip is exact within fp16 ----
        std::mt19937 rng(61);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        const int rows = 16;
        const int head_dim = 6;
        const int n = rows * head_dim;
        std::vector<float> k(n), v(n);
        for (int i = 0; i < n; ++i) {
            k[i] = normal(rng);
            v[i] = normal(rng);
        }
        k[0] = 0.0f;
        k[1] = -0.0f;
        k[2] = 65504.0f; // largest finite f16
        k[3] = 1e-7f;    // f16 subnormal
        v[0] = 0.5f;
        v[1] = -2.25f;
        block b;
        std::string error;
        CHECK(encode(k, v, rows, head_dim, 16, b, &error));
        CHECK(b.header.k_planes == 16 && b.header.v_planes == 16);
        CHECK(b.k_planes.size() == 16 * size_t((n + 7) / 8));
        CHECK(validate(b, &error));
        std::vector<float> k16, v16;
        CHECK(decode(b, 16, k16, v16, &error));
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            exact = exact && k16[i] == f16_bits_to_f32(f32_to_f16_bits(k[i]));
            exact = exact && v16[i] == f16_bits_to_f32(f32_to_f16_bits(v[i]));
        }
        CHECK(exact);

        // ---- SIMD tail: an odd row count is not a multiple of the vector width ----
        {
            const int odd_rows = 7;
            const int odd_dim = 13; // n = 91
            const int odd_n = odd_rows * odd_dim;
            std::vector<float> ok(odd_n), ov(odd_n);
            for (int i = 0; i < odd_n; ++i) {
                ok[i] = normal(rng);
                ov[i] = normal(rng);
            }
            block ob;
            CHECK(encode(ok, ov, odd_rows, odd_dim, 16, ob, &error));
            std::vector<float> odk, odv;
            CHECK(decode(ob, 16, odk, odv, &error));
            bool odd_exact = true;
            for (int i = 0; i < odd_n; ++i) {
                odd_exact = odd_exact && odk[i] == f16_bits_to_f32(f32_to_f16_bits(ok[i]));
                odd_exact = odd_exact && odv[i] == f16_bits_to_f32(f32_to_f16_bits(ov[i]));
            }
            CHECK(odd_exact);
            // A partial decode is exactly the full decode with the unread low
            // bits cleared - the tail included.
            std::vector<float> o8k, o8v;
            CHECK(decode(ob, 8, o8k, o8v, &error));
            bool mask_ok = true;
            for (int i = 0; i < odd_n; ++i) {
                mask_ok = mask_ok && f32_to_f16_bits(o8k[i]) == (f32_to_f16_bits(odk[i]) & 0xFF00u);
            }
            CHECK(mask_ok);
            // The dispatched (hardware-aware) kernel must match an independent
            // scalar reference over the same packed planes, tail included.
            std::vector<uint16_t> ref_bits(size_t(odd_n), 0);
            const size_t odd_plane_bytes = (size_t(odd_n) + 7) / 8;
            for (int p = 0; p < 16; ++p) {
                const uint8_t * plane = ob.k_planes.data() + size_t(p) * odd_plane_bytes;
                for (int i = 0; i < odd_n; ++i) {
                    if ((plane[i >> 3] >> (7 - (i & 7))) & 1u) ref_bits[size_t(i)] |= uint16_t(1u << (15 - p));
                }
            }
            bool reference_ok = true;
            for (int i = 0; i < odd_n; ++i) {
                reference_ok = reference_ok && f32_to_f16_bits(odk[i]) == ref_bits[size_t(i)];
            }
            CHECK(reference_ok);
        }

        // ---- error decreases monotonically with more planes ----
        std::vector<double> errors;
        for (int planes = 1; planes <= 16; ++planes) {
            std::vector<float> kp, vp;
            CHECK(decode(b, planes, kp, vp, &error));
            // Skip the f16-extreme probes so the printed curve is representative.
            errors.push_back(mse_range(k, kp, 4) + mse_range(v, vp, 4));
        }
        bool monotone = true;
        for (size_t i = 1; i < errors.size(); ++i) monotone = monotone && errors[i] <= errors[i - 1];
        CHECK(monotone);
        CHECK(errors.back() < 1e-5); // fp16 roundtrip residual only
        std::printf("bitdecoding MSE by planes: 1=%.6f 4=%.6f 8=%.6f 12=%.6f 16=%.6f\n",
                errors[0], errors[3], errors[7], errors[11], errors[15]);

        // ---- partial-read byte savings match the estimator ----
        const size_t plane_bytes = (n + 7) / 8;
        compute_estimate est;
        CHECK(estimate(b, 8, est, &error));
        CHECK(est.header_bytes == kSerializedHeaderBytes);
        CHECK(est.k_bytes == 8 * plane_bytes && est.v_bytes == 8 * plane_bytes);
        CHECK(est.total_bytes == kSerializedHeaderBytes + 16 * plane_bytes);
        CHECK(est.full_bytes == kSerializedHeaderBytes + 32 * plane_bytes);
        CHECK(est.fraction > 0.5 && est.fraction < 0.55);
        CHECK(estimate(b, 16, est, &error));
        CHECK(est.total_bytes == est.full_bytes && est.fraction == 1.0);
        CHECK(estimate(b, 4, est, &error));
        CHECK(est.total_bytes == kSerializedHeaderBytes + 8 * plane_bytes);
        std::printf("bitdecoding read bytes: 4 planes=%llu 8 planes=%llu full=%llu\n",
                (unsigned long long) (kSerializedHeaderBytes + 8 * plane_bytes),
                (unsigned long long) (kSerializedHeaderBytes + 16 * plane_bytes),
                (unsigned long long) (kSerializedHeaderBytes + 32 * plane_bytes));

        // A partial decode leaves the unread planes at zero - no hidden bits.
        std::vector<float> k8, v8;
        CHECK(decode(b, 8, k8, v8, &error));
        bool low_bits_zero = true;
        for (int i = 0; i < n; ++i) {
            low_bits_zero = low_bits_zero && (f32_to_f16_bits(k8[i]) & 0xFF) == 0;
            low_bits_zero = low_bits_zero && (f32_to_f16_bits(v8[i]) & 0xFF) == 0;
        }
        CHECK(low_bits_zero);

        // ---- attention over partially decoded rows ----
        std::vector<float> query(head_dim);
        for (auto & q : query) q = normal(rng);
        std::vector<float> full_attn, weights;
        CHECK(attention_block(b, 16, query, full_attn, &weights, &error));
        CHECK(weights.size() == size_t(rows));
        double weight_sum = 0.0;
        for (const float w : weights) weight_sum += w;
        CHECK(std::abs(weight_sum - 1.0) < 1e-5);
        std::vector<float> dense_attn;
        CHECK(attention(k16, v16, rows, head_dim, query, dense_attn, nullptr, &error));
        CHECK(max_abs_diff(full_attn, dense_attn) < 1e-6);

        std::vector<double> deviations;
        for (const int planes : { 2, 4, 6, 8, 10, 12, 16 }) {
            std::vector<float> out;
            CHECK(attention_block(b, planes, query, out, nullptr, &error));
            deviations.push_back(max_abs_diff(out, dense_attn));
        }
        std::printf("bitdecoding attention |dev|: 2=%.6f 4=%.6f 6=%.6f 8=%.6f 10=%.6f 12=%.6f 16=%.6f\n",
                deviations[0], deviations[1], deviations[2], deviations[3],
                deviations[4], deviations[5], deviations[6]);
        for (size_t i = 1; i < deviations.size(); ++i) CHECK(deviations[i] <= deviations[i - 1] + 1e-6);
        CHECK(deviations.back() < 1e-6);
        CHECK(deviations[3] <= 0.3); // 8 planes

        // ---- determinism ----
        block b_again;
        CHECK(encode(k, v, rows, head_dim, 16, b_again, &error));
        CHECK(b_again.k_planes == b.k_planes && b_again.v_planes == b.v_planes);
        std::vector<float> k_again, v_again;
        CHECK(decode(b, 16, k_again, v_again, &error));
        CHECK(k_again == k16 && v_again == v16);

        // ---- malformed headers are refused ----
        std::vector<float> refused_k, refused_v, refused_out;
        block bad = b;
        bad.header.magic = 0;
        CHECK(!decode(bad, 16, refused_k, refused_v, &error));
        CHECK(!error.empty());
        bad = b;
        bad.header.version = 9;
        CHECK(!decode(bad, 16, refused_k, refused_v, &error));
        CHECK(!decode(b, 17, refused_k, refused_v, &error));
        CHECK(!decode(b, -1, refused_k, refused_v, &error));
        bad = b;
        bad.k_planes.pop_back();
        CHECK(!decode(bad, 16, refused_k, refused_v, &error));
        bad = b;
        bad.header.flags = kBlockHasK; // no V
        CHECK(!decode(bad, 16, refused_k, refused_v, &error));
        block scratch;
        CHECK(!encode(k, v, 0, head_dim, 16, scratch, &error));
        CHECK(!encode(k, v, rows, head_dim, 0, scratch, &error));
        CHECK(!encode(k, std::vector<float>(size_t(n) - 1, 0.0f), rows, head_dim, 16, scratch, &error));
        CHECK(!attention(k16, v16, rows, head_dim, std::vector<float>(head_dim - 1, 0.0f),
                refused_out, nullptr, &error));
        CHECK(!attention_block(b, 16, std::vector<float>(), refused_out, nullptr, &error));
        // Zero planes is a legal (all-zero) decode.
        CHECK(decode(b, 0, refused_k, refused_v, &error));
        bool all_zero = true;
        for (const float x : refused_k) all_zero = all_zero && x == 0.0f;
        CHECK(all_zero);

        std::printf("PASS bitdecoding checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL bitdecoding checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
