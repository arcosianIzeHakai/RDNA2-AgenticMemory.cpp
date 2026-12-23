#include "llama-kv-prism.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace server_prism {

namespace {

constexpr double kPi = 3.14159265358979323846;

int nearest_index(float value, float min, float step, int levels) {
    if (levels <= 1 || step <= 0.0f) return 0;
    const int index = int(std::lround((value - min) / step - 0.5f));
    return std::max(0, std::min(levels - 1, index));
}

} // namespace

bool encode(const std::vector<std::array<float, 3>> & triplets, const config & cfg,
        encoded & out, std::string * error) {
    out = {};
    if (triplets.empty()) {
        if (error) *error = "no triplets";
        return false;
    }
    if (cfg.z_levels < 2 || cfg.radius_levels < 2 || cfg.angle_levels < 2 ||
            cfg.z_levels > 256 || cfg.radius_levels > 256 || cfg.angle_levels > 256) {
        if (error) *error = "levels must be 2..256";
        return false;
    }
    float z_min = triplets.front()[0], z_max = z_min;
    for (const auto & t : triplets) {
        z_min = std::min(z_min, t[0]);
        z_max = std::max(z_max, t[0]);
    }
    const float z_step = cfg.z_levels > 1 ? (z_max - z_min) / float(cfg.z_levels) : 0.0f;
    out.z_levels = cfg.z_levels;
    out.radius_levels = cfg.radius_levels;
    out.angle_levels = cfg.angle_levels;
    out.book.z_center.resize(size_t(cfg.z_levels));
    for (int i = 0; i < cfg.z_levels; ++i) out.book.z_center[size_t(i)] = z_min + (float(i) + 0.5f) * z_step;
    out.book.slice_radius.assign(size_t(cfg.z_levels), 1e-6f);

    out.z.resize(triplets.size());
    for (size_t i = 0; i < triplets.size(); ++i) {
        out.z[i] = uint8_t(nearest_index(triplets[i][0], z_min, z_step, cfg.z_levels));
    }
    for (size_t i = 0; i < triplets.size(); ++i) {
        const float r = std::sqrt(triplets[i][1] * triplets[i][1] + triplets[i][2] * triplets[i][2]);
        auto & slice = out.book.slice_radius[out.z[i]];
        slice = std::max(slice, r);
    }
    out.radius.resize(triplets.size());
    out.angle.resize(triplets.size());
    for (size_t i = 0; i < triplets.size(); ++i) {
        const float r = std::sqrt(triplets[i][1] * triplets[i][1] + triplets[i][2] * triplets[i][2]);
        const float r_max = out.book.slice_radius[out.z[i]];
        const float r_step = r_max / float(cfg.radius_levels);
        out.radius[i] = uint8_t(nearest_index(r, 0.0f, r_step, cfg.radius_levels));
        const float theta = std::atan2(triplets[i][2], triplets[i][1]);
        int angle = int(std::floor((theta + kPi) / (2.0f * kPi) * float(cfg.angle_levels)));
        angle = std::max(0, std::min(cfg.angle_levels - 1, angle));
        out.angle[i] = uint8_t(angle);
    }
    return true;
}

std::vector<std::array<float, 3>> decode(const encoded & in) {
    std::vector<std::array<float, 3>> out(in.z.size());
    if (in.z_levels < 2 || in.radius_levels < 2 || in.angle_levels < 2) return out;
    for (size_t i = 0; i < in.z.size(); ++i) {
        const size_t slice = in.z[i];
        const float r_max = in.book.slice_radius[slice];
        const float radius = (float(in.radius[i]) + 0.5f) * r_max / float(in.radius_levels);
        const float theta = -float(kPi) +
                (float(in.angle[i]) + 0.5f) * 2.0f * float(kPi) / float(in.angle_levels);
        out[i][0] = in.book.z_center[slice];
        out[i][1] = radius * std::cos(theta);
        out[i][2] = radius * std::sin(theta);
    }
    return out;
}

double mse(const std::vector<std::array<float, 3>> & a, const std::vector<std::array<float, 3>> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double total = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t d = 0; d < 3; ++d) {
            const double diff = double(a[i][d]) - double(b[i][d]);
            total += diff * diff;
        }
    }
    return total / double(a.size() * 3);
}

double scalar_mse(const std::vector<std::array<float, 3>> & triplets, int levels) {
    if (triplets.empty() || levels < 2) return 0.0;
    std::vector<std::array<float, 3>> reconstructed(triplets.size());
    for (size_t d = 0; d < 3; ++d) {
        float lo = triplets.front()[d], hi = lo;
        for (const auto & t : triplets) {
            lo = std::min(lo, t[d]);
            hi = std::max(hi, t[d]);
        }
        const float step = (hi - lo) / float(levels);
        for (size_t i = 0; i < triplets.size(); ++i) {
            const int index = nearest_index(triplets[i][d], lo, step, levels);
            reconstructed[i][d] = lo + (float(index) + 0.5f) * step;
        }
    }
    return mse(triplets, reconstructed);
}

// ---- KV-cache consumer: prism block with a per-block header ----

int triplets_per_row(int head_dim) {
    return head_dim > 0 ? (head_dim + 2) / 3 : 0;
}

config kv_block_config() {
    config cfg;
    cfg.z_levels = 8;
    cfg.radius_levels = 2;
    cfg.angle_levels = 16;
    return cfg;
}

namespace {

float percentile_sorted(const std::vector<float> & sorted, float q) {
    if (sorted.empty()) return 0.0f;
    const float pos = q * float(sorted.size() - 1);
    const size_t lo = size_t(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1, lo + 1);
    const float frac = pos - float(lo);
    return sorted[lo] * (1.0f - frac) + sorted[hi] * frac;
}

bool validate_plane(const plane & p, const char * name, std::string * error) {
    auto fail = [&](const char * msg) {
        if (error) *error = std::string(name) + ": " + msg;
        return false;
    };
    const block_header & h = p.header;
    if (h.magic != kBlockMagic) return fail("bad magic");
    if (h.version != kBlockVersion) return fail("unsupported version");
    if (h.rows == 0) return fail("no rows");
    if (h.head_dim == 0) return fail("no head_dim");
    if (h.z_levels < 2 || h.z_levels > 256 || h.radius_levels < 2 || h.radius_levels > 256 ||
            h.angle_levels < 2 || h.angle_levels > 256) {
        return fail("levels must be 2..256");
    }
    if (h.z_center.size() != h.z_levels || h.z_extent.size() != h.z_levels ||
            h.slice_radius.size() != h.z_levels || h.slice_radius_min.size() != h.z_levels) {
        return fail("codebook size mismatch");
    }
    const size_t expected = size_t(h.rows) * size_t(triplets_per_row(int(h.head_dim)));
    if (p.z.size() != expected || p.radius.size() != expected || p.angle.size() != expected) {
        return fail("payload size mismatch");
    }
    for (size_t i = 0; i < expected; ++i) {
        if (p.z[i] >= h.z_levels || p.radius[i] >= h.radius_levels || p.angle[i] >= h.angle_levels) {
            return fail("index out of range");
        }
    }
    for (size_t s = 0; s < h.z_levels; ++s) {
        if (!std::isfinite(h.z_center[s]) || !std::isfinite(h.z_extent[s]) ||
                !std::isfinite(h.slice_radius[s]) || !std::isfinite(h.slice_radius_min[s])) {
            return fail("non-finite codebook");
        }
        if (h.z_extent[s] < 0.0f || h.slice_radius_min[s] < 0.0f ||
                h.slice_radius[s] < h.slice_radius_min[s]) {
            return fail("inconsistent radius band");
        }
    }
    return true;
}

bool encode_plane(const float * src, int rows, int head_dim, const config & cfg, plane & out,
        std::string * error) {
    const int tpr = triplets_per_row(head_dim);
    std::vector<std::array<float, 3>> triplets(size_t(rows) * size_t(tpr));
    size_t n = 0;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < tpr; ++g) {
            std::array<float, 3> t = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < 3; ++c) {
                const int d = 3 * g + c;
                if (d < head_dim) t[c] = src[size_t(r) * size_t(head_dim) + size_t(d)];
            }
            triplets[n++] = t;
        }
    }
    encoded enc;
    if (!encode(triplets, cfg, enc, error)) return false;
    const int z_levels = enc.z_levels;
    out = {};
    out.header.magic = kBlockMagic;
    out.header.version = kBlockVersion;
    out.header.rows = uint32_t(rows);
    out.header.head_dim = uint32_t(head_dim);
    out.header.z_levels = uint16_t(z_levels);
    out.header.radius_levels = uint16_t(enc.radius_levels);
    out.header.angle_levels = uint16_t(enc.angle_levels);
    out.z = std::move(enc.z);
    out.angle = std::move(enc.angle);

    // Per-slice codebook from the real members: mean z center, half z range,
    // and a robust radius band (5th/95th percentile once a slice has enough
    // members, exact min/max otherwise). A max-over-rows radius wastes most
    // radial bins below the occupied annulus.
    std::vector<std::vector<float>> z_members(static_cast<size_t>(z_levels));
    std::vector<std::vector<float>> r_members(static_cast<size_t>(z_levels));
    for (size_t i = 0; i < triplets.size(); ++i) {
        z_members[out.z[i]].push_back(triplets[i][0]);
        r_members[out.z[i]].push_back(std::sqrt(triplets[i][1] * triplets[i][1] +
                triplets[i][2] * triplets[i][2]));
    }
    out.header.z_center = enc.book.z_center;
    out.header.z_extent.assign(size_t(z_levels), 0.0f);
    out.header.slice_radius.assign(size_t(z_levels), 1e-6f);
    out.header.slice_radius_min.assign(size_t(z_levels), 0.0f);
    for (int s = 0; s < z_levels; ++s) {
        auto & zv = z_members[size_t(s)];
        auto & rv = r_members[size_t(s)];
        if (zv.empty()) continue;
        double z_sum = 0.0;
        float z_lo = zv.front(), z_hi = z_lo;
        for (const float z : zv) {
            z_sum += z;
            z_lo = std::min(z_lo, z);
            z_hi = std::max(z_hi, z);
        }
        out.header.z_center[size_t(s)] = float(z_sum / double(zv.size()));
        out.header.z_extent[size_t(s)] = 0.5f * (z_hi - z_lo);
        std::sort(rv.begin(), rv.end());
        const bool robust = rv.size() >= 16;
        float r_lo = robust ? percentile_sorted(rv, 0.05f) : rv.front();
        float r_hi = robust ? percentile_sorted(rv, 0.95f) : rv.back();
        if (r_hi <= r_lo) r_hi = r_lo + 1e-6f;
        out.header.slice_radius_min[size_t(s)] = r_lo;
        out.header.slice_radius[size_t(s)] = r_hi;
    }

    // Radius indices against the per-slice band.
    out.radius.resize(triplets.size());
    for (size_t i = 0; i < triplets.size(); ++i) {
        const size_t s = out.z[i];
        const float lo = out.header.slice_radius_min[s];
        const float hi = out.header.slice_radius[s];
        const float r = std::sqrt(triplets[i][1] * triplets[i][1] + triplets[i][2] * triplets[i][2]);
        out.radius[i] = uint8_t(nearest_index(r, lo, (hi - lo) / float(enc.radius_levels),
                enc.radius_levels));
    }
    return true;
}

bool decode_plane(const plane & p, std::vector<float> & out, std::string * error) {
    if (!validate_plane(p, "plane", error)) return false;
    const int head_dim = int(p.header.head_dim);
    const int tpr = triplets_per_row(head_dim);
    out.assign(size_t(p.header.rows) * size_t(head_dim), 0.0f);
    size_t n = 0;
    for (uint32_t r = 0; r < p.header.rows; ++r) {
        for (int g = 0; g < tpr; ++g) {
            const size_t s = p.z[n];
            const float lo = p.header.slice_radius_min[s];
            const float hi = p.header.slice_radius[s];
            const float radius = lo + (float(p.radius[n]) + 0.5f) * (hi - lo) /
                    float(p.header.radius_levels);
            const float theta = -float(kPi) + (float(p.angle[n]) + 0.5f) * 2.0f * float(kPi) /
                    float(p.header.angle_levels);
            const float x = radius * std::cos(theta);
            const float y = radius * std::sin(theta);
            const float z = p.header.z_center[s];
            const float values[3] = { z, x, y };
            for (int c = 0; c < 3; ++c) {
                const int d = 3 * g + c;
                if (d < head_dim) out[size_t(r) * size_t(head_dim) + size_t(d)] = values[c];
            }
            ++n;
        }
    }
    for (const float x : out) {
        if (!std::isfinite(x)) {
            if (error) *error = "non-finite decoded value";
            return false;
        }
    }
    return true;
}

// Exact softmax attention for one query - the weighting is never approximated.
void attention_core(const float * q, const float * k, const float * v, int rows, int head_dim,
        float * out, float * weights) {
    const double scale = 1.0 / std::sqrt(double(head_dim));
    std::vector<double> scores(size_t(rows), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (int r = 0; r < rows; ++r) {
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += double(q[d]) * double(k[size_t(r) * size_t(head_dim) + size_t(d)]);
        scores[size_t(r)] = dot * scale;
        max_score = std::max(max_score, scores[size_t(r)]);
    }
    double sum = 0.0;
    for (int r = 0; r < rows; ++r) {
        scores[size_t(r)] = std::exp(scores[size_t(r)] - max_score);
        sum += scores[size_t(r)];
    }
    for (int r = 0; r < rows; ++r) {
        const double p = sum > 0.0 ? scores[size_t(r)] / sum : 0.0;
        scores[size_t(r)] = p;
        if (weights) weights[r] = float(p);
    }
    for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int r = 0; r < rows; ++r) acc += scores[size_t(r)] * double(v[size_t(r) * size_t(head_dim) + size_t(d)]);
        out[d] = float(acc);
    }
}

} // namespace

bool encode_block(const float * k, const float * v, int rows, int head_dim, const config & cfg,
        prism_block & out, std::string * error) {
    out = {};
    if (!k || !v) {
        if (error) *error = "null K/V data";
        return false;
    }
    if (rows <= 0) {
        if (error) *error = "no rows";
        return false;
    }
    if (head_dim <= 0) {
        if (error) *error = "no head_dim";
        return false;
    }
    if (!encode_plane(k, rows, head_dim, cfg, out.k, error)) return false;
    out.k.header.flags = kBlockHasK;
    if (!encode_plane(v, rows, head_dim, cfg, out.v, error)) return false;
    out.v.header.flags = kBlockHasV;
    return true;
}

bool decode_block(const prism_block & in, std::vector<float> & k_out, std::vector<float> & v_out,
        std::string * error) {
    k_out.clear();
    v_out.clear();
    if ((in.k.header.flags & kBlockHasK) == 0 || (in.v.header.flags & kBlockHasV) == 0) {
        if (error) *error = "block is missing a K or V plane";
        return false;
    }
    if (in.k.header.rows != in.v.header.rows || in.k.header.head_dim != in.v.header.head_dim) {
        if (error) *error = "K/V block metadata mismatch";
        return false;
    }
    if (!decode_plane(in.k, k_out, error)) return false;
    if (!decode_plane(in.v, v_out, error)) return false;
    return true;
}

bool attention_reference(const std::vector<float> & queries, int n_queries, const prism_block & block,
        std::vector<float> & out, std::vector<float> * weights, std::string * error) {
    out.clear();
    if (weights) weights->clear();
    std::vector<float> k, v;
    if (!decode_block(block, k, v, error)) return false;
    if (n_queries < 0) {
        if (error) *error = "negative query count";
        return false;
    }
    const size_t head_dim = size_t(block.k.header.head_dim);
    const size_t rows = size_t(block.k.header.rows);
    if (queries.size() != size_t(n_queries) * head_dim) {
        if (error) *error = "query size mismatch";
        return false;
    }
    out.assign(size_t(n_queries) * head_dim, 0.0f);
    if (weights) weights->assign(size_t(n_queries) * rows, 0.0f);
    for (int q = 0; q < n_queries; ++q) {
        attention_core(&queries[size_t(q) * head_dim], k.data(), v.data(), int(rows), int(head_dim),
                &out[size_t(q) * head_dim],
                weights ? &(*weights)[size_t(q) * rows] : nullptr);
    }
    return true;
}

std::vector<float> attention_dense(const std::vector<float> & queries, int n_queries,
        const std::vector<float> & k, const std::vector<float> & v, int rows, int head_dim) {
    std::vector<float> out;
    if (n_queries < 0 || rows <= 0 || head_dim <= 0) return out;
    if (queries.size() != size_t(n_queries) * size_t(head_dim) ||
            k.size() != size_t(rows) * size_t(head_dim) || v.size() != size_t(rows) * size_t(head_dim)) {
        return out;
    }
    out.assign(size_t(n_queries) * size_t(head_dim), 0.0f);
    for (int q = 0; q < n_queries; ++q) {
        attention_core(&queries[size_t(q) * head_dim], k.data(), v.data(), rows, head_dim,
                &out[size_t(q) * head_dim], nullptr);
    }
    return out;
}

// ---- single plane (one K or V side of the cache) ----

bool encode_plane_block(const float * src, int rows, int head_dim, const config & cfg,
        plane & out, std::string * error) {
    out = {};
    if (src == nullptr) {
        if (error) *error = "null plane data";
        return false;
    }
    if (rows <= 0 || head_dim <= 0) {
        if (error) *error = "empty plane";
        return false;
    }
    return encode_plane(src, rows, head_dim, cfg, out, error);
}

bool decode_plane_block(const plane & in, std::vector<float> & out, std::string * error) {
    out.clear();
    return decode_plane(in, out, error);
}

// ---- KV cache row framing ----

namespace {

constexpr uint32_t kRowMagic   = 0x31535250u; // "PRS1"
constexpr uint16_t kRowVersion = 1;
constexpr size_t   kRowFixed   = 4 + 2 + 2 + 4 + 4 + 2 + 2 + 2 + 2 + 4; // 28

uint32_t row_checksum(const uint8_t * data, size_t need) {
    uint32_t hash = 2166136261u;
    const auto mix = [&hash](const uint8_t * p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            hash ^= p[i];
            hash *= 16777619u;
        }
    };
    mix(data, kRowFixed - 4);
    mix(data + kRowFixed, need - kRowFixed);
    return hash | 1u;
}

} // namespace

size_t row_block_bytes(int head_dim, int z_levels, int rows) {
    if (head_dim <= 0 || rows <= 0 || z_levels < 2 || z_levels > 256) {
        return 0;
    }
    return kRowFixed + size_t(z_levels) * 4 * sizeof(ggml_fp16_t) +
            size_t(rows) * size_t(triplets_per_row(head_dim)) * 3;
}

bool store_plane_row(uint8_t * dst, size_t dst_size, const plane & in, std::string * error) {
    const auto fail = [&](const char * msg) {
        if (error) *error = msg;
        return false;
    };
    if (dst == nullptr) return fail("null row");
    if (!validate_plane(in, "plane", error)) return false;
    const size_t need = row_block_bytes(int(in.header.head_dim), int(in.header.z_levels), int(in.header.rows));
    if (need == 0 || need > dst_size) return fail("row block does not fit");

    std::memset(dst, 0, need);

    const uint32_t magic = kRowMagic;
    const uint16_t version = kRowVersion;
    const uint16_t flags = in.header.flags;
    const uint32_t rows = in.header.rows;
    const uint32_t head_dim = in.header.head_dim;
    const uint16_t z_levels = in.header.z_levels;
    const uint16_t radius_levels = in.header.radius_levels;
    const uint16_t angle_levels = in.header.angle_levels;
    const uint16_t reserved = 0;
    std::memcpy(dst + 0, &magic, sizeof(magic));
    std::memcpy(dst + 4, &version, sizeof(version));
    std::memcpy(dst + 6, &flags, sizeof(flags));
    std::memcpy(dst + 8, &rows, sizeof(rows));
    std::memcpy(dst + 12, &head_dim, sizeof(head_dim));
    std::memcpy(dst + 16, &z_levels, sizeof(z_levels));
    std::memcpy(dst + 18, &radius_levels, sizeof(radius_levels));
    std::memcpy(dst + 20, &angle_levels, sizeof(angle_levels));
    std::memcpy(dst + 22, &reserved, sizeof(reserved));

    uint8_t * codebook = dst + kRowFixed;
    for (const auto * vec : { &in.header.z_center, &in.header.z_extent,
                             &in.header.slice_radius, &in.header.slice_radius_min }) {
        for (const float value : *vec) {
            const ggml_fp16_t half = ggml_fp32_to_fp16(value);
            std::memcpy(codebook, &half, sizeof(half));
            codebook += sizeof(half);
        }
    }
    const size_t payload = size_t(rows) * size_t(triplets_per_row(int(head_dim)));
    std::memcpy(codebook, in.z.data(), payload);
    codebook += payload;
    std::memcpy(codebook, in.radius.data(), payload);
    codebook += payload;
    std::memcpy(codebook, in.angle.data(), payload);

    const uint32_t checksum = row_checksum(dst, need);
    std::memcpy(dst + 24, &checksum, sizeof(checksum));
    return true;
}

bool is_plane_row(const uint8_t * src, size_t src_size) {
    if (src == nullptr || src_size < kRowFixed) return false;
    uint32_t magic = 0;
    uint16_t version = 0;
    uint32_t rows = 0;
    uint32_t head_dim = 0;
    uint16_t z_levels = 0;
    uint32_t checksum = 0;
    std::memcpy(&magic, src + 0, sizeof(magic));
    std::memcpy(&version, src + 4, sizeof(version));
    std::memcpy(&rows, src + 8, sizeof(rows));
    std::memcpy(&head_dim, src + 12, sizeof(head_dim));
    std::memcpy(&z_levels, src + 16, sizeof(z_levels));
    std::memcpy(&checksum, src + 24, sizeof(checksum));
    if (magic != kRowMagic || version != kRowVersion || rows == 0 || head_dim == 0) return false;
    const size_t need = row_block_bytes(int(head_dim), int(z_levels), int(rows));
    if (need == 0 || need > src_size) return false;
    return row_checksum(src, need) == checksum;
}

bool load_plane_row(const uint8_t * src, size_t src_size, plane & out, std::string * error) {
    const auto fail = [&](const char * msg) {
        if (error) *error = msg;
        return false;
    };
    if (!is_plane_row(src, src_size)) return fail("not a prism row block");

    uint16_t flags = 0;
    uint32_t rows = 0;
    uint32_t head_dim = 0;
    uint16_t z_levels = 0;
    uint16_t radius_levels = 0;
    uint16_t angle_levels = 0;
    std::memcpy(&flags, src + 6, sizeof(flags));
    std::memcpy(&rows, src + 8, sizeof(rows));
    std::memcpy(&head_dim, src + 12, sizeof(head_dim));
    std::memcpy(&z_levels, src + 16, sizeof(z_levels));
    std::memcpy(&radius_levels, src + 18, sizeof(radius_levels));
    std::memcpy(&angle_levels, src + 20, sizeof(angle_levels));

    out = {};
    out.header.magic = kBlockMagic;
    out.header.version = kBlockVersion;
    out.header.flags = flags;
    out.header.rows = rows;
    out.header.head_dim = head_dim;
    out.header.z_levels = z_levels;
    out.header.radius_levels = radius_levels;
    out.header.angle_levels = angle_levels;

    const uint8_t * codebook = src + kRowFixed;
    for (auto * vec : { &out.header.z_center, &out.header.z_extent,
                        &out.header.slice_radius, &out.header.slice_radius_min }) {
        vec->resize(z_levels);
        for (size_t s = 0; s < z_levels; ++s) {
            ggml_fp16_t half = 0;
            std::memcpy(&half, codebook, sizeof(half));
            codebook += sizeof(half);
            (*vec)[s] = ggml_fp16_to_fp32(half);
        }
    }
    const size_t payload = size_t(rows) * size_t(triplets_per_row(int(head_dim)));
    out.z.assign(codebook, codebook + payload);
    codebook += payload;
    out.radius.assign(codebook, codebook + payload);
    codebook += payload;
    out.angle.assign(codebook, codebook + payload);

    return validate_plane(out, "plane", error);
}

} // namespace server_prism
