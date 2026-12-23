#include "server-hdc.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace server_hdc {

namespace {

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

uint64_t fnv1a(const std::string & text, uint64_t seed) {
    uint64_t hash = 1469598103934665603ULL ^ seed;
    for (unsigned char c : text) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

encoder::encoder(config cfg) : cfg_(cfg) {
    if (cfg_.dim < 64 || cfg_.dim > (1u << 20)) {
        throw std::invalid_argument("HDC dimension must be 64..1048576");
    }
}

hypervector encoder::token(const std::string & text) const {
    hypervector out(cfg_.dim);
    uint64_t state = fnv1a(text, cfg_.seed);
    for (size_t i = 0; i < cfg_.dim; ++i) {
        if (i % 64 == 0) state = splitmix64(state);
        out[i] = ((state >> (i % 64)) & 1ULL) ? int8_t(1) : int8_t(-1);
    }
    return out;
}

hypervector encoder::bind(const hypervector & a, const hypervector & b) {
    if (a.size() != b.size()) throw std::invalid_argument("HDC bind dimension mismatch");
    hypervector out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = int8_t(a[i] * b[i]);
    return out;
}

hypervector encoder::bundle(const hypervector & a, const hypervector & b) {
    if (a.size() != b.size()) throw std::invalid_argument("HDC bundle dimension mismatch");
    hypervector out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        const int sum = int(a[i]) + int(b[i]);
        out[i] = sum >= 0 ? int8_t(1) : int8_t(-1);
    }
    return out;
}

hypervector encoder::permute(const hypervector & a, size_t shift) {
    if (a.empty()) return a;
    const size_t n = shift % a.size();
    hypervector out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[(i + n) % a.size()] = a[i];
    return out;
}

double encoder::cosine(const hypervector & a, const hypervector & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

std::vector<float> encoder::project(const hypervector & vector, size_t out_dim, uint64_t seed) {
    std::vector<float> out;
    if (vector.empty() || out_dim == 0) return out;
    out.assign(out_dim, 0.0f);
    const float scale = 1.0f / std::sqrt(float(vector.size()));
    for (size_t j = 0; j < out_dim; ++j) {
        uint64_t state = splitmix64(seed ^ (j * 0x9e3779b97f4a7c15ULL));
        float sum = 0.0f;
        for (size_t i = 0; i < vector.size(); ++i) {
            if (i % 64 == 0) state = splitmix64(state);
            const float sign = ((state >> (i % 64)) & 1ULL) ? 1.0f : -1.0f;
            sum += sign * float(vector[i]);
        }
        out[j] = sum * scale;
    }
    return out;
}

hypervector memory::key(const std::string & subject, const std::string & relation) const {
    return encoder::bind(enc_.token(subject), enc_.token(relation));
}
hypervector memory::trace() const {
    hypervector out(counts_.size());
    for (size_t i = 0; i < counts_.size(); ++i) out[i] = counts_[i] >= 0 ? int8_t(1) : int8_t(-1);
    return out;
}

void memory::add(const std::string & subject, const std::string & relation, const std::string & object) {
    const hypervector stored = encoder::bind(key(subject, relation), enc_.token(object));
    if (!has_trace_) counts_.assign(stored.size(), 0);
    for (size_t i = 0; i < stored.size(); ++i) counts_[i] += stored[i];
    has_trace_ = true;
    objects_.push_back(object);
}

std::string memory::recall(const std::string & subject, const std::string & relation) const {
    if (!has_trace_ || objects_.empty()) return {};
    const hypervector noisy = encoder::unbind(trace(), key(subject, relation));
    std::string best;
    double best_score = -2.0;
    for (const auto & object : objects_) {
        const double score = encoder::cosine(noisy, enc_.token(object));
        if (score > best_score) {
            best_score = score;
            best = object;
        }
    }
    return best;
}

kv_injection plan_kv_injection(const std::vector<float> & projected, size_t n_tokens,
        size_t row_values, const std::string & kv_body_type) {
    kv_injection plan;
    plan.n_tokens = n_tokens;
    plan.row_values = row_values;
    if (n_tokens == 0 || n_tokens > 4096 || row_values == 0 || row_values > 65535) {
        plan.body_gate = "injection rows are out of bounds";
        return plan;
    }
    if (projected.size() != n_tokens * row_values) {
        plan.body_gate = "projected trace does not fill the requested rows";
        return plan;
    }
    if (kv_body_type != "f16") {
        plan.body_gate = "KV body is " + kv_body_type + ", direct KV injection requires f16 rows";
        return plan;
    }
    plan.rows = projected;
    plan.admitted = true;
    return plan;
}

} // namespace server_hdc
