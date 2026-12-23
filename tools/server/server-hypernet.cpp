#include "server-hypernet.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>

namespace server_hypernet {

namespace {

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

float normal(uint64_t & state) {
    // Box-Muller from two uniform draws.
    const auto uniform = [&state] {
        state = splitmix64(state);
        return (double(state >> 11) + 1.0) / (double(1ULL << 53) + 1.0);
    };
    const double u1 = uniform();
    const double u2 = uniform();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

std::vector<float> projection(size_t rows, size_t cols, double scale, uint64_t & state) {
    std::vector<float> out(rows * cols);
    for (auto & value : out) value = normal(state) * float(scale);
    return out;
}

} // namespace

adapter_hypernet::adapter_hypernet(config cfg) : cfg_(cfg) {
    if (cfg_.doc_dim == 0 || cfg_.hidden == 0 || cfg_.rank == 0 || cfg_.out_dim == 0 ||
            cfg_.doc_dim > 8192 || cfg_.hidden > 8192 || cfg_.rank > 256 || cfg_.out_dim > 8192) {
        throw std::invalid_argument("invalid hypernetwork shape");
    }
    uint64_t state = cfg_.seed;
    w1_ = projection(cfg_.hidden, cfg_.doc_dim, 1.0 / std::sqrt(double(cfg_.doc_dim)), state);
    w2_ = projection(cfg_.out_dim * cfg_.rank, cfg_.hidden, 1.0 / std::sqrt(double(cfg_.hidden)), state);
    w3_ = projection(cfg_.rank * cfg_.doc_dim, cfg_.hidden, 1.0 / std::sqrt(double(cfg_.hidden)), state);
}

adapter_delta adapter_hypernet::generate(const std::vector<float> & document) const {
    if (document.size() != cfg_.doc_dim) {
        throw std::invalid_argument("document dimension does not match the hypernetwork");
    }
    std::vector<float> hidden(cfg_.hidden, 0.0f);
    for (size_t h = 0; h < cfg_.hidden; ++h) {
        double sum = 0.0;
        const float * row = w1_.data() + h * cfg_.doc_dim;
        for (size_t d = 0; d < cfg_.doc_dim; ++d) sum += double(row[d]) * document[d];
        hidden[h] = float(std::tanh(sum));
    }
    adapter_delta out;
    out.a.resize(cfg_.out_dim * cfg_.rank);
    out.b.resize(cfg_.rank * cfg_.doc_dim);
    for (size_t i = 0; i < out.a.size(); ++i) {
        double sum = 0.0;
        const float * row = w2_.data() + i * cfg_.hidden;
        for (size_t h = 0; h < cfg_.hidden; ++h) sum += double(row[h]) * hidden[h];
        out.a[i] = float(sum);
    }
    for (size_t i = 0; i < out.b.size(); ++i) {
        double sum = 0.0;
        const float * row = w3_.data() + i * cfg_.hidden;
        for (size_t h = 0; h < cfg_.hidden; ++h) sum += double(row[h]) * hidden[h];
        out.b[i] = float(sum);
    }
    out.scale = 1.0f / std::sqrt(float(cfg_.rank));
    return out;
}

std::vector<float> adapter_hypernet::materialize(const adapter_delta & delta) const {
    if (delta.a.size() != cfg_.out_dim * cfg_.rank || delta.b.size() != cfg_.rank * cfg_.doc_dim) {
        throw std::invalid_argument("adapter delta does not match the hypernetwork shape");
    }
    std::vector<float> out(cfg_.out_dim * cfg_.doc_dim, 0.0f);
    for (size_t o = 0; o < cfg_.out_dim; ++o) {
        for (size_t r = 0; r < cfg_.rank; ++r) {
            const float a = delta.a[o * cfg_.rank + r] * delta.scale;
            if (a == 0.0f) continue;
            for (size_t d = 0; d < cfg_.doc_dim; ++d) {
                out[o * cfg_.doc_dim + d] += a * delta.b[r * cfg_.doc_dim + d];
            }
        }
    }
    return out;
}

std::vector<float> document_embedding(const std::string & text, size_t doc_dim) {
    if (doc_dim == 0 || doc_dim > 8192) {
        throw std::invalid_argument("invalid embedding dimension");
    }
    std::vector<double> counts(doc_dim, 0.0);
    std::string token;
    auto flush = [&] {
        if (token.empty()) return;
        uint64_t h = 0xcbf29ce484222325ULL;
        for (const char c : token) h = (h ^ uint64_t(static_cast<unsigned char>(c))) * 0x100000001b3ULL;
        h = splitmix64(h);
        counts[h % doc_dim] += (h >> 63) ? -1.0 : 1.0;
        token.clear();
    };
    for (const unsigned char c : text) {
        if (std::isalnum(c)) {
            token.push_back(static_cast<char>(std::tolower(c)));
        } else {
            flush();
        }
    }
    flush();
    std::vector<float> out(doc_dim, 0.0f);
    double norm_sq = 0.0;
    for (size_t i = 0; i < doc_dim; ++i) {
        const double value = std::copysign(std::log1p(std::fabs(counts[i])), counts[i]);
        out[i] = static_cast<float>(value);
        norm_sq += value * value;
    }
    if (norm_sq > 0.0) {
        const double inverse = 1.0 / std::sqrt(norm_sq);
        for (auto & value : out) value = static_cast<float>(double(value) * inverse);
    }
    return out;
}

std::vector<float> adapter_hypernet::apply(const std::vector<float> & document) const {
    const adapter_delta delta = generate(document);
    const size_t D = cfg_.doc_dim, R = cfg_.rank, O = cfg_.out_dim;
    std::vector<double> u(R, 0.0);
    for (size_t r = 0; r < R; ++r) {
        for (size_t d = 0; d < D; ++d) u[r] += double(delta.b[r * D + d]) * document[d];
    }
    std::vector<float> out(O, 0.0f);
    for (size_t o = 0; o < O; ++o) {
        double sum = 0.0;
        for (size_t r = 0; r < R; ++r) sum += double(delta.a[o * R + r]) * u[r];
        out[o] = float(sum * delta.scale);
    }
    return out;
}

double adapter_hypernet::mapping_error(const std::vector<float> & document, const std::vector<float> & target) const {
    if (target.size() != cfg_.out_dim) throw std::invalid_argument("target dimension does not match the hypernetwork");
    const std::vector<float> out = apply(document);
    double sum = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double diff = double(out[i]) - target[i];
        sum += diff * diff;
    }
    return sum;
}

std::vector<float> adapter_hypernet::parameters() const {
    std::vector<float> out;
    out.reserve(w1_.size() + w2_.size() + w3_.size());
    out.insert(out.end(), w1_.begin(), w1_.end());
    out.insert(out.end(), w2_.begin(), w2_.end());
    out.insert(out.end(), w3_.begin(), w3_.end());
    return out;
}

training_report adapter_hypernet::train(const std::vector<std::vector<float>> & documents,
        const std::vector<std::vector<float>> & targets, const training_config & cfg) {
    training_report report;
    if (documents.empty() || documents.size() != targets.size()) {
        throw std::invalid_argument("training needs one target per document");
    }
    for (const auto & document : documents) {
        if (document.size() != cfg_.doc_dim) throw std::invalid_argument("training document dimension mismatch");
    }
    for (const auto & target : targets) {
        if (target.size() != cfg_.out_dim) throw std::invalid_argument("training target dimension mismatch");
    }
    const size_t D = cfg_.doc_dim, H = cfg_.hidden, R = cfg_.rank, O = cfg_.out_dim;
    const size_t A_SIZE = O * R, B_SIZE = R * D;
    const double scale = 1.0 / std::sqrt(double(R));
    const size_t count = documents.size();

    std::vector<double> m1(w1_.size(), 0.0), v1(w1_.size(), 0.0);
    std::vector<double> m2(w2_.size(), 0.0), v2(w2_.size(), 0.0);
    std::vector<double> m3(w3_.size(), 0.0), v3(w3_.size(), 0.0);
    std::vector<double> g1(w1_.size(), 0.0), g2(w2_.size(), 0.0), g3(w3_.size(), 0.0);

    auto mean_loss = [&] {
        double total = 0.0;
        for (size_t n = 0; n < count; ++n) {
            const auto & d = documents[n];
            const auto & t = targets[n];
            std::vector<double> h(H, 0.0), u(R, 0.0);
            for (size_t i = 0; i < H; ++i) {
                double z = 0.0;
                for (size_t j = 0; j < D; ++j) z += double(w1_[i * D + j]) * d[j];
                h[i] = std::tanh(z);
            }
            for (size_t r = 0; r < R; ++r) {
                for (size_t j = 0; j < D; ++j) {
                    double b = 0.0;
                    for (size_t i = 0; i < H; ++i) b += double(w3_[(r * D + j) * H + i]) * h[i];
                    u[r] += b * d[j];
                }
            }
            double loss = 0.0;
            for (size_t o = 0; o < O; ++o) {
                double value = 0.0;
                for (size_t r = 0; r < R; ++r) {
                    double a = 0.0;
                    for (size_t i = 0; i < H; ++i) a += double(w2_[(o * R + r) * H + i]) * h[i];
                    value += a * u[r];
                }
                value *= scale;
                const double diff = value - t[o];
                loss += 0.5 * diff * diff;
            }
            total += loss;
        }
        return total / double(count);
    };

    report.initial_loss = mean_loss();
    double previous = report.initial_loss;
    bool finite = std::isfinite(previous);

    for (size_t epoch = 0; epoch < cfg.epochs && finite; ++epoch) {
        std::fill(g1.begin(), g1.end(), 0.0);
        std::fill(g2.begin(), g2.end(), 0.0);
        std::fill(g3.begin(), g3.end(), 0.0);

        for (size_t n = 0; n < count; ++n) {
            const auto & d = documents[n];
            const auto & t = targets[n];
            std::vector<double> h(H, 0.0), a(A_SIZE, 0.0), b(B_SIZE, 0.0), u(R, 0.0), err(O, 0.0);
            for (size_t i = 0; i < H; ++i) {
                double z = 0.0;
                for (size_t j = 0; j < D; ++j) z += double(w1_[i * D + j]) * d[j];
                h[i] = std::tanh(z);
            }
            for (size_t i = 0; i < A_SIZE; ++i) {
                double sum = 0.0;
                for (size_t k = 0; k < H; ++k) sum += double(w2_[i * H + k]) * h[k];
                a[i] = sum;
            }
            for (size_t i = 0; i < B_SIZE; ++i) {
                double sum = 0.0;
                for (size_t k = 0; k < H; ++k) sum += double(w3_[i * H + k]) * h[k];
                b[i] = sum;
            }
            for (size_t r = 0; r < R; ++r) {
                for (size_t j = 0; j < D; ++j) u[r] += b[r * D + j] * d[j];
            }
            for (size_t o = 0; o < O; ++o) {
                double value = 0.0;
                for (size_t r = 0; r < R; ++r) value += a[o * R + r] * u[r];
                err[o] = value * scale - t[o];
            }
            // Backward: de = err, then through A/B, the hidden layer and w1.
            std::vector<double> da(A_SIZE, 0.0), db(B_SIZE, 0.0), dh(H, 0.0);
            for (size_t o = 0; o < O; ++o) {
                for (size_t r = 0; r < R; ++r) da[o * R + r] += scale * err[o] * u[r];
            }
            std::vector<double> at_e(R, 0.0);
            for (size_t o = 0; o < O; ++o) {
                for (size_t r = 0; r < R; ++r) at_e[r] += a[o * R + r] * err[o];
            }
            for (size_t r = 0; r < R; ++r) {
                for (size_t j = 0; j < D; ++j) db[r * D + j] += scale * at_e[r] * d[j];
            }
            for (size_t i = 0; i < A_SIZE; ++i) {
                for (size_t k = 0; k < H; ++k) dh[k] += double(w2_[i * H + k]) * da[i];
            }
            for (size_t i = 0; i < B_SIZE; ++i) {
                for (size_t k = 0; k < H; ++k) dh[k] += double(w3_[i * H + k]) * db[i];
            }
            for (size_t k = 0; k < H; ++k) {
                const double dz = dh[k] * (1.0 - h[k] * h[k]);
                for (size_t j = 0; j < D; ++j) g1[k * D + j] += dz * d[j];
            }
            for (size_t i = 0; i < A_SIZE; ++i) {
                for (size_t k = 0; k < H; ++k) g2[i * H + k] += da[i] * h[k];
            }
            for (size_t i = 0; i < B_SIZE; ++i) {
                for (size_t k = 0; k < H; ++k) g3[i * H + k] += db[i] * h[k];
            }
        }

        const double beta1 = 0.9, beta2 = 0.999;
        const double beta1_pow = std::pow(beta1, double(epoch + 1));
        const double beta2_pow = std::pow(beta2, double(epoch + 1));
        auto adam = [&](std::vector<float> & w, const std::vector<double> & g,
                std::vector<double> & m, std::vector<double> & v) {
            for (size_t i = 0; i < w.size(); ++i) {
                const double grad = g[i] / double(count) + double(cfg.weight_decay) * w[i];
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
                v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
                const double mh = m[i] / (1.0 - beta1_pow);
                const double vh = v[i] / (1.0 - beta2_pow);
                w[i] = float(double(w[i]) - double(cfg.learning_rate) * mh / (std::sqrt(vh) + 1e-8));
            }
        };
        adam(w1_, g1, m1, v1);
        adam(w2_, g2, m2, v2);
        adam(w3_, g3, m3, v3);

        previous = mean_loss();
        report.epoch_loss.push_back(previous);
        finite = std::isfinite(previous);
    }

    report.final_loss = previous;
    report.converged = finite && report.final_loss < report.initial_loss;
    return report;
}

} // namespace server_hypernet
