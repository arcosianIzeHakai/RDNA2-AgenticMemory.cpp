#include "server-reservoir.h"

#include <cmath>
#include <stdexcept>

namespace server_reservoir {

namespace {

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

double uniform(uint64_t & state) {
    state = splitmix64(state);
    return double(state >> 11) / double(1ULL << 53); // [0, 1)
}

// Solves a x = b for a symmetric positive definite `a` (n x n, row major) by
// Cholesky. `a` and `b` are consumed; the solution is left in `b`.
bool cholesky_solve(std::vector<double> a, std::vector<double> & b, int n) {
    for (int i = 0; i < n; ++i) {
        double d = a[size_t(i) * n + i];
        for (int k = 0; k < i; ++k) d -= a[size_t(i) * n + k] * a[size_t(i) * n + k];
        if (d <= 1e-12) return false;
        const double l = std::sqrt(d);
        a[size_t(i) * n + i] = l;
        for (int j = i + 1; j < n; ++j) {
            double s = a[size_t(j) * n + i];
            for (int k = 0; k < i; ++k) s -= a[size_t(j) * n + k] * a[size_t(i) * n + k];
            a[size_t(j) * n + i] = s / l;
        }
    }
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= a[size_t(i) * n + k] * b[k];
        b[i] = s / a[size_t(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < n; ++k) s -= a[size_t(k) * n + i] * b[k];
        b[i] = s / a[size_t(i) * n + i];
    }
    return true;
}

} // namespace

reservoir::reservoir(config cfg) : cfg_(cfg) {
    if (cfg_.units < 8 || cfg_.units > 4096) {
        throw std::invalid_argument("reservoir units must be 8..4096");
    }
    if (!(cfg_.spectral_radius > 0.0 && cfg_.spectral_radius < 1.0) ||
            !(cfg_.leak > 0.0 && cfg_.leak <= 1.0)) {
        throw std::invalid_argument("reservoir radius must be in (0,1) and leak in (0,1]");
    }
    uint64_t state = cfg_.seed;
    weights_.resize(cfg_.units * cfg_.units);
    const double scale = cfg_.spectral_radius / std::sqrt(double(cfg_.units));
    for (auto & w : weights_) w = (uniform(state) * 2.0 - 1.0) * scale;
    input_weights_.resize(cfg_.units);
    for (auto & w : input_weights_) w = (uniform(state) * 2.0 - 1.0) * cfg_.input_scale;
    state_.assign(cfg_.units, 0.0);
}

void reservoir::reset() {
    std::fill(state_.begin(), state_.end(), 0.0);
}

const std::vector<double> & reservoir::step(double input) {
    std::vector<double> pre(cfg_.units, 0.0);
    for (size_t i = 0; i < cfg_.units; ++i) {
        double sum = input_weights_[i] * input;
        const double * row = weights_.data() + i * cfg_.units;
        for (size_t j = 0; j < cfg_.units; ++j) sum += row[j] * state_[j];
        pre[i] = sum;
    }
    for (size_t i = 0; i < cfg_.units; ++i) {
        state_[i] = (1.0 - cfg_.leak) * state_[i] + cfg_.leak * std::tanh(pre[i]);
    }
    return state_;
}

bool readout::train(const std::vector<std::vector<double>> & states,
        const std::vector<double> & targets, double ridge, std::string * error) {
    weights_.clear();
    if (states.empty() || states.size() != targets.size()) {
        if (error) *error = "readout needs one target per state";
        return false;
    }
    const size_t n = states.size();
    const size_t d = states.front().size();
    if (d == 0 || ridge <= 0.0) {
        if (error) *error = "readout needs non-empty states and a positive ridge";
        return false;
    }
    std::vector<double> a(d * d, 0.0), b(d, 0.0);
    for (size_t s = 0; s < n; ++s) {
        if (states[s].size() != d) {
            if (error) *error = "readout state dimension mismatch";
            return false;
        }
        for (size_t i = 0; i < d; ++i) {
            b[i] += states[s][i] * targets[s];
            for (size_t j = 0; j < d; ++j) a[i * d + j] += states[s][i] * states[s][j];
        }
    }
    for (size_t i = 0; i < d; ++i) a[i * d + i] += ridge;
    if (!cholesky_solve(std::move(a), b, int(d))) {
        if (error) *error = "readout ridge system is not positive definite";
        return false;
    }
    weights_ = std::move(b);
    return true;
}

double readout::predict(const std::vector<double> & state) const {
    if (weights_.empty() || weights_.size() != state.size()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < state.size(); ++i) sum += weights_[i] * state[i];
    return sum;
}

} // namespace server_reservoir
