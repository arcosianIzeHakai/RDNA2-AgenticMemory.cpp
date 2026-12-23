#pragma once
// 1242 Reservoir computing first slice - fixed recurrent reservoir with a
// trained linear readout.
//
// The reservoir is a fixed random recurrent network: only the readout is
// trained (ridge regression), which is why the training cost is a small linear
// solve instead of backpropagation through time. This slice is the runtime
// component and its temporal-memory receipt; a model-runtime integration is a
// later slice.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace server_reservoir {

struct config {
    size_t   units           = 128;
    double   spectral_radius = 0.9;
    double   leak            = 0.3;
    double   input_scale     = 0.5;
    uint64_t seed            = 7;
};

class reservoir {
public:
    explicit reservoir(config cfg = {});

    size_t units() const { return cfg_.units; }
    void reset();
    // Feeds one scalar and returns the new state.
    const std::vector<double> & step(double input);
    const std::vector<double> & state() const { return state_; }

private:
    config cfg_;
    std::vector<double> weights_;       // units x units
    std::vector<double> input_weights_; // units
    std::vector<double> state_;
};

// Ridge-regression readout over reservoir states.
class readout {
public:
    bool train(const std::vector<std::vector<double>> & states,
               const std::vector<double> & targets,
               double ridge = 1e-6, std::string * error = nullptr);
    double predict(const std::vector<double> & state) const;
    bool trained() const { return !weights_.empty(); }

private:
    std::vector<double> weights_;
};

} // namespace server_reservoir
