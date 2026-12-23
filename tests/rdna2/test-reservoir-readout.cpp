// 1242 Reservoir computing: a fixed reservoir plus a ridge-trained readout
// solves a temporal memory task (delayed copy) and the runtime integration's
// selection logic. No model, no GPU.
#include "server-reservoir.h"
#include "server-reservoir-runtime.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_reservoir;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        reservoir res({ 128, 0.9, 0.3, 0.5, 7 });
        CHECK(res.units() == 128);
        readout read;

        // Delayed copy: the target is the input 5 steps ago. The reservoir must
        // carry that memory for the readout to recover it.
        const int delay = 5;
        const int warmup = 50, train_steps = 600, test_steps = 150;
        std::vector<double> stream;
        for (int t = 0; t < warmup + train_steps + test_steps + delay; ++t) {
            stream.push_back(std::sin(0.1 * t) + 0.1 * std::sin(0.37 * t));
        }
        res.reset();
        std::vector<std::vector<double>> train_states;
        std::vector<double> train_targets;
        for (int t = 0; t < warmup + train_steps; ++t) {
            const auto & state = res.step(stream[t]);
            if (t >= warmup && t >= delay) {
                train_states.push_back(state);
                train_targets.push_back(stream[t - delay]);
            }
        }
        std::string error;
        CHECK(read.train(train_states, train_targets, 1e-4, &error));
        CHECK(read.trained());

        std::vector<double> test_targets;
        std::vector<double> predictions;
        for (int t = warmup + train_steps; t < warmup + train_steps + test_steps; ++t) {
            const auto & state = res.step(stream[t]);
            predictions.push_back(read.predict(state));
            test_targets.push_back(stream[t - delay]);
        }
        double mse = 0.0, baseline = 0.0, mean = 0.0, max_state = 0.0;
        for (double y : test_targets) mean += y;
        mean /= double(test_targets.size());
        for (size_t i = 0; i < test_targets.size(); ++i) {
            mse += (predictions[i] - test_targets[i]) * (predictions[i] - test_targets[i]);
            baseline += (mean - test_targets[i]) * (mean - test_targets[i]);
        }
        mse /= double(test_targets.size());
        baseline /= double(test_targets.size());
        for (double s : res.state()) max_state = std::max(max_state, std::fabs(s));
        std::printf("reservoir delayed-copy MSE %.6f vs variance baseline %.6f (max|state| %.3f)\n",
                mse, baseline, max_state);
        CHECK(mse < 0.01);
        CHECK(mse < 0.1 * baseline);
        CHECK(max_state < 2.0); // the reservoir stays bounded (echo state)

        // An untrained readout predicts nothing, and a malformed training set is refused.
        readout untrained;
        CHECK(!untrained.trained());
        CHECK(untrained.predict(res.state()) == 0.0);
        readout bad;
        CHECK(!bad.train({}, {}, 1e-4, &error));
        CHECK(!error.empty());

        // ---- [1242] runtime integration: selection / plan logic ----
        using namespace server_reservoir_runtime;
        // The layer access point is the kqv_out-<L> residual-stream node.
        CHECK(layer_name_matches("kqv_out-8", 8));
        CHECK(!layer_name_matches("kqv_out-8", 9));
        CHECK(!layer_name_matches("kqv_out-8", -1));
        CHECK(!layer_name_matches(nullptr, 8));

        // Copy indicator over the recent window.
        CHECK(is_copy_token({ 5, 6, 7 }, 6, 4));
        CHECK(is_copy_token({ 5, 6, 7 }, 5, 4));
        CHECK(!is_copy_token({ 5, 6, 7 }, 5, 2)); // 5 fell out of a 2-token window
        CHECK(!is_copy_token({ 5, 6, 7 }, 9, 4));
        CHECK(!is_copy_token({}, 9, 4));
        CHECK(!is_copy_token({ 5 }, 5, 0));

        // Steering only after warmup with a trained readout and a positive assist.
        server_reservoir_runtime::config rcfg;
        rcfg.enabled = true;
        rcfg.assist  = 0.1;
        rcfg.warmup  = 16;
        CHECK(!steering_allowed(rcfg, false, 100));
        CHECK(!steering_allowed(rcfg, true, 15));
        CHECK(steering_allowed(rcfg, true, 16));
        rcfg.assist = 0.0;
        CHECK(!steering_allowed(rcfg, true, 100));
        rcfg.assist = 0.1;
        rcfg.enabled = false;
        CHECK(!steering_allowed(rcfg, true, 100));

        // Env switch: default off, layer+assist enable, anything incomplete stays off.
#if defined(_WIN32)
        _putenv_s("LLAMA_RESERVOIR", "");
#else
        setenv("LLAMA_RESERVOIR", "", 1);
#endif
        CHECK(!config_from_env().enabled);
#if defined(_WIN32)
        _putenv_s("LLAMA_RESERVOIR", "layer=4,units=64,assist=0.05,window=3");
#else
        setenv("LLAMA_RESERVOIR", "layer=4,units=64,assist=0.05,window=3", 1);
#endif
        const server_reservoir_runtime::config parsed = config_from_env();
        CHECK(parsed.enabled);
        CHECK(parsed.layer == 4 && parsed.units == 64 && parsed.assist == 0.05 && parsed.window == 3);
#if defined(_WIN32)
        _putenv_s("LLAMA_RESERVOIR", "units=64,assist=0.05");
#else
        setenv("LLAMA_RESERVOIR", "units=64,assist=0.05", 1);
#endif
        CHECK(!config_from_env().enabled); // no layer: fail closed
#if defined(_WIN32)
        _putenv_s("LLAMA_RESERVOIR", "");
#else
        setenv("LLAMA_RESERVOIR", "", 1);
#endif

        std::printf("PASS reservoir_readout checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL reservoir_readout checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
