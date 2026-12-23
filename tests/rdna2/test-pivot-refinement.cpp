#include "server-agent-safety.h"

#include <iostream>
#include <stdexcept>

using namespace server_agent_safety;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        PIVOTOptimizer optimizer;
        pivot_trajectory seed;
        seed.id = "seed";
        seed.total_loss = std::numeric_limits<double>::infinity();

        // Each generation proposes the next repair with a lower measured loss;
        // the final plan verifies. Acceptance is strictly monotonic.
        int generated = 0;
        auto generate = [&](const pivot_trajectory & best, const std::vector<pivot_loss> & losses) {
            (void) losses;
            std::vector<pivot_trajectory> out;
            if (generated >= 4) return out;
            ++generated;
            pivot_trajectory candidate = best;
            candidate.id = "gen-" + std::to_string(generated);
            candidate.steps.push_back({"repair-" + std::to_string(generated),
                    "verify", generated == 4 ? "ok" : "still failing",
                    "payload-" + std::to_string(generated)});
            return std::vector<pivot_trajectory>{candidate};
        };
        auto execute = [](const pivot_trajectory & candidate, pivot_trajectory & executed,
                std::vector<pivot_loss> & losses, std::string & error) {
            (void) error;
            executed = candidate;
            const int step = static_cast<int>(candidate.steps.size());
            const double loss = 10.0 - static_cast<double>(step) * 2.0; // 8, 6, 4, 2
            losses.push_back({loss, "residual", "step " + std::to_string(step), static_cast<size_t>(step - 1)});
            const bool verified = candidate.steps.back().observed == "ok";
            if (verified) losses.push_back({0.0, "verified", "", static_cast<size_t>(step - 1)});
            return verified;
        };
        auto constraints = [](const pivot_trajectory & candidate, std::string & violation) {
            if (candidate.steps.size() > 8) { violation = "too many steps"; return false; }
            return true;
        };
        PIVOTOptimizer::config cfg;
        cfg.max_iterations = 6;
        const auto result = optimizer.optimize(seed, generate, execute, constraints, cfg);
        CHECK(result.accepted);
        CHECK(result.verified);
        CHECK(result.candidates == 4);
        CHECK(result.best.steps.size() == 4);
        // Loss never increased across the accepted path (final residual is 2).
        CHECK(result.best.total_loss <= 2.0);
        CHECK(result.to_json().at("verified").get<bool>());

        // A candidate that violates a constraint is never accepted, whatever
        // its loss.
        generated = 0;
        auto violating = [&](const pivot_trajectory & best, const std::vector<pivot_loss> &) {
            pivot_trajectory candidate = best;
            candidate.steps.resize(9);
            return std::vector<pivot_trajectory>{candidate};
        };
        auto perfect = [](const pivot_trajectory & candidate, pivot_trajectory & executed,
                std::vector<pivot_loss> & losses, std::string &) {
            executed = candidate;
            losses.push_back({0.0, "verified", "", 0});
            return true;
        };
        const auto rejected = optimizer.optimize(seed, violating, perfect, constraints, cfg);
        CHECK(!rejected.accepted);
        CHECK(rejected.rejected.size() == 1);

        // Equal-loss candidates are rejected: quality never decreases, and it
        // never moves sideways either.
        generated = 0;
        auto equal_loss = [&](const pivot_trajectory & best, const std::vector<pivot_loss> &) {
            if (generated++ >= 2) return std::vector<pivot_trajectory>{};
            pivot_trajectory candidate = best;
            candidate.id = "equal";
            return std::vector<pivot_trajectory>{candidate};
        };
        auto fixed_loss = [](const pivot_trajectory & candidate, pivot_trajectory & executed,
                std::vector<pivot_loss> & losses, std::string &) {
            executed = candidate;
            losses.push_back({5.0, "residual", "", 0});
            return false;
        };
        const auto flat = optimizer.optimize(seed, equal_loss, fixed_loss, constraints, cfg);
        CHECK(flat.accepted); // the first measured candidate improves on infinity
        CHECK(!flat.verified);
        CHECK(flat.best.total_loss == 5.0);
        CHECK(flat.iterations == 2);

        // Missing callbacks refuse cleanly.
        const auto invalid = optimizer.optimize(seed, {}, {}, {}, cfg);
        CHECK(!invalid.accepted);
        CHECK(!invalid.reason.empty());

        // The original single-candidate refiner keeps its behavior.
        PIVOTRefiner refiner;
        CHECK(refiner.evaluate_candidate(1.0, 1.0).accepted);
        CHECK(!refiner.evaluate_candidate(2.0, 0.0).accepted);
        CHECK(refiner.best_loss() == 1.0);

        std::cout << "PASS test-pivot-refinement checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-pivot-refinement checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
