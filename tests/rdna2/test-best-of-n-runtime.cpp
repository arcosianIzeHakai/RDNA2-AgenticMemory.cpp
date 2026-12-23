#include "server-best-of-n-runtime.h"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace server_best_of_n_runtime;
    unsigned checks = 0;
    auto check = [&](bool value) { ++checks; if (!value) throw std::runtime_error("best-of-N check failed"); };
    try {
        const std::vector<std::string> outputs = {"wrong", "verified-a", "verified-b", "verified-b", "bad-score"};
        auto generate = [&](size_t i, std::string & text, std::string &) { text = outputs.at(i); return true; };
        auto verify = [](const std::string & text) {
            if (text == "wrong") return verification{false, 1000.0, "wrong exact value"};
            if (text == "verified-a") return verification{true, 0.5, "exact verified"};
            if (text == "verified-b") return verification{true, 0.9, "exact verified"};
            return verification{true, std::numeric_limits<double>::infinity(), "invalid proof"};
        };
        const auto selected = run(outputs.size(), generate, verify);
        check(selected.at("ok") == true);
        check(selected.at("selected").at("index") == 2);
        check(selected.at("selected").at("text") == "verified-b");
        check(selected.at("candidates").at(0).at("status") == "rejected");
        check(selected.at("candidates").at(3).at("status") == "duplicate");
        check(selected.at("candidates").at(4).at("status") == "rejected");
        const auto no_pass = run(1, generate, verify);
        check(no_pass.at("ok") == false && !no_pass.contains("selected"));
        const auto unavailable = run(2, [](size_t, std::string &, std::string & error) { error = "worker unavailable"; return false; }, verify);
        check(!unavailable.at("ok").get<bool>() && unavailable.at("candidates").at(0).at("status") == "unavailable");
        const auto tied = run(3, generate, [](const std::string &) { return verification{true, 1.0, "verified"}; });
        check(tied.at("selected").at("index") == 0);
        size_t called = 0;
        const auto stopped = run(3, [&](size_t i, std::string & text, std::string & error) { ++called; return generate(i, text, error); },
                verify, [&] { return called > 0; });
        check(stopped.at("stopped") == true && called == 1 && !stopped.contains("selected"));
        called = 0;
        const auto stopped_last = run(1, [&](size_t, std::string & text, std::string &) {
            ++called;
            text = "verified-a";
            return true;
        }, verify, [&] { return called > 0; });
        check(stopped_last.at("stopped") == true && !stopped_last.contains("selected"));
        bool verified_then_stopped = false;
        const auto stopped_verifier = run(1, generate, [&](const std::string &) {
            verified_then_stopped = true;
            return verification{true, 1.0, "verified"};
        }, [&] { return verified_then_stopped; });
        check(stopped_verifier.at("stopped") == true && !stopped_verifier.contains("selected"));
        check(run(0, generate, verify).at("ok") == false);
        std::cout << "PASS best_of_n_runtime checks=" << checks << '\n';
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
