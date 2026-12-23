#pragma once

#include "hash/hash.h"
#include "nlohmann/json.hpp"

#include <cmath>
#include <functional>
#include <set>
#include <string>

namespace server_best_of_n_runtime {

struct verification {
    bool passed = false;
    double score = 0.0;
    std::string reason;
};

using generator = std::function<bool(size_t, std::string &, std::string &)>;
using verifier = std::function<verification(const std::string &)>;

// The host provides actual candidate generation and a verifier. Failed or
// duplicate candidates cannot be selected. The executor never runs tools or
// loads a model by itself, and never invents a score or delegates verification
// to the candidate's own claimed outcome.
inline nlohmann::json run(size_t count, const generator & generate, const verifier & verify,
        const std::function<bool()> & cancelled = {}) {
    using nlohmann::json;
    if (count == 0 || !generate || !verify) {
        return {{"ok", false}, {"error", "best-of-N requires a generator, verifier and candidate count"}};
    }
    json candidates = json::array();
    std::set<std::string> hashes;
    json best;
    bool stopped = false;
    for (size_t index = 0; index < count; ++index) {
        if (cancelled && cancelled()) { stopped = true; break; }
        std::string text, error;
        bool generated = false;
        try { generated = generate(index, text, error); } catch (const std::exception & ex) { error = ex.what(); }
        if (cancelled && cancelled()) { stopped = true; break; }
        if (!generated || text.empty()) {
            candidates.push_back({{"index", index}, {"status", "unavailable"}, {"reason", error}});
            continue;
        }
        const auto digest = hash_sha256_hex(text.data(), text.size());
        if (!hashes.insert(digest).second) {
            candidates.push_back({{"index", index}, {"status", "duplicate"}, {"sha256", digest}});
            continue;
        }
        verification checked;
        try { checked = verify(text); } catch (const std::exception & ex) { checked.reason = ex.what(); }
        if (cancelled && cancelled()) { stopped = true; break; }
        if (!std::isfinite(checked.score)) {
            checked.passed = false;
            checked.score = 0;
            checked.reason = "verifier returned a nonfinite score";
        }
        const json candidate = {{"index", index}, {"status", checked.passed ? "verified" : "rejected"},
                {"sha256", digest}, {"score", checked.score}, {"reason", checked.reason}, {"text", text}};
        candidates.push_back(candidate);
        if (checked.passed && (best.is_null() || checked.score > best.at("score").get<double>())) best = candidate;
    }
    if (stopped || (cancelled && cancelled())) return {{"ok", false}, {"stopped", true}, {"candidates", candidates}};
    if (best.is_null()) return {{"ok", false}, {"error", "no candidate passed verification"}, {"candidates", candidates}};
    return {{"ok", true}, {"selected", best}, {"candidates", candidates}};
}
}
