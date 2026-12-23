#include "server-quant-planner.h"

#include "nlohmann/json.hpp"

#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace server_quant_planner {

namespace {

int64_t option_bytes(int bits, int64_t weights) {
    return (int64_t(bits) * weights + 7) / 8;
}

} // namespace

allocation plan(const std::vector<layer> & layers, int64_t byte_budget, int64_t weights_per_layer) {
    if (layers.empty() || weights_per_layer <= 0 || byte_budget <= 0) {
        throw std::invalid_argument("quantization plan needs layers, weights and a positive budget");
    }
    if (byte_budget > (1 << 22)) {
        throw std::invalid_argument("quantization plan budget is too large for the exact solver");
    }
    for (const auto & item : layers) {
        if (item.options.empty()) throw std::invalid_argument("every layer needs at least one option");
        for (const auto & opt : item.options) {
            if (opt.bits <= 0 || opt.bits > 32 || opt.error < 0.0) {
                throw std::invalid_argument("invalid quantization option");
            }
        }
    }
    const int64_t width = byte_budget + 1;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> cost(size_t(width), inf);
    std::vector<std::vector<int>> choice(layers.size());
    for (auto & row : choice) row.assign(size_t(width), -1);
    cost[0] = 0.0;
    for (size_t l = 0; l < layers.size(); ++l) {
        std::vector<double> next(size_t(width), inf);
        for (int64_t c = 0; c <= byte_budget; ++c) {
            if (!(cost[size_t(c)] < inf)) continue;
            for (size_t o = 0; o < layers[l].options.size(); ++o) {
                const auto & opt = layers[l].options[o];
                const int64_t spend = option_bytes(opt.bits, weights_per_layer);
                if (c + spend > byte_budget) continue;
                const double candidate = cost[size_t(c)] + opt.error;
                // Strictly better wins; equal cost keeps the earlier (lower
                // byte) state, which the outer loop visits first.
                if (candidate < next[size_t(c + spend)]) {
                    next[size_t(c + spend)] = candidate;
                    choice[l][size_t(c + spend)] = int(o);
                }
            }
        }
        cost = std::move(next);
    }
    allocation best;
    for (int64_t c = 0; c <= byte_budget; ++c) {
        if (!(cost[size_t(c)] < inf)) continue;
        if (!best.feasible || cost[size_t(c)] < best.expected_error) {
            best.feasible = true;
            best.expected_error = cost[size_t(c)];
            best.bytes = c;
        }
    }
    if (!best.feasible) return best;
    // Reconstruct backwards.
    best.bits.assign(layers.size(), 0);
    int64_t at = best.bytes;
    for (size_t l = layers.size(); l-- > 0;) {
        const int o = choice[l][size_t(at)];
        if (o < 0) throw std::runtime_error("quantization plan reconstruction failed");
        best.bits[l] = layers[l].options[size_t(o)].bits;
        at -= option_bytes(layers[l].options[size_t(o)].bits, weights_per_layer);
    }
    return best;
}

std::string serialize_sensitivities(const sensitivity_profile & profile) {
    nlohmann::json tensors = nlohmann::json::array();
    for (const auto & entry : profile.tensors) {
        tensors.push_back({
            { "tensor", entry.tensor },
            { "bits", entry.bits },
            { "error", entry.error },
        });
    }
    return nlohmann::json{
        { "schema", "quant_sensitivity_v1" },
        { "tensors", tensors },
    }.dump();
}

bool parse_sensitivities(const std::string & text, sensitivity_profile & out, std::string * error) {
    out = {};
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(text);
    } catch (const std::exception &) {
        if (error) *error = "sensitivity payload is not valid JSON";
        return false;
    }
    try {
        if (doc.at("schema") != "quant_sensitivity_v1") {
            if (error) *error = "unknown sensitivity schema";
            return false;
        }
        const auto & list = doc.at("tensors");
        if (!list.is_array()) {
            if (error) *error = "tensors must be an array";
            return false;
        }
        std::set<std::pair<std::string, int>> names;
        sensitivity_profile parsed;
        for (const auto & item : list) {
            sensitivity entry;
            entry.tensor = item.at("tensor").get<std::string>();
            entry.bits = item.at("bits").get<int>();
            entry.error = item.at("error").get<double>();
            if (entry.tensor.empty() || entry.tensor.size() > 256) {
                if (error) *error = "tensor name must be 1..256 bytes";
                return false;
            }
            if (entry.bits < 1 || entry.bits > 32) {
                if (error) *error = "bits must be 1..32";
                return false;
            }
            if (!std::isfinite(entry.error) || entry.error < 0.0) {
                if (error) *error = "error must be finite and >= 0";
                return false;
            }
            if (!names.emplace(entry.tensor, entry.bits).second) {
                if (error) *error = "duplicate tensor width in the sensitivity profile";
                return false;
            }
            parsed.tensors.push_back(std::move(entry));
        }
        out = std::move(parsed);
    } catch (const std::exception &) {
        if (error) *error = "malformed sensitivity document";
        return false;
    }
    return true;
}

ggml_type type_for_bits(int bits) {
    switch (bits) {
        case 2: return GGML_TYPE_Q2_K;
        case 3: return GGML_TYPE_Q3_K;
        case 4: return GGML_TYPE_Q4_K;
        case 5: return GGML_TYPE_Q5_K;
        case 6: return GGML_TYPE_Q6_K;
        case 8: return GGML_TYPE_Q8_0;
        default: return GGML_TYPE_COUNT;
    }
}

bool overrides_for_profile(const sensitivity_profile & profile,
        std::vector<tensor_override> & out, std::string * error) {
    out.clear();
    for (const auto & entry : profile.tensors) {
        if (type_for_bits(entry.bits) == GGML_TYPE_COUNT) {
            if (error) {
                *error = "no ggml type for planned width " + std::to_string(entry.bits) +
                        " of " + entry.tensor;
            }
            out.clear();
            return false;
        }
        out.push_back({ entry.tensor, entry.bits });
    }
    return true;
}

} // namespace server_quant_planner
