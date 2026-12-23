// 1214 Workload-calibrated quantization first slice: the sensitivity-driven
// bit allocator. No model, no GPU.
#include "server-quant-planner.h"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_quant_planner;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        const int64_t weights = 1024;
        // Two layers: the first is insensitive (flat error curve), the second
        // is very sensitive (steep). A uniform 4-bit allocation fits an 8-bit
        // total budget; the planner may spend on the sensitive layer instead.
        std::vector<layer> layers = {
            { "insensitive", {{ 2, 0.020 }, { 4, 0.019 }, { 8, 0.018 }} },
            { "sensitive",   {{ 2, 0.900 }, { 4, 0.050 }, { 8, 0.010 }} },
        };
        const int64_t budget = 12 * weights / 8 * 1; // 12 bits total => 6 average
        const auto planned = plan(layers, budget, weights);
        CHECK(planned.feasible);
        CHECK(planned.bits.size() == 2);
        CHECK(planned.bytes <= budget);
        // The sensitive layer gets the steep-curve width, the flat one stays low.
        CHECK(planned.bits[1] == 8);
        CHECK(planned.bits[0] == 4);
        CHECK(planned.expected_error < 0.05);

        // Best uniform 4-bit allocation at the same budget, for comparison.
        double uniform_error = 0.0;
        int64_t uniform_bytes = 0;
        for (const auto & item : layers) {
            for (const auto & opt : item.options) {
                if (opt.bits == 4) { uniform_error += opt.error; uniform_bytes += (4 * weights + 7) / 8; }
            }
        }
        CHECK(uniform_bytes <= budget);
        std::printf("planner error %.6f (< uniform-4bit %.6f) bytes %lld/%lld bits %d,%d\n",
                planned.expected_error, uniform_error, (long long) planned.bytes, (long long) budget,
                planned.bits[0], planned.bits[1]);
        CHECK(planned.expected_error < uniform_error);

        // A budget that fits nothing is infeasible, not a silent guess.
        const auto impossible = plan(layers, 1, weights);
        CHECK(!impossible.feasible);

        // A single layer with its cheapest option is exact.
        const auto single = plan({{ "one", {{ 4, 0.25 }} }}, 4 * weights / 8, weights);
        CHECK(single.feasible && single.bits[0] == 4 && single.expected_error == 0.25);

        // Invalid inputs are refused.
        bool threw = false;
        try { (void) plan({}, 10, weights); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void) plan({{ "bad", {{ 0, 0.1 }} }}, 10, weights); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // ---- measured sensitivities (CPU-26) ----
        std::string error;
        sensitivity_profile profile;
        profile.tensors = {
            { "blk.0.attn_q.weight",   4, 0.0123 },
            { "blk.0.ffn_down.weight", 8, 0.0010 },
            { "blk.1.attn_k.weight",   2, 0.2000 },
        };
        const std::string payload = serialize_sensitivities(profile);
        sensitivity_profile loaded;
        CHECK(parse_sensitivities(payload, loaded, &error));
        bool identical = loaded.tensors.size() == profile.tensors.size();
        for (size_t i = 0; identical && i < loaded.tensors.size(); ++i) {
            identical = loaded.tensors[i].tensor == profile.tensors[i].tensor &&
                    loaded.tensors[i].bits == profile.tensors[i].bits &&
                    loaded.tensors[i].error == profile.tensors[i].error;
        }
        CHECK(identical);
        CHECK(parse_sensitivities(serialize_sensitivities({}), loaded, &error));
        CHECK(loaded.tensors.empty());
        // Malformed payloads are refused.
        CHECK(!parse_sensitivities("not json", loaded, &error));
        CHECK(!error.empty());
        CHECK(!parse_sensitivities("{}", loaded, &error));
        auto doc = nlohmann::json::parse(payload);
        doc["schema"] = "quant_sensitivity_v2";
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));
        doc = nlohmann::json::parse(payload);
        doc["tensors"][0]["bits"] = 0;
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));
        doc = nlohmann::json::parse(payload);
        doc["tensors"][0]["bits"] = 33;
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));
        doc = nlohmann::json::parse(payload);
        doc["tensors"][0]["error"] = -1.0;
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));
        doc = nlohmann::json::parse(payload);
        doc["tensors"][1]["tensor"] = doc["tensors"][0]["tensor"];
        doc["tensors"][1]["bits"] = doc["tensors"][0]["bits"];
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));
        doc = nlohmann::json::parse(payload);
        doc["tensors"][0].erase("tensor");
        CHECK(!parse_sensitivities(doc.dump(), loaded, &error));

        // The plan becomes per-tensor overrides for the quantization path.
        std::vector<tensor_override> overrides;
        CHECK(overrides_for_profile(profile, overrides, &error));
        CHECK(overrides.size() == 3);
        CHECK(overrides[0].pattern == "blk.0.attn_q.weight" && overrides[0].bits == 4);
        CHECK(overrides[2].pattern == "blk.1.attn_k.weight" && overrides[2].bits == 2);
        // No plan: no overrides, so the default quantization path is unchanged.
        CHECK(overrides_for_profile({}, overrides, &error));
        CHECK(overrides.empty());
        // A width without a ggml type is refused.
        sensitivity_profile odd;
        odd.tensors = { { "blk.0.x.weight", 7, 0.5 } };
        CHECK(!overrides_for_profile(odd, overrides, &error));
        // The width -> type map is explicit and total for the supported widths.
        CHECK(type_for_bits(2) == GGML_TYPE_Q2_K && type_for_bits(4) == GGML_TYPE_Q4_K);
        CHECK(type_for_bits(8) == GGML_TYPE_Q8_0 && type_for_bits(7) == GGML_TYPE_COUNT);

        // ---- [1214] measured profile: per-tensor perturbation of B1-9B.Q8_0 ----
        // Probe: llama-perplexity LLAMA_QUANT_SENSITIVITY over one chunk of the
        // 1231 corpus (-c 4096 -b 512 -ub 512, -ngl 99, q8_0 KV, gfx1030);
        // error is the relative perplexity increase when that one tensor is
        // quantize-dequantized to the width. The q8_0 control measured 0 exactly.
        const char * measured_json = R"({"schema":"quant_sensitivity_v1","tensors":[
            {"tensor":"blk.0.ffn_down.weight","bits":8,"error":0.000000},
            {"tensor":"blk.0.ffn_down.weight","bits":4,"error":0.000000},
            {"tensor":"blk.0.ffn_down.weight","bits":2,"error":0.000695},
            {"tensor":"blk.8.ffn_down.weight","bits":4,"error":0.001493},
            {"tensor":"blk.8.ffn_down.weight","bits":2,"error":0.001533},
            {"tensor":"blk.16.ffn_down.weight","bits":4,"error":0.000000},
            {"tensor":"blk.16.ffn_down.weight","bits":2,"error":0.000060},
            {"tensor":"blk.20.ffn_down.weight","bits":4,"error":0.000280},
            {"tensor":"blk.20.ffn_down.weight","bits":2,"error":0.003755},
            {"tensor":"blk.24.ffn_down.weight","bits":4,"error":0.000365},
            {"tensor":"blk.24.ffn_down.weight","bits":2,"error":0.002880},
            {"tensor":"blk.28.ffn_down.weight","bits":4,"error":0.000176},
            {"tensor":"blk.28.ffn_down.weight","bits":2,"error":0.002429}]})";
        sensitivity_profile measured;
        CHECK(parse_sensitivities(measured_json, measured, &error));
        CHECK(measured.tensors.size() == 13);
        const auto error_at = [&](const std::string & name, int bits) {
            for (const auto & item : measured.tensors) {
                if (item.tensor == name && item.bits == bits) return item.error;
            }
            return -1.0;
        };
        const std::vector<std::string> measured_names = {
            "blk.0.ffn_down.weight",  "blk.8.ffn_down.weight",  "blk.16.ffn_down.weight",
            "blk.20.ffn_down.weight", "blk.24.ffn_down.weight", "blk.28.ffn_down.weight",
        };
        std::vector<layer> measured_layers;
        for (const auto & name : measured_names) {
            // 8 bits is the storage type itself: exact, as the measured control shows.
            measured_layers.push_back({ name, {{ 2, error_at(name, 2) }, { 4, error_at(name, 4) }, { 8, 0.0 }} });
        }
        for (const auto & item : measured_layers) {
            for (const auto & opt : item.options) CHECK(opt.error >= 0.0);
        }
        // Same byte model as the planner tests (weights scaled to 1024: the exact
        // solver is capped at a 4 MiB budget and the cost is linear in the size).
        const int64_t measured_weights = 1024;
        const int64_t measured_budget  = 15 * measured_weights / 8; // 3-bit average per layer
        const auto measured_plan = plan(measured_layers, measured_budget, measured_weights);
        CHECK(measured_plan.feasible);
        CHECK(measured_plan.bytes <= measured_budget);
        // Deterministic: the same profile and budget give the same allocation.
        const auto measured_plan_again = plan(measured_layers, measured_budget, measured_weights);
        CHECK(measured_plan_again.bits == measured_plan.bits);
        CHECK(measured_plan_again.expected_error == measured_plan.expected_error);
        // Best uniform allocation that fits: 2 bits everywhere (uniform 4-bit is 3072 bytes > 1920).
        double uniform2_error = 0.0;
        int64_t uniform2_bytes = 0;
        int64_t uniform4_bytes = 0;
        for (const auto & item : measured_layers) {
            uniform2_error += item.options[0].error;
            uniform2_bytes += (2 * measured_weights + 7) / 8;
            uniform4_bytes += (4 * measured_weights + 7) / 8;
        }
        CHECK(uniform2_bytes <= measured_budget);
        CHECK(uniform4_bytes > measured_budget);
        std::printf("measured plan error %.6f (< uniform-2bit %.6f) bytes %lld/%lld bits %d,%d,%d,%d,%d,%d\n",
                measured_plan.expected_error, uniform2_error, (long long) measured_plan.bytes,
                (long long) measured_budget, measured_plan.bits[0], measured_plan.bits[1], measured_plan.bits[2],
                measured_plan.bits[3], measured_plan.bits[4], measured_plan.bits[5]);
        CHECK(measured_plan.expected_error < uniform2_error);

        std::printf("PASS quant_planner checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL quant_planner checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
