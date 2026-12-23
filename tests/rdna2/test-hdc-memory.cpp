// 1240 AXIOM first slice: the hyperdimensional algebra and the associative
// key-value memory. No model, no GPU.
#include "server-hdc.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_hdc;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        encoder enc({ 4096, 0x4158494f4dULL });
        const auto a = enc.token("alpha");
        const auto b = enc.token("beta");
        CHECK(a.size() == 4096);

        // Binding is its own inverse on bipolar vectors: (a (x) b) (x) b == a.
        CHECK(encoder::bind(encoder::bind(a, b), b) == a);
        // Permutation round-trips.
        CHECK(encoder::permute(encoder::permute(a, 7), 4096 - 7) == a);
        // A bundle resembles both inputs and not an unrelated vector.
        const auto bundled = encoder::bundle(a, b);
        CHECK(encoder::cosine(bundled, a) > 0.0);
        CHECK(encoder::cosine(bundled, b) > 0.0);
        CHECK(encoder::cosine(bundled, enc.token("gamma")) < 0.2);
        // Distinct symbols are near-orthogonal.
        CHECK(std::abs(encoder::cosine(a, b)) < 0.2);

        // Associative recall over one bundled trace.
        memory mem(enc);
        const std::vector<std::pair<std::string, std::string>> facts = {
            {"suffix-automaton", "directed-acyclic-graph"},
            {"block-sparse", "masked-attention"},
            {"pool-dpp", "determinantal-sampler"},
            {"esamp", "latent-sampler"},
            {"knapspec", "layer-skip-draft"},
            {"roundtable", "multi-model-board"},
            {"timetravel", "workspace-journal"},
            {"subagent", "isolated-slot"},
            {"dmem", "dual-process-gate"},
            {"nanospec", "active-vocabulary"},
            {"whiflash", "draft-routing"},
            {"spork", "early-dispatch"},
            {"self-quiz", "recall-monitor"},
            {"hdc", "hyperdimensional"},
            {"axiom", "kv-injection"},
            {"suffix-tree", "row-list-routing"},
        };
        for (const auto & fact : facts) {
            mem.add(fact.first, "kind", fact.second);
        }
        size_t recalled = 0;
        for (const auto & fact : facts) {
            if (mem.recall(fact.first, "kind") == fact.second) ++recalled;
        }
        std::printf("HDC recall: %zu/%zu facts at dim %zu\n", recalled, facts.size(), enc.dim());
        CHECK(recalled >= facts.size() - 1);
        CHECK(mem.size() == facts.size());

        // Projection into a KV-compatible dense space, then attention readback:
        // injected K/V rows carry the facts and a query key retrieves its value.
        {
            const size_t kv_dim = 64;
            CHECK(encoder::project(a, kv_dim, 7) == encoder::project(a, kv_dim, 7)); // deterministic
            const auto cosf = [](const std::vector<float> & x, const std::vector<float> & y) {
                double dot = 0.0, nx = 0.0, ny = 0.0;
                for (size_t i = 0; i < x.size(); ++i) {
                    dot += double(x[i]) * y[i];
                    nx += double(x[i]) * x[i];
                    ny += double(y[i]) * y[i];
                }
                return dot / std::sqrt(nx * ny);
            };
            CHECK(cosf(encoder::project(a, kv_dim, 7), encoder::project(a, kv_dim, 8)) < 0.5);
            std::vector<std::vector<float>> keys, values;
            for (const auto & fact : facts) {
                keys.push_back(encoder::project(encoder::bind(enc.token(fact.first), enc.token("kind")), kv_dim, 0x1234));
                values.push_back(encoder::project(enc.token(fact.second), kv_dim, 0x5678));
            }
            size_t readback = 0;
            for (size_t probe = 0; probe < facts.size(); ++probe) {
                const auto query = encoder::project(encoder::bind(enc.token(facts[probe].first), enc.token("kind")), kv_dim, 0x1234);
                std::vector<double> scores(keys.size());
                double best = -1e30;
                for (size_t i = 0; i < keys.size(); ++i) {
                    double dot = 0.0;
                    for (size_t d = 0; d < kv_dim; ++d) dot += double(query[d]) * keys[i][d];
                    scores[i] = dot;
                    best = std::max(best, dot);
                }
                double sum = 0.0;
                for (auto & s : scores) { s = std::exp(s - best); sum += s; }
                std::vector<double> mixed(kv_dim, 0.0);
                for (size_t i = 0; i < keys.size(); ++i) {
                    for (size_t d = 0; d < kv_dim; ++d) mixed[d] += scores[i] / sum * values[i][d];
                }
                size_t winner = 0;
                double winner_score = -1e30;
                for (size_t i = 0; i < facts.size(); ++i) {
                    double dot = 0.0, norm = 0.0;
                    for (size_t d = 0; d < kv_dim; ++d) { dot += mixed[d] * values[i][d]; norm += double(values[i][d]) * values[i][d]; }
                    const double cos = dot / std::sqrt(norm);
                    if (cos > winner_score) { winner_score = cos; winner = i; }
                }
                if (winner == probe) ++readback;
            }
            std::printf("HDC KV readback: %zu/%zu\n", readback, facts.size());
            CHECK(readback >= facts.size() - 1);
        }

        // A memory with no trace recalls nothing rather than inventing a value.
        memory empty(enc);
        CHECK(empty.recall("anything", "kind").empty());

        // 1240 second slice: the KV injection plan admits an F16 body and fails
        // closed on the deployment q8_0 body, producing no rows.
        {
            const auto projected = encoder::project(enc.token("needle"), 2 * 8, 0x4158494f4dULL);
            CHECK(projected.size() == 16);
            CHECK(projected == encoder::project(enc.token("needle"), 2 * 8, 0x4158494f4dULL));
            const auto admitted = plan_kv_injection(projected, 2, 8, "f16");
            CHECK(admitted.admitted && admitted.body_gate.empty());
            CHECK(admitted.rows == projected && admitted.n_tokens == 2 && admitted.row_values == 8);
            const auto gated = plan_kv_injection(projected, 2, 8, "q8_0");
            CHECK(!gated.admitted && gated.rows.empty() && !gated.body_gate.empty());
            CHECK(plan_kv_injection(projected, 2, 9, "f16").body_gate == "projected trace does not fill the requested rows");
            CHECK(plan_kv_injection(projected, 0, 8, "f16").body_gate == "injection rows are out of bounds");
        }

        std::printf("PASS hdc_memory checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL hdc_memory checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
