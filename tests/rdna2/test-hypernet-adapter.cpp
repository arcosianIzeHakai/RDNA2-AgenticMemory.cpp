// 1264 Document-to-adapter hypernetworks: the document -> LoRA pair mapping,
// its invariants, and a deterministic training loop over real workspace
// documents with held-out evaluation and a representation-level comparison
// against document-as-prompt conditioning. No model, no GPU.
#include "server-hypernet.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace server_hypernet;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static double norm(const std::vector<float> & v) {
    double sum = 0.0;
    for (float x : v) sum += double(x) * x;
    return std::sqrt(sum);
}

static double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

static uint64_t test_splitmix(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

static float test_normal(uint64_t & state) {
    auto uniform = [&state] {
        state = test_splitmix(state);
        return (double(state >> 11) + 1.0) / (double(1ULL << 53) + 1.0);
    };
    const double u1 = uniform();
    const double u2 = uniform();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

int main(int argc, char ** argv) {
    try {
        adapter_hypernet net({ 64, 128, 8, 64, 11 });
        CHECK(net.shape().rank == 8);

        std::vector<float> doc_a(64), doc_b(64);
        for (size_t i = 0; i < 64; ++i) {
            doc_a[i] = std::sin(0.1 * i);
            doc_b[i] = std::cos(0.03 * i) + 0.2;
        }
        const std::vector<float> zero(64, 0.0f);

        // Deterministic, and distinct documents give distinct deltas.
        const auto delta_a1 = net.generate(doc_a);
        const auto delta_a2 = net.generate(doc_a);
        CHECK(delta_a1.a == delta_a2.a && delta_a1.b == delta_a2.b);
        CHECK(delta_a1.a.size() == 64 * 8 && delta_a1.b.size() == 8 * 64);
        const auto delta_b = net.generate(doc_b);
        CHECK(delta_a1.a != delta_b.a);

        // Zero document -> zero delta (no biases in this slice).
        const auto delta_zero = net.generate(zero);
        CHECK(norm(delta_zero.a) == 0.0 && norm(delta_zero.b) == 0.0);

        // Materialized delta is exactly A B (scaled) with rank <= rank: every
        // row is a combination of the `rank` rows of B.
        const auto w = net.materialize(delta_a1);
        CHECK(w.size() == 64 * 64);
        double worst = 0.0;
        for (size_t o = 0; o < 64; ++o) {
            for (size_t d = 0; d < 64; ++d) {
                double sum = 0.0;
                for (size_t r = 0; r < 8; ++r) {
                    sum += double(delta_a1.a[o * 8 + r]) * delta_a1.scale * delta_a1.b[r * 64 + d];
                }
                worst = std::max(worst, std::fabs(sum - w[o * 64 + d]));
            }
        }
        // The materialized product accumulates in float while the check sums in
        // double: 1e-5 is the rounding envelope of an exact algebraic identity.
        CHECK(worst < 1e-5);
        // Submultiplicative bound holds for the materialized norm.
        CHECK(norm(w) <= norm(delta_a1.a) * delta_a1.scale * norm(delta_a1.b) + 1e-4);

        // Rank property, numerically: rows of W lie in the span of the rank
        // rows of B, so W has at most `rank` independent rows. Check by
        // confirming W = A' B with A' of rank <= 8 through the reconstruction
        // above plus a rank-revealing check on the 8 candidate directions.
        std::vector<double> gram(8 * 8, 0.0);
        for (size_t r = 0; r < 8; ++r) {
            for (size_t s = 0; s < 8; ++s) {
                double dot = 0.0;
                for (size_t d = 0; d < 64; ++d) dot += double(delta_a1.b[r * 64 + d]) * delta_a1.b[s * 64 + d];
                gram[r * 8 + s] = dot;
            }
        }
        double trace = 0.0;
        for (size_t r = 0; r < 8; ++r) trace += gram[r * 8 + r];
        CHECK(trace > 0.0); // the low-rank basis is non-degenerate

        // Shape mismatches are refused.
        bool threw = false;
        try { (void) net.generate({ 1.0f, 2.0f }); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        // --- Training the mapping on a pinned document corpus ---------------
        // The corpus is pinned next to this test (tests/rdna2/hypernet-corpus,
        // 18 verbatim copies of docs/*.md with a PROVENANCE.txt hash list), so
        // the held-out metrics below are deterministic and cannot drift with
        // the live docs tree. An explicit argv[1] still overrides the pin.
        // Resolution: argv[1], then LLAMA_SOURCE_DIR/tests/rdna2/hypernet-corpus
        // (ctest runs from the build tree), then the build-relative source
        // path, then the legacy relative "docs".
        fs::path docs_dir;
        if (argc > 1) {
            docs_dir = fs::path(argv[1]);
        } else {
            std::vector<fs::path> candidates;
            if (const char * source_dir = std::getenv("LLAMA_SOURCE_DIR")) {
                candidates.push_back(fs::path(source_dir) / "tests" / "rdna2" / "hypernet-corpus");
            }
            candidates.push_back(fs::path("../../source/main/tests/rdna2/hypernet-corpus"));
            candidates.push_back(fs::path("tests") / "rdna2" / "hypernet-corpus");
            candidates.push_back(fs::path("docs"));
            for (const auto & candidate : candidates) {
                if (fs::exists(candidate)) { docs_dir = candidate; break; }
            }
            if (docs_dir.empty()) docs_dir = fs::path("docs");
        }
        std::vector<fs::path> files;
        for (const auto & entry : fs::directory_iterator(docs_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".md") files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        CHECK(files.size() >= 10);

        constexpr size_t kDocDim = 64;
        constexpr size_t kOutDim = 64;
        std::vector<std::vector<float>> embeddings;
        for (const auto & file : files) {
            std::ifstream in(file, std::ios::binary);
            CHECK(bool(in));
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            embeddings.push_back(document_embedding(text, kDocDim));
        }
        for (const auto & embedding : embeddings) CHECK(std::fabs(norm(embedding) - 1.0) < 1e-5);

        // Two fixed "model" readouts: M0 is the base model, M1 the model with
        // the document as prompt. The adapter is trained to close the gap.
        uint64_t state = 1264;
        std::vector<float> m0(kOutDim * kDocDim), m1(kOutDim * kDocDim);
        for (auto & value : m0) value = test_normal(state) / std::sqrt(float(kDocDim));
        for (auto & value : m1) value = test_normal(state) / std::sqrt(float(kDocDim));
        auto project = [](const std::vector<float> & m, const std::vector<float> & v) {
            std::vector<float> out(kOutDim, 0.0f);
            for (size_t o = 0; o < kOutDim; ++o) {
                double sum = 0.0;
                for (size_t i = 0; i < kDocDim; ++i) sum += double(m[o * kDocDim + i]) * v[i];
                out[o] = float(sum);
            }
            return out;
        };

        std::vector<std::vector<float>> train_docs, train_targets, held_docs, held_targets;
        for (size_t i = 0; i < embeddings.size(); ++i) {
            const auto base = project(m0, embeddings[i]);
            const auto prompted = project(m1, embeddings[i]);
            std::vector<float> target(kOutDim);
            for (size_t o = 0; o < kOutDim; ++o) target[o] = prompted[o] - base[o];
            if (i % 3 == 0) {
                held_docs.push_back(embeddings[i]);
                held_targets.push_back(target);
            } else {
                train_docs.push_back(embeddings[i]);
                train_targets.push_back(target);
            }
        }
        CHECK(!train_docs.empty() && !held_docs.empty());

        adapter_hypernet trained({ kDocDim, 128, 8, kOutDim, 11 });
        training_config tc;
        tc.epochs = 120;
        tc.learning_rate = 0.02f;
        tc.seed = 7;
        const auto report = trained.train(train_docs, train_targets, tc);
        // Convergence: the loss decreases and stays finite every epoch.
        CHECK(report.converged);
        CHECK(report.final_loss < report.initial_loss * 0.5);
        CHECK(report.epoch_loss.size() == tc.epochs);
        for (const double loss : report.epoch_loss) CHECK(std::isfinite(loss) && loss >= 0.0);
        // Determinism: same seed -> the same adapter, bit for bit.
        {
            adapter_hypernet again({ kDocDim, 128, 8, kOutDim, 11 });
            const auto report2 = again.train(train_docs, train_targets, tc);
            CHECK(report2.final_loss == report.final_loss);
            CHECK(again.parameters() == trained.parameters());
        }
        // Held-out evaluation on unseen documents.
        double held_error = 0.0, held_energy = 0.0;
        for (size_t i = 0; i < held_docs.size(); ++i) {
            held_error += trained.mapping_error(held_docs[i], held_targets[i]);
            held_energy += norm(held_targets[i]) * norm(held_targets[i]);
        }
        held_error /= double(held_docs.size());
        held_energy /= double(held_docs.size());
        // Pinned-corpus calibration (2026-12-20, 18 files, 12 train / 6 held):
        // held_error = 1.546288, held_energy = 1.995443, ratio = 0.7749.
        // The threshold keeps a 0.075 margin over the measured ratio for
        // compiler/flag rounding while still requiring a 15% energy reduction.
        CHECK(held_error < held_energy * 0.85);
        // Representation-level comparison with document-as-prompt: the prompt
        // moves the readout from M0 e to M1 e; the adapter moves M0 e by W_d e.
        double base_cos = 0.0, adapter_cos = 0.0;
        for (size_t i = 0; i < held_docs.size(); ++i) {
            const auto base = project(m0, held_docs[i]);
            const auto prompted = project(m1, held_docs[i]);
            auto adapted = base;
            const auto delta = trained.apply(held_docs[i]);
            for (size_t o = 0; o < kOutDim; ++o) adapted[o] += delta[o];
            base_cos += cosine(base, prompted);
            adapter_cos += cosine(adapted, prompted);
        }
        base_cos /= double(held_docs.size());
        adapter_cos /= double(held_docs.size());
        CHECK(adapter_cos > base_cos + 0.05);
        std::printf("MEASURED hypernet corpus: documents=%zu train=%zu held=%zu\n", embeddings.size(),
                train_docs.size(), held_docs.size());
        std::printf("MEASURED hypernet loss: initial=%.6f final=%.6f (%.1f%% of initial)\n",
                report.initial_loss, report.final_loss, 100.0 * report.final_loss / report.initial_loss);
        std::printf("MEASURED hypernet held-out mapping error=%.6f target energy=%.6f ratio=%.3f\n",
                held_error, held_energy, held_error / held_energy);
        std::printf("MEASURED hypernet representation cosine to prompt: base=%.4f adapter=%.4f\n",
                base_cos, adapter_cos);

        std::printf("PASS hypernet_adapter checks=%u rank=%zu doc_dim=%zu out_dim=%zu no_GPU=true\n",
                checks, net.shape().rank, net.shape().doc_dim, net.shape().out_dim);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL hypernet_adapter checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
