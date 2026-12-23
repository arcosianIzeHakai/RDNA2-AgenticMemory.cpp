// 1211 - archive retrieval through the real CPU embedding model and reranker.
//
// Part A is deterministic: stub embedder/reranker models prove the labeled
// space, the incremental branch indexing, the dense/lexical merge, the
// reranker stage and the explicitly named lexical baseline.
//
// Part B is the measurement: a fixed probe set (record -> paraphrase query)
// compares BM25 (lexical baseline), the real bge-small-en-v1.5 dense ranking
// and the real jina reranker. It runs only when the GGUFs are present.
#include "server-cpu-models.h"
#include "server-embedding-retrieval.h"
#include "server-memory-archive.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("cpu embedding retrieval assertion failed"); } } while (0)

static void set_env(const char * name, const std::string & value) {
#if defined(_WIN32)
    if (_putenv_s(name, value.c_str()) != 0) throw std::runtime_error("failed setting test environment");
#else
    if (setenv(name, value.c_str(), 1) != 0) throw std::runtime_error("failed setting test environment");
#endif
}

static std::vector<float> unit(std::vector<float> values) {
    double norm = 0.0;
    for (float v : values) norm += (double) v * v;
    if (!(norm > 0.0)) return values;
    norm = std::sqrt(norm);
    for (float & v : values) v = (float) (v / norm);
    return values;
}

// Deterministic concept embedding: two concepts, everything else is a third.
static bool stub_embed(const std::string & text, std::vector<float> & out) {
    if (text.find("telescope") != std::string::npos || text.find("quasar") != std::string::npos) {
        out = unit({1.0f, 0.0f, 0.0f});
    } else if (text.find("violet") != std::string::npos || text.find("color") != std::string::npos) {
        out = unit({0.0f, 1.0f, 0.0f});
    } else {
        out = unit({0.0f, 0.0f, 1.0f});
    }
    return true;
}

static bool stub_rerank(const std::string &, const std::vector<std::string> & documents,
        std::vector<float> & scores) {
    scores.clear();
    for (const auto & doc : documents) {
        scores.push_back(doc.find("telescope") != std::string::npos ? 0.9f : 0.1f);
    }
    return true;
}

static std::string append(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & text) {
    std::string source;
    std::string error;
    if (!archive.append_event(id, "main", "user", "message", "success",
            json{{"role", "user"}, {"content", text}}, source, error) || !error.empty()) {
        throw std::runtime_error("could not append fixture record: " + error);
    }
    return source;
}

static bool contains_source(const std::vector<server_memory_archive::search_hit> & hits,
        const std::string & source_id, size_t k) {
    for (size_t i = 0; i < hits.size() && i < k; ++i) {
        if (hits[i].source_id == source_id) return true;
    }
    return false;
}

int main() {
    const auto cwd = fs::current_path();
    const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto root = cwd / ("cpu-embedding-retrieval-fixture-" + stamp);
    const auto probe_root = cwd / ("cpu-embedding-probe-fixture-" + stamp);
    try {
        CHECK(fs::create_directory(root));

        // ---- Part A: deterministic mechanics ------------------------------
        {
            const server_memory_archive::identity id{"profile-a", "conversation-a", "main"};
            server_memory_archive::archive archive(root, 64ull * 1024ull * 1024ull, 0);
            const std::string violet = append(archive, id, "the secret color is violet");
            const std::string quasar = append(archive, id, "the quasar calibration note mentions mirror optics");
            append(archive, id, "a plain unrelated sentence");

            server_embedding_retrieval::model_binding models;
            models.embed = stub_embed;
            models.rerank = stub_rerank;
            models.embedding_model_id = "stub-embed-v1";
            models.reranker_model_id = "stub-rerank-v1";
            server_embedding_retrieval::options opts;
            opts.index_branch_sources = 16;
            server_embedding_retrieval::receipt receipt;
            // No keyword overlap with "quasar ..." beyond "telescope" absent:
            // the FTS list is empty, so the hit must come from the branch index.
            auto hits = server_embedding_retrieval::search(archive, id, "main", "telescope",
                    {}, 4, models, opts, receipt);
            CHECK(receipt.mode == "semantic");
            CHECK(receipt.embedding_space == "cpu-embed:stub-embed-v1");
            CHECK(receipt.documents_indexed >= 3);
            CHECK(receipt.dense_hits >= 1);
            CHECK(contains_source(hits, quasar, 4));
            CHECK(!contains_source(hits, violet, 4));
            bool rerank_labeled = false;
            for (const auto & hit : hits) {
                if (hit.rank_source.find("+rerank") != std::string::npos) rerank_labeled = true;
            }
            CHECK(receipt.rerank_applied);
            CHECK(rerank_labeled);
            CHECK(hits.front().source_id == quasar);

            // Second search reuses the persisted vectors: nothing re-indexed.
            server_embedding_retrieval::receipt again;
            server_embedding_retrieval::search(archive, id, "main", "telescope", {}, 4, models, opts, again);
            CHECK(again.documents_indexed == 0);

            // Without a model the result is the explicitly named baseline.
            server_embedding_retrieval::model_binding none;
            server_embedding_retrieval::receipt baseline;
            auto lexical = server_embedding_retrieval::search(archive, id, "main", "violet", {}, 4,
                    none, opts, baseline);
            CHECK(baseline.mode == "lexical_baseline");
            CHECK(!lexical.empty());
            for (const auto & hit : lexical) CHECK(hit.rank_source == "lexical_baseline");
        }

        // ---- Part A2: CPU helper slot control (model-free) ----------------
        {
            server_cpu_models::CpuModelWorkers workers;
            std::string error;

            // Every control call rejects an unknown slot.
            CHECK(!workers.configure("bogus", root.u8string(), &error));
            CHECK(error.find("slot") != std::string::npos);
            error.clear();
            CHECK(!workers.load("bogus", &error));
            CHECK(error.find("slot") != std::string::npos);
            CHECK(!workers.unload("bogus"));

            // configure rejects a missing file and leaves the slot untouched.
            const auto missing = root / "does-not-exist.gguf";
            const std::string embed_before = workers.status()["embedding"]["path"].get<std::string>();
            const char * old_models = std::getenv("LLAMA_RUNTIME_MODELS_DIR");
            const std::string models_before = old_models ? old_models : std::string();
            set_env("LLAMA_RUNTIME_MODELS_DIR", root.u8string());
            error.clear();
            CHECK(!workers.configure("embed", missing.u8string(), &error));
            CHECK(error.find("not found") != std::string::npos);
            set_env("LLAMA_RUNTIME_MODELS_DIR", models_before);
            CHECK(workers.status()["embedding"]["path"].get<std::string>() == embed_before);

            // A directory is not a model file either.
            error.clear();
            CHECK(!workers.configure("rank", root.u8string(), &error));
            CHECK(!error.empty());

            // Unloading a never-loaded slot succeeds and leaves it unloaded.
            CHECK(workers.unload("reason"));
            CHECK(!workers.status()["small_reasoning"]["loaded"].get<bool>());

            // available_models: recursive *.gguf only, sorted by path, {path, bytes}.
            const auto models_fixture = root / "models";
            CHECK(fs::create_directories(models_fixture / "nested"));
            {
                std::ofstream(models_fixture / "b.gguf", std::ios::binary) << "12345";
                std::ofstream(models_fixture / "nested" / "a.gguf", std::ios::binary) << "123";
                std::ofstream(models_fixture / "notes.txt", std::ios::binary) << "not a model";
            }
            const char * old_models_dir = std::getenv("LLAMA_RUNTIME_MODELS_DIR");
            const std::string saved_models_dir = old_models_dir ? old_models_dir : std::string();
            set_env("LLAMA_RUNTIME_MODELS_DIR", models_fixture.u8string());
            const auto available = workers.available_models();
            set_env("LLAMA_RUNTIME_MODELS_DIR", saved_models_dir);
            CHECK(available.is_array());
            CHECK(available.size() == 2);
            CHECK(available[0]["path"].get<std::string>() == (models_fixture / "b.gguf").u8string());
            CHECK(available[0]["bytes"].get<std::uintmax_t>() == 5);
            CHECK(available[1]["path"].get<std::string>() == (models_fixture / "nested" / "a.gguf").u8string());
            CHECK(available[1]["bytes"].get<std::uintmax_t>() == 3);

            // The listing is capped at 500 even when more models exist.
            const auto cap_fixture = root / "models-cap";
            CHECK(fs::create_directories(cap_fixture));
            for (int i = 0; i < 505; ++i) {
                char name[32];
                std::snprintf(name, sizeof(name), "m%03d.gguf", i);
                std::ofstream(cap_fixture / name, std::ios::binary) << "x";
            }
            set_env("LLAMA_RUNTIME_MODELS_DIR", cap_fixture.u8string());
            const auto capped = workers.available_models();
            set_env("LLAMA_RUNTIME_MODELS_DIR", saved_models_dir);
            CHECK(capped.size() == 500);
            CHECK(capped.front()["path"].get<std::string>() == (cap_fixture / "m000.gguf").u8string());
            CHECK(capped.back()["path"].get<std::string>() == (cap_fixture / "m499.gguf").u8string());

            // A slot configured to an existing non-model file reports the load
            // failure cleanly, stays unloaded, and unload resets its error.
            // configure() only accepts .gguf files inside the models directory.
            const auto not_a_model = root / "not-a-model.gguf";
            { std::ofstream(not_a_model, std::ios::binary) << "not a gguf"; }
            const auto outside_model = root.parent_path() / "outside-model.gguf";
            { std::ofstream(outside_model, std::ios::binary) << "x"; }
            set_env("LLAMA_RUNTIME_MODELS_DIR", root.u8string());
            error.clear();
            CHECK(!workers.configure("embed", outside_model.u8string(), &error));
            CHECK(!error.empty());
            error.clear();
            CHECK(!workers.configure("embed", (root / "not-a-model.txt").u8string(), &error));
            CHECK(!error.empty());
            error.clear();
            CHECK(workers.configure("embed", not_a_model.u8string(), &error));
            auto embed_status = workers.status()["embedding"];
            CHECK(embed_status["configured"].get<bool>());
            CHECK(embed_status["model"].get<std::string>() == "not-a-model");
            CHECK(!embed_status["loaded"].get<bool>());
            error.clear();
            CHECK(!workers.load("embed", &error));
            CHECK(!error.empty());
            CHECK(!workers.status()["embedding"]["loaded"].get<bool>());
            CHECK(workers.unload("embed"));
            CHECK(workers.status()["embedding"]["last_error"].get<std::string>().empty());
            set_env("LLAMA_RUNTIME_MODELS_DIR", saved_models_dir);
        }

        // ---- Part B: fixed probe set with the real CPU models -------------
        const char * embed_file = std::getenv("LLAMA_RUNTIME_EMBED_MODEL");
        const char * rerank_file = std::getenv("LLAMA_RUNTIME_RERANK_MODEL");
        const char * models_dir = std::getenv("LLAMA_RUNTIME_MODELS_DIR");
#ifdef _WIN32
        const fs::path default_dir = "D:/models";
#else
        const fs::path default_dir = "models";
#endif
        const fs::path embed_path = embed_file ? fs::path(embed_file)
                : (models_dir ? fs::path(models_dir) : default_dir) / "bge-small-en-v1.5-q4_k_m.gguf";
        const fs::path rerank_path = rerank_file ? fs::path(rerank_file)
                : (models_dir ? fs::path(models_dir) : default_dir) / "jina-reranker-v1-tiny-en-Q4_K_M.gguf";

        // ---- Part B0: real slot lifecycle when a helper model is present --
        if (fs::is_regular_file(embed_path)) {
            server_cpu_models::CpuModelWorkers workers;
            std::string error;
            CHECK(workers.configure("embed", embed_path.u8string(), &error));
            CHECK(workers.status()["embedding"]["configured"].get<bool>());
            CHECK(!workers.status()["embedding"]["loaded"].get<bool>());
            CHECK(workers.load("embed", &error));
            auto loaded = workers.status()["embedding"];
            CHECK(loaded["loaded"].get<bool>());
            CHECK(loaded["context"].get<uint32_t>() > 0);
            std::vector<float> vector;
            CHECK(workers.embed("the telescope points at the quasar", vector, &error));
            CHECK(!vector.empty());
            // configure on a live slot unloads it first, then re-identifies it.
            CHECK(workers.configure("embed", embed_path.u8string(), &error));
            CHECK(!workers.status()["embedding"]["loaded"].get<bool>());
            CHECK(workers.unload("embed"));
            CHECK(!workers.status()["embedding"]["loaded"].get<bool>());
            std::printf("PASS cpu model slot lifecycle (embed)\n");
        } else {
            std::printf("SKIP cpu model slot lifecycle: %s not present\n", embed_path.u8string().c_str());
        }

        if (!fs::is_regular_file(embed_path) || !fs::is_regular_file(rerank_path)) {
            std::printf("SKIP probe measurement: CPU models not present (%s)\n", embed_path.u8string().c_str());
        } else {
            CHECK(fs::create_directory(probe_root));
            const server_memory_archive::identity id{"profile-probe", "conversation-probe", "main"};
            server_memory_archive::archive archive(probe_root, 64ull * 1024ull * 1024ull, 0);
            const std::vector<std::pair<std::string, std::string>> probes = {
                {"The deployment credential rotates every ninety days.",
                 "how often is the release key changed"},
                {"The staging database listens on port 55432.",
                 "which port does the test server use"},
                {"Mira owns the incident review process.",
                 "who handles postmortems"},
                {"The backup tapes live in vault seven.",
                 "where are the archives stored"},
                {"Invoice reconciliation closes on Friday.",
                 "when does accounting finish"},
                {"The telescope mount needs a counterweight.",
                 "what does the astronomy rig require"},
                {"Chamomile is the base of the herbal tea blend.",
                 "what is in the calming drink"},
                {"The latency regression came from a lock convoy in the SSD writer.",
                 "why did requests get slower"},
                {"Customer refunds above five hundred dollars need a second approver.",
                 "who must sign off on large paybacks"},
                {"The Qwen preset uses a 262144 token context with q8 KV cache.",
                 "what settings does the big model run with"},
            };
            std::vector<std::string> sources;
            for (const auto & probe : probes) sources.push_back(append(archive, id, probe.first));

            server_cpu_models::CpuModelWorkers cpu;
            server_embedding_retrieval::model_binding models;
            models.embed = [&cpu](const std::string & text, std::vector<float> & out) {
                return cpu.embed(text, out, nullptr);
            };
            models.rerank = [&cpu](const std::string & query, const std::vector<std::string> & documents,
                    std::vector<float> & scores) {
                return cpu.rerank(query, documents, scores, nullptr);
            };
            models.embedding_model_id = cpu.embedding_model_id();
            models.reranker_model_id = "jina-reranker-v1-tiny-en-Q4_K_M";
            server_embedding_retrieval::options opts;
            opts.index_branch_sources = 64;
            opts.rerank_top_n = 4;

            size_t fts1 = 0, fts3 = 0, sem1 = 0, sem3 = 0, rerank1 = 0;
            std::printf("%-3s %-6s %-6s %-6s %-6s %-7s %s\n", "#", "fts@1", "fts@3", "sem@1", "sem@3", "rr@1", "query");
            for (size_t i = 0; i < probes.size(); ++i) {
                std::string error;
                const auto lexical = archive.search(id, "main", probes[i].second, {}, 4, error);
                server_embedding_retrieval::receipt receipt;
                const auto semantic = server_embedding_retrieval::search(archive, id, "main",
                        probes[i].second, {}, 4, models, opts, receipt);
                if (!receipt.error.empty()) {
                    std::printf("    retrieval receipt error: %s\n", receipt.error.c_str());
                }
                CHECK(receipt.rerank_applied);
                const bool f1 = contains_source(lexical, sources[i], 1);
                const bool f3 = contains_source(lexical, sources[i], 3);
                const bool s1 = contains_source(semantic, sources[i], 1);
                const bool s3 = contains_source(semantic, sources[i], 3);
                const bool r1 = semantic.size() > 0 && semantic[0].source_id == sources[i];
                fts1 += f1; fts3 += f3; sem1 += s1; sem3 += s3; rerank1 += r1;
                std::printf("%-3zu %-6d %-6d %-6d %-6d %-7d %s\n", i + 1, (int) f1, (int) f3,
                        (int) s1, (int) s3, (int) r1, probes[i].second.c_str());
            }
            const size_t n = probes.size();
            std::printf("probe totals n=%zu fts@1=%zu fts@3=%zu sem@1=%zu sem@3=%zu rerank@1=%zu\n",
                    n, fts1, fts3, sem1, sem3, rerank1);
            // The real model must not be worse than the lexical baseline on
            // this fixed set; the printed table carries the actual numbers.
            CHECK(sem3 >= fts3);
            CHECK(sem1 >= fts1);
        }

        std::printf("PASS cpu_embedding_retrieval checks=%u no_GPU=true\n", checks);
        std::error_code ignored;
        fs::remove_all(root, ignored);
        fs::remove_all(probe_root, ignored);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL cpu_embedding_retrieval checks=%u: %s\n", checks, e.what());
        std::error_code ignored;
        fs::remove_all(root, ignored);
        fs::remove_all(probe_root, ignored);
        return 1;
    }
}
