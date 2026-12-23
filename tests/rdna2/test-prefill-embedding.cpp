// 1153 - prefill-derived embedding store and hybrid retrieval.
//
// Model-free: a real temporary archive, real SQLite rows, exact vectors. It
// proves the storage roundtrip, space isolation, the dense/lexical blend and
// the LRU cap without any inference.
#include "server-memory-archive.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("prefill embedding assertion failed"); } } while (0)

static std::vector<float> unit(std::initializer_list<float> values) {
    std::vector<float> out(values);
    double norm = 0.0;
    for (float v : out) norm += (double) v * v;
    norm = std::sqrt(norm);
    CHECK(norm > 0.0);
    for (float & v : out) v = (float) (v / norm);
    return out;
}

static double dot(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double out = 0.0;
    for (size_t i = 0; i < a.size(); ++i) out += (double) a[i] * b[i];
    return out;
}

int main() {
    const auto cwd = fs::current_path();
    const auto root = cwd / ("prefill-embedding-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        CHECK(fs::create_directory(root));
        const server_memory_archive::identity id{"profile-emb", "conversation-emb", "main"};
        server_memory_archive::archive archive(root, 64ull * 1024ull * 1024ull, 0);
        std::string error;
        std::string source1;
        std::string source2;
        CHECK(archive.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", "the secret color is violet"}}, source1, error));
        CHECK(error.empty());
        CHECK(archive.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", "an unrelated sentence"}}, source2, error));
        CHECK(error.empty());

        const auto vec_a = unit({1.0f, 0.0f, 0.0f, 0.0f});
        const auto vec_b = unit({0.0f, 1.0f, 0.0f, 0.0f});
        server_memory_archive::source_embedding record;
        record.space_id = "space-A";
        record.dim = 4;
        record.dtype = 1; // f16
        record.n_tokens = 12;
        record.values = vec_a;
        record.source_id = source1;
        CHECK(archive.put_source_embedding(id, "main", record, 1024 * 1024, error));
        CHECK(error.empty());
        record.source_id = source2;
        record.values = vec_b;
        CHECK(archive.put_source_embedding(id, "main", record, 1024 * 1024, error));
        CHECK(error.empty());

        // Roundtrip through the f16 blob.
        server_memory_archive::source_embedding got;
        CHECK(archive.get_source_embedding(id, "main", "space-A", source1, got, error));
        CHECK(error.empty());
        CHECK(got.dim == 4);
        CHECK(got.dtype == 1);
        CHECK(got.n_tokens == 12);
        CHECK(std::fabs(dot(got.values, vec_a) - 1.0) < 0.01);

        // Dense ranking: the exact vector wins and both are found.
        auto matches = archive.search_source_embeddings(id, "space-A", vec_a, 4, 64, error);
        CHECK(error.empty());
        CHECK(matches.size() == 2);
        CHECK(matches[0].source_id == source1);
        CHECK(matches[0].score > matches[1].score);

        // Space isolation: a different space is a miss, never a mixed hit.
        auto foreign = archive.search_source_embeddings(id, "space-B", vec_a, 4, 64, error);
        CHECK(foreign.empty());

        // Hybrid: a query with no lexical match still returns the dense hit.
        auto hybrid = archive.search_hybrid(id, "main", "zzz-no-such-token", vec_a, "space-A",
                {}, 4, 1.0, false, 0, error);
        CHECK(error.empty());
        bool dense_found = false;
        for (const auto & hit : hybrid) if (hit.source_id == source1) dense_found = true;
        CHECK(dense_found);

        // Hybrid with alpha 0 is pure lexical and still returns the FTS hit.
        auto lexical = archive.search_hybrid(id, "main", "violet", {}, "", {}, 4, 0.0, false, 0, error);
        CHECK(error.empty());
        bool lexical_found = false;
        for (const auto & hit : lexical) if (hit.source_id == source1) lexical_found = true;
        CHECK(lexical_found);

        // Status is conversation-scoped.
        auto status = archive.source_embedding_status(id, "space-A", error);
        CHECK(status.value("vectors", 0) == 2);
        CHECK(status.value("sources", 0) == 2);
        CHECK(status.value("bytes", 0) > 0);

        // LRU cap: room for one f16 vector evicts down to one row.
        record.source_id = source2;
        record.values = vec_b;
        CHECK(archive.put_source_embedding(id, "main", record, 8, error));
        CHECK(error.empty());
        status = archive.source_embedding_status(id, "space-A", error);
        CHECK(status.value("vectors", 0) == 1);

        // Clearing is space-scoped.
        CHECK(archive.clear_source_embeddings(id, "main", "space-A", error) == 1);
        status = archive.source_embedding_status(id, "space-A", error);
        CHECK(status.value("vectors", 0) == 0);

        // --- ANN prefilter -------------------------------------------------
        // The SimHash sketch is deterministic, and identical vectors share it.
        const auto ann_query = unit({0.8f, 0.1f, 0.05f, 0.05f});
        CHECK(server_memory_archive::archive::embedding_simhash(ann_query) ==
                server_memory_archive::archive::embedding_simhash(ann_query));
        CHECK(server_memory_archive::archive::embedding_simhash(ann_query) !=
                server_memory_archive::archive::embedding_simhash(unit({0.05f, 0.05f, 0.1f, 0.8f})));
        std::vector<std::string> ann_sources;
        for (int i = 0; i < 6; ++i) {
            std::string source;
            CHECK(archive.append_event(id, "main", "user", "message", "success",
                    json{{"role", "user"}, {"content", "ann record " + std::to_string(i)}}, source, error));
            ann_sources.push_back(source);
            server_memory_archive::source_embedding ann_record;
            ann_record.space_id = "space-ann";
            ann_record.dim = 4;
            ann_record.dtype = 0;
            ann_record.n_tokens = 8;
            ann_record.values = ann_query; // identical direction: one sketch bucket
            ann_record.source_id = source;
            CHECK(archive.put_source_embedding(id, "main", ann_record, 1024 * 1024, error));
        }
        const auto ann_hits = archive.search_source_embeddings(id, "space-ann", ann_query, 1, 64, error);
        CHECK(error.empty());
        CHECK(ann_hits.size() == 1);
        CHECK(std::find(ann_sources.begin(), ann_sources.end(), ann_hits[0].source_id) != ann_sources.end());

        // --- Labeled fallback backfill -------------------------------------
        std::string cold_source;
        CHECK(archive.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", "the quasar calibration note mentions mirror optics"}},
                cold_source, error));
        CHECK(error.empty());
        const auto cold_hits = archive.search_hybrid(id, "main", "quasar calibration", {}, "",
                {}, 4, 0.6, true, 1024 * 1024, error);
        CHECK(error.empty());
        bool fallback_found = false;
        for (const auto & hit : cold_hits) {
            if (hit.source_id == cold_source && hit.rank_source == "fallback_cpu") fallback_found = true;
        }
        CHECK(fallback_found);
        server_memory_archive::source_embedding fallback_stored;
        CHECK(archive.get_source_embedding(id, "main", "fallback-cpu-trigram-v1", cold_source,
                fallback_stored, error));
        CHECK(fallback_stored.dim == 256);
        // The fallback is labeled: it is never visible in a primary space.
        error.clear();
        CHECK(!archive.get_source_embedding(id, "main", "space-A", cold_source, fallback_stored, error));
        CHECK(error.empty());

        // --- Real-model backfill space (1153 + 1211) -----------------------
        // A caller-supplied embedder replaces the trigram baseline for backfill
        // but keeps its own labeled space; the trigram baseline stays intact.
        {
            std::string model_source;
            CHECK(archive.append_event(id, "main", "user", "message", "success",
                    json{{"role", "user"}, {"content", "the pulsar timing note mentions a hydrogen maser"}},
                    model_source, error));
            CHECK(error.empty());
            server_memory_archive::archive::hybrid_backfill backfill;
            backfill.space_id = "cpu-embed:test-model-v1";
            backfill.embed = [](const std::string & text, std::vector<float> & out) {
                out.assign(4, 0.0f);
                const bool instrument = text.find("pulsar") != std::string::npos ||
                        text.find("maser") != std::string::npos ||
                        text.find("hydrogen") != std::string::npos ||
                        text.find("timing") != std::string::npos;
                out[instrument ? 0 : 1] = 1.0f;
                return true;
            };
            const auto model_hits = archive.search_hybrid(id, "main", "pulsar maser", {}, "", {},
                    4, 0.6, true, 1024 * 1024, error, backfill);
            CHECK(error.empty());
            bool cpu_backfill_found = false;
            for (const auto & hit : model_hits) {
                if (hit.source_id == model_source && hit.rank_source == "cpu_backfill") cpu_backfill_found = true;
            }
            CHECK(cpu_backfill_found);
            server_memory_archive::source_embedding stored;
            CHECK(archive.get_source_embedding(id, "main", "cpu-embed:test-model-v1", model_source, stored, error));
            CHECK(stored.dim == 4);
            // The two backfill spaces never mix.
            error.clear();
            CHECK(!archive.get_source_embedding(id, "main", "fallback-cpu-trigram-v1", model_source, stored, error));
            CHECK(error.empty());
        }

        // --- Synthetic retrieval quality (ranking mechanics) ----------------
        // Concept vectors model semantics deterministically: this measures the
        // blend and the index, not the model's embedding quality.
        {
            const std::vector<std::string> facts = {
                "orbital launch window is tuesday at dawn",
                "meeting room reservation code is cedar",
                "the backup tape lives in vault seven",
                "herbal tea blend uses chamomile",
                "the telescope mount needs a counterweight",
                "invoice reconciliation closes on friday",
            };
            const std::vector<std::string> queries = {
                "when do we fly", "where do we meet", "where is the copy",
                "what do we drink", "what does the stargazer need", "when is the money check",
            };
            const std::string quality_space = "space-quality";
            std::vector<std::string> fact_sources;
            for (size_t i = 0; i < facts.size(); ++i) {
                std::string source;
                CHECK(archive.append_event(id, "main", "user", "message", "success",
                        json{{"role", "user"}, {"content", facts[i]}}, source, error));
                fact_sources.push_back(source);
                std::vector<float> fact_vec(8, 0.0f);
                fact_vec[i] = 1.0f;
                fact_vec[(i + 3) % 8] = 0.15f;
                server_memory_archive::source_embedding quality_record;
                quality_record.space_id = quality_space;
                quality_record.dim = 8;
                quality_record.dtype = 0;
                quality_record.n_tokens = 8;
                quality_record.values = fact_vec;
                quality_record.source_id = source;
                CHECK(archive.put_source_embedding(id, "main", quality_record, 1024 * 1024, error));
            }
            size_t fts_recall = 0;
            size_t hybrid_recall = 0;
            size_t dense_recall = 0;
            for (size_t i = 0; i < queries.size(); ++i) {
                std::vector<float> query_vec(8, 0.0f);
                query_vec[i] = 1.0f;
                query_vec[(i + 5) % 8] = 0.1f;
                const auto lexical = archive.search(id, "main", queries[i], {}, 4, error);
                for (const auto & hit : lexical) if (hit.source_id == fact_sources[i]) ++fts_recall;
                const auto blended = archive.search_hybrid(id, "main", queries[i], query_vec, quality_space,
                        {}, 4, 0.6, false, 0, error);
                for (const auto & hit : blended) if (hit.source_id == fact_sources[i]) ++hybrid_recall;
                const auto dense = archive.search_source_embeddings(id, quality_space, query_vec, 1, 64, error);
                if (!dense.empty() && dense[0].source_id == fact_sources[i]) ++dense_recall;
            }
            std::printf("quality recall@4 (synthetic): fts=%zu/%zu hybrid=%zu/%zu dense@1=%zu/%zu\n",
                    fts_recall, queries.size(), hybrid_recall, queries.size(), dense_recall, queries.size());
            CHECK(hybrid_recall >= fts_recall);
            CHECK(dense_recall == queries.size());
        }

        std::printf("PASS prefill_embedding checks=%u no_GPU=true\n", checks);
        fs::remove_all(root);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL prefill_embedding checks=%u: %s\n", checks, e.what());
        std::error_code ignored;
        fs::remove_all(root, ignored);
        return 1;
    }
}
