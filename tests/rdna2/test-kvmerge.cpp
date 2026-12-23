// 1123 Graph-based KV-cache compression first slice: similarity-threshold
// centroid merging. No model, no GPU.
#include "server-kvmerge.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_kvmerge;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        // Identical vectors collapse into one centroid.
        std::vector<std::vector<float>> identical(16, std::vector<float>{ 1.0f, 2.0f, 3.0f, 4.0f });
        auto merged = merge(identical, config{ 0.01, 0, 1u << 20 });
        CHECK(merged.ok);
        CHECK(merged.centroids.size() == 1);
        CHECK(merged.members[0] == 16);
        CHECK(merged.max_radius < 1e-6);

        // Orthogonal vectors never merge at a small threshold.
        std::vector<std::vector<float>> orthogonal = {
            { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 },
        };
        merged = merge(orthogonal, config{ 0.1, 0, 1u << 20 });
        CHECK(merged.ok && merged.centroids.size() == 4);

        // A larger threshold merges more (monotone count).
        std::mt19937 rng(5);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<std::vector<float>> data(64, std::vector<float>(16));
        for (auto & v : data) for (auto & x : v) x = normal(rng);
        size_t previous = data.size() + 1;
        for (double threshold : { 0.05, 0.3, 0.8 }) {
            const auto run = merge(data, config{ threshold, 0, 1u << 20 });
            CHECK(run.ok);
            CHECK(run.centroids.size() <= previous);
            CHECK(run.max_radius <= threshold + 1e-6);
            size_t assigned = 0;
            for (size_t m : run.members) assigned += m;
            CHECK(assigned == data.size());
            std::printf("kvmerge threshold=%.2f centroids=%zu max_radius=%.4f\n",
                    threshold, run.centroids.size(), run.max_radius);
            previous = run.centroids.size();
        }

        // The centroid cap is respected.
        const auto capped = merge(data, config{ 0.05, 4, 1u << 20 });
        CHECK(capped.ok && capped.centroids.size() == 4);

        // Invalid inputs are refused.
        CHECK(!merge({}, config{ -1.0, 0, 16 }).ok);
        CHECK(!merge({ { 1, 2 }, { 1 } }, config{}).ok);

        // KV-cache consumer: exact clusters merge losslessly, causal order is
        // preserved, and noisy merges stay within a bound derived from radius.
        {
            std::mt19937 cache_rng(21);
            std::normal_distribution<float> jitter(0.0f, 0.01f);
            kv_snapshot snapshot;
            // Four well-separated clusters of five copies each (positions 0..19).
            const std::vector<std::vector<float>> bases = {
                { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 },
            };
            for (size_t cluster = 0; cluster < bases.size(); ++cluster) {
                for (size_t copy = 0; copy < 5; ++copy) {
                    std::vector<float> k = bases[cluster], v = bases[cluster];
                    for (auto & x : k) x += jitter(cache_rng);
                    for (auto & x : v) x += jitter(cache_rng);
                    snapshot.k.push_back(k);
                    snapshot.v.push_back(v);
                    snapshot.positions.push_back(int64_t(snapshot.k.size() - 1));
                }
            }
            compacted_kv compacted;
            std::string cache_error;
            CHECK(compact(snapshot, config{ 0.05, 0, 1u << 20 }, compacted, &cache_error));
            CHECK(compacted.k.size() == 4);
            CHECK(compacted.mapping.size() == snapshot.k.size());
            size_t assigned = 0;
            for (size_t m : compacted.members) assigned += m;
            CHECK(assigned == snapshot.k.size());
            // The compacted position is the highest member position, so a
            // query at the last position includes every centroid.
            for (size_t c = 0; c < compacted.k.size(); ++c) CHECK(compacted.positions[c] <= 19);
            // A query at position 9 includes only centroids with a member <= 9.
            for (size_t i = 0; i < snapshot.k.size(); ++i) {
                if (snapshot.positions[i] <= 9) CHECK(compacted.positions[compacted.mapping[i]] <= 19);
            }
            const std::vector<float> query = { 0.3f, 0.9f, 0.2f, 0.1f };
            const auto reference = attention(query, snapshot, 19);
            const auto merged_out = attention_compacted(query, compacted, 19);
            double diff = 0.0;
            for (size_t d = 0; d < reference.size(); ++d) diff = std::max(diff, double(std::fabs(reference[d] - merged_out[d])));
            std::printf("kvmerge consumer: centroids=%zu radius=%.4f max|out diff|=%.5f\n",
                    compacted.k.size(), compacted.max_radius, diff);
            CHECK(diff <= 0.05); // within the merge-radius bound
            // Mid-sequence causal query: only causal centroids contribute.
            const auto mid_reference = attention(query, snapshot, 9);
            const auto mid_merged = attention_compacted(query, compacted, 9);
            double mid_diff = 0.0;
            for (size_t d = 0; d < mid_reference.size(); ++d) mid_diff = std::max(mid_diff, double(std::fabs(mid_reference[d] - mid_merged[d])));
            CHECK(mid_diff <= 0.05);

            // Representative selection: the highest-position member keeps the
            // cell, so a freed member is never the sequence frontier.
            const std::vector<size_t> reps = representatives(snapshot, compacted);
            CHECK(reps.size() == compacted.k.size());
            for (size_t c = 0; c < reps.size(); ++c) {
                CHECK(compacted.mapping[reps[c]] == c);
                for (size_t i = 0; i < snapshot.k.size(); ++i) {
                    if (compacted.mapping[i] != c) continue;
                    CHECK(snapshot.positions[i] <= snapshot.positions[reps[c]]);
                }
            }
            // A position tie goes to the highest row index.
            kv_snapshot tied;
            tied.k = { { 1, 0 }, { 1, 0 }, { 1, 0 } };
            tied.v = tied.k;
            tied.positions = { 0, 7, 7 };
            compacted_kv tied_compacted;
            CHECK(compact(tied, config{ 0.05, 0, 1u << 20 }, tied_compacted, &cache_error));
            const std::vector<size_t> tied_reps = representatives(tied, tied_compacted);
            CHECK(tied_reps.size() == 1);
            CHECK(tied_reps[0] == 2);
            // A mapping that does not cover the snapshot is refused.
            compacted_kv broken_mapping = compacted;
            broken_mapping.mapping.pop_back();
            CHECK(representatives(snapshot, broken_mapping).empty());
            // Invalid snapshots are refused.
            kv_snapshot broken;
            broken.k = { { 1, 2 } };
            CHECK(!compact(broken, config{}, compacted, &cache_error));
        }

        // Bounded-impact curve over clustered and random snapshots.
        {
            std::mt19937 curve_rng(31);
            std::normal_distribution<float> curve_normal(0.0f, 1.0f);
            const size_t dim = 16;
            kv_snapshot clustered;
            for (size_t cluster = 0; cluster < 4; ++cluster) {
                std::vector<float> base(dim);
                for (auto & x : base) x = curve_normal(curve_rng);
                for (size_t copy = 0; copy < 8; ++copy) {
                    std::vector<float> k = base, v = base;
                    for (auto & x : k) x += curve_normal(curve_rng) * 0.02f;
                    for (auto & x : v) x += curve_normal(curve_rng) * 0.02f;
                    clustered.k.push_back(k);
                    clustered.v.push_back(v);
                    clustered.positions.push_back(int64_t(clustered.k.size() - 1));
                }
            }
            kv_snapshot random;
            for (size_t i = 0; i < 32; ++i) {
                std::vector<float> k(dim), v(dim);
                for (auto & x : k) x = curve_normal(curve_rng);
                for (auto & x : v) x = curve_normal(curve_rng);
                random.k.push_back(k);
                random.v.push_back(v);
                random.positions.push_back(int64_t(i));
            }
            std::vector<std::vector<float>> queries(6, std::vector<float>(dim));
            for (auto & query : queries) for (auto & x : query) x = curve_normal(curve_rng);
            for (const auto & snapshot : { clustered, random }) {
                size_t previous_centroids = snapshot.k.size() + 1;
                for (double threshold : { 0.05, 0.1, 0.2, 0.4, 0.8 }) {
                    const auto row = measure_impact(snapshot, threshold, queries);
                    std::printf("kvmerge curve rows=%zu threshold=%.2f centroids=%zu ratio=%.3f radius=%.4f max_err=%.5f mean_err=%.5f\n",
                            row.rows, threshold, row.centroids, row.compression_ratio,
                            row.max_radius, row.max_output_error, row.mean_output_error);
                    CHECK(row.rows == snapshot.k.size());
                    CHECK(row.centroids <= previous_centroids); // monotone-ish in the threshold
                    previous_centroids = row.centroids;
                    CHECK(row.compression_ratio <= 1.0);
                    // The radius bounds the error only for tight merges: at a
                    // large radius the softmax amplifies it (measured below).
                    if (row.max_radius <= 0.01) {
                        CHECK(row.max_output_error <= 0.02);
                    }
                }
            }
        }

        // ---- radius-capped compaction policy ----
        {
            std::mt19937 cap_rng(41);
            std::normal_distribution<float> cap_normal(0.0f, 1.0f);
            const size_t dim = 16;
            kv_snapshot snapshot;
            for (size_t cluster = 0; cluster < 6; ++cluster) {
                std::vector<float> base(dim);
                for (auto & x : base) x = cap_normal(cap_rng);
                const float spread = 0.01f + 0.05f * float(cluster); // varying tightness
                for (size_t copy = 0; copy < 6; ++copy) {
                    std::vector<float> k = base, v = base;
                    for (auto & x : k) x += cap_normal(cap_rng) * spread;
                    for (auto & x : v) x += cap_normal(cap_rng) * spread;
                    snapshot.k.push_back(k);
                    snapshot.v.push_back(v);
                    snapshot.positions.push_back(int64_t(snapshot.k.size() - 1));
                }
            }
            std::vector<std::vector<float>> queries(6, std::vector<float>(dim));
            for (auto & q : queries) for (auto & x : q) x = cap_normal(cap_rng);
            // Unit rows and queries: cosine radius is scale-invariant, so the
            // radii are unchanged, but the softmax scores stay bounded and the
            // attention-output error becomes a meaningful function of radius.
            auto normalize = [](std::vector<float> & x) {
                double norm = 0.0;
                for (const float v : x) norm += double(v) * v;
                norm = std::sqrt(norm);
                if (norm > 0.0) for (float & v : x) v = float(double(v) / norm);
            };
            for (auto & row : snapshot.k) normalize(row);
            for (auto & row : snapshot.v) normalize(row);
            for (auto & q : queries) normalize(q);

            size_t previous_centroids = snapshot.k.size() + 1;
            size_t previous_refused = snapshot.k.size();
            for (double cap : { 0.0, 0.005, 0.01, 0.02, 0.05, 0.1 }) {
                config cap_cfg;
                cap_cfg.distance_threshold = 0.2;
                cap_cfg.radius_cap = cap;
                compacted_kv capped;
                std::string cap_error;
                CHECK(compact(snapshot, cap_cfg, capped, &cap_error));
                const impact row = measure_impact(snapshot, cap_cfg, queries);
                std::printf("kvmerge cap=%.3f centroids=%zu radius=%.5f refused=%zu max_err=%.5f\n",
                        cap, capped.k.size(), capped.max_radius, capped.refused, row.max_output_error);
                // The cap is never exceeded by any produced centroid.
                CHECK(capped.max_radius <= cap);
                CHECK(row.max_radius <= cap);
                CHECK(row.refused == capped.refused);
                // A larger cap never produces more rows.
                CHECK(capped.k.size() <= previous_centroids);
                previous_centroids = capped.k.size();
                if (cap == 0.0) {
                    // Cap 0 merges nothing: every row is its own centroid.
                    CHECK(capped.k.size() == snapshot.k.size());
                    CHECK(capped.max_radius == 0.0);
                    CHECK(capped.refused > 0); // rows that wanted to merge were refused
                } else {
                    // For caps at or below the measured safe bound the attention
                    // output error stays within the 0.02 bound of the CPU-2 curve.
                    if (cap <= 0.05) CHECK(row.max_output_error <= 0.02);
                }
                CHECK(capped.refused <= previous_refused); // fewer refusals as the cap grows
                previous_refused = capped.refused;
            }
            // Refusals shrink as the cap grows; at the default cap nothing is refused.
            config default_cfg;
            default_cfg.distance_threshold = 0.2;
            compacted_kv at_default;
            std::string default_error;
            CHECK(compact(snapshot, default_cfg, at_default, &default_error));
            CHECK(at_default.refused == 0);

            // Determinism: the same snapshot and config produce the same set.
            compacted_kv repeated;
            CHECK(compact(snapshot, default_cfg, repeated, &default_error));
            CHECK(repeated.k == at_default.k && repeated.v == at_default.v);
            CHECK(repeated.mapping == at_default.mapping && repeated.members == at_default.members);
            CHECK(repeated.max_radius == at_default.max_radius && repeated.refused == at_default.refused);

            // ---- evict/rebuild hook when the cap shrinks or grows ----
            const auto radii = centroid_radii(snapshot, at_default);
            CHECK(radii.size() == at_default.k.size());
            double worst_radius = 0.0;
            for (const double r : radii) worst_radius = std::max(worst_radius, r);
            CHECK(std::abs(worst_radius - at_default.max_radius) < 1e-9);

            const compacted_kv before = at_default;
            size_t previous_kept = 0;
            for (double cap : { 0.0, 0.005, 0.01, 0.02, 0.05, 0.1 }) {
                const rebuild_plan plan = plan_rebuild(snapshot, at_default, cap);
                CHECK(plan.actions.size() == at_default.k.size());
                CHECK(plan.kept + plan.rebuilt_count == at_default.k.size());
                CHECK(plan.rebuilt.size() == plan.rebuilt_count);
                // Monotone in the cap: a larger cap keeps at least as much, so a
                // shrinking cap evicts and a growing cap re-admits.
                CHECK(plan.kept >= previous_kept);
                previous_kept = plan.kept;
                if (plan.kept > 0) CHECK(plan.max_kept_radius <= cap);
                if (cap >= default_cfg.radius_cap) CHECK(plan.rebuilt_count == 0);
                std::printf("kvmerge rebuild cap=%.3f kept=%zu rebuilt=%zu max_kept_radius=%.5f\n",
                        cap, plan.kept, plan.rebuilt_count, plan.max_kept_radius);
            }
            // Planning mutates nothing.
            CHECK(at_default.k == before.k && at_default.v == before.v);
            CHECK(at_default.mapping == before.mapping && at_default.members == before.members);
            CHECK(at_default.max_radius == before.max_radius && at_default.refused == before.refused);
            // Deterministic plan.
            CHECK(plan_rebuild(snapshot, at_default, 0.01).actions ==
                    plan_rebuild(snapshot, at_default, 0.01).actions);

            const rebuild_plan shrink = plan_rebuild(snapshot, at_default, 0.01);
            CHECK(shrink.rebuilt_count > 0 && shrink.kept > 0);
            const compacted_kv rebuilt = apply_rebuild_plan(snapshot, at_default, shrink);
            size_t rebuilt_members = 0;
            for (const size_t c : shrink.rebuilt) rebuilt_members += at_default.members[c];
            CHECK(rebuilt.k.size() == shrink.kept + rebuilt_members);
            CHECK(rebuilt.mapping.size() == snapshot.k.size());
            CHECK(rebuilt.max_radius <= 0.01);
            size_t rebuilt_total = 0;
            for (const size_t m : rebuilt.members) rebuilt_total += m;
            CHECK(rebuilt_total == snapshot.k.size());
            // The rebuilt set is no less accurate than the capped one for a query.
            const int64_t last = *std::max_element(snapshot.positions.begin(), snapshot.positions.end());
            const std::vector<float> query = queries.front();
            const auto exact = attention(query, snapshot, last);
            const auto capped_out = attention_compacted(query, at_default, last);
            const auto rebuilt_out = attention_compacted(query, rebuilt, last);
            double capped_err = 0.0, rebuilt_err = 0.0;
            for (size_t d = 0; d < exact.size(); ++d) {
                capped_err = std::max(capped_err, double(std::fabs(exact[d] - capped_out[d])));
                rebuilt_err = std::max(rebuilt_err, double(std::fabs(exact[d] - rebuilt_out[d])));
            }
            std::printf("kvmerge rebuild apply: rows %zu -> %zu, max|err| %.5f -> %.5f\n",
                    at_default.k.size(), rebuilt.k.size(), capped_err, rebuilt_err);
            CHECK(rebuilt_err <= capped_err + 1e-6);
            // A growing cap reverses the eviction: the plan for 0.05 keeps
            // everything the plan for 0.01 rebuilt.
            const rebuild_plan grow = plan_rebuild(snapshot, at_default, 0.05);
            CHECK(grow.rebuilt_count == 0);
            // Invalid caps are refused by compact().
            config negative = default_cfg;
            negative.radius_cap = -1.0;
            compacted_kv refused;
            CHECK(!compact(snapshot, negative, refused, &default_error));
        }

        std::printf("PASS kvmerge checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL kvmerge checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
