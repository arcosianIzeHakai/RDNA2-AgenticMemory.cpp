#pragma once
// 1123 Graph-based dynamic KV-cache compression - first slice.
//
// KV entries are nodes of a similarity graph; entries closer than a threshold
// are merged into one centroid. This is the pure merging core (greedy
// centroid clustering with a tunable distance threshold); the KV-cache
// consumer that swaps merged rows in the cache is a later slice.

#include <cstddef>
#include <string>
#include <vector>

namespace server_kvmerge {

struct config {
    double distance_threshold = 0.10; // cosine distance below which entries merge
    size_t max_centroids      = 0;    // 0 = unbounded
    size_t max_vectors        = 1u << 20;
    double radius_cap         = 0.05; // compaction radius cap; 0 refuses every merge
};

struct result {
    bool                            ok = false;
    std::string                     error;
    std::vector<std::vector<float>>  centroids;
    std::vector<size_t>             members;    // vectors per centroid
    std::vector<size_t>             assignment; // centroid of each input
    double                          max_radius = 0.0; // worst member->centroid cosine distance
};

// Merges similar vectors (cosine distance <= threshold). Deterministic: inputs
// are visited in order and a vector joins the nearest existing centroid that
// is within the threshold, otherwise it starts a new one.
result merge(const std::vector<std::vector<float>> & vectors, const config & cfg = {});

// Cosine distance in [0, 2], or 2 for mismatched/empty vectors.
double cosine_distance(const std::vector<float> & a, const std::vector<float> & b);

// A cache snapshot: one K and V row per position.
struct kv_snapshot {
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    std::vector<int64_t> positions;
};

// The compacted set: merged K rows, member-weighted mean V rows, the original
// row -> compacted row mapping, member counts, the highest original position
// per compacted row (causal order preserved) and the merge radius.
struct compacted_kv {
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;
    std::vector<size_t> mapping;
    std::vector<size_t> members;
    std::vector<int64_t> positions;
    double max_radius = 0.0;
    size_t refused = 0; // rows refused a merge by the radius cap
};

// Radius-capped compaction: a row merges only when the resulting centroid keeps
// every member (including the new one) at cosine distance <= cfg.radius_cap.
// Refused rows form their own centroid, so the radius cap takes precedence over
// max_centroids. cfg.radius_cap == 0 refuses every merge; max_radius is the
// worst radius actually produced and refused counts the cap refusals.
bool compact(const kv_snapshot & in, const config & cfg, compacted_kv & out, std::string * error = nullptr);

// Reference attention for one query over the causal rows (position <= query).
std::vector<float> attention(const std::vector<float> & query, const kv_snapshot & kv, int64_t query_pos);

// The same over the compacted set; each centroid weighs as its member count.
std::vector<float> attention_compacted(const std::vector<float> & query, const compacted_kv & kv, int64_t query_pos);

// One row of the compression/quality trade-off curve.
struct impact {
    size_t rows = 0;
    size_t centroids = 0;
    double compression_ratio = 0.0; // centroids / rows (lower is more compressed)
    double max_radius = 0.0;
    double max_output_error = 0.0;  // worst attention output difference over queries
    double mean_output_error = 0.0;
    size_t refused = 0;
};

// Compacts one snapshot at a threshold and measures the attention-output error
// for a set of queries evaluated at the last position. This legacy overload is
// uncapped so earlier receipts stay reproducible; use the config overload for
// the radius-capped policy.
impact measure_impact(const kv_snapshot & snapshot, double threshold,
        const std::vector<std::vector<float>> & queries);

// The radius-capped policy, reporting the max radius actually produced and the
// number of rows refused a merge.
impact measure_impact(const kv_snapshot & snapshot, const config & cfg,
        const std::vector<std::vector<float>> & queries);

// Per-centroid radius: worst member-to-centroid cosine distance.
std::vector<double> centroid_radii(const kv_snapshot & in, const compacted_kv & compacted);

enum class centroid_action { keep, rebuild };

// Pure decision hook for a shrinking or growing cap: a centroid whose radius
// exceeds `cap` is rebuilt from its members, the rest are kept. The decision is
// a monotone function of the cap (a larger cap keeps at least what a smaller
// one kept), so a shrinking cap evicts and a growing cap re-admits. Nothing is
// mutated - the caller applies the plan.
struct rebuild_plan {
    std::vector<centroid_action> actions; // per compacted centroid
    std::vector<size_t> rebuilt;          // centroid indices to rebuild from members
    size_t kept = 0;
    size_t rebuilt_count = 0;
    double max_kept_radius = 0.0;
};

rebuild_plan plan_rebuild(const kv_snapshot & in, const compacted_kv & compacted, double cap);

// Applies a plan purely: returns the rebuilt set (kept centroids plus one row
// per member of a rebuilt centroid). The input is left untouched.
compacted_kv apply_rebuild_plan(const kv_snapshot & in, const compacted_kv & compacted,
        const rebuild_plan & plan);

// The input row that keeps a centroid's cache storage: its member with the
// highest position (ties: the highest row index). Causal order is preserved
// because the representative is never earlier than any member, and every other
// member can be freed without hiding a row that was already visible to future
// queries. Returns one entry per centroid, or an empty vector on bad input.
std::vector<size_t> representatives(const kv_snapshot & in, const compacted_kv & compacted);

} // namespace server_kvmerge
